"""Shared utilities for the standalone ExoPath model-analysis experiments.

This module deliberately imports and calls the repository's existing model,
data, loss, and training implementations without editing them.
"""

from __future__ import annotations

import copy
import csv
import hashlib
import importlib
import json
import os
import platform
import random
import socket
import subprocess
import sys
import time
from argparse import Namespace
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader


SEED = 2025
REPO_ROOT = Path(__file__).resolve().parents[2]
ANALYSIS_DIR = REPO_ROOT / "experiments" / "model_analysis"
RESULTS_DIR = REPO_ROOT / "results" / "model_analysis"
FIGURES_DIR = REPO_ROOT / "figures" / "model_analysis"
CHECKPOINTS_DIR = RESULTS_DIR / "checkpoints"
DATA_ROOT = REPO_ROOT.parent / "Time-Series-Library" / "dataset"
FIG8_BENCHMARK_BATCH = 8
# Direct execution of a script under ``experiments/model_analysis`` or
# ``experiments/appendix_analysis`` otherwise places only that directory on
# sys.path. Add the repository root so the unchanged ``models``, ``exp``, and
# ``data_provider`` packages resolve.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def ensure_dirs() -> None:
    for path in (RESULTS_DIR, FIGURES_DIR, CHECKPOINTS_DIR):
        path.mkdir(parents=True, exist_ok=True)


def seed_everything(seed: int = SEED) -> None:
    """Apply the exact single-seed policy required by Section 4.4."""
    if seed != SEED:
        raise ValueError(f"Model analysis is fixed to seed={SEED}; received {seed}.")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    # These calls are safe on a CPU build and make the policy explicit.
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _base_namespace() -> Namespace:
    """Defaults mirroring run.py, including fields used by repository models."""
    return Namespace(
        task_name="long_term_forecast",
        is_training=1,
        model_id="analysis",
        model="ExoPath",
        data="custom",
        root_path="",
        data_path="",
        features="MS",
        target="OT",
        freq="h",
        checkpoints=str(CHECKPOINTS_DIR),
        seq_len=96,
        label_len=48,
        pred_len=96,
        seasonal_patterns="Monthly",
        inverse=False,
        enc_in=7,
        dec_in=7,
        c_out=1,
        d_model=64,
        n_heads=8,
        e_layers=2,
        d_layers=1,
        d_ff=2048,
        moving_avg=25,
        factor=1,
        distil=True,
        dropout=0.1,
        embed="timeF",
        activation="gelu",
        channel_independence=1,
        decomp_method="moving_avg",
        use_norm=1,
        down_sampling_layers=0,
        down_sampling_window=1,
        down_sampling_method=None,
        seg_len=96,
        num_workers=0,
        itr=1,
        train_epochs=30,
        batch_size=32,
        patience=7,
        learning_rate=1e-4,
        weight_decay=0.0,
        des="model_analysis",
        loss="MSE",
        lradj="type3",
        use_amp=False,
        use_gpu=1,
        gpu=0,
        gpu_type="cuda",
        use_multi_gpu=False,
        devices="0",
        device_ids=[0],
        p_hidden_dims=[128, 128],
        p_hidden_layers=2,
        use_dtw=False,
        augmentation_ratio=0,
        seed=SEED,
        jitter=False,
        scaling=False,
        permutation=False,
        randompermutation=False,
        magwarp=False,
        timewarp=False,
        windowslice=False,
        windowwarp=False,
        rotation=False,
        spawner=False,
        dtwwarp=False,
        shapedtwwarp=False,
        wdba=False,
        discdtw=False,
        discsdtw=False,
        extra_tag="",
        top_k=5,
        patch_len=16,
        individual=False,
        alpha=0.5,
        beta=0.5,
        # Native XLinear temporal feed-forward width.  ExoPath uses d_ff
        # below; keep this separate because XLinear's implementation really
        # expects t_ff.
        t_ff=0,
        num_groups=0,
        use_dbloss=1,
        dbloss_alpha=0.5,
        dbloss_beta=0.5,
        clip_strategy="norm_clip_1.0",
        output_attention=False,
        num_class=2,
    )


def dataset_args(name: str, model: str = "ExoPath", rank: Optional[int] = None) -> Namespace:
    """Return the paper-aligned seed-2025 configuration for one analysis dataset."""
    args = _base_namespace()
    key = name.strip().lower()
    args.model = model

    if key in {"be", "epf-be", "epf_be"}:
        # Exact architecture/optimization setting from
        # script_val/exogenous_forecast/EPF/BE_MS_24.sh.  The analysis seed is
        # fixed globally to 2025 for consistency with Section 4.4.
        args.model_id = "BE_MS_168_24"
        args.root_path = str(DATA_ROOT / "EPF")
        args.data_path = "BE.csv"
        args.seq_len, args.label_len, args.pred_len = 168, 84, 24
        args.enc_in = args.dec_in = 3
        args.c_out = 1
        args.learning_rate = 6.368133933086496e-4
        args.weight_decay = 2.620800401732645e-7
        args.lradj = "cosine"
        args.patience = 20
        args.d_model = 512
        args.d_ff = 1536
        args.num_groups = 8
        args.batch_size = 8
        args.dropout = 0.5
        args.dbloss_alpha = 0.2
        args.dbloss_beta = 0.3
    elif key in {"de", "epf-de", "epf_de"}:
        args.model_id = "DE_MS_168_24"
        args.root_path = str(DATA_ROOT / "EPF")
        args.data_path = "DE.csv"
        args.seq_len, args.label_len, args.pred_len = 168, 84, 24
        args.enc_in = args.dec_in = 3
        args.c_out = 1
        args.learning_rate = 7e-4
        args.weight_decay = 0.0
        args.lradj = "type3"
        args.patience = 7
        args.d_model = 64
        args.d_ff = 2048
        args.num_groups = 24
        args.batch_size = 24
        args.dropout = 0.05
        args.dbloss_alpha = 0.65
        args.dbloss_beta = 0.0
    elif key in {"fr", "epf-fr", "epf_fr"}:
        # Exact MS/24 configuration from
        # script_val/exogenous_forecast/EPF/FR_MS_24.sh.
        args.model_id = "FR_MS_168_24"
        args.root_path = str(DATA_ROOT / "EPF")
        args.data_path = "FR.csv"
        args.seq_len, args.label_len, args.pred_len = 168, 84, 24
        args.enc_in = args.dec_in = 3
        args.c_out = 1
        args.learning_rate = 3e-4
        args.weight_decay = 0.0
        args.lradj = "cos_warmup"
        args.patience = 10
        args.d_model = 640
        args.d_ff = 4096
        args.num_groups = 12
        args.batch_size = 8
        args.dropout = 0.5
        args.dbloss_alpha = 0.05
        args.dbloss_beta = 0.65
    elif key in {"np", "epf-np", "epf_np"}:
        args.model_id = "NP_MS_168_24"
        args.root_path = str(DATA_ROOT / "EPF")
        args.data_path = "NP.csv"
        args.seq_len, args.label_len, args.pred_len = 168, 84, 24
        args.enc_in = args.dec_in = 3
        args.c_out = 1
        args.learning_rate = 1e-3
        args.weight_decay = 0.0
        args.lradj = "cosine"
        args.patience = 15
        args.d_model = 256
        args.d_ff = 5120
        args.num_groups = 12
        args.batch_size = 192
        args.dropout = 0.15
        args.dbloss_alpha = 0.65
        args.dbloss_beta = 0.05
    elif key in {"pjm", "epf-pjm", "epf_pjm"}:
        args.model_id = "PJM_MS_168_24"
        args.root_path = str(DATA_ROOT / "EPF")
        args.data_path = "PJM.csv"
        args.seq_len, args.label_len, args.pred_len = 168, 84, 24
        args.enc_in = args.dec_in = 3
        args.c_out = 1
        args.learning_rate = 5e-5
        args.weight_decay = 0.0
        args.lradj = "cosine"
        args.patience = 10
        args.d_model = 640
        args.d_ff = 4096
        args.num_groups = 24
        args.batch_size = 32
        args.dropout = 0.45
        args.dbloss_alpha = 0.05
        args.dbloss_beta = 0.25
    elif key in {"weather", "weather-ms", "weather_ms"}:
        args.model_id = "weather_MS_96_96"
        args.root_path = str(DATA_ROOT / "weather")
        args.data_path = "weather.csv"
        args.seq_len, args.label_len, args.pred_len = 96, 48, 96
        args.enc_in = args.dec_in = 21
        args.c_out = 1
        args.learning_rate = 7e-3
        args.weight_decay = 0.0
        args.lradj = "cos_warmup"
        args.patience = 5
        args.d_model = 64
        args.d_ff = 2048
        args.num_groups = 21
        args.batch_size = 160
        args.dropout = 0.1
        args.dbloss_alpha = 0.4
        args.dbloss_beta = 0.25
    elif key in {"ecl", "electricity", "electricity-ms", "electricity_ms"}:
        args.model_id = "electricity_MS_96_96"
        args.root_path = str(DATA_ROOT / "electricity")
        args.data_path = "electricity.csv"
        args.seq_len, args.label_len, args.pred_len = 96, 48, 96
        args.enc_in = args.dec_in = 321
        args.c_out = 1
        args.learning_rate = 5e-4
        args.weight_decay = 3e-7
        args.lradj = "type3"
        args.patience = 10
        args.d_model = 256
        args.d_ff = 5120
        # Paper operating point for ECL-MS/96. Keep this synchronized with
        # script_val/exogenous_forecast/ECL/electricity_MS_96.sh.
        args.num_groups = 32
        args.batch_size = 8
        args.dropout = 0.1
        args.dbloss_alpha = 0.3
        args.dbloss_beta = 0.4
    elif key in {"etth1", "etth1-ms", "etth1_ms"}:
        # Exact MS/96 configuration from
        # script_val/exogenous_forecast/ETTh1/ETTh1_MS_96.sh.
        args.model_id = "ETTh1_MS_96_96"
        args.data = "ETTh1"
        args.root_path = str(DATA_ROOT / "ETT-small")
        args.data_path = "ETTh1.csv"
        args.seq_len, args.label_len, args.pred_len = 96, 48, 96
        args.enc_in = args.dec_in = 7
        args.c_out = 1
        args.learning_rate = 4e-3
        args.weight_decay = 0.0
        args.lradj = "type3"
        args.patience = 10
        args.d_model = 192
        args.d_ff = 64
        args.num_groups = 16
        args.batch_size = 8
        args.dropout = 0.05
        args.dbloss_alpha = 0.85
        args.dbloss_beta = 0.8
    elif key in {"traffic", "traffic-ms", "traffic_ms"}:
        # Exact MS/96 configuration from
        # script_val/exogenous_forecast/Traffic/traffic_MS_96.sh.
        args.model_id = "traffic_MS_96_96"
        args.root_path = str(DATA_ROOT / "traffic")
        args.data_path = "traffic.csv"
        args.seq_len, args.label_len, args.pred_len = 96, 48, 96
        args.enc_in = args.dec_in = 862
        args.c_out = 1
        args.learning_rate = 3e-4
        args.weight_decay = 0.0
        args.lradj = "type3"
        args.patience = 15
        args.d_model = 640
        args.d_ff = 1024
        args.num_groups = 16
        args.batch_size = 16
        args.dropout = 0.25
        args.dbloss_alpha = 0.6
        args.dbloss_beta = 0.1
    else:
        raise ValueError(f"Unknown model-analysis dataset: {name}")

    if rank is not None:
        args.num_groups = int(rank)
    args.seed = SEED
    args.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return args


# ============================================================================
# Figure 7: official/recommended ECL-MS/96 baseline configurations
# ============================================================================




def _set_fields(
    args,
    **kwargs,
):
    for key, value in kwargs.items():

        setattr(
            args,
            key,
            value,
        )

    return args


def _figure8_ecl_ms96_base(
    model: str,
):
    """
    Task-only ECL-MS/96 configuration.

    Baseline architecture/training settings are added
    separately inside baseline_args().
    """

    args = _base_namespace()

    args.task_name = (
        "long_term_forecast"
    )

    args.is_training = 1
    args.model = model

    args.data = "custom"

    args.root_path = str(
        DATA_ROOT
        / "electricity"
    )

    args.data_path = (
        "electricity.csv"
    )

    args.features = "MS"
    args.target = "OT"
    args.freq = "h"

    args.seq_len = 96
    args.label_len = 48
    args.pred_len = 96

    args.enc_in = 321
    args.dec_in = 321
    args.c_out = 1

    # --------------------------------------------------
    # TimeXer / TSLib benchmark defaults.
    # These are overridden where exact model settings
    # are available.
    # --------------------------------------------------

    args.d_model = 512
    args.n_heads = 8
    args.e_layers = 2
    args.d_layers = 1
    args.d_ff = 2048

    args.factor = 1
    args.dropout = 0.1

    args.embed = "timeF"
    args.activation = "gelu"

    args.moving_avg = 25

    args.train_epochs = 10
    args.batch_size = 32
    args.patience = 3

    args.learning_rate = 1e-4
    args.weight_decay = 0.0

    args.loss = "MSE"
    args.lradj = "type1"

    args.use_amp = False
    args.use_dbloss = 0

    args.clip_strategy = "None"

    # PatchTST defaults.
    args.patch_len = 16
    args.stride = 8

    args.fc_dropout = 0.05
    args.head_dropout = 0.0

    args.revin = 1
    args.affine = 0

    args.subtract_last = 0
    args.decomposition = 0

    args.kernel_size = 25
    args.individual = False

    # Global Section 4.4 seed.
    args.seed = SEED
    args.random_seed = SEED

    args.augmentation_ratio = 0

    args.use_gpu = 1
    args.gpu = 0

    return args


def baseline_args(
    model: str,
):
    """
    Figure-8 ECL-MS/96 configuration.

    REUSE OLD CHECKPOINT:
        ExoPath
        CrossLinear
        DLinear
        TimeMixer

    RERUN WITH NEW CHECKPOINT:
        TimeXer
        XLinear
        iTransformer
        PatchTST
        TiDE

    Only ExoPath uses DBLoss.
    """

    canonical = {
        "exopath": "ExoPath",
        "timexer": "TimeXer",
        "crosslinear": "CrossLinear",
        "xlinear": "XLinear",
        "itransformer": "iTransformer",
        "dlinear": "DLinear",
        "patchtst": "PatchTST",
        "timemixer": "TimeMixer",
        "tide": "TiDE",
    }

    key = (
        model
        .strip()
        .casefold()
    )

    if key not in canonical:

        raise ValueError(
            "No Figure-8 configuration "
            f"registered for {model!r}."
        )

    model = canonical[key]

    # ==================================================
    # ExoPath
    # KEEP OLD CHECKPOINT
    # ==================================================

    if model == "ExoPath":

        args = dataset_args(
            "ECL",
            model="ExoPath",
        )

        args.use_dbloss = 1

        args.dbloss_alpha = 0.3
        args.dbloss_beta = 0.4

        args.num_groups = 32

        args.figure8_retrain = False

        args.figure8_train_impl = (
            "generic"
        )

        args.figure8_config_scope = (
            "paper ECL-MS/96"
        )

        args.figure8_config_source = (
            "ExoPath paper configuration"
        )

        args.figure8_reference_seed = 2025

        args.model_id = (
            "electricity_MS_96_96_"
            "ExoPath_"
            "paper_r32_dbloss_seed2025"
        )

        return args

    # ==================================================
    # Generic baseline ECL task.
    # ==================================================

    args = _figure8_ecl_ms96_base(
        model
    )

    # ==================================================
    # TimeXer
    # RERUN
    #
    # Exact released ECL-MS/96 hyperparameters.
    # We still use seed=2025 for the final common
    # Section 4.4 experiment.
    # ==================================================

    if model == "TimeXer":

        _set_fields(
            args,

            c_out=321,

            e_layers=1,

            factor=3,

            d_model=512,
            d_ff=2048,

            n_heads=8,

            patch_len=16,

            dropout=0.1,

            batch_size=4,

            learning_rate=1e-4,

            train_epochs=10,
            patience=3,

            lradj="type1",
        )

        args.figure8_retrain = True

        args.figure8_train_impl = (
            "generic"
        )

        args.figure8_config_scope = (
            "exact released "
            "ECL-MS/96 hyperparameters"
        )

        args.figure8_config_source = (
            "TimeXer official "
            "ECL exogenous script"
        )

        args.figure8_reference_seed = 2021

        args.model_id = (
            "electricity_MS_96_96_"
            "TimeXer_"
            "rerunV3_seed2025"
        )

    # ==================================================
    # CrossLinear
    # KEEP OLD CHECKPOINT
    # ==================================================

    elif model == "CrossLinear":

        _set_fields(
            args,

            c_out=1,

            patch_len=2,

            d_model=256,
            d_ff=1024,

            alpha=1.0,
            beta=1.0,

            batch_size=16,

            learning_rate=1e-4,

            train_epochs=10,
            patience=3,

            lradj="type1",
        )

        args.figure8_retrain = False

        args.figure8_train_impl = (
            "generic"
        )

        args.figure8_config_scope = (
            "exact official "
            "ECL-MS/96"
        )

        args.figure8_config_source = (
            "CrossLinear official "
            "ECL exogenous script"
        )

        args.figure8_reference_seed = 2021

        # Must stay compatible with old checkpoint.
        args.model_id = (
            "electricity_MS_96_96_"
            "CrossLinear_"
            "official_ms96_seed2025"
        )

    # ==================================================
    # XLinear
    # RERUN
    #
    # Architecture from official electricity_ms.sh.
    # Training goes through exp_main_xlinear.Exp_Main.
    # ==================================================

    elif model == "XLinear":

        _set_fields(
            args,

            c_out=1,

            d_model=2048,

            # XLinear-native temporal width; not an ExoPath d_ff setting.
            t_ff=512,
            c_ff=24,

            c_dropout=0.0,

            t_dropout=0.5,

            head_dropout=0.7,

            embed_dropout=0.0,

            # run_longExp.py default.
            dropout=0.05,

            usenorm=1,

            batch_size=32,

            learning_rate=1e-4,

            train_epochs=30,

            patience=3,

            lradj="type3",

            pct_start=0.3,

            num_workers=10,

            itr=1,

            des="Exp",
        )

        args.figure8_retrain = True

        args.figure8_train_impl = (
            "xlinear_native"
        )

        args.figure8_config_scope = (
            "native XLinear training logic, "
            "common ECL split"
        )

        args.figure8_config_source = (
            "XLinear electricity_ms.sh + "
            "exp_main_xlinear.py"
        )

        args.figure8_reference_seed = 2025

        args.model_id = (
            "electricity_MS_96_96_"
            "XLinear_"
            "nativeExp_rerunV3_seed2025"
        )

    # ==================================================
    # iTransformer
    # RERUN
    #
    # Official iTransformer ECL/96 multivariate profile,
    # adapted only from features=M to the common Figure-8 MS task.
    # Official script: e_layers=3, d_model=512, d_ff=512,
    # batch_size=16, learning_rate=5e-4.
    # ==================================================

    elif model == "iTransformer":

        _set_fields(
            args,

            c_out=321,

            d_model=512,
            d_ff=512,

            n_heads=8,

            e_layers=3,
            d_layers=1,

            factor=1,

            dropout=0.1,

            batch_size=16,

            learning_rate=5e-4,

            train_epochs=10,
            patience=3,

            lradj="type1",
        )

        args.figure8_retrain = True

        args.figure8_train_impl = (
            "generic"
        )

        args.figure8_config_scope = (
            "official ECL/96 profile adapted M->MS"
        )

        args.figure8_config_source = (
            "iTransformer official ECL multivariate script"
        )

        args.figure8_reference_seed = 2023

        args.model_id = (
            "electricity_MS_96_96_"
            "iTransformer_officialECLadaptMS_"
            "rerunV3_seed2025"
        )

    # ==================================================
    # DLinear
    # KEEP OLD CHECKPOINT
    #
    # Your current result already matches the
    # benchmark result almost exactly.
    # ==================================================

    elif model == "DLinear":

        _set_fields(
            args,

            c_out=321,

            moving_avg=25,

            individual=False,

            batch_size=32,

            learning_rate=1e-4,

            train_epochs=10,

            patience=3,

            lradj="type1",
        )

        args.figure8_retrain = False

        args.figure8_train_impl = (
            "generic"
        )

        args.figure8_config_scope = (
            "existing verified "
            "ECL-MS/96 reproduction"
        )

        args.figure8_config_source = (
            "existing DLinear checkpoint"
        )

        args.figure8_reference_seed = 2021

        # Old checkpoint namespace.
        args.model_id = (
            "electricity_MS_96_96_"
            "DLinear_"
            "ecl96_adapted_ms_seed2025"
        )

    # ==================================================
    # PatchTST
    # RERUN
    #
    # Official Time-Series-Library ECL/96 PatchTST profile,
    # adapted only from features=M to the common Figure-8 MS task.
    # The released ECL script explicitly sets factor=3 and batch_size=16.
    # d_model/d_ff/lr use the corresponding repository defaults.
    # ==================================================

    elif model == "PatchTST":

        _set_fields(
            args,

            c_out=321,

            d_model=512,
            d_ff=2048,

            n_heads=8,

            e_layers=2,
            d_layers=1,

            factor=3,

            dropout=0.1,

            patch_len=16,
            stride=8,

            batch_size=16,

            learning_rate=1e-4,

            train_epochs=10,
            patience=3,

            lradj="type1",
        )

        args.figure8_retrain = True

        args.figure8_train_impl = (
            "generic"
        )

        args.figure8_config_scope = (
            "official ECL/96 profile adapted M->MS"
        )

        args.figure8_config_source = (
            "Time-Series-Library official ECL PatchTST script"
        )

        args.figure8_reference_seed = 2021

        args.model_id = (
            "electricity_MS_96_96_"
            "PatchTST_officialECLadaptMS_"
            "rerunV3_seed2025"
        )

    # ==================================================
    # TimeMixer
    # KEEP OLD CHECKPOINT
    # ==================================================

    elif model == "TimeMixer":

        _set_fields(
            args,

            label_len=0,

            c_out=321,

            d_model=16,
            d_ff=32,

            e_layers=3,
            d_layers=1,

            factor=3,

            dropout=0.1,

            channel_independence=1,

            decomp_method="moving_avg",

            use_norm=1,

            down_sampling_layers=3,

            down_sampling_window=2,

            down_sampling_method="avg",

            batch_size=32,

            learning_rate=1e-2,

            train_epochs=20,

            patience=10,

            lradj="TST",

            pct_start=0.2,
        )

        args.figure8_retrain = False

        args.figure8_train_impl = (
            "generic"
        )

        args.figure8_config_scope = (
            "existing verified "
            "ECL-MS/96 reproduction"
        )

        args.figure8_config_source = (
            "existing TimeMixer checkpoint"
        )

        args.figure8_reference_seed = 2021

        args.model_id = (
            "electricity_MS_96_96_"
            "TimeMixer_"
            "ecl96_adapted_ms_seed2025"
        )

    # ==================================================
    # TiDE
    # RERUN
    #
    # No dedicated official ECL TiDE shell was found.
    # Use the repository TiDE implementation/default profile under
    # the common ECL-MS/96 protocol, and describe it as such.
    # ==================================================

    elif model == "TiDE":

        _set_fields(
            args,

            c_out=1,

            d_model=512,
            d_ff=2048,

            e_layers=2,
            d_layers=1,

            dropout=0.1,

            batch_size=32,

            learning_rate=1e-4,

            train_epochs=10,
            patience=3,

            lradj="type1",
        )

        args.figure8_retrain = True

        args.figure8_train_impl = (
            "generic"
        )

        args.figure8_config_scope = (
            "TSLib implementation under common ECL-MS/96"
        )

        args.figure8_config_source = (
            "TSLib TiDE implementation/defaults; "
            "no dedicated official ECL script found"
        )

        args.figure8_reference_seed = 2021

        args.model_id = (
            "electricity_MS_96_96_"
            "TiDE_TSLibMS_"
            "rerunV3_seed2025"
        )

    else:

        raise AssertionError(
            model
        )

    # Only ExoPath uses DBLoss.
    args.use_dbloss = 0

    args.seed = SEED
    args.random_seed = SEED

    return args
    

def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    return model.module if hasattr(model, "module") else model


def build_experiment(args: Namespace):
    from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast

    seed_everything(args.seed)
    return Exp_Long_Term_Forecast(args)


def make_setting(args: Namespace, suffix: str = "") -> str:
    stem = f"long_term_forecast_{args.model_id}_sl{args.seq_len}_pl{args.pred_len}_0"
    return f"{stem}_{suffix}" if suffix else stem


def checkpoint_for_setting(args: Namespace, setting: str) -> Path:
    return Path(args.checkpoints) / setting / "checkpoint.pth"


def find_checkpoint(explicit: Optional[str], args: Namespace, setting: Optional[str] = None) -> Optional[Path]:
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint does not exist: {path}")
        return path
    candidates: List[Path] = []
    if setting:
        candidates.append(checkpoint_for_setting(args, setting))
    candidates.extend(
        [
            CHECKPOINTS_DIR / args.model / args.model_id / "checkpoint.pth",
            REPO_ROOT / "checkpoints" / args.model_id / "checkpoint.pth",
        ]
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return None


def load_checkpoint(model: torch.nn.Module, checkpoint: Path, device: torch.device) -> None:
    payload = torch.load(str(checkpoint), map_location=device)
    if isinstance(payload, Mapping):
        for key in ("state_dict", "model_state_dict", "model"):
            if key in payload and isinstance(payload[key], Mapping):
                payload = payload[key]
                break
    if not isinstance(payload, Mapping):
        raise TypeError(f"Unsupported checkpoint payload in {checkpoint}")
    state = dict(payload)
    target = model.state_dict()
    if state and all(str(k).startswith("module.") for k in state) and not all(
        str(k).startswith("module.") for k in target
    ):
        state = {str(k)[7:]: v for k, v in state.items()}
    model.load_state_dict(state, strict=True)


def require_or_train_checkpoint(
    args: Namespace,
    explicit: Optional[str],
    setting: str,
    train_if_missing: bool,
    allow_cpu_training: bool = False,
) -> Tuple[object, Path, Dict[str, float]]:
    """Build/load a model, optionally invoking the unchanged Exp.train method."""
    checkpoint = find_checkpoint(explicit, args, setting)
    exp = build_experiment(args)
    metadata: Dict[str, float] = {}
    if checkpoint is None:
        if not train_if_missing:
            raise FileNotFoundError(
                "No checkpoint was found. Supply --checkpoint or enable training with "
                "--train_if_missing on a CUDA machine."
            )
        if not torch.cuda.is_available() and not allow_cpu_training:
            raise RuntimeError(
                "Training was requested but this environment is CPU-only. Formal Section 4.4 "
                "runs require CUDA; pass --allow_cpu_training only for debugging."
            )
        start = time.perf_counter()
        exp.train(setting)
        elapsed = time.perf_counter() - start
        checkpoint = checkpoint_for_setting(args, setting)
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Original trainer did not create {checkpoint}")
        metadata = {
            "total_training_seconds": float(elapsed),
            "training_epochs_completed": int(getattr(exp, "actual_train_epochs", 0)),
            "total_training_iters": int(getattr(exp, "total_train_iters", 0)),
        }
    else:
        load_checkpoint(exp.model, checkpoint, exp.device)
    exp.model.eval()
    return exp, checkpoint.resolve(), metadata


def prepare_batch(batch, args: Namespace, device: torch.device):
    batch_x, batch_y, batch_x_mark, batch_y_mark = batch
    batch_x = batch_x.float().to(device)
    batch_y = batch_y.float().to(device)
    batch_x_mark = batch_x_mark.float().to(device)
    batch_y_mark = batch_y_mark.float().to(device)
    dec_zeros = torch.zeros_like(batch_y[:, -args.pred_len :, :]).float()
    dec_inp = torch.cat([batch_y[:, : args.label_len, :], dec_zeros], dim=1).to(device)
    return batch_x, batch_y, batch_x_mark, batch_y_mark, dec_inp


def cropped_prediction(model: torch.nn.Module, prepared, args: Namespace):
    batch_x, batch_y, batch_x_mark, batch_y_mark, dec_inp = prepared
    outputs = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
    if isinstance(outputs, tuple):
        outputs = outputs[0]
    f_dim = -1 if args.features == "MS" else 0
    pred = outputs[:, -args.pred_len :, f_dim:]
    true = batch_y[:, -args.pred_len :, f_dim:]
    return pred, true


@torch.no_grad()
def evaluate_loader(model: torch.nn.Module, loader: DataLoader, args: Namespace, device: torch.device):
    model.eval()
    squared_error = 0.0
    absolute_error = 0.0
    count = 0
    for batch in loader:
        pred, true = cropped_prediction(model, prepare_batch(batch, args, device), args)
        squared_error += torch.sum((pred - true) ** 2).item()
        absolute_error += torch.sum(torch.abs(pred - true)).item()
        count += true.numel()
    if count == 0:
        raise RuntimeError("Evaluation loader is empty.")
    return squared_error / count, absolute_error / count


def get_data(exp, flag: str):
    return exp._get_data(flag)


def read_variable_names(args: Namespace) -> Tuple[List[str], str]:
    path = Path(args.root_path) / args.data_path
    columns = list(pd.read_csv(path, nrows=0).columns)
    if "date" not in columns:
        raise ValueError(f"Expected a 'date' column in {path}")
    if args.target not in columns:
        raise ValueError(f"Target {args.target!r} not found in {path}")
    exogenous = [c for c in columns if c not in {"date", args.target}]
    return exogenous, args.target


def exact_equal_frequency_bins(values: Sequence[float], n_bins: int = 5) -> np.ndarray:
    """Stable, exactly near-equal bins even when volatility values are tied."""
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="mergesort")
    bins = np.empty(len(values), dtype=int)
    for bin_index, positions in enumerate(np.array_split(order, n_bins)):
        bins[positions] = bin_index + 1
    return bins


def count_parameters(model: torch.nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def write_csv(path: Path, rows: Iterable[Mapping], fieldnames: Optional[Sequence[str]] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if not rows:
        raise ValueError(f"Refusing to write empty result file: {path}")
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def protected_source_files() -> List[Path]:
    roots = [REPO_ROOT / "models", REPO_ROOT / "layers", REPO_ROOT / "exp", REPO_ROOT / "data_provider"]
    files: List[Path] = [REPO_ROOT / "run.py"]
    for root in roots:
        files.extend(p for p in root.rglob("*.py") if "__pycache__" not in p.parts)
    return sorted(set(files))


def source_hashes() -> Dict[str, str]:
    result = {}
    for path in protected_source_files():
        result[str(path.relative_to(REPO_ROOT)).replace("\\", "/")] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def save_source_manifest(path: Path) -> None:
    payload = {"seed": SEED, "sha256": source_hashes()}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def verify_source_manifest(path: Path) -> Tuple[bool, List[str]]:
    expected = json.loads(path.read_text(encoding="utf-8"))["sha256"]
    current = source_hashes()
    changed = sorted(
        key for key in set(expected) | set(current) if expected.get(key) != current.get(key)
    )
    return not changed, changed


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unavailable (workspace is not a valid Git worktree)"


def environment_lines() -> List[str]:
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CUDA unavailable"
    cuda = torch.version.cuda or "CUDA unavailable"
    return [
        f"seed={SEED}",
        f"GPU={gpu}",
        f"CUDA={cuda}",
        f"PyTorch={torch.__version__}",
        f"Python={platform.python_version()}",
        f"hostname={socket.gethostname()}",
        f"platform={platform.platform()}",
        f"git_commit={git_commit()}",
    ]


def require_seed(seed: int) -> int:
    if int(seed) != SEED:
        raise ValueError(f"Only seed={SEED} is permitted for these experiments.")
    return SEED


def add_common_checkpoint_args(parser, train_default: bool = True) -> None:
    parser.add_argument("--seed", type=int, default=SEED, choices=[SEED])
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument(
        "--train_if_missing",
        action="store_true",
        default=train_default,
        help="Use the unchanged repository trainer when no checkpoint exists (default: enabled).",
    )
    parser.add_argument(
        "--no_train_if_missing",
        action="store_false",
        dest="train_if_missing",
        help="Fail instead of training when the checkpoint is missing.",
    )
    parser.add_argument("--allow_cpu_training", action="store_true")


def clone_args(args: Namespace, **updates) -> Namespace:
    result = copy.deepcopy(args)
    for key, value in updates.items():
        setattr(result, key, value)
    return result
