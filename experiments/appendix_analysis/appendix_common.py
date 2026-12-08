"""Shared configurations for the final A.1 and A.4 appendix experiments.

This module contains no model implementation. It only builds repository
argument namespaces and restores/trains the checkpoints used by the missing
context and qualitative forecasting analyses.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Mapping


REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_ANALYSIS = REPO_ROOT / "experiments" / "model_analysis"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(MODEL_ANALYSIS) not in sys.path:
    sys.path.insert(0, str(MODEL_ANALYSIS))

from common import (  # noqa: E402
    DATA_ROOT,
    SEED,
    _base_namespace,
    build_experiment,
    checkpoint_for_setting,
    dataset_args,
    find_checkpoint,
    load_checkpoint,
    make_setting,
    seed_everything,
)


APPENDIX_RESULTS = REPO_ROOT / "results" / "appendix_analysis"
APPENDIX_FIGURES = REPO_ROOT / "figures" / "appendix_analysis"
APPENDIX_CHECKPOINTS = APPENDIX_RESULTS / "checkpoints"
for directory in (APPENDIX_RESULTS, APPENDIX_FIGURES, APPENDIX_CHECKPOINTS):
    directory.mkdir(parents=True, exist_ok=True)

MISSING_DATASET = "ECL"
VISUAL_DATASET = "Weather"


def existing_result_path(filename: str) -> Path:
    """Return the canonical appendix result location."""
    return APPENDIX_RESULTS / filename


def checkpoint_record_path(checkpoint: Path | str) -> str:
    """Store a repository-relative checkpoint path for portable audit CSVs."""
    resolved = Path(checkpoint).resolve()
    try:
        return resolved.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return str(resolved)


def update_args(args, values: Mapping[str, object]):
    for key, value in values.items():
        setattr(args, key, value)
    return args


def exopath_args(
    dataset: str,
    *,
    features: str = "MS",
    seq_len: int | None = None,
    pred_len: int = 96,
):
    """Reuse the reported ExoPath setting and change only task dimensions."""
    args = dataset_args(dataset, model="ExoPath")
    if seq_len is not None:
        args.seq_len = int(seq_len)
    args.pred_len = int(pred_len)
    args.label_len = 48
    args.features = features
    args.c_out = 1 if features == "MS" else args.enc_in
    args.use_dbloss = 1
    args.seed = SEED
    args.checkpoints = str(APPENDIX_CHECKPOINTS)
    return args


WEATHER_META = {
    "data": "custom",
    "root_path": str(DATA_ROOT / "weather"),
    "data_path": "weather.csv",
    "freq": "h",
    "channels": 21,
}

WEATHER_MS_VISUAL_PROFILES: Dict[str, Dict[str, object]] = {
    "TimeXer": {
        "e_layers": 1,
        "factor": 3,
        "d_model": 128,
        "d_ff": 2048,
        "n_heads": 8,
        "dropout": 0.1,
        "batch_size": 32,
        "learning_rate": 1e-4,
        "train_epochs": 10,
        "patience": 3,
        "lradj": "type1",
        "c_out": 21,
        "use_dbloss": 0,
        "clip_strategy": "None",
    },
    "CrossLinear": {
        "patch_len": 16,
        "d_model": 256,
        "d_ff": 1024,
        "alpha": 0.5,
        "beta": 1.0,
        "batch_size": 64,
        "learning_rate": 1e-4,
        "train_epochs": 10,
        "patience": 3,
        "lradj": "type1",
        "c_out": 1,
        "use_dbloss": 0,
        "clip_strategy": "None",
    },
}


def _weather_task_args(model: str, pred_len: int):
    args = _base_namespace()
    args.model = model
    args.data = WEATHER_META["data"]
    args.root_path = WEATHER_META["root_path"]
    args.data_path = WEATHER_META["data_path"]
    args.features = "MS"
    args.target = "OT"
    args.freq = WEATHER_META["freq"]
    args.seq_len = 96
    args.label_len = 48
    args.pred_len = int(pred_len)
    args.enc_in = args.dec_in = int(WEATHER_META["channels"])
    args.c_out = 1
    args.seed = SEED
    args.checkpoints = str(APPENDIX_CHECKPOINTS)
    args.use_amp = False
    args.augmentation_ratio = 0
    return args


def weather_ms_visual_args(
    model: str,
    *,
    pred_len: int = 96,
    experiment_tag: str = "visual",
):
    """Build the fixed Weather-MS configuration for one A.4 model."""
    if not experiment_tag or any(ch.isspace() for ch in experiment_tag):
        raise ValueError("experiment_tag must be a non-empty path-safe token")
    if model == "ExoPath":
        args = exopath_args("Weather", features="MS", seq_len=96, pred_len=pred_len)
        args.model_id = (
            f"Weather_MS_96_{pred_len}_ExoPath_{experiment_tag}_seed{SEED}"
        )
        return args

    if model not in WEATHER_MS_VISUAL_PROFILES:
        raise ValueError(f"No Weather-MS visual profile for {model!r}")
    args = _weather_task_args(model, pred_len)
    update_args(args, WEATHER_MS_VISUAL_PROFILES[model])
    args.model_id = f"Weather_MS_96_{pred_len}_{model}_{experiment_tag}_seed{SEED}"
    return args


def train_or_load(
    args,
    *,
    force_retrain: bool = False,
    setting_suffix: str = "",
):
    """Restore a matching checkpoint, or train with validation checkpointing."""
    seed_everything(SEED)
    setting = (
        make_setting(args, suffix=setting_suffix)
        if setting_suffix
        else make_setting(args)
    )
    checkpoint = find_checkpoint(None, args, setting)
    exp = build_experiment(args)

    if checkpoint is None or force_retrain:
        if force_retrain and checkpoint is not None:
            print(f"[retrain] Replacing checkpoint through a fresh run: {checkpoint}")
        exp.train(setting)
        checkpoint = checkpoint_for_setting(args, setting)
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Trainer did not create {checkpoint}")
    else:
        load_checkpoint(exp.model, checkpoint, exp.device)

    return exp, checkpoint, setting
