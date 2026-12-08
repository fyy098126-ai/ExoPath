"""
 Figure 7 rerun/reuse pipeline for ECL-MS/96.

RERUN:
    TimeXer
    XLinear
    iTransformer
    PatchTST
    TiDE

REUSE VERIFIED OLD CHECKPOINT:
    ExoPath
    CrossLinear
    DLinear
    TimeMixer

XLinear uses:
    exp.exp_main_xlinear.Exp_Main

All methods are finally benchmarked with:
    FP32
    benchmark batch = 8
    warmup = 20
    timed iterations = 100

Accuracy is always evaluated BEFORE benchmark optimizer steps.
"""

from __future__ import annotations

import argparse
import gc
import shutil
import time

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from common import (
    CHECKPOINTS_DIR,
    RESULTS_DIR,
    SEED,
    baseline_args,
    build_experiment,
    checkpoint_for_setting,
    count_parameters,
    ensure_dirs,
    environment_lines,
    get_data,
    load_checkpoint,
    make_setting,
    prepare_batch,
    require_seed,
    seed_everything,
    synchronize,
)

from exp.exp_main_xlinear import (
    Exp_Main as Exp_XLinear
)

from rank_sensitivity import (
    TrackingEarlyStopping,
    track_best_epoch,
)


# ============================================================
# Final Figure-8 set
# ============================================================

ALL_MODELS = [
    "ExoPath",
    "XLinear",
    "CrossLinear",
    "TimeXer",
    "TimeMixer",
    "iTransformer",
    "PatchTST",
    "TiDE",
    "DLinear",
]


RERUN_MODELS = {
    "TimeXer",
    "XLinear",
    "iTransformer",
    "PatchTST",
    "TiDE",
}


REUSE_MODELS = {
    "ExoPath",
    "CrossLinear",
    "DLinear",
    "TimeMixer",
}


EXPECTED_RERUN_CONFIGS = {
    "TimeXer": {
        "d_model": 512,
        "d_ff": 2048,
        "e_layers": 1,
        "factor": 3,
        "batch_size": 4,
        "learning_rate": 1e-4,
        "c_out": 321,
    },
    "XLinear": {
        "d_model": 2048,
        "t_ff": 512,
        "c_ff": 24,
        "c_dropout": 0.0,
        "t_dropout": 0.5,
        "head_dropout": 0.7,
        "embed_dropout": 0.0,
        "batch_size": 32,
        "learning_rate": 1e-4,
        "train_epochs": 30,
        "patience": 3,
        "c_out": 1,
    },
    "iTransformer": {
        "d_model": 512,
        "d_ff": 512,
        "e_layers": 3,
        "factor": 1,
        "batch_size": 16,
        "learning_rate": 5e-4,
        "c_out": 321,
    },
    "PatchTST": {
        "d_model": 512,
        "d_ff": 2048,
        "e_layers": 2,
        "factor": 3,
        "batch_size": 16,
        "learning_rate": 1e-4,
        "c_out": 321,
    },
    "TiDE": {
        "d_model": 512,
        "d_ff": 2048,
        "e_layers": 2,
        "batch_size": 32,
        "learning_rate": 1e-4,
        "c_out": 1,
    },
}


def validate_rerun_config(args) -> None:
    """Fail before training if an audited Figure-8 rerun profile drifted."""

    if args.model not in RERUN_MODELS:
        return

    expected = EXPECTED_RERUN_CONFIGS[args.model]
    mismatches = []

    for field, wanted in expected.items():
        actual = getattr(args, field, None)

        if isinstance(wanted, float):
            same = (
                actual is not None
                and np.isclose(
                    float(actual),
                    wanted,
                    rtol=0.0,
                    atol=1e-12,
                )
            )
        else:
            same = actual == wanted

        if not same:
            mismatches.append(
                f"{field}: actual={actual!r}, expected={wanted!r}"
            )

    if args.model == "XLinear":
        if getattr(args, "figure8_train_impl", None) != "xlinear_native":
            mismatches.append(
                "figure8_train_impl must be 'xlinear_native'"
            )

    if bool(getattr(args, "use_dbloss", 0)):
        mismatches.append(
            "rerun baseline must use standard MSE, not DBLoss"
        )

    if mismatches:
        raise RuntimeError(
            f"{args.model}: Figure-8 rerun configuration mismatch:\n  - "
            + "\n  - ".join(mismatches)
        )

    print(f"[config verified] {args.model}")


BENCHMARK_BATCH_SIZE = 8
WARMUP_ITERS = 20
BENCHMARK_ITERS = 100


FINAL_CSV = (
    RESULTS_DIR
    / "ecl_efficiency_seed2025.csv"
)


PARTIAL_CSV = (
    RESULTS_DIR
    / "ecl_efficiency_seed2025.partial.csv"
)


BACKUP_CSV = (
    RESULTS_DIR
    / "ecl_efficiency_seed2025.before_rerun.csv"
)


RERUN_CHECKPOINT_ROOT = (
    CHECKPOINTS_DIR
    / "ecl_efficiency_rerun_v3"
)

# Paper/Table-2 values are NOT substituted into Figure 7.
# They are included only for sanity-checking the local reruns.
PAPER_REFERENCE_MSE = {
    "ExoPath": 0.233,
    "XLinear": 0.256,
    "CrossLinear": 0.251,
    "TimeXer": 0.261,
    "TimeMixer": 0.275,
    "iTransformer": 0.299,
    "PatchTST": 0.339,
    "TiDE": 0.405,
    "DLinear": 0.387,
}


# ============================================================
# Model / experiment construction
# ============================================================

def resolve_model_name(
    requested: str,
) -> Optional[str]:

    model_dir = (
        Path(__file__)
        .resolve()
        .parents[2]
        / "models"
    )

    mapping = {
        path.stem.casefold():
        path.stem

        for path
        in model_dir.glob("*.py")
    }

    return mapping.get(
        requested.casefold()
    )


def build_model_experiment(
    args,
):
    """
    XLinear uses its own Exp.
    Everything else uses the repository's generic Exp.
    """

    if args.model == "XLinear":

        return Exp_XLinear(
            args
        )

    return build_experiment(
        args
    )


# ============================================================
# Unified forward / target extraction
# ============================================================

def _unpack_output(
    output,
):

    if isinstance(
        output,
        tuple,
    ):

        return output[0]

    return output


def prediction_from_prepared(
    exp,
    prepared,
    args,
):

    (
        batch_x,
        batch_y,
        batch_x_mark,
        batch_y_mark,
        dec_inp,
    ) = prepared

    # -------------------------
    # XLinear native forward
    # -------------------------

    if args.model == "XLinear":

        output = exp.model(
            batch_x
        )

    # -------------------------
    # Standard forecasting call
    # -------------------------

    else:

        output = exp.model(
            batch_x,
            batch_x_mark,
            dec_inp,
            batch_y_mark,
        )

    output = _unpack_output(
        output
    )

    f_dim = (
        -1
        if args.features == "MS"
        else 0
    )

    pred = output[
        :,
        -args.pred_len:,
        f_dim:,
    ]

    true = batch_y[
        :,
        -args.pred_len:,
        f_dim:,
    ]

    if pred.shape != true.shape:

        raise RuntimeError(
            f"{args.model}: "
            "prediction/target shape mismatch: "
            f"{tuple(pred.shape)} vs "
            f"{tuple(true.shape)}"
        )

    return pred, true


# ============================================================
# Accuracy evaluation
# ============================================================

@torch.no_grad()
def evaluate_experiment(
    exp,
    args,
) -> Tuple[float, float]:

    exp.model.eval()

    if args.model == "XLinear":

        _, loader = exp._get_data(
            flag="test"
        )

    else:

        _, loader = get_data(
            exp,
            "test",
        )

    squared_error = 0.0
    absolute_error = 0.0
    count = 0

    for batch in loader:

        prepared = prepare_batch(
            batch,
            args,
            exp.device,
        )

        pred, true = (
            prediction_from_prepared(
                exp,
                prepared,
                args,
            )
        )

        squared_error += (
            torch.sum(
                (pred - true) ** 2
            ).item()
        )

        absolute_error += (
            torch.sum(
                torch.abs(
                    pred - true
                )
            ).item()
        )

        count += true.numel()

    if count == 0:

        raise RuntimeError(
            f"{args.model}: empty test loader."
        )

    mse = (
        squared_error
        / count
    )

    mae = (
        absolute_error
        / count
    )

    return (
        float(mse),
        float(mae),
    )


# ============================================================
# Common efficiency benchmark
# ============================================================

def benchmark_training_step(
    exp,
    args,
    *,
    benchmark_batch_size: int,
    warmup_iters: int,
    benchmark_iters: int,
    allow_cpu: bool,
):
    """
    Measures one complete training step:

        forward
        loss
        backward
        optimizer.step

    Data-loader overhead is excluded.
    """

    device = exp.device

    if (
        device.type != "cuda"
        and not allow_cpu
    ):

        raise RuntimeError(
            "Formal Figure-8 timing and "
            "memory require CUDA."
        )

    original_batch_size = int(
        args.batch_size
    )

    args.batch_size = int(
        benchmark_batch_size
    )

    if hasattr(
        exp,
        "args",
    ):

        exp.args.batch_size = int(
            benchmark_batch_size
        )

    try:

        # ------------------------------------------
        # Rebuild loader using common benchmark B=8
        # ------------------------------------------

        if args.model == "XLinear":

            _, train_loader = (
                exp._get_data(
                    flag="train"
                )
            )

        else:

            _, train_loader = (
                get_data(
                    exp,
                    "train",
                )
            )

        prepared = prepare_batch(
            next(
                iter(
                    train_loader
                )
            ),
            args,
            device,
        )

        criterion = (
            exp._select_criterion()
        )

        optimizer = (
            exp._select_optimizer()
        )

        exp.model.train()

        def step():

            optimizer.zero_grad(
                set_to_none=True
            )

            pred, true = (
                prediction_from_prepared(
                    exp,
                    prepared,
                    args,
                )
            )

            loss = criterion(
                pred,
                true,
            )

            loss.backward()

            # ExoPath's own clipping remains enabled.
            # Baselines use their native/default path.
            if (
                args.model != "XLinear"
                and getattr(
                    args,
                    "clip_strategy",
                    "None",
                )
                != "None"
            ):

                torch.nn.utils.clip_grad_norm_(
                    exp.model.parameters(),
                    max_norm=1.0,
                )

            optimizer.step()

        # ------------------------------------------
        # Warm-up
        # ------------------------------------------

        for _ in range(
            warmup_iters
        ):

            step()

        synchronize(
            device
        )

        if device.type == "cuda":

            torch.cuda.empty_cache()

            torch.cuda.reset_peak_memory_stats(
                device
            )

        # ------------------------------------------
        # Timed steps
        # ------------------------------------------

        elapsed_ms: List[float] = []

        for _ in range(
            benchmark_iters
        ):

            synchronize(
                device
            )

            start = (
                time.perf_counter()
            )

            step()

            synchronize(
                device
            )

            elapsed_ms.append(
                (
                    time.perf_counter()
                    - start
                )
                * 1000.0
            )

        peak_memory_gb = (
            torch.cuda.max_memory_allocated(
                device
            )
            / (1024 ** 3)

            if device.type == "cuda"

            else float("nan")
        )

        return (
            float(
                np.mean(
                    elapsed_ms
                )
            ),
            float(
                np.std(
                    elapsed_ms,
                    ddof=1,
                )
            ),
            float(
                peak_memory_gb
            ),
        )

    finally:

        args.batch_size = (
            original_batch_size
        )

        if hasattr(
            exp,
            "args",
        ):

            exp.args.batch_size = (
                original_batch_size
            )


# ============================================================
# Old verified checkpoint handling
# ============================================================

def _load_old_csv():

    if not FINAL_CSV.is_file():

        raise FileNotFoundError(
            f"{FINAL_CSV} is required because "
            "verified models must reuse "
            "their existing checkpoints."
        )

    frame = pd.read_csv(
        FINAL_CSV
    )

    required = {
        "model",
        "checkpoint_path",
    }

    missing = (
        required
        - set(
            frame.columns
        )
    )

    if missing:

        raise ValueError(
            "Existing Figure-8 CSV is "
            f"missing columns: {sorted(missing)}"
        )

    if frame[
        "model"
    ].duplicated().any():

        duplicated = frame.loc[
            frame[
                "model"
            ].duplicated(),
            "model",
        ].tolist()

        raise ValueError(
            "Existing Figure-8 CSV "
            "contains duplicated rows: "
            f"{duplicated}"
        )

    return frame


def _existing_checkpoint(
    old_frame,
    model,
):

    row = old_frame[
        old_frame[
            "model"
        ]
        == model
    ]

    if len(row) != 1:

        raise ValueError(
            f"Expected exactly one old CSV row "
            f"for {model}; found {len(row)}."
        )

    path = Path(
        str(
            row.iloc[0][
                "checkpoint_path"
            ]
        )
    )

    if not path.is_file():

        raise FileNotFoundError(
            f"Verified checkpoint for "
            f"{model} is missing:\n{path}"
        )

    value = row.iloc[0].get(
        "best_epoch",
        np.nan,
    )

    best_epoch = pd.to_numeric(
        pd.Series(
            [value]
        ),
        errors="coerce",
    ).iloc[0]

    return (
        path,
        float(
            best_epoch
        ),
    )


# ============================================================
# New rerun checkpoint handling
# ============================================================
def _remove_new_checkpoint_if_requested(
    args,
    setting,
    *,
    force_rerun,
):
    """
    Delete ONLY a checkpoint directory located under the dedicated
    Figure-8 rerun root.

    Old verified checkpoints can never be deleted by this function.
    """

    if not force_rerun:
        return

    checkpoint = checkpoint_for_setting(
        args,
        setting,
    )

    directory = checkpoint.parent.resolve()
    rerun_root = (
        RERUN_CHECKPOINT_ROOT
        .resolve()
    )

    # ------------------------------------------------------
    # Safety:
    # directory must be a CHILD of the dedicated rerun root.
    # ------------------------------------------------------

    try:
        relative = directory.relative_to(
            rerun_root
        )
    except ValueError as exc:

        raise RuntimeError(
            "Refusing to remove checkpoint outside "
            "the dedicated rerun root.\n"
            f"checkpoint directory: {directory}\n"
            f"allowed root:        {rerun_root}"
        ) from exc

    if str(relative) in {
        "",
        ".",
    }:

        raise RuntimeError(
            "Refusing to remove the rerun root itself."
        )

    if directory.is_dir():

        print(
            "[force rerun] removing NEW checkpoint: "
            f"{directory}"
        )

        shutil.rmtree(
            directory
        )
def train_or_load_new_checkpoint(
    args,
    setting,
    *,
    force_rerun,
    allow_cpu,
):
    """
    Train/load ONLY from the dedicated rerun checkpoint root.

    Crucially, this function does NOT call common.find_checkpoint(),
    because find_checkpoint() also searches legacy/global fallback paths.
    That could silently reload the old checkpoint that we explicitly want
    to replace.
    """

    if args.model not in RERUN_MODELS:

        raise ValueError(
            f"{args.model} is not registered as a rerun model."
        )

    # All new checkpoints live under:
    #
    # checkpoints/ecl_efficiency_rerun_v3/<setting>/checkpoint.pth
    #
    args.checkpoints = str(
        RERUN_CHECKPOINT_ROOT
    )

    _remove_new_checkpoint_if_requested(
        args,
        setting,
        force_rerun=force_rerun,
    )

    checkpoint = checkpoint_for_setting(
        args,
        setting,
    )

    # ======================================================
    # New rerun checkpoint already exists
    # ======================================================

    if checkpoint.is_file():

        print(
            f"[reuse new] {args.model}: "
            f"{checkpoint}"
        )

        exp = build_model_experiment(
            args
        )

        load_checkpoint(
            exp.model,
            checkpoint,
            exp.device,
        )

        return (
            exp,
            checkpoint,
            float("nan"),
            "new_checkpoint_reused",
        )

    # ======================================================
    # No new checkpoint -> train
    # ======================================================

    if (
        not torch.cuda.is_available()
        and not allow_cpu
    ):

        raise RuntimeError(
            f"{args.model}: rerun requires CUDA."
        )

    print(
        f"[rerun train] {args.model}\n"
        f"  checkpoint root: {RERUN_CHECKPOINT_ROOT}\n"
        f"  model_id:        {args.model_id}"
    )

    exp = build_model_experiment(
        args
    )

    # ======================================================
    # XLinear: native Exp
    # ======================================================

    if args.model == "XLinear":

        print(
            "[XLinear] using "
            "exp.exp_main_xlinear.Exp_Main"
        )

        exp.train(
            setting
        )

        best_epoch = float(
            getattr(
                exp,
                "best_epoch",
                np.nan,
            )
        )

    # ======================================================
    # Other rerun models
    # ======================================================

    else:

        with track_best_epoch():

            exp.train(
                setting
            )

        tracker = (
            TrackingEarlyStopping
            .last_instance
        )

        best_epoch = float(
            tracker.best_epoch
            if tracker is not None
            else np.nan
        )

    checkpoint = checkpoint_for_setting(
        args,
        setting,
    )

    if not checkpoint.is_file():

        raise FileNotFoundError(
            f"{args.model}: training finished but "
            f"no checkpoint was created:\n"
            f"{checkpoint}"
        )

    print(
        f"[rerun done] {args.model}: "
        f"{checkpoint}"
    )

    return (
        exp,
        checkpoint,
        best_epoch,
        "rerun_trained",
    )


def _load_verified_checkpoint(
    args,
    checkpoint,
):

    exp = build_model_experiment(
        args
    )

    load_checkpoint(
        exp.model,
        checkpoint,
        exp.device,
    )

    return exp


# ============================================================
# Result row
# ============================================================

def _row_from_run(
    args,
    *,
    mse,
    mae,
    mean_ms,
    std_ms,
    peak_gb,
    params,
    best_epoch,
    checkpoint,
    checkpoint_origin,
):

    uses_dbloss = bool(
        args.use_dbloss
    )

    reference_mse = (
        PAPER_REFERENCE_MSE.get(
            args.model,
            np.nan,
        )
    )

    return {
        "seed": SEED,

        "model": args.model,

        "dataset": "ECL",

        "features": "MS",

        "target": "OT",

        "seq_len": 96,

        "label_len": int(
            args.label_len
        ),

        "pred_len": 96,

        # For compatibility with old CSV.
        "batch_size":
            BENCHMARK_BATCH_SIZE,

        "training_batch_size":
            int(
                args.batch_size
            ),

        "benchmark_batch_size":
            BENCHMARK_BATCH_SIZE,

        "precision": "FP32",

        "warmup_iters":
            WARMUP_ITERS,

        "benchmark_iters":
            BENCHMARK_ITERS,

        "training_loss": (
            "DBLoss"
            if uses_dbloss
            else "MSELoss"
        ),

        "dbloss_alpha": (
            float(
                args.dbloss_alpha
            )
            if uses_dbloss
            else np.nan
        ),

        "dbloss_beta": (
            float(
                args.dbloss_beta
            )
            if uses_dbloss
            else np.nan
        ),

        "routing_rank": (
            int(
                args.num_groups
            )
            if args.model == "ExoPath"
            else np.nan
        ),

        "d_model":
            getattr(
                args,
                "d_model",
                np.nan,
            ),

        # d_ff is not an XLinear backbone
        # hyperparameter.
        "d_ff": (
            np.nan
            if args.model == "XLinear"
            else getattr(
                args,
                "d_ff",
                np.nan,
            )
        ),

        "t_ff":
            getattr(
                args,
                "t_ff",
                np.nan,
            ),

        "c_ff":
            getattr(
                args,
                "c_ff",
                np.nan,
            ),

        "learning_rate":
            float(
                args.learning_rate
            ),

        "train_epochs":
            int(
                args.train_epochs
            ),

        "patience":
            int(
                args.patience
            ),

        "config_scope":
            getattr(
                args,
                "figure8_config_scope",
                "",
            ),

        "config_source":
            getattr(
                args,
                "figure8_config_source",
                "",
            ),

        "reference_seed":
            getattr(
                args,
                "figure8_reference_seed",
                np.nan,
            ),

        "status": "ok",

        "checkpoint_origin":
            checkpoint_origin,

        "MSE":
            float(
                mse
            ),

        "MAE":
            float(
                mae
            ),

        "paper_reference_MSE":
            reference_mse,

        "delta_to_reference_MSE": (
            float(mse)
            - reference_mse
        ),

        "training_ms_per_iter":
            float(
                mean_ms
            ),

        "std_ms_per_iter":
            float(
                std_ms
            ),

        "peak_memory_gb":
            float(
                peak_gb
            ),

        "params":
            int(
                params
            ),

        "best_epoch":
            best_epoch,

        "checkpoint_path":
            str(
                checkpoint.resolve()
            ),
    }


# ============================================================
# One model
# ============================================================

def run_model(
    model,
    old_frame,
    *,
    force_rerun,
    allow_cpu,
):

    args = baseline_args(
        model
    )

    if args.model != model:

        raise ValueError(
            f"Unexpected model canonicalization: "
            f"{model} -> {args.model}"
        )

    if model in RERUN_MODELS:

        validate_rerun_config(
            args
        )

        args.checkpoints = str(
            RERUN_CHECKPOINT_ROOT
        )

    exp = None

    try:

        # ==================================================
        # KEEP verified old checkpoint
        # ==================================================

        if model in REUSE_MODELS:

            checkpoint, best_epoch = (
                _existing_checkpoint(
                    old_frame,
                    model,
                )
            )

            exp = (
                _load_verified_checkpoint(
                    args,
                    checkpoint,
                )
            )

            checkpoint_origin = (
                "verified_old_checkpoint"
            )

        # ==================================================
        # RERUN / use new rerun checkpoint
        # ==================================================

        elif model in RERUN_MODELS:

            print(
                f"[rerun config] {model}: "
                f"model_id={args.model_id}, "
                f"batch={args.batch_size}, "
                f"lr={args.learning_rate}, "
                f"d_model={getattr(args, 'd_model', None)}, "
                f"d_ff={getattr(args, 'd_ff', None)}, "
                f"t_ff={getattr(args, 't_ff', None)}, "
                f"c_ff={getattr(args, 'c_ff', None)}, "
                f"e_layers={getattr(args, 'e_layers', None)}, "
                f"factor={getattr(args, 'factor', None)}, "
                f"c_out={getattr(args, 'c_out', None)}"
            )

            setting = make_setting(
                args
            )

            (
                exp,
                checkpoint,
                best_epoch,
                checkpoint_origin,
            ) = (
                train_or_load_new_checkpoint(
                    args,
                    setting,
                    force_rerun=force_rerun,
                    allow_cpu=allow_cpu,
                )
            )

        else:

            raise ValueError(
                f"{model} is in neither "
                "reuse nor rerun set."
            )

        # ==================================================
        # Accuracy FIRST
        # ==================================================

        mse, mae = (
            evaluate_experiment(
                exp,
                args,
            )
        )

        params = count_parameters(
            exp.model
        )

        # ==================================================
        # Efficiency SECOND
        #
        # Benchmark performs optimizer.step(), therefore it
        # must always be after test accuracy.
        # ==================================================

        (
            mean_ms,
            std_ms,
            peak_gb,
        ) = benchmark_training_step(
            exp,
            args,

            benchmark_batch_size=(
                BENCHMARK_BATCH_SIZE
            ),

            warmup_iters=(
                WARMUP_ITERS
            ),

            benchmark_iters=(
                BENCHMARK_ITERS
            ),

            allow_cpu=allow_cpu,
        )

        row = _row_from_run(
            args,

            mse=mse,
            mae=mae,

            mean_ms=mean_ms,
            std_ms=std_ms,

            peak_gb=peak_gb,

            params=params,

            best_epoch=best_epoch,

            checkpoint=checkpoint,

            checkpoint_origin=(
                checkpoint_origin
            ),
        )

        print(
            f"[OK] "
            f"{model:12s} "
            f"MSE={mse:.6f} "
            f"MAE={mae:.6f} "
            f"time={mean_ms:.2f}ms "
            f"mem={peak_gb:.3f}GB "
            f"origin={checkpoint_origin}"
        )

        return row

    finally:

        if exp is not None:

            del exp

        gc.collect()

        if torch.cuda.is_available():

            torch.cuda.empty_cache()


# ============================================================
# Main
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--models",
        nargs="+",
        default=ALL_MODELS,
        choices=ALL_MODELS,
    )

    parser.add_argument(
        "--force_rerun",
        action="store_true",
        help=(
            "Delete ONLY the new rerunV3 "
            "checkpoint directories and train "
            "those requested rerun models again. "
            "Old verified checkpoints are never removed."
        ),
    )

    parser.add_argument(
        "--allow_cpu_benchmark",
        action="store_true",
    )

    cli = parser.parse_args()

    require_seed(
        SEED
    )

    seed_everything(
        SEED
    )

    ensure_dirs()

    requested = list(
        dict.fromkeys(
            cli.models
        )
    )

    old_frame = (
        _load_old_csv()
    )

    environment_path = (
        RESULTS_DIR
        / "environment_seed2025.txt"
    )

    environment_path.write_text(
        "\n".join(
            environment_lines()
        )
        + "\n",
        encoding="utf-8",
    )

    rows = []
    failures = []

    for model in requested:

        seed_everything(
            SEED
        )

        try:

            row = run_model(
                model,
                old_frame,

                force_rerun=(
                    cli.force_rerun
                ),

                allow_cpu=(
                    cli.allow_cpu_benchmark
                ),
            )

            rows.append(
                row
            )

        except Exception as exc:

            message = (
                f"{model}: "
                f"{type(exc).__name__}: "
                f"{exc}"
            )

            failures.append(
                message
            )

            print(
                "[FAILED] "
                + message
            )

    result = pd.DataFrame(
        rows
    )

    order = {
        model: index

        for index, model
        in enumerate(
            ALL_MODELS
        )
    }

    if not result.empty:

        result["_order"] = (
            result[
                "model"
            ].map(
                order
            )
        )

        result = (
            result
            .sort_values(
                "_order"
            )
            .drop(
                columns=[
                    "_order"
                ]
            )
            .reset_index(
                drop=True
            )
        )

    # Always write partial audit file.
    result.to_csv(
        PARTIAL_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    # ------------------------------------------------------
    # Never corrupt the old final CSV on failed reruns.
    # ------------------------------------------------------

    if failures:

        print(
            "\nRun incomplete."
        )

        print(
            "The existing final CSV "
            "has NOT been overwritten."
        )

        print(
            f"Partial results -> "
            f"{PARTIAL_CSV}"
        )

        for message in failures:

            print(
                "  - "
                + message
            )

        raise RuntimeError(
            "Figure-8 rerun incomplete."
        )

    # ------------------------------------------------------
    # Subset mode is diagnostic only.
    # ------------------------------------------------------

    if set(
        requested
    ) != set(
        ALL_MODELS
    ):

        print(
            "\nSubset run complete."
        )

        print(
            f"Results -> {PARTIAL_CSV}"
        )

        return

    if len(result) != len(
        ALL_MODELS
    ):

        raise RuntimeError(
            "Full run must produce "
            "one row for all 9 models."
        )

    # ------------------------------------------------------
    # Backup original CSV once.
    # ------------------------------------------------------

    if (
        FINAL_CSV.is_file()
        and not BACKUP_CSV.is_file()
    ):

        shutil.copy2(
            FINAL_CSV,
            BACKUP_CSV,
        )

        print(
            "Backed up old CSV -> "
            f"{BACKUP_CSV}"
        )

    # ------------------------------------------------------
    # Commit final CSV.
    # ------------------------------------------------------

    result.to_csv(
        FINAL_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    print(
        "\nFinal CSV -> "
        f"{FINAL_CSV}"
    )

    print(
        result.to_string(
            index=False
        )
    )

    # ------------------------------------------------------
    # Generate final figure + LaTeX table.
    # ------------------------------------------------------

    from plot_all import (
        plot_figure7
    )

    paths = plot_figure7(
        RESULTS_DIR
    )

    print(
        "\nGenerated Figure 7:"
    )

    for path in paths:

        print(
            path
        )


if __name__ == "__main__":

    main()
