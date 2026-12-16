"""Appendix A.2: dependence on the training objective.

This controlled experiment tests whether ExoPath's competitive forecasting
performance depends on DBLoss.  It compares ExoPath trained with standard MSE
against the reported ExoPath + DBLoss setting while keeping all settings fixed
within each dataset/horizon pair.  ECL, Traffic, and ETTh2 use the four reported
MS horizons 96, 192, 336, and 720.  EPF-DE uses 24, 48, 96, and 168; the
reported 24-step configuration is retained and only ``pred_len`` changes for
the three longer appendix stress tests.  Validation MSE selects each
checkpoint.  The paper table reports test MSE and MAE averaged over the four
horizons of each dataset.  DBLoss is treated as a complementary training
objective, not as an ExoPath architectural contribution.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import itertools
import json
import re
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch


REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_ANALYSIS = REPO_ROOT / "experiments" / "model_analysis"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(MODEL_ANALYSIS) not in sys.path:
    sys.path.insert(0, str(MODEL_ANALYSIS))

from common import SEED, dataset_args, make_setting, require_seed, seed_everything  # noqa: E402
from experiments.appendix_analysis.run_to_run_stability import (  # noqa: E402
    _extract_run_command,
    _option_value,
)
from experiments.appendix_analysis.sensitivity_protocol import (  # noqa: E402
    APPENDIX_CHECKPOINTS,
    RESULTS_DIR,
    merge_audit_rows,
    require_complete_grid,
    train_and_evaluate,
)


DATASETS = ("ECL", "Traffic", "ETTh2", "DE")
OBJECTIVES = ("MSE", "DBLoss")
DISPLAY_VARIANT = {
    "MSE": "ExoPath + MSE",
    "DBLoss": "ExoPath + DBLoss",
}
DISPLAY_DATASET = {
    "ECL": "ECL",
    "Traffic": "Traffic",
    "ETTh2": "ETTh2",
    "DE": "EPF-DE",
}

PREDICTION_LENGTHS = {
    "ECL": (96, 192, 336, 720),
    "Traffic": (96, 192, 336, 720),
    "ETTh2": (96, 192, 336, 720),
    "DE": (24, 48, 96, 168),
}

REPORTED_SCRIPT = {
    ("ECL", horizon): REPO_ROOT
    / "script_val"
    / "exogenous_forecast"
    / "ECL"
    / f"electricity_MS_{horizon}.sh"
    for horizon in PREDICTION_LENGTHS["ECL"]
}
REPORTED_SCRIPT.update(
    {
        ("Traffic", horizon): REPO_ROOT
        / "script_val"
        / "exogenous_forecast"
        / "Traffic"
        / f"traffic_MS_{horizon}.sh"
        for horizon in PREDICTION_LENGTHS["Traffic"]
    }
)
REPORTED_SCRIPT.update(
    {
        ("ETTh2", horizon): REPO_ROOT
        / "script_val"
        / "exogenous_forecast"
        / "ETTh2"
        / f"ETTh2_MS_{horizon}.sh"
        for horizon in PREDICTION_LENGTHS["ETTh2"]
    }
)
REPORTED_SCRIPT.update(
    {
        ("DE", horizon): REPO_ROOT
        / "script_val"
        / "exogenous_forecast"
        / "EPF"
        / "DE_MS_24.sh"
        for horizon in PREDICTION_LENGTHS["DE"]
    }
)

RESULT_PATH = RESULTS_DIR / "training_objective_multihorizon_seed2025.csv"
SUMMARY_PATH = RESULTS_DIR / "training_objective_multihorizon_summary_seed2025.csv"
WIDE_TABLE_PATH = RESULTS_DIR / "training_objective_multihorizon_table_seed2025.csv"
LATEX_TABLE_PATH = RESULTS_DIR / "table_appendix_training_objective_multihorizon.tex"

# Every field below must be identical for MSE and DBLoss on a given dataset.
# Operational identifiers and ``use_dbloss`` are intentionally excluded.
PROTECTED_FIELDS = (
    "model",
    "data",
    "root_path",
    "data_path",
    "features",
    "target",
    "freq",
    "seq_len",
    "label_len",
    "pred_len",
    "enc_in",
    "dec_in",
    "c_out",
    "d_model",
    "d_ff",
    "num_groups",
    "dropout",
    "batch_size",
    "learning_rate",
    "weight_decay",
    "lradj",
    "patience",
    "train_epochs",
    "dbloss_alpha",
    "dbloss_beta",
)


def _config_payload(args) -> Dict[str, object]:
    return {field: getattr(args, field) for field in PROTECTED_FIELDS}


def _config_fingerprint(args) -> str:
    encoded = json.dumps(
        _config_payload(args), sort_keys=True, default=str, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _reported_horizon_args(dataset: str, pred_len: int):
    """Load the reported horizon configuration from its script_val command."""
    if dataset not in DATASETS or pred_len not in PREDICTION_LENGTHS[dataset]:
        raise ValueError(f"Unsupported dataset/horizon pair: {dataset}/H={pred_len}")

    # ETTh2 shares the ETT-small loader/root with ETTh1.  Every task-specific
    # architecture and optimization field is then overwritten from ETTh2's
    # own reported shell command below.
    args = dataset_args("ETTh1" if dataset == "ETTh2" else dataset, model="ExoPath")
    script = REPORTED_SCRIPT[(dataset, pred_len)]
    command = _extract_run_command(script)
    fields = {
        "data": str,
        "data_path": str,
        "features": str,
        "target": str,
        "seq_len": int,
        "label_len": int,
        "pred_len": int,
        "enc_in": int,
        "dec_in": int,
        "c_out": int,
        "learning_rate": float,
        "weight_decay": float,
        "lradj": str,
        "patience": int,
        "d_model": int,
        "d_ff": int,
        "num_groups": int,
        "batch_size": int,
        "dropout": float,
        "dbloss_alpha": float,
        "dbloss_beta": float,
        "train_epochs": int,
    }
    for field, cast in fields.items():
        setattr(args, field, cast(_option_value(command, f"--{field}")))
    args.model = "ExoPath"
    base_model_id = _option_value(command, "--model_id")

    if dataset == "ETTh2":
        # Keep the repository's absolute ETT-small data root rather than the
        # shell script's environment-relative path.
        args.data = "ETTh2"
        args.data_path = "ETTh2.csv"
    if dataset == "DE" and pred_len != 24:
        # DE has one reported day-ahead script.  Longer horizons are explicitly
        # appendix-only stress tests: change pred_len and the identifier only.
        args.pred_len = int(pred_len)
        base_model_id = re.sub(r"_24$", f"_{pred_len}", base_model_id)

    source = script.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    source_sha256 = hashlib.sha256(script.read_bytes()).hexdigest()
    return args, base_model_id, source, source_sha256


def configuration_args(dataset: str, pred_len: int, objective: str):
    """Change only the training objective within one dataset/horizon pair."""
    if objective not in OBJECTIVES:
        raise ValueError(f"Unknown objective {objective!r}; expected {OBJECTIVES}.")
    args, base_model_id, source, source_sha256 = _reported_horizon_args(
        dataset, pred_len
    )
    if args.features != "MS":
        raise ValueError(f"Training-objective analysis requires MS mode: {dataset}")
    expected_seq_len = 168 if dataset == "DE" else 96
    if int(args.seq_len) != expected_seq_len or int(args.pred_len) != int(pred_len):
        raise ValueError(
            f"Unexpected task for {dataset}: L={args.seq_len}, H={args.pred_len}; "
            f"expected L={expected_seq_len}, H={pred_len}."
        )
    args.use_dbloss = 1 if objective == "DBLoss" else 0
    args.checkpoints = str(
        APPENDIX_CHECKPOINTS / "appendix_training_objective" / dataset.lower()
    )
    args.model_id = (
        f"{base_model_id}_ExoPath_objective_{objective.lower()}_seed{SEED}"
    )
    return args, base_model_id, source, source_sha256


def evaluate_configuration(
    dataset: str,
    pred_len: int,
    objective: str,
    *,
    train_missing: bool,
    allow_cpu_training: bool,
) -> Dict:
    seed_everything(SEED)
    args, base_model_id, source, source_sha256 = configuration_args(
        dataset, pred_len, objective
    )
    setting = make_setting(args, suffix="training_objective_analysis")
    print(
        f"[training objective] dataset={dataset} objective={objective} "
        f"features=MS L={args.seq_len} H={args.pred_len} seed={SEED}"
    )
    metrics = train_and_evaluate(
        args,
        setting,
        train_missing=train_missing,
        allow_cpu_training=allow_cpu_training,
    )
    return {
        "seed": SEED,
        "dataset": dataset,
        "display_dataset": DISPLAY_DATASET[dataset],
        "model": "ExoPath",
        "features": "MS",
        "lookback": int(args.seq_len),
        "pred_len": int(args.pred_len),
        "training_objective": objective,
        "use_dbloss": int(args.use_dbloss),
        "base_model_id": base_model_id,
        "configuration_source": source,
        "configuration_source_sha256": source_sha256,
        "configuration_sha256": _config_fingerprint(args),
        "dbloss_alpha": float(args.dbloss_alpha),
        "dbloss_beta": float(args.dbloss_beta),
        **metrics,
    }


def validate(frame: pd.DataFrame) -> pd.DataFrame:
    required = {
        "seed",
        "dataset",
        "model",
        "features",
        "lookback",
        "pred_len",
        "training_objective",
        "use_dbloss",
        "configuration_sha256",
        "configuration_source",
        "configuration_source_sha256",
        "validation_MSE",
        "validation_MAE",
        "test_MSE",
        "test_MAE",
        "params",
        "checkpoint_path",
    }
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Training-objective CSV lacks columns: {missing}")
    frame = frame[
        frame["dataset"].isin(DATASETS)
        & frame["training_objective"].isin(OBJECTIVES)
    ].copy()
    require_complete_grid(
        frame,
        ["dataset", "pred_len", "training_objective"],
        (
            (dataset, pred_len, objective)
            for dataset in DATASETS
            for pred_len in PREDICTION_LENGTHS[dataset]
            for objective in OBJECTIVES
        ),
    )
    if frame.duplicated(["dataset", "pred_len", "training_objective"]).any():
        raise ValueError("Duplicate dataset/horizon/training-objective rows found.")
    if set(pd.to_numeric(frame["seed"]).astype(int)) != {SEED}:
        raise ValueError("Training-objective analysis must use seed 2025 only.")
    if set(frame["model"].astype(str)) != {"ExoPath"}:
        raise ValueError("Training-objective analysis must contain ExoPath only.")
    if set(frame["features"].astype(str)) != {"MS"}:
        raise ValueError("Training-objective analysis must contain MS tasks only.")

    numeric = frame[["validation_MSE", "validation_MAE", "test_MSE", "test_MAE"]].apply(
        pd.to_numeric, errors="coerce"
    )
    if not np.isfinite(numeric.to_numpy()).all() or (numeric.to_numpy() < 0.0).any():
        raise ValueError("Training-objective analysis contains invalid metrics.")

    expected_flags = {"MSE": 0, "DBLoss": 1}
    for row in frame.itertuples():
        if int(row.use_dbloss) != expected_flags[str(row.training_objective)]:
            raise ValueError(
                f"Loss flag mismatch for {row.dataset}/{row.training_objective}."
            )
    for dataset in DATASETS:
        for pred_len in PREDICTION_LENGTHS[dataset]:
            part = frame[
                frame["dataset"].eq(dataset)
                & pd.to_numeric(frame["pred_len"]).eq(pred_len)
            ]
            if part["configuration_sha256"].nunique() != 1:
                raise ValueError(
                    f"{dataset}/H={pred_len}: MSE and DBLoss changed protected "
                    "configuration fields."
                )
            if pd.to_numeric(part["params"]).nunique() != 1:
                raise ValueError(
                    f"{dataset}/H={pred_len}: parameter count changed across objectives."
                )
            expected = configuration_args(dataset, pred_len, "DBLoss")[0]
            if set(pd.to_numeric(part["lookback"]).astype(int)) != {
                int(expected.seq_len)
            }:
                raise ValueError(f"{dataset}/H={pred_len}: lookback changed.")
    return frame


def summarize(frame: pd.DataFrame) -> pd.DataFrame:
    """Measure how closely the standard-MSE variant retains DBLoss accuracy.

    The MSE-trained variant is the subject of this dependency check.  A small
    positive gap means that DBLoss provides an additional optimization benefit
    while the architecture trained with conventional MSE remains close to the
    reported setting.  Competitiveness against other architectures must be
    established by cross-referencing the main benchmark table, not inferred
    from this two-row comparison alone.
    """
    frame = validate(frame)
    rows = []
    for dataset in DATASETS:
        for pred_len in PREDICTION_LENGTHS[dataset]:
            part = frame[
                frame["dataset"].eq(dataset)
                & pd.to_numeric(frame["pred_len"]).eq(pred_len)
            ].set_index("training_objective")
            mse_row = part.loc["MSE"]
            dbloss_row = part.loc["DBLoss"]
            rows.append(
                {
                    "dataset": dataset,
                    "display_dataset": DISPLAY_DATASET[dataset],
                    "lookback": int(mse_row["lookback"]),
                    "pred_len": int(mse_row["pred_len"]),
                    "MSE_objective_test_MSE": float(mse_row["test_MSE"]),
                    "MSE_objective_test_MAE": float(mse_row["test_MAE"]),
                    "DBLoss_test_MSE": float(dbloss_row["test_MSE"]),
                    "DBLoss_test_MAE": float(dbloss_row["test_MAE"]),
                    "MSE_objective_MSE_gap_to_DBLoss_percent": float(
                        100.0
                        * (
                            float(mse_row["test_MSE"])
                            - float(dbloss_row["test_MSE"])
                        )
                        / max(float(dbloss_row["test_MSE"]), np.finfo(float).eps)
                    ),
                    "MSE_objective_MAE_gap_to_DBLoss_percent": float(
                        100.0
                        * (
                            float(mse_row["test_MAE"])
                            - float(dbloss_row["test_MAE"])
                        )
                        / max(float(dbloss_row["test_MAE"]), np.finfo(float).eps)
                    ),
                }
            )
    summary = pd.DataFrame(rows)
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(SUMMARY_PATH, index=False, encoding="utf-8-sig")
    return summary


def write_paper_tables(frame: pd.DataFrame) -> None:
    frame = validate(frame)
    wide_rows = []
    for objective in OBJECTIVES:
        row: Dict[str, object] = {"Variant": DISPLAY_VARIANT[objective]}
        averaged = (
            frame[frame["training_objective"].eq(objective)]
            .groupby("dataset", as_index=True)[["test_MSE", "test_MAE"]]
            .mean()
        )
        for dataset in DATASETS:
            record = averaged.loc[dataset]
            display = DISPLAY_DATASET[dataset]
            row[f"{display} MSE"] = float(record["test_MSE"])
            row[f"{display} MAE"] = float(record["test_MAE"])
        wide_rows.append(row)
    pd.DataFrame(wide_rows).to_csv(WIDE_TABLE_PATH, index=False, encoding="utf-8-sig")

    lines = [
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        "Variant & "
        + " & ".join(DISPLAY_DATASET[dataset] for dataset in DATASETS)
        + r" \\",
        r" & \multicolumn{1}{c}{Avg. MSE / MAE} & \multicolumn{1}{c}{Avg. MSE / MAE} & \multicolumn{1}{c}{Avg. MSE / MAE} & \multicolumn{1}{c}{Avg. MSE / MAE} \\",
        r"\midrule",
    ]
    for objective in OBJECTIVES:
        averaged = (
            frame[frame["training_objective"].eq(objective)]
            .groupby("dataset", as_index=True)[["test_MSE", "test_MAE"]]
            .mean()
        )
        cells = [
            f"{float(averaged.loc[dataset, 'test_MSE']):.4f} / "
            f"{float(averaged.loc[dataset, 'test_MAE']):.4f}"
            for dataset in DATASETS
        ]
        lines.append(
            f"{DISPLAY_VARIANT[objective]} & " + " & ".join(cells) + r" \\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    LATEX_TABLE_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=DATASETS)
    parser.add_argument(
        "--objectives", nargs="+", default=list(OBJECTIVES), choices=OBJECTIVES
    )
    parser.add_argument(
        "--pred_lens",
        type=int,
        nargs="+",
        default=None,
        help="Optional horizon subset; normally use with one --datasets value.",
    )
    parser.add_argument("--seed", type=int, default=SEED, choices=[SEED])
    parser.add_argument("--train_missing", action="store_true")
    parser.add_argument("--allow_cpu_training", action="store_true")
    parser.add_argument("--table_only", action="store_true")
    cli = parser.parse_args()
    require_seed(cli.seed)
    seed_everything(SEED)

    if not cli.table_only:
        for dataset in cli.datasets:
            allowed = PREDICTION_LENGTHS[dataset]
            selected = (
                list(allowed)
                if cli.pred_lens is None
                else [value for value in cli.pred_lens if value in allowed]
            )
            invalid = [] if cli.pred_lens is None else sorted(set(cli.pred_lens) - set(allowed))
            if invalid and len(cli.datasets) == 1:
                raise ValueError(
                    f"{dataset} supports prediction lengths {allowed}; received {invalid}."
                )
            if not selected:
                raise ValueError(f"No selected prediction length applies to {dataset}.")
            for pred_len in selected:
                for objective in cli.objectives:
                    row = evaluate_configuration(
                        dataset,
                        pred_len,
                        objective,
                        train_missing=cli.train_missing,
                        allow_cpu_training=cli.allow_cpu_training,
                    )
                    merge_audit_rows(
                        RESULT_PATH,
                        [row],
                        key_columns=["dataset", "pred_len", "training_objective"],
                        sort_columns=["dataset", "pred_len", "training_objective"],
                    )
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

    if not RESULT_PATH.is_file():
        raise FileNotFoundError(
            f"Missing result CSV: {RESULT_PATH}. Run with --train_missing first."
        )
    frame = pd.read_csv(RESULT_PATH)
    try:
        complete = validate(frame)
    except ValueError:
        partial = (
            not cli.table_only
            and (
                set(cli.datasets) != set(DATASETS)
                or set(cli.objectives) != set(OBJECTIVES)
                or cli.pred_lens is not None
            )
        )
        if partial:
            print(
                "Partial training-objective sweep saved. Complete the remaining "
                "dataset/objective blocks, then run with --table_only."
            )
            return
        raise

    summary = summarize(complete)
    write_paper_tables(complete)
    print(complete.to_string(index=False))
    print(summary.to_string(index=False))
    print(RESULT_PATH)
    print(SUMMARY_PATH)
    print(WIDE_TABLE_PATH)
    print(LATEX_TABLE_PATH)


if __name__ == "__main__":
    main()
