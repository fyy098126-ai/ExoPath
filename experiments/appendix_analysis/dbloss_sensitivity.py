"""Appendix DBLoss sensitivity on three non-EPF datasets.

The experiment is one-factor-at-a-time on ECL, Traffic, and ETTh1 under their
reported MS/96 configurations.  For each dataset, the alpha sweep keeps its
reported beta and ``d_model`` fixed; the beta sweep keeps its reported alpha
and ``d_model`` fixed. Validation MSE selects checkpoints, whereas the
paper-facing figure reports test MSE.

The script follows the same auditable protocol as
``dmodel_sensitivity_multidataset.py``: resumable CSV writes, complete-grid
validation, a plot-only mode, a descriptive summary, vector PDF, and a
600-dpi PNG. It never changes ExoPath forward logic.
"""

from __future__ import annotations

import argparse
import gc
import itertools
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch


REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_ANALYSIS = REPO_ROOT / "experiments" / "model_analysis"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(MODEL_ANALYSIS) not in sys.path:
    sys.path.insert(0, str(MODEL_ANALYSIS))

from common import (  # noqa: E402
    SEED,
    dataset_args,
    make_setting,
    require_seed,
    seed_everything,
)
from experiments.appendix_analysis.sensitivity_protocol import (  # noqa: E402
    APPENDIX_CHECKPOINTS,
    RESULTS_DIR,
    configure_publication_style,
    finish_axes,
    merge_audit_rows,
    require_complete_grid,
    save_vector_and_png,
    set_data_dependent_ylim,
    train_and_evaluate,
)


DATASETS = ["ECL", "Traffic", "ETTh1"]
PARAMETERS = ("alpha", "beta")
PARAMETER_VALUES = {
    "alpha": (0.05, 0.25, 0.45, 0.65, 0.85),
    "beta": (0.00, 0.20, 0.40, 0.60, 0.80),
}
PANEL_STYLE = {
    "alpha": r"DBLoss coefficient $\alpha$",
    "beta": r"DBLoss coefficient $\beta$",
}
DATASET_STYLE = {
    "ECL": ("#3B78B4", "o"),
    "Traffic": ("#E9782D", "s"),
    "ETTh1": ("#4C9B63", "^"),
}

RESULT_PATH = RESULTS_DIR / "dbloss_sensitivity_ecl_traffic_etth1_seed2025.csv"
SUMMARY_PATH = RESULTS_DIR / "dbloss_sensitivity_summary_ecl_traffic_etth1_seed2025.csv"


def _float_tag(value: float) -> str:
    return f"{float(value):g}".replace(".", "p")


def configuration_args(dataset: str, parameter: str, value: float):
    """Construct one run while varying exactly one DBLoss coefficient."""
    args = dataset_args(dataset, model="ExoPath")
    if args.features != "MS" or args.seq_len != 96 or args.pred_len != 96:
        raise ValueError(
            f"DBLoss sensitivity requires the fixed {dataset}-MS/96-to-96 task."
        )

    base_alpha = float(args.dbloss_alpha)
    base_beta = float(args.dbloss_beta)
    base_d_model = int(args.d_model)
    args.use_dbloss = 1

    if parameter == "alpha":
        args.dbloss_alpha = float(value)
    elif parameter == "beta":
        args.dbloss_beta = float(value)
    else:
        raise ValueError(f"Unsupported DBLoss parameter: {parameter!r}")

    args.checkpoints = str(APPENDIX_CHECKPOINTS / "appendix_dbloss" / dataset.lower())
    args.model_id = (
        f"{dataset}_MS_96_96_dbloss_"
        f"a{_float_tag(args.dbloss_alpha)}_"
        f"b{_float_tag(args.dbloss_beta)}_seed{SEED}"
    )
    return args, base_alpha, base_beta, base_d_model


def evaluate_configuration(
    dataset: str,
    parameter: str,
    value: float,
    *,
    train_missing: bool,
    allow_cpu_training: bool,
) -> Dict:
    seed_everything(SEED)
    args, base_alpha, base_beta, base_d_model = configuration_args(
        dataset, parameter, value
    )
    setting = make_setting(args)
    print(
        f"[DBLoss sensitivity] dataset={dataset} parameter={parameter} "
        f"value={value:g} L=96 H=96 d_model={base_d_model} loss=DBLoss"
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
        "model": "ExoPath",
        "features": "MS",
        "lookback": 96,
        "pred_len": 96,
        "parameter": parameter,
        "value": float(value),
        "d_model": int(args.d_model),
        "dbloss_alpha": float(args.dbloss_alpha),
        "dbloss_beta": float(args.dbloss_beta),
        "base_d_model": base_d_model,
        "base_dbloss_alpha": base_alpha,
        "base_dbloss_beta": base_beta,
        "optimization_loss": "DBLoss",
        **metrics,
    }


def validate(frame: pd.DataFrame) -> pd.DataFrame:
    """Reject incomplete or confounded rows before a paper figure is drawn."""
    required = {
        "seed",
        "dataset",
        "model",
        "features",
        "lookback",
        "pred_len",
        "parameter",
        "value",
        "d_model",
        "dbloss_alpha",
        "dbloss_beta",
        "base_d_model",
        "base_dbloss_alpha",
        "base_dbloss_beta",
        "optimization_loss",
        "test_MSE",
    }
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"DBLoss sensitivity CSV lacks columns: {missing}")

    frame = frame[
        frame["dataset"].isin(DATASETS)
        & frame["model"].eq("ExoPath")
        & frame["parameter"].isin(PARAMETERS)
    ].copy()
    frame["value"] = pd.to_numeric(frame["value"], errors="raise")
    require_complete_grid(
        frame,
        ["dataset", "parameter", "value"],
        itertools.chain.from_iterable(
            (
                (dataset, parameter, float(value))
                for parameter in PARAMETERS
                for value in PARAMETER_VALUES[parameter]
            )
            for dataset in DATASETS
        ),
    )
    if frame.duplicated(["dataset", "parameter", "value"]).any():
        raise ValueError("Duplicate DBLoss dataset/parameter/value rows found.")
    if set(pd.to_numeric(frame["seed"]).astype(int)) != {SEED}:
        raise ValueError("Only seed 2025 may enter the DBLoss sensitivity figure.")
    if set(frame["features"].astype(str)) != {"MS"}:
        raise ValueError("DBLoss sensitivity must contain only MS rows.")
    if set(pd.to_numeric(frame["lookback"]).astype(int)) != {96} or set(
        pd.to_numeric(frame["pred_len"]).astype(int)
    ) != {96}:
        raise ValueError("DBLoss sensitivity must keep L=H=96.")
    if set(frame["optimization_loss"].astype(str)) != {"DBLoss"}:
        raise ValueError("Every row in this experiment must use DBLoss.")

    mse = pd.to_numeric(frame["test_MSE"], errors="coerce").to_numpy()
    if not np.isfinite(mse).all() or np.any(mse < 0.0):
        raise ValueError("Non-finite or negative test MSE found.")

    for row in frame.itertuples():
        base = dataset_args(str(row.dataset), model="ExoPath")
        if int(row.d_model) != int(base.d_model):
            raise ValueError("DBLoss sweep changed d_model.")
        if row.parameter == "alpha":
            if not np.isclose(float(row.dbloss_alpha), float(row.value)):
                raise ValueError("Alpha row does not match its requested value.")
            if not np.isclose(float(row.dbloss_beta), float(base.dbloss_beta)):
                raise ValueError("Alpha sweep changed the fixed beta value.")
        elif row.parameter == "beta":
            if not np.isclose(float(row.dbloss_beta), float(row.value)):
                raise ValueError("Beta row does not match its requested value.")
            if not np.isclose(float(row.dbloss_alpha), float(base.dbloss_alpha)):
                raise ValueError("Beta sweep changed the fixed alpha value.")
    return frame


def plot(frame: pd.DataFrame) -> List[Path]:
    """Create one compact two-panel KBS-ready DBLoss figure."""
    frame = validate(frame)
    configure_publication_style()
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(6.25, 2.70),
        sharey=True,
        constrained_layout=False,
    )
    all_mse = frame["test_MSE"].astype(float).to_numpy()

    handles = []
    labels = []
    for index, (parameter, ax) in enumerate(zip(PARAMETERS, axes)):
        expected = [float(value) for value in PARAMETER_VALUES[parameter]]
        x = np.arange(len(expected))
        for dataset in DATASETS:
            part = (
                frame[
                    frame["dataset"].eq(dataset)
                    & frame["parameter"].eq(parameter)
                ]
                .set_index("value")
                .loc[expected]
            )
            values = part["test_MSE"].astype(float).to_numpy()
            color, marker = DATASET_STYLE[dataset]
            (line,) = ax.plot(
                x,
                values,
                color=color,
                marker=marker,
                linewidth=1.5,
                markersize=3.8,
                markeredgewidth=0.55,
            )
            if index == 0:
                handles.append(line)
                labels.append(dataset)
        ax.set_xticks(x, [f"{value:.2f}" for value in expected])
        ax.set_xlabel(PANEL_STYLE[parameter])
        ax.text(
            0.02,
            0.98,
            f"({chr(97 + index)})",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8.2,
            fontweight="bold",
        )
        finish_axes(ax)

    for ax in axes:
        ax.set_ylabel("MSE")
        ax.tick_params(axis="y", labelleft=True)
    set_data_dependent_ylim(axes[0], all_mse)
    fig.subplots_adjust(
        left=0.085,
        right=0.990,
        bottom=0.220,
        top=0.825,
        wspace=0.30,
    )
    fig.legend(
        handles,
        labels,
        frameon=False,
        ncol=len(DATASETS),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.985),
        columnspacing=1.3,
        handletextpad=0.4,
    )
    paths = save_vector_and_png(
        fig, "fig_appendix_dbloss_sensitivity_ecl_traffic_etth1"
    )
    plt.close(fig)
    return paths


def summarize(frame: pd.DataFrame) -> pd.DataFrame:
    """Write descriptive spreads without treating settings as repeated runs."""
    frame = validate(frame)
    rows = []
    for dataset in DATASETS:
        for parameter in PARAMETERS:
            part = frame[
                frame["dataset"].eq(dataset) & frame["parameter"].eq(parameter)
            ].copy()
            values = part["test_MSE"].astype(float)
            best = part.loc[values.idxmin()]
            rows.append(
                {
                    "dataset": dataset,
                    "parameter": parameter,
                    "min_test_MSE": float(values.min()),
                    "max_test_MSE": float(values.max()),
                    "mean_test_MSE": float(values.mean()),
                    "relative_range_percent": float(
                        100.0 * (values.max() - values.min()) / values.mean()
                    ),
                    "best_value": float(best["value"]),
                }
            )
    summary = pd.DataFrame(rows)
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(SUMMARY_PATH, index=False, encoding="utf-8-sig")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--parameters",
        nargs="+",
        default=list(PARAMETERS),
        choices=PARAMETERS,
        help="Run alpha, beta, or both blocks. The final figure requires both.",
    )
    parser.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    parser.add_argument("--seed", type=int, default=SEED, choices=[SEED])
    parser.add_argument("--train_missing", action="store_true")
    parser.add_argument("--allow_cpu_training", action="store_true")
    parser.add_argument("--plot_only", action="store_true")
    cli = parser.parse_args()
    require_seed(cli.seed)
    seed_everything(SEED)

    if not cli.plot_only:
        for dataset in cli.datasets:
            for parameter in cli.parameters:
                for value in PARAMETER_VALUES[parameter]:
                    row = evaluate_configuration(
                        dataset,
                        parameter,
                        float(value),
                        train_missing=cli.train_missing,
                        allow_cpu_training=cli.allow_cpu_training,
                    )
                    merge_audit_rows(
                        RESULT_PATH,
                        [row],
                        key_columns=["dataset", "parameter", "value"],
                        sort_columns=["dataset", "parameter", "value"],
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
        if (
            not cli.plot_only
            and (
                set(cli.parameters) != set(PARAMETERS)
                or set(cli.datasets) != set(DATASETS)
            )
        ):
            print(
                "Partial DBLoss sweep saved. Run the remaining dataset/parameter block, "
                "then use --plot_only to create the final figure."
            )
            print(RESULT_PATH)
            return
        raise

    outputs = plot(complete)
    summary = summarize(complete)
    print(complete.sort_values(["dataset", "parameter", "value"]).to_string(index=False))
    print(summary.to_string(index=False))
    print(RESULT_PATH)
    print(SUMMARY_PATH)
    for path in outputs:
        print(path)


if __name__ == "__main__":
    main()
