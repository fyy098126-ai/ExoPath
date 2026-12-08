"""Appendix ExoPath model-width sensitivity, independent of DBLoss sweeps.

Only ``d_model`` varies.  Lookback and prediction lengths remain 168 and 24,
respectively, and all other settings retain each market's reported ExoPath
configuration.  The single-seed protocol follows the other analyses.
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_ANALYSIS = REPO_ROOT / "experiments" / "model_analysis"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(MODEL_ANALYSIS) not in sys.path:
    sys.path.insert(0, str(MODEL_ANALYSIS))

from common import SEED, dataset_args, make_setting, require_seed, seed_everything  # noqa: E402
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


DATASETS = ["DE", "BE", "FR"]
DMODEL_VALUES = [64, 128, 256, 512, 1024]
RESULT_PATH = RESULTS_DIR / "dmodel_sensitivity_epf_de_be_fr_seed2025.csv"
SUMMARY_PATH = RESULTS_DIR / "dmodel_sensitivity_summary_epf_de_be_fr_seed2025.csv"

COLORS = {"DE": "#E64B35", "BE": "#4DBBD5", "FR": "#00A087"}
MARKERS = {"DE": "o", "BE": "s", "FR": "^"}


def preflight_datasets(datasets: List[str]) -> None:
    """Validate every requested dataset before launching the first training job."""
    missing_data: List[str] = []
    for dataset in datasets:
        try:
            args = dataset_args(dataset, model="ExoPath")
        except ValueError as exc:
            raise RuntimeError(
                f"Dataset {dataset!r} is not registered in "
                "experiments/model_analysis/common.py. Deploy the matching "
                "common.py from the sensitivity bundle before running this sweep."
            ) from exc
        if args.features != "MS" or args.seq_len != 168 or args.pred_len != 24:
            raise ValueError(
                f"{dataset} must use the fixed EPF MS/168/24 protocol; got "
                f"features={args.features}, lookback={args.seq_len}, horizon={args.pred_len}."
            )
        data_path = Path(args.root_path) / args.data_path
        if not data_path.is_file():
            missing_data.append(str(data_path))
    if missing_data:
        formatted = "\n  ".join(missing_data)
        raise FileNotFoundError(
            "Missing EPF dataset files required by the d_model sweep:\n  " + formatted
        )


def evaluate_configuration(
    dataset: str,
    d_model: int,
    train_missing: bool,
    allow_cpu_training: bool,
) -> Dict:
    seed_everything(SEED)
    args = dataset_args(dataset, model="ExoPath")
    if args.features != "MS" or args.seq_len != 168 or args.pred_len != 24:
        raise ValueError(f"{dataset} is not configured as the fixed EPF MS/168/24 protocol.")
    reported_d_model = int(args.d_model)
    args.d_model = int(d_model)
    args.use_dbloss = 1
    args.label_len = 84
    args.checkpoints = str(APPENDIX_CHECKPOINTS / "appendix_dmodel" / dataset.lower())
    args.model_id = f"{dataset}_MS_168_24_ExoPath_dm{d_model}_seed2025"
    setting = make_setting(args, suffix="dmodel_sensitivity")
    print(
        f"[d_model] dataset={dataset} d_model={d_model} "
        f"lookback=168 pred_len=24 loss=DBLoss"
    )
    metrics = train_and_evaluate(
        args, setting, train_missing=train_missing, allow_cpu_training=allow_cpu_training
    )
    return {
        "seed": SEED,
        "dataset": dataset,
        "model": "ExoPath",
        "features": "MS",
        "lookback": 168,
        "pred_len": 24,
        "d_model": int(d_model),
        "reported_d_model": reported_d_model,
        "optimization_loss": "DBLoss",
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
        "d_model",
        "optimization_loss",
        "dbloss_alpha",
        "dbloss_beta",
        "test_MSE",
    }
    missing_columns = required.difference(frame.columns)
    if missing_columns:
        raise ValueError(f"Missing result columns: {sorted(missing_columns)}")
    frame = frame[
        frame["dataset"].isin(DATASETS)
        & frame["model"].eq("ExoPath")
        & frame["d_model"].isin(DMODEL_VALUES)
    ].copy()
    require_complete_grid(
        frame,
        ["dataset", "d_model"],
        itertools.product(DATASETS, DMODEL_VALUES),
    )
    if set(pd.to_numeric(frame["lookback"])) != {168} or set(pd.to_numeric(frame["pred_len"])) != {24}:
        raise ValueError("EPF d_model sensitivity must keep lookback=168 and horizon=24.")
    if set(pd.to_numeric(frame["seed"]).astype(int)) != {SEED}:
        raise ValueError("Only seed 2025 may enter the d_model figure.")
    if set(frame["features"].astype(str)) != {"MS"}:
        raise ValueError("The d_model figure must contain only MS rows.")
    if set(frame["optimization_loss"].astype(str)) != {"DBLoss"}:
        raise ValueError("The d_model sweep must retain ExoPath's DBLoss objective.")
    mse = pd.to_numeric(frame["test_MSE"], errors="coerce").to_numpy()
    if not np.isfinite(mse).all() or np.any(mse < 0.0):
        raise ValueError("Non-finite or negative test MSE found in d_model results.")
    for row in frame.itertuples():
        base = dataset_args(row.dataset, model="ExoPath")
        if not np.isclose(float(row.dbloss_alpha), float(base.dbloss_alpha)):
            raise ValueError(f"{row.dataset} d_model sweep changed DBLoss alpha.")
        if not np.isclose(float(row.dbloss_beta), float(base.dbloss_beta)):
            raise ValueError(f"{row.dataset} d_model sweep changed DBLoss beta.")
    return frame


def plot(frame: pd.DataFrame) -> List[Path]:
    frame = validate(frame)
    configure_publication_style()
    fig, ax = plt.subplots(figsize=(3.45, 2.48), constrained_layout=True)
    x = np.arange(len(DMODEL_VALUES))
    all_mse: List[float] = []
    for dataset in DATASETS:
        part = frame[frame["dataset"].eq(dataset)].set_index("d_model").loc[DMODEL_VALUES]
        mse = part["test_MSE"].astype(float).to_numpy()
        all_mse.extend(mse.tolist())
        ax.plot(
            x,
            mse,
            color=COLORS[dataset],
            marker=MARKERS[dataset],
            label=dataset,
            markeredgewidth=0.7,
        )
    ax.set_xticks(x, [str(value) for value in DMODEL_VALUES])
    ax.set_xlabel(r"Hidden dimension $d_{\mathrm{model}}$")
    ax.set_ylabel("MSE")
    set_data_dependent_ylim(ax, all_mse)
    finish_axes(ax)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        frameon=False,
        columnspacing=1.15,
        handletextpad=0.35,
    )
    paths = save_vector_and_png(
        fig, "fig_appendix_dmodel_sensitivity_epf_de_be_fr"
    )
    plt.close(fig)
    return paths


def summarize(frame: pd.DataFrame) -> pd.DataFrame:
    """Report descriptive spread without treating configurations as repeats."""
    frame = validate(frame)
    rows = []
    for dataset in DATASETS:
        part = frame[frame["dataset"].eq(dataset)].copy()
        mse = part["test_MSE"].astype(float)
        best = part.loc[mse.idxmin()]
        rows.append(
            {
                "dataset": dataset,
                "min_MSE": float(mse.min()),
                "max_MSE": float(mse.max()),
                "mean_MSE": float(mse.mean()),
                "relative_range_percent": float(
                    100.0 * (mse.max() - mse.min()) / mse.mean()
                ),
                "best_d_model": int(best["d_model"]),
            }
        )
    summary = pd.DataFrame(rows)
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(SUMMARY_PATH, index=False, encoding="utf-8-sig")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    parser.add_argument("--values", type=int, nargs="+", default=DMODEL_VALUES)
    parser.add_argument("--seed", type=int, default=SEED, choices=[SEED])
    parser.add_argument("--train_missing", action="store_true")
    parser.add_argument("--allow_cpu_training", action="store_true")
    parser.add_argument("--plot_only", action="store_true")
    cli = parser.parse_args()
    require_seed(cli.seed)
    seed_everything(SEED)
    if cli.values != DMODEL_VALUES:
        raise ValueError(
            f"The CrossLinear-style protocol fixes d_model to {DMODEL_VALUES}; "
            f"received {cli.values}."
        )

    if not cli.plot_only:
        preflight_datasets(cli.datasets)
        for dataset in cli.datasets:
            for value in DMODEL_VALUES:
                row = evaluate_configuration(
                    dataset,
                    value,
                    train_missing=cli.train_missing,
                    allow_cpu_training=cli.allow_cpu_training,
                )
                merge_audit_rows(
                    RESULT_PATH,
                    [row],
                    key_columns=["dataset", "d_model"],
                    sort_columns=["dataset", "d_model"],
                )
    if not RESULT_PATH.is_file():
        raise FileNotFoundError(RESULT_PATH)
    frame = pd.read_csv(RESULT_PATH)
    try:
        complete = validate(frame)
    except ValueError:
        if not cli.plot_only and set(cli.datasets) != set(DATASETS):
            print(
                "Partial d_model sweep saved. Run the remaining datasets, "
                "then use --plot_only to create the final figure."
            )
            print(RESULT_PATH)
            return
        raise
    outputs = plot(complete)
    print(complete.sort_values(["dataset", "d_model"]).to_string(index=False))
    print(summarize(complete).to_string(index=False))
    print(RESULT_PATH)
    print(SUMMARY_PATH)
    for path in outputs:
        print(path)


if __name__ == "__main__":
    main()
