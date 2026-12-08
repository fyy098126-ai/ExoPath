"""Long-lookback generalization study with exogenous forecasting baselines.

For each model and dataset, only the input lookback length changes.  The
prediction length remains 96.  ExoPath retains its reported DBLoss objective;
comparison models (including the newly added XLinear curve) use standard MSE,
matching the paper's baseline protocol.  XLinear is run with the released
Figure-8 profile and is not substituted with the generic baseline defaults.
"""

from __future__ import annotations

import argparse
import copy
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

from common import (  # noqa: E402
    SEED,
    checkpoint_for_setting,
    dataset_args,
    make_setting,
    require_seed,
    seed_everything,
)
from experiments.appendix_analysis.sensitivity_protocol import (  # noqa: E402
    APPENDIX_CHECKPOINTS,
    RESULTS_DIR,
    checkpoint_record_path,
    configure_publication_style,
    finish_axes,
    merge_audit_rows,
    require_complete_grid,
    save_vector_and_png,
    set_data_dependent_ylim,
    train_and_evaluate,
)


DATASETS = ["ECL", "Traffic", "ETTh1"]
MODELS = ["ExoPath", "CrossLinear", "TimeXer", "DLinear", "XLinear"]
LOOKBACK_VALUES = [96, 192, 336, 512, 720]
RESULT_PATH = RESULTS_DIR / "lookback_generalization_multimodel_seed2025.csv"
SUMMARY_PATH = RESULTS_DIR / "lookback_generalization_summary_seed2025.csv"

MODEL_STYLE = {
    "ExoPath": ("#3B78B4", "o"),
    "CrossLinear": ("#55A868", "s"),
    "TimeXer": ("#F07A2B", "^"),
    "DLinear": ("#7F7F7F", "D"),
    "XLinear": ("#E86AAE", "P"),
}


def apply_baseline_defaults(args, model: str) -> None:
    """Freeze repository-default architecture settings across lookbacks.

    ExoPath keeps each dataset's reported configuration.  The comparison
    implementations use their audited architecture defaults; these values are
    held constant for all five lookback lengths.  XLinear uses its separate
    released profile below rather than the generic TSLib defaults.
    """
    if model == "ExoPath":
        args.use_dbloss = 1
        return
    args.use_dbloss = 0

    # Keep the released XLinear electricity profile intact while changing
    # only ``seq_len`` in this lookback study.  This is the same profile used
    # by the paper's Figure-8 efficiency experiment.
    if model == "XLinear":
        args.c_out = 1
        args.d_model = 2048
        args.t_ff = 512
        args.c_ff = 24
        args.c_dropout = 0.0
        args.t_dropout = 0.5
        args.head_dropout = 0.7
        args.embed_dropout = 0.0
        args.dropout = 0.05
        args.usenorm = 1
        args.batch_size = 32
        args.learning_rate = 1e-4
        args.weight_decay = 0.0
        args.train_epochs = 30
        args.patience = 3
        args.lradj = "type3"
        args.pct_start = 0.3
        args.num_workers = 10
        args.itr = 1
        args.clip_strategy = "None"
        args.loss = "MSE"
        return

    args.d_model = 512
    args.d_ff = 2048
    args.n_heads = 8
    args.e_layers = 2
    args.patch_len = 16
    args.dropout = 0.1
    args.alpha = 0.5
    args.beta = 0.5
    args.individual = False


def enforce_loss_policy(args, model: str) -> str:
    """Fail before model construction if a baseline is assigned DBLoss."""
    expected_flag = 1 if model == "ExoPath" else 0
    actual_flag = int(args.use_dbloss)
    if actual_flag != expected_flag:
        raise RuntimeError(
            f"Loss-policy violation for {model}: use_dbloss={actual_flag}; "
            f"expected {expected_flag}. Only ExoPath may use DBLoss."
        )
    return "DBLoss" if expected_flag else "MSELoss"


def configuration_args(dataset: str, model: str, lookback: int):
    """Build the exact configuration shared by training and visualization."""
    args = dataset_args(dataset, model=model)
    if args.features != "MS" or args.pred_len != 96:
        raise ValueError(f"{dataset} is not configured for MS forecasting with horizon 96.")
    apply_baseline_defaults(args, model)
    loss_name = enforce_loss_policy(args, model)
    args.seq_len = int(lookback)
    args.label_len = 48
    args.checkpoints = str(
        APPENDIX_CHECKPOINTS / "appendix_lookback" / dataset.lower() / model.lower()
    )
    args.model_id = f"{dataset}_MS_sl{lookback}_pl96_{model}_seed2025"
    return args, loss_name


def evaluate_configuration(
    dataset: str,
    model: str,
    lookback: int,
    train_missing: bool,
    allow_cpu_training: bool,
) -> Dict:
    seed_everything(SEED)
    args, loss_name = configuration_args(dataset, model, lookback)
    # The decoder history is not the factor under study.  Keeping it at 48
    # prevents lookback length from silently changing another input setting.
    setting = make_setting(args, suffix="lookback_generalization")
    print(
        f"[lookback] dataset={dataset} model={model} lookback={lookback} "
        f"pred_len=96 loss={loss_name}"
    )
    invalid_checkpoint_path = ""
    finite_retry = False
    try:
        metrics = train_and_evaluate(
            args,
            setting,
            train_missing=train_missing,
            allow_cpu_training=allow_cpu_training,
        )
    except FloatingPointError:
        # A partially written or numerically diverged historical checkpoint
        # must never enter the paper CSV.  Keep it for audit, and, only when
        # training is explicitly allowed, retry the identical configuration
        # under a separate result identifier.  No scientific hyperparameter
        # (including seed, learning rate, loss, width, or rank) is changed.
        if not train_missing:
            raise
        invalid_checkpoint = checkpoint_for_setting(args, setting)
        if not invalid_checkpoint.is_file():
            raise
        invalid_checkpoint_path = checkpoint_record_path(invalid_checkpoint)
        retry_args = copy.deepcopy(args)
        retry_args.model_id = f"{args.model_id}_finite_retry"
        retry_setting = make_setting(retry_args, suffix="lookback_generalization")
        print(
            "[lookback] non-finite checkpoint rejected; preserving it for audit "
            f"and retrying the identical configuration: {invalid_checkpoint_path}"
        )
        metrics = train_and_evaluate(
            retry_args,
            retry_setting,
            train_missing=True,
            allow_cpu_training=allow_cpu_training,
        )
        finite_retry = True
    return {
        "seed": SEED,
        "dataset": dataset,
        "model": model,
        "features": "MS",
        "lookback": int(lookback),
        "pred_len": 96,
        "d_model": int(args.d_model),
        # Keep the XLinear released profile auditable in the result CSV.  The
        # generic baselines leave these fields empty; their architecture is
        # still recorded by ``d_model`` and the source configuration code.
        "t_ff": int(args.t_ff) if model == "XLinear" else np.nan,
        "c_ff": int(args.c_ff) if model == "XLinear" else np.nan,
        "c_dropout": float(args.c_dropout) if model == "XLinear" else np.nan,
        "t_dropout": float(args.t_dropout) if model == "XLinear" else np.nan,
        "head_dropout": float(args.head_dropout) if model == "XLinear" else np.nan,
        "embed_dropout": float(args.embed_dropout) if model == "XLinear" else np.nan,
        "batch_size": int(args.batch_size),
        "learning_rate": float(args.learning_rate),
        "train_epochs": int(args.train_epochs),
        "patience": int(args.patience),
        "lradj": str(args.lradj),
        "usenorm": int(args.usenorm) if model == "XLinear" else np.nan,
        "optimization_loss": loss_name,
        "dbloss_alpha": float(args.dbloss_alpha) if model == "ExoPath" else np.nan,
        "dbloss_beta": float(args.dbloss_beta) if model == "ExoPath" else np.nan,
        "finite_retry": finite_retry,
        "rejected_checkpoint_path": invalid_checkpoint_path,
        **metrics,
    }


def validate(frame: pd.DataFrame) -> pd.DataFrame:
    required = {
        "dataset",
        "model",
        "features",
        "lookback",
        "pred_len",
        "optimization_loss",
        "test_MSE",
    }
    missing_columns = required.difference(frame.columns)
    if missing_columns:
        raise ValueError(f"Missing result columns: {sorted(missing_columns)}")
    frame = frame[
        frame["dataset"].isin(DATASETS)
        & frame["model"].isin(MODELS)
        & frame["lookback"].isin(LOOKBACK_VALUES)
    ].copy()
    require_complete_grid(
        frame,
        ["dataset", "model", "lookback"],
        itertools.product(DATASETS, MODELS, LOOKBACK_VALUES),
    )
    if set(frame["features"]) != {"MS"} or set(pd.to_numeric(frame["pred_len"])) != {96}:
        raise ValueError("Lookback comparison must use MS forecasting with horizon 96.")
    expected_loss = frame["model"].map(
        lambda name: "DBLoss" if name == "ExoPath" else "MSELoss"
    )
    if not frame["optimization_loss"].eq(expected_loss).all():
        raise ValueError("Loss audit failed: baselines must not use DBLoss.")
    if not np.isfinite(pd.to_numeric(frame["test_MSE"])).all():
        raise ValueError("Non-finite MSE found in lookback results.")
    xlinear = frame[frame["model"].eq("XLinear")]
    if not xlinear.empty:
        expected_xlinear = {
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
            "lradj": "type3",
            "usenorm": 1,
        }
        for field, expected_value in expected_xlinear.items():
            if field not in xlinear.columns:
                raise ValueError(f"XLinear audit column missing: {field}")
            observed = xlinear[field]
            if isinstance(expected_value, str):
                ok = observed.astype(str).eq(expected_value).all()
            elif isinstance(expected_value, float):
                ok = np.isclose(
                    pd.to_numeric(observed), expected_value, rtol=0.0, atol=1e-12
                ).all()
            else:
                ok = pd.to_numeric(observed).eq(expected_value).all()
            if not ok:
                raise ValueError(
                    f"XLinear profile audit failed for {field}: "
                    f"expected {expected_value!r}"
                )
    return frame


def add_relative_change(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    reference = (
        frame[frame["lookback"].eq(96)]
        .set_index(["dataset", "model"])["test_MSE"]
        .astype(float)
    )
    frame["MSE_change_vs_L96_percent"] = [
        100.0 * (float(row.test_MSE) / reference.loc[(row.dataset, row.model)] - 1.0)
        for row in frame.itertuples()
    ]
    return frame


def plot(frame: pd.DataFrame) -> List[Path]:
    frame = add_relative_change(validate(frame))
    configure_publication_style()
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.50), constrained_layout=False)
    x = np.arange(len(LOOKBACK_VALUES))
    handles = []
    labels = []
    for dataset, ax in zip(DATASETS, axes):
        panel_mse: List[float] = []
        for model in MODELS:
            part = (
                frame[frame["dataset"].eq(dataset) & frame["model"].eq(model)]
                .set_index("lookback")
                .loc[LOOKBACK_VALUES]
            )
            mse = part["test_MSE"].astype(float).to_numpy()
            panel_mse.extend(mse.tolist())
            color, marker = MODEL_STYLE[model]
            (line,) = ax.plot(
                x,
                mse,
                color=color,
                marker=marker,
                label=model,
                markersize=3.2,
                markeredgewidth=0.45,
            )
            if dataset == DATASETS[0]:
                handles.append(line)
                labels.append(model)
        ax.set_xticks(x, [str(value) for value in LOOKBACK_VALUES])
        ax.set_xlabel(r"Lookback length $L$")
        ax.set_title(dataset, fontweight="bold", pad=4)
        set_data_dependent_ylim(ax, panel_mse)
        finish_axes(ax)
    axes[0].set_ylabel("MSE")
    fig.subplots_adjust(left=0.075, right=0.992, bottom=0.215, top=0.79, wspace=0.30)
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.985),
        ncol=len(MODELS),
        frameon=False,
        fontsize=7.2,
        markerscale=0.78,
        handlelength=1.45,
        columnspacing=0.9,
        handletextpad=0.3,
        borderaxespad=0.15,
    )
    paths = save_vector_and_png(fig, "fig_appendix_lookback_generalization_multimodel")
    plt.close(fig)
    return paths


def summarize(frame: pd.DataFrame) -> pd.DataFrame:
    frame = add_relative_change(validate(frame))
    rows = []
    for dataset in DATASETS:
        for model in MODELS:
            part = frame[frame["dataset"].eq(dataset) & frame["model"].eq(model)]
            indexed = part.set_index("lookback")
            best = part.loc[part["test_MSE"].astype(float).idxmin()]
            rows.append(
                {
                    "dataset": dataset,
                    "model": model,
                    "MSE_L96": float(indexed.loc[96, "test_MSE"]),
                    "MSE_L720": float(indexed.loc[720, "test_MSE"]),
                    "L720_change_vs_L96_percent": float(
                        indexed.loc[720, "MSE_change_vs_L96_percent"]
                    ),
                    "best_lookback": int(best["lookback"]),
                    "best_MSE": float(best["test_MSE"]),
                }
            )
    summary = pd.DataFrame(rows)
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(SUMMARY_PATH, index=False, encoding="utf-8-sig")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    parser.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    parser.add_argument("--values", type=int, nargs="+", default=LOOKBACK_VALUES)
    parser.add_argument("--seed", type=int, default=SEED, choices=[SEED])
    parser.add_argument("--train_missing", action="store_true")
    parser.add_argument("--allow_cpu_training", action="store_true")
    parser.add_argument("--plot_only", action="store_true")
    cli = parser.parse_args()
    require_seed(cli.seed)
    seed_everything(SEED)
    if cli.values != LOOKBACK_VALUES:
        raise ValueError(
            f"The CrossLinear-style protocol fixes lookback to {LOOKBACK_VALUES}; "
            f"received {cli.values}."
        )

    if not cli.plot_only:
        for dataset in cli.datasets:
            for model in cli.models:
                for lookback in LOOKBACK_VALUES:
                    row = evaluate_configuration(
                        dataset,
                        model,
                        lookback,
                        train_missing=cli.train_missing,
                        allow_cpu_training=cli.allow_cpu_training,
                    )
                    merge_audit_rows(
                        RESULT_PATH,
                        [row],
                        key_columns=["dataset", "model", "lookback"],
                        sort_columns=["dataset", "model", "lookback"],
                    )
    if not RESULT_PATH.is_file():
        raise FileNotFoundError(RESULT_PATH)
    frame = pd.read_csv(RESULT_PATH)
    try:
        complete = add_relative_change(validate(frame))
    except ValueError:
        staged_run = (
            not cli.plot_only
            and (
                set(cli.datasets) != set(DATASETS)
                or set(cli.models) != set(MODELS)
            )
        )
        if staged_run:
            print(
                "Partial lookback sweep saved. Run the remaining dataset/model "
                "blocks, then use --plot_only to create the final figure."
            )
            print(RESULT_PATH)
            return
        raise
    # Training runs persist their audit rows above.  ``--plot_only`` is kept
    # read-only with respect to the source result CSV: it computes the derived
    # relative-change column in memory and writes only the summary/figure.
    # The paper figure still uses raw MSE to avoid hiding absolute quality.
    if not cli.plot_only:
        complete.sort_values(["dataset", "model", "lookback"]).to_csv(
            RESULT_PATH, index=False, encoding="utf-8-sig"
        )
    outputs = plot(complete)
    print(complete.sort_values(["dataset", "model", "lookback"]).to_string(index=False))
    print(summarize(complete).to_string(index=False))
    print(RESULT_PATH)
    print(SUMMARY_PATH)
    for path in outputs:
        print(path)
    if cli.plot_only:
        print(f"plot_only: source result CSV was not modified: {RESULT_PATH}")


if __name__ == "__main__":
    main()
