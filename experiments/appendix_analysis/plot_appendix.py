from __future__ import annotations

import argparse

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from appendix_common import APPENDIX_FIGURES, existing_result_path

FIGDIR = APPENDIX_FIGURES
FIGDIR.mkdir(parents=True, exist_ok=True)

BLUE = "#3B78B4"
ORANGE = "#E9782D"
GREEN = "#4C9B63"
PURPLE = "#8A6BBE"
BROWN = "#A56A5B"
GRAY = "#6E7781"
LIGHT_GRAY = "#D5DCE3"

MODEL_COLORS = {
    "ExoPath": BLUE,
    "TimeMixer": PURPLE,
    "PatchTST": GRAY,
    "DLinear": BROWN,
    "TimeXer": ORANGE,
    "CrossLinear": GREEN,
}
DATASET_COLORS = {
    "ECL": BLUE,
    "Weather": ORANGE,
    "ETTh1": GREEN,
}

def journal_style():
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": [
            "Times New Roman",
            "Times",
            "Nimbus Roman",
            "Liberation Serif",
            "DejaVu Serif",
        ],
        "font.size": 9.0,
        "axes.titlesize": 9.5,
        "axes.labelsize": 9.0,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 8.0,
        "axes.linewidth": 0.8,
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })

def clean_axes(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(
        axis=grid_axis,
        color=LIGHT_GRAY,
        linestyle="--",
        linewidth=0.5,
        alpha=0.35,
    )
    ax.set_axisbelow(True)

def save(fig, stem):
    fig.savefig(
        FIGDIR / f"{stem}.pdf",
        bbox_inches="tight",
        pad_inches=0.03,
    )
    fig.savefig(
        FIGDIR / f"{stem}.png",
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.03,
    )
    plt.close(fig)

def plot_missing():
    journal_style()
    frame = pd.read_csv(
        existing_result_path("missing_history_ecl_ms96_seed2025.csv")
    )

    required = {"strategy", "missing_ratio", "MSE"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"A.1 result CSV lacks columns: {sorted(missing)}")
    frame = frame[frame["strategy"].isin(["zero", "gaussian"])].copy()
    frame["missing_ratio"] = pd.to_numeric(frame["missing_ratio"], errors="raise")
    frame["MSE"] = pd.to_numeric(frame["MSE"], errors="raise")
    expected = {
        (strategy, ratio)
        for strategy in ("zero", "gaussian")
        for ratio in (0.0, 0.1, 0.3, 0.5)
    }
    observed = {
        (str(row.strategy), float(row.missing_ratio))
        for row in frame.itertuples()
    }
    if observed != expected:
        raise ValueError(
            "A.1 requires the complete ECL grid at 0%, 10%, 30%, and 50%."
        )
    if not np.isfinite(frame["MSE"].to_numpy()).all():
        raise ValueError("A.1 contains non-finite MSE values.")

    fig, ax = plt.subplots(figsize=(3.45, 2.48), constrained_layout=True)

    for strategy, label, marker, color in [
        ("zero", "Zero masking", "o", BLUE),
        ("gaussian", "Gaussian replacement", "s", ORANGE),
    ]:
        subset = frame[frame["strategy"] == strategy].sort_values("missing_ratio")
        ax.plot(
            100.0 * subset["missing_ratio"],
            subset["MSE"],
            marker=marker,
            markersize=3.5,
            markeredgewidth=0.5,
            linewidth=1.5,
            color=color,
            label=label,
        )

    # TimeXer-style presentation: the horizontal axis reports the masking
    # ratio and the vertical axis shows the actual test error.  Relative MSE
    # remains in the audit CSV but is not used to magnify visual differences.
    ax.set_xlabel("Mask ratio (%)")
    ax.set_ylabel("MSE")
    ax.set_xticks([0, 10, 30, 50])
    values = frame["MSE"].to_numpy(dtype=float)
    span = max(float(values.max() - values.min()), 0.02)
    ax.set_ylim(max(0.0, float(values.min()) - 0.08 * span), float(values.max()) + 0.08 * span)
    clean_axes(ax, grid_axis="both")
    ax.legend(
        frameon=False,
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        columnspacing=1.1,
        handletextpad=0.35,
    )
    save(fig, "fig_appendix_missing_context_ecl")

def plot_dbloss():
    """Render only the dedicated alpha/beta result grid."""
    from dbloss_sensitivity import RESULT_PATH, plot, validate

    if not RESULT_PATH.is_file():
        raise FileNotFoundError(
            f"Missing DBLoss result CSV: {RESULT_PATH}. Run "
            "dbloss_sensitivity.py before plotting."
        )
    frame = validate(pd.read_csv(RESULT_PATH))
    for path in plot(frame):
        print(path)


def table_training_objective():
    """Regenerate the controlled training-objective-dependence paper table."""
    from training_objective_analysis import RESULT_PATH, summarize, validate
    from training_objective_analysis import write_paper_tables

    if not RESULT_PATH.is_file():
        raise FileNotFoundError(
            f"Missing training-objective result CSV: {RESULT_PATH}. Run "
            "training_objective_analysis.py before generating the table."
        )
    frame = validate(pd.read_csv(RESULT_PATH))
    summarize(frame)
    write_paper_tables(frame)


def plot_dmodel():
    """Render model-width sensitivity without mixing in DBLoss rows."""
    from dmodel_sensitivity_multidataset import RESULT_PATH, plot, validate

    if not RESULT_PATH.is_file():
        raise FileNotFoundError(
            f"Missing d_model result CSV: {RESULT_PATH}. Run "
            "dmodel_sensitivity_multidataset.py before plotting."
        )
    frame = validate(pd.read_csv(RESULT_PATH))
    for path in plot(frame):
        print(path)

def plot_lookback():
    """Render the final ECL/Traffic/ETTh1 multi-model lookback figure."""
    from lookback_generalization_multimodel import RESULT_PATH, plot, validate

    if not RESULT_PATH.is_file():
        raise FileNotFoundError(
            f"Missing lookback result CSV: {RESULT_PATH}. Run "
            "lookback_generalization_multimodel.py before plotting."
        )
    frame = validate(pd.read_csv(RESULT_PATH))
    for path in plot(frame):
        print(path)

def plot_visualization(dataset="Traffic"):
    journal_style()
    slug = str(dataset).lower()
    meta_path = existing_result_path(
        f"visualization_{slug}_advantage_seed2025.csv"
    )
    data_path = existing_result_path(
        f"visualization_{slug}_advantage_seed2025.npz"
    )
    meta = pd.read_csv(meta_path).sort_values("selection_quantile")
    data = np.load(data_path)
    if len(meta) != 2:
        raise ValueError(
            "Qualitative figure requires exactly two audited advantage cases."
        )
    required_columns = {
        "case",
        "selection_quantile",
        "test_index",
        "relative_MSE_improvement_percent",
        "ground_truth_verified_identical",
    }
    missing_columns = sorted(required_columns.difference(meta.columns))
    if missing_columns:
        raise ValueError(f"Qualitative CSV lacks columns: {missing_columns}")
    verified = (
        meta["ground_truth_verified_identical"]
        .astype(str)
        .str.strip()
        .str.lower()
        .eq("true")
    )
    if not verified.all():
        raise ValueError("Qualitative CSV did not verify shared ground truth.")

    # TimeXer-style showcase: models occupy columns and representative
    # positive-advantage cases occupy rows. Selection is auditable in CSV.
    cases = tuple(meta["case"].astype(str))
    models = ("TimeXer", "CrossLinear", "ExoPath")
    required_keys = {
        f"{case}_true" for case in cases
    } | {
        f"{case}_{model}_pred" for case in cases for model in models
    }
    missing_keys = sorted(required_keys.difference(data.files))
    if missing_keys:
        raise ValueError(f"Qualitative NPZ lacks arrays: {missing_keys}")

    # Explicit caption bands keep the two case labels stable when the figure
    # is resized or embedded at double-column width.  The six data axes share
    # both scales so visual comparisons cannot be altered by panel-wise limits.
    fig = plt.figure(figsize=(7.16, 3.82), facecolor="white")
    grid = fig.add_gridspec(
        3,
        3,
        height_ratios=[1.0, 0.13, 1.0],
        left=0.058,
        right=0.993,
        bottom=0.205,
        top=0.865,
        wspace=0.14,
        hspace=0.10,
    )
    axes = np.empty((2, 3), dtype=object)
    for column_index in range(3):
        axes[0, column_index] = fig.add_subplot(grid[0, column_index])
        axes[1, column_index] = fig.add_subplot(
            grid[2, column_index],
            sharex=axes[0, 0],
            sharey=axes[0, 0],
        )
    case_one_label_axis = fig.add_subplot(grid[1, :])
    case_one_label_axis.axis("off")
    truth_handle = None
    prediction_handle = None
    for row_index, case in enumerate(cases):
        true = np.asarray(data[f"{case}_true"], dtype=float)
        x_future = np.arange(1, len(true) + 1)
        for column_index, model in enumerate(models):
            ax = axes[row_index, column_index]
            prediction = np.asarray(data[f"{case}_{model}_pred"], dtype=float)
            if prediction.shape != true.shape:
                raise ValueError(
                    f"Shape mismatch for {case}/{model}: "
                    f"prediction={prediction.shape}, truth={true.shape}"
                )
            (truth_line,) = ax.plot(
                x_future,
                true,
                color=BLUE,
                linewidth=1.05,
                label="Ground truth",
                solid_capstyle="round",
                zorder=2,
            )
            (prediction_line,) = ax.plot(
                x_future,
                prediction,
                color=ORANGE,
                linewidth=1.00,
                label="Prediction",
                solid_capstyle="round",
                zorder=3,
            )
            if row_index == 0 and column_index == 0:
                truth_handle = truth_line
                prediction_handle = prediction_line
            if row_index == 0:
                title = "ExoPath (Ours)" if model == "ExoPath" else model
                ax.set_title(title, fontsize=9.1, fontweight="semibold", pad=3.2)
            ax.set_xlim(1, len(true))
            ax.set_xticks([1, 24, 48, 72, 96])
            ax.grid(False)
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_color("#555B61")
                spine.set_linewidth(0.58)
            ax.tick_params(
                axis="both",
                direction="out",
                width=0.58,
                length=2.4,
                labelsize=7.4,
            )
            if row_index == 0:
                ax.tick_params(axis="x", labelbottom=False)
            if column_index > 0:
                ax.tick_params(axis="y", labelleft=False)

    # Case identifiers are row-level subcaptions in dedicated layout bands,
    # never annotations inside the data axes.
    case_one_label_axis.text(
        0.5,
        0.45,
        r"$\mathbf{(a)}$ Case 1",
        transform=case_one_label_axis.transAxes,
        ha="center",
        va="center",
        fontsize=8.0,
    )
    fig.text(
        0.525,
        0.105,
        r"$\mathbf{(b)}$ Case 2",
        ha="center",
        va="center",
        fontsize=8.0,
    )
    fig.supxlabel("Forecasting step", y=0.012, fontsize=8.8)
    if truth_handle is not None and prediction_handle is not None:
        fig.legend(
            [truth_handle, prediction_handle],
            ["Ground truth", "Prediction"],
            frameon=False,
            ncol=2,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.987),
            fontsize=7.8,
            handlelength=1.75,
            columnspacing=1.15,
            handletextpad=0.4,
            borderaxespad=0.0,
        )
    save(fig, f"fig_appendix_qualitative_{slug}")


def plot_visualization_candidates(dataset="Traffic"):
    """Render a diagnostic contact sheet for the audited candidate windows."""
    journal_style()
    slug = str(dataset).lower()
    meta = pd.read_csv(
        existing_result_path(f"visualization_{slug}_candidates_seed2025.csv")
    ).sort_values("rank")
    data = np.load(
        existing_result_path(f"visualization_{slug}_candidates_seed2025.npz")
    )
    if len(meta) < 2:
        raise ValueError("The qualitative candidate sheet requires at least two rows.")

    columns = 4
    rows = int(np.ceil(len(meta) / columns))
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(7.16, 1.55 * rows),
        squeeze=False,
        facecolor="white",
    )
    truth_handle = None
    prediction_handle = None
    for position, record in enumerate(meta.itertuples(index=False)):
        ax = axes.flat[position]
        candidate = str(record.candidate)
        true = np.asarray(data[f"{candidate}_true"], dtype=float)
        prediction = np.asarray(data[f"{candidate}_ExoPath_pred"], dtype=float)
        x_future = np.arange(1, len(true) + 1)
        (truth_line,) = ax.plot(x_future, true, color=BLUE, linewidth=0.95)
        (prediction_line,) = ax.plot(
            x_future, prediction, color=ORANGE, linewidth=0.95
        )
        if truth_handle is None:
            truth_handle = truth_line
            prediction_handle = prediction_line
        selected_value = getattr(record, "selected_case", "")
        selected = "" if pd.isna(selected_value) else str(selected_value).strip()
        suffix = f"; {selected.title()}" if selected else ""
        ax.set_title(
            rf"C{int(record.rank)}: $\rho$={float(record.ExoPath_truth_correlation):.2f}, "
            rf"nRMSE={float(record.ExoPath_normalized_RMSE):.2f}{suffix}",
            fontsize=7.2,
            pad=2.0,
        )
        ax.set_xlim(1, len(true))
        ax.set_xticks([1, 48, 96])
        ax.tick_params(axis="both", labelsize=6.5, width=0.5, length=2.0)
        for spine in ax.spines.values():
            spine.set_linewidth(0.5)
            spine.set_color("#666666")
        ax.grid(False)

    for position in range(len(meta), rows * columns):
        axes.flat[position].axis("off")
    if truth_handle is not None and prediction_handle is not None:
        fig.legend(
            [truth_handle, prediction_handle],
            ["Ground truth", "ExoPath prediction"],
            loc="upper center",
            ncol=2,
            frameon=False,
            fontsize=7.4,
            bbox_to_anchor=(0.5, 0.997),
        )
    fig.supxlabel("Forecasting step", y=0.01, fontsize=8.2)
    fig.subplots_adjust(
        left=0.055,
        right=0.995,
        bottom=0.10,
        top=0.92,
        wspace=0.18,
        hspace=0.34,
    )
    save(fig, f"fig_appendix_qualitative_{slug}_candidates")


def plot_stability():
    """Generate the all-MS three-seed paper tables obtained from script_val."""
    from run_to_run_stability import RESULT_PATH, summarize, _selected_frame
    from run_to_run_stability import DEFAULT_SCRIPTS, SEEDS, _resolve_script

    if not RESULT_PATH.is_file():
        raise FileNotFoundError(
            f"Missing stability result CSV: {RESULT_PATH}. Run "
            "run_to_run_stability.py before plotting."
        )
    scripts = [_resolve_script(path) for path in DEFAULT_SCRIPTS]
    frame = _selected_frame(pd.read_csv(RESULT_PATH), scripts, SEEDS)
    summary = summarize(frame)
    print(summary.to_string(index=False))

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--type",
        required=True,
        choices=[
            "missing_value",
            "objective",
            "dbloss",
            "dmodel",
            "lookback",
            "stability",
            "visualization",
            "visualization_candidates",
            "all",
        ]
    )
    parser.add_argument(
        "--dataset",
        default="Traffic",
        choices=["Traffic", "ETTh1", "ECL", "Weather"],
        help="Dataset used by visualization and visualization_candidates.",
    )

    args = parser.parse_args()


    if args.type == "missing_value":

        plot_missing()


    elif args.type == "objective":

        table_training_objective()


    elif args.type == "dbloss":

        plot_dbloss()


    elif args.type == "dmodel":

        plot_dmodel()


    elif args.type == "lookback":

        plot_lookback()


    elif args.type == "stability":

        plot_stability()


    elif args.type == "visualization":

        plot_visualization(args.dataset)


    elif args.type == "visualization_candidates":

        plot_visualization_candidates(args.dataset)


    elif args.type == "all":

        plot_missing()
        table_training_objective()
        plot_dbloss()
        plot_lookback()
        plot_stability()
        plot_visualization(args.dataset)



if __name__ == "__main__":

    main()
