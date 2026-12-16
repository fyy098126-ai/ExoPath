"""Rebuild Figures 3--5 and 7 from saved CSV/NPY analysis results."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, TextArea, VPacker

try:
    from common import FIGURES_DIR, RESULTS_DIR, SEED
except ModuleNotFoundError:
    # Allow this shared plotting module to be imported by response-scoped
    # analysis scripts executed from experiments/model_analysis.
    from experiments.model_analysis.common import FIGURES_DIR, RESULTS_DIR, SEED
import matplotlib as mpl

mpl.rcParams["font.family"] = "Times New Roman"
mpl.rcParams["mathtext.fontset"] = "stix"

BLUE = "#3B78B4"
ORANGE = "#E9782D"
GRAY = "#6E7781"
LIGHT_GRAY = "#D5DCE3"
ROUTING_BLUE = LinearSegmentedColormap.from_list(
    "exopath_routing_blue",
    ["#F7FAFC", "#DCE8F4", "#AFCBE8", "#6E9FCB", "#356FA5", "#244B73"],
)


def journal_style() -> None:
    mpl.rcParams.update(
        {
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
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def validate_seed(frame: pd.DataFrame, path: Path) -> None:
    if "seed" not in frame.columns:
        raise ValueError(f"Result CSV lacks seed column: {path}")
    seeds = set(pd.to_numeric(frame["seed"], errors="raise").astype(int))
    if seeds != {SEED}:
        raise ValueError(f"Expected only seed={SEED} in {path}; found {sorted(seeds)}")


def read_result(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    validate_seed(frame, path)
    return frame


def save_pair(
    fig,
    stem: str,
    figures_dir: Path,
    *,
    tight: bool = True,
) -> Tuple[Path, Path]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    pdf = figures_dir / f"{stem}.pdf"
    png = figures_dir / f"{stem}.png"
    save_kwargs = {"bbox_inches": "tight", "pad_inches": 0.02} if tight else {}
    fig.savefig(pdf, **save_kwargs)
    fig.savefig(png, dpi=600, **save_kwargs)
    plt.close(fig)
    return pdf, png


def clean_axes(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color=LIGHT_GRAY, linewidth=0.6, alpha=0.65)
    ax.set_axisbelow(True)


def weather_display_name(name: str) -> str:
    """Repair only unit glyphs already corrupted in the source CSV header."""
    return (
        str(name)
        .replace("W/m�", "W/m²")
        .replace("�mol/m�/s", "µmol/m²/s")
        .replace("(degC)", "(°C)")
        .replace("(g/m**3)", "(g/m³)")
    )


# def plot_figure3(results_dir: Path = RESULTS_DIR, figures_dir: Path = FIGURES_DIR):
#     journal_style()
#     path = Path(results_dir) / "ec_ema_de_quantiles_seed2025.csv"
#     frame = read_result(path)
#     frame = frame.set_index("quantile").loc[[f"Q{i}" for i in range(1, 6)]].reset_index()
#     x = np.arange(1, 6)
#     alpha_mean = frame["alpha_mean"].to_numpy(dtype=float)
#     alpha_std = frame["alpha_std"].to_numpy(dtype=float)
#     residual_mean = frame["residual_energy_ratio_mean"].to_numpy(dtype=float)
#     residual_std = frame["residual_energy_ratio_std"].to_numpy(dtype=float)
#     fig, ax = plt.subplots(figsize=(3.45, 2.48), constrained_layout=True)
#     alpha_plot = ax.errorbar(
#         x,
#         alpha_mean,
#         yerr=alpha_std,
#         marker="o",
#         markersize=4.5,
#         linewidth=1.5,
#         ecolor="#AFCBE8",
#         elinewidth=0.7,
#         capsize=1.8,
#         capthick=0.7,
#         color=BLUE,
#         label=r"Smoothing coefficient $\alpha$",
#     )
#     residual_plot = ax.errorbar(
#         x,
#         residual_mean,
#         yerr=residual_std,
#         marker="s",
#         markersize=4.5,
#         linewidth=1.5,
#         ecolor="#F2BFA3",
#         elinewidth=0.7,
#         capsize=1.8,
#         capthick=0.7,
#         color=ORANGE,
#         label="Residual energy ratio",
#     )
#     # De-emphasize dispersion without altering the reported standard deviation.
#     for container in (alpha_plot, residual_plot):
#         for cap in container[1]:
#             cap.set_alpha(0.5)
#         for bar_collection in container[2]:
#             bar_collection.set_alpha(0.5)
#     ax.set_xticks(x, frame["quantile"])
#     ax.set_xlabel("Exogenous Variation Quantile", fontsize=9.5)
#     ax.set_ylabel("Value", fontsize=9.5)
#     ax.tick_params(axis="both", labelsize=8.25)
#     lower = min(
#         float(np.min(alpha_mean - alpha_std)),
#         float(np.min(residual_mean - residual_std)),
#     )
#     upper = max(
#         float(np.max(alpha_mean + alpha_std)),
#         float(np.max(residual_mean + residual_std)),
#     )
#     padding = 0.025
#     ax.set_ylim(lower - padding, upper + padding)
#     ax.spines["top"].set_visible(False)
#     ax.spines["right"].set_visible(False)
#     ax.grid(
#         axis="y",
#         color=LIGHT_GRAY,
#         linewidth=0.45,
#         linestyle="--",
#         alpha=0.35,
#     )
#     ax.set_axisbelow(True)
#     # Keep the true error bars in the axes, but use simple line-and-marker
#     # handles in the legend so the legend identifies series rather than
#     # repeating the uncertainty glyph.
#     legend_handles = [
#         Line2D(
#             [0],
#             [0],
#             color=BLUE,
#             marker="o",
#             linewidth=1.5,
#             markersize=4.5,
#             label=r"Smoothing coefficient $\alpha$",
#         ),
#         Line2D(
#             [0],
#             [0],
#             color=ORANGE,
#             marker="s",
#             linewidth=1.5,
#             markersize=4.5,
#             label="Residual energy ratio",
#         ),
#     ]
#     ax.legend(
#         handles=legend_handles,
#         frameon=False,
#         fontsize=8,
#         ncol=2,
#         loc="lower center",
#         bbox_to_anchor=(0.5, 1.015),
#         columnspacing=0.8,
#         handletextpad=0.4,
#         borderaxespad=0.0,
#     )
#     return save_pair(fig, "fig3_ecema_response_de", Path(figures_dir))


def plot_figure3(
    results_dir: Path = RESULTS_DIR,
    figures_dir: Path = FIGURES_DIR,
):

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from pathlib import Path


    csv_path = Path(results_dir) / (
        "ec_ema_de_quantiles_seed2025.csv"
    )

    if not csv_path.exists():
        raise FileNotFoundError(csv_path)


    df = pd.read_csv(csv_path)


    # keep ordered quantiles
    order = [
        "Q1",
        "Q2",
        "Q3",
        "Q4",
        "Q5",
    ]

    df["quantile"] = pd.Categorical(
        df["quantile"],
        categories=order,
        ordered=True
    )

    df = (
        df
        .sort_values("quantile")
        .reset_index(drop=True)
    )


    x = np.arange(len(df))


    alpha = df["alpha_mean"].values
    alpha_err = df["alpha_std"].fillna(0).values


    residual = (
        df["residual_energy_ratio_mean"]
        .values
    )

    residual_err = (
        df["residual_energy_ratio_std"]
        .fillna(0)
        .values
    )


    # ==========================
    # style
    # ==========================

    plt.rcParams.update(
    {
        # Times New Roman
        "font.family": "Times New Roman",
        "font.size": 9,

        # axes
        "axes.labelsize": 10,
        "axes.titlesize": 10,

        # ticks
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,

        # legend
        "legend.fontsize": 8,

        # pdf embedding
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
    )

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(7.0, 2.8),
        dpi=300,
    )


    blue = "#3776B6"
    orange = "#E97824"


    # ==========================
    # (a) alpha response
    # ==========================

    ax = axes[0]


    ax.errorbar(
        x,
        alpha,
        yerr=alpha_err,
        marker="o",
        markersize=5,
        linewidth=2.0,
        color=blue,

        # very light error bars
        ecolor="#C7DDF2",
        elinewidth=1.2,
        capsize=2,
        capthick=1,

        zorder=3,
    )


    ax.set_title(
        "(a) Adaptive smoothing response"
    )

    ax.set_ylabel(
        r"Smoothing coefficient $\alpha$"
    )

    ax.set_xlabel(
        "Exogenous variation quantile"
    )


    ax.set_xticks(
        x,
        order
    )


    # ==========================
    # (b) residual allocation
    # ==========================

    ax = axes[1]


    ax.errorbar(
        x,
        residual,
        yerr=residual_err,
        marker="s",
        markersize=5,
        linewidth=2.0,
        color=orange,

        ecolor="#F6D0B5",
        elinewidth=1.2,
        capsize=2,
        capthick=1,

        zorder=3,
    )


    ax.set_title(
        "(b) Residual energy allocation"
    )


    ax.set_ylabel(
        "Residual energy ratio"
    )


    ax.set_xlabel(
        "Exogenous variation quantile"
    )


    ax.set_xticks(
        x,
        order
    )


    # ==========================
    # common formatting
    # ==========================

    for ax in axes:

        ax.grid(
            axis="y",
            linestyle="--",
            linewidth=0.45,
            alpha=0.35,
        )


        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)


        ax.tick_params(
            direction="out",
            length=3,
        )


        ax.set_axisbelow(True)


    # slightly tighter spacing
    plt.tight_layout(
        pad=1.0
    )


    out_dir = Path(figures_dir)
    out_dir.mkdir(
        parents=True,
        exist_ok=True
    )


    pdf_path = (
        out_dir /
        "fig3_ecema_response_de.pdf"
    )

    png_path = (
        out_dir /
        "fig3_ecema_response_de.png"
    )


    fig.savefig(
        pdf_path,
        bbox_inches="tight"
    )

    fig.savefig(
        png_path,
        dpi=600,
        bbox_inches="tight"
    )


    plt.close(fig)


    return [
        pdf_path,
        png_path
    ]

def plot_figure4(
    results_dir: Path = RESULTS_DIR,
    figures_dir: Path = FIGURES_DIR,
):
    journal_style()

    results_dir = Path(results_dir)

    relative_path = results_dir / "fig4_routing_relative.npy"
    relative_csv_path = results_dir / "fig4_routing_relative.csv"
    order_path = results_dir / "fig4_variable_order.csv"

    relative = np.load(relative_path)
    relative_frame = read_result(relative_csv_path)
    order_frame = read_result(order_path)

    # ---------------------------------------------------------
    # Basic validation
    # ---------------------------------------------------------
    if relative.shape != (20, 20):
        raise ValueError(
            f"Expected the Weather contribution map to have shape (20, 20), "
            f"found {relative.shape}."
        )

    if not np.isfinite(relative).all() or np.min(relative) < 0.0:
        raise ValueError(
            "Relative routing contributions must be finite and non-negative."
        )

    required_columns = {
        "original_index",
        "original_name",
        "display_name",
        "mean_relative_contribution",
        "sorted_position",
    }

    missing_columns = required_columns.difference(order_frame.columns)

    if missing_columns:
        raise ValueError(
            "Figure 4 variable-order metadata is incomplete; missing columns: "
            + ", ".join(sorted(missing_columns))
        )

    dataset_order = order_frame.sort_values("original_index").copy()

    original_indices = dataset_order["original_index"].to_numpy(dtype=int)

    if not np.array_equal(
        original_indices,
        np.arange(1, 21),
    ):
        raise ValueError(
            f"Expected original variable indices 1--20, "
            f"found {original_indices}."
        )

    window_columns = [f"W{i}" for i in range(1, 21)]

    required_relative_columns = {
        "original_index",
        *window_columns,
    }

    missing_relative_columns = (
        required_relative_columns.difference(relative_frame.columns)
    )

    if missing_relative_columns:
        raise ValueError(
            "Figure 4 relative CSV is incomplete; missing columns: "
            + ", ".join(sorted(missing_relative_columns))
        )

    relative_from_csv = (
        relative_frame
        .sort_values("original_index")[window_columns]
        .to_numpy(dtype=float)
    )

    if not np.allclose(
        relative_from_csv,
        relative,
        rtol=1e-7,
        atol=1e-10,
    ):
        raise ValueError(
            "Figure 4 relative CSV disagrees with the saved NPY matrix."
        )

    # Each forecasting window is normalized over variables.
    if not np.allclose(
        relative.sum(axis=0),
        np.ones(20),
        rtol=1e-6,
        atol=1e-7,
    ):
        raise ValueError(
            "Figure 4 relative contribution columns must sum to one."
        )

    # ---------------------------------------------------------
    # IMPORTANT:
    # Sort directly by the stored mean routing contribution.
    #
    # Largest contribution -> top
    # Smallest contribution -> bottom
    # ---------------------------------------------------------
    ranked_frame = order_frame.copy()

    ranked_frame["mean_relative_contribution"] = pd.to_numeric(
        ranked_frame["mean_relative_contribution"],
        errors="raise",
    )

    ranked_frame = ranked_frame.sort_values(
        by=["mean_relative_contribution", "original_index"],
        ascending=[False, True],
        kind="stable",
    ).reset_index(drop=True)

    sorted_order = (
        ranked_frame["original_index"]
        .to_numpy(dtype=int)
        - 1
    )

    sorted_labels = (
        ranked_frame["display_name"]
        .astype(str)
        .map(weather_display_name)
        .tolist()
    )

    # Optional consistency check against stored sorted_position.
    stored_position = (
        order_frame
        .sort_values("sorted_position")["original_index"]
        .to_numpy(dtype=int)
        - 1
    )

    if not np.array_equal(sorted_order, stored_position):
        print(
            "[Figure 4] Warning: stored sorted_position differs from "
            "descending mean_relative_contribution. "
            "The figure uses mean_relative_contribution."
        )

    # ---------------------------------------------------------
    # Color normalization
    # ---------------------------------------------------------
    contribution_max = float(np.max(relative))

    if (
        not np.isfinite(contribution_max)
        or contribution_max <= 0.0
    ):
        raise ValueError(
            "Routing contribution must contain positive finite values."
        )

    # Only adjust visual contrast.
    # Original numerical values remain unchanged.
    norm = PowerNorm(
        gamma=0.35,
        vmin=0.0,
        vmax=contribution_max,
        clip=False,
    )

    # ---------------------------------------------------------
    # Plot
    # ---------------------------------------------------------
    fig, ax = plt.subplots(
        figsize=(3.55, 3.15),
        constrained_layout=True,
    )

    # THIS is the key modification:
    # reorder the rows of the actual heatmap.
    sorted_relative = relative[sorted_order, :]

    image = ax.pcolormesh(
        sorted_relative,
        cmap=ROUTING_BLUE,
        norm=norm,
        shading="flat",
        edgecolors="none",
        linewidth=0.0,
        antialiased=False,
        rasterized=False,
    )

    ax.set_aspect("equal")

    ax.set_xlim(0, 20)
    ax.set_ylim(20, 0)

    ax.set_xlabel(
        "Forecasting Window",
        fontsize=9.5,
    )

    # Show W1, W3, ..., W19
    tick_positions = np.arange(0, 20, 2)

    ax.set_xticks(
        tick_positions + 0.5,
        [window_columns[i] for i in tick_positions],
    )

    ax.set_yticks(
        np.arange(20) + 0.5,
        sorted_labels,
    )

    ax.tick_params(
        axis="x",
        labelsize=7.5,
        length=2.5,
        pad=1.5,
    )

    ax.tick_params(
        axis="y",
        labelsize=7.75,
        length=2.5,
        pad=2.0,
    )

    # ---------------------------------------------------------
    # Colorbar
    # ---------------------------------------------------------
    cbar = fig.colorbar(
        image,
        ax=ax,
        fraction=0.035,
        pad=0.018,
        aspect=25,
    )

    cbar.set_label(
        "Relative routing contribution",
        fontsize=8.5,
    )

    cbar.ax.tick_params(
        labelsize=7.5,
    )

    cbar.outline.set_linewidth(0.6)

    return save_pair(
        fig,
        "fig4_routing_relative_weather_sorted",
        Path(figures_dir),
        tight=False,
    )


def plot_figure5(results_dir: Path = RESULTS_DIR, figures_dir: Path = FIGURES_DIR):
    journal_style()
    path = Path(results_dir) / "routing_rank_sensitivity_ecl_traffic_seed2025.csv"
    frame = read_result(path)
    required_datasets = ["ECL", "Traffic"]
    required_ranks = [1, 4, 8, 16, 32, 64, 128]
    required_columns = {
        "dataset",
        "rank",
        "effective_rank",
        "router_context_width",
        "test_MSE",
    }
    missing_columns = required_columns.difference(frame.columns)
    if missing_columns:
        raise ValueError(
            "Figure 5 is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )
    frame["rank"] = pd.to_numeric(frame["rank"], errors="raise").astype(int)
    frame["effective_rank"] = pd.to_numeric(
        frame["effective_rank"], errors="raise"
    ).astype(int)
    frame["test_MSE"] = pd.to_numeric(frame["test_MSE"], errors="raise")

    fig, ax = plt.subplots(figsize=(3.65, 2.72), constrained_layout=True)
    x = np.arange(len(required_ranks))
    styles = {
        "ECL": dict(color=BLUE, marker="o"),
        "Traffic": dict(color=ORANGE, marker="s"),
    }
    for dataset in required_datasets:
        subset = frame[frame["dataset"].astype(str).str.casefold() == dataset.casefold()]
        subset = subset.sort_values("rank")
        observed_ranks = subset["rank"].tolist()
        if observed_ranks != required_ranks:
            raise ValueError(
                f"Figure 5 requires {dataset} ranks {required_ranks}; "
                f"found {observed_ranks}."
            )
        if not np.array_equal(
            subset["rank"].to_numpy(), subset["effective_rank"].to_numpy()
        ):
            raise ValueError(
                f"At least one nominal {dataset} rank was capped by the router width."
            )
        ax.plot(
            x,
            subset["test_MSE"].to_numpy(),
            color=styles[dataset]["color"],
            marker=styles[dataset]["marker"],
            markersize=4.4,
            linewidth=1.55,
            label=dataset,
        )

    # Categorical spacing is conventional for a discrete sensitivity sweep and
    # keeps the powers-of-two rank labels legible at single-column print width.
    ax.set_xticks(x, [str(value) for value in required_ranks])
    ax.set_xlabel(r"Routing rank $r$")
    ax.set_ylabel("MSE")
    clean_axes(ax)
    ax.grid(axis="x", visible=False)
    ax.legend(
        frameon=False,
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        borderaxespad=0.15,
        columnspacing=1.4,
        handlelength=1.8,
    )
    return save_pair(
        fig,
        "fig5_routing_rank_sensitivity_ecl_traffic",
        Path(figures_dir),
    )

def plot_figure7(
    results_dir: Path = RESULTS_DIR,
    figures_dir: Path = FIGURES_DIR,
):
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from pathlib import Path

    # ============================================================
    # Load data
    # ============================================================
    csv_path = Path(results_dir) / "ecl_efficiency_seed2025.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing file: {csv_path}")

    df = pd.read_csv(csv_path)

    # Flexible column mapping
    col_model = "model"
    col_mse = "MSE" if "MSE" in df.columns else "mse"
    col_time = (
        "training_ms_per_iter"
        if "training_ms_per_iter" in df.columns
        else "latency"
    )
    col_mem = (
        "peak_memory_gb"
        if "peak_memory_gb" in df.columns
        else "memory"
    )

    needed = [col_model, col_mse, col_time, col_mem]
    for c in needed:
        if c not in df.columns:
            raise ValueError(f"Column '{c}' not found in {csv_path}")

    df = df[[col_model, col_mse, col_time, col_mem]].copy()
    df = df.dropna()
    df = df.sort_values(by=col_time).reset_index(drop=True)

    # Only keep models that were actually plotted in your current Figure 7
    keep_order = [
        "DLinear",
        "ExoPath",
        "XLinear",
        "CrossLinear",
        "TimeXer",
        "iTransformer",
        "PatchTST",
        "TimeMixer",
        "TiDE",
    ]
    df = df[df[col_model].isin(keep_order)].copy()
    df["__order"] = df[col_model].map({m: i for i, m in enumerate(keep_order)})
    df = df.sort_values(by="__order").reset_index(drop=True)

    # ============================================================
    # Style
    # ============================================================
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "mathtext.fontset": "stix",
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 12,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=300)

    # ============================================================
    # Colors
    # ============================================================
    colors = {
        "ExoPath": "#3B6FB6",
        "XLinear": "#E86AAE",
        "CrossLinear": "#E2C318",
        "TimeXer": "#F26C5B",
        "TimeMixer": "#6BD25F",
        "iTransformer": "#78C4E3",
        "PatchTST": "#F0B8B8",
        "TiDE": "#F1AF43",
        "DLinear": "#8A63D2",
    }

    # ============================================================
    # Bubble size
    # Matplotlib ``s`` is marker area (pt^2), so map it directly and
    # linearly to peak allocated GPU memory.  Do not add a minimum-area
    # offset: that would visually compress the differences between the
    # low-memory models and contradict the figure caption.
    # ============================================================
    mem = df[col_mem].astype(float).to_numpy()
    mem_max = mem.max()
    if not np.all(np.isfinite(mem)) or np.any(mem <= 0.0):
        raise ValueError("Figure 7 requires finite, positive memory values")

    max_bubble_area = 2200.0
    bubble_area_per_gb = max_bubble_area / mem_max
    sizes = bubble_area_per_gb * mem

    # ============================================================
    # Scatter bubbles
    # ============================================================
    for i, row in df.iterrows():
        name = row[col_model]
        x = float(row[col_time])
        y = float(row[col_mse])

        ax.scatter(
            x,
            y,
            s=float(sizes[i]),
            color=colors.get(name, "#808080"),
            alpha=0.82,
            edgecolors="white",
            linewidths=1.2,
            zorder=3,
        )

        # Highlight ExoPath using an outline without changing its encoded area.
        if name == "ExoPath":
            ax.scatter(
                x,
                y,
                s=float(sizes[i]),
                facecolors="none",
                edgecolors="#1F3F73",
                linewidths=1.1,
                zorder=4,
            )

    # ============================================================
    # Manual text positions in DATA coordinates
    # 避免文字压到气泡/坐标轴/Memory Footprint框
    # ============================================================
    label_pos = {
        "DLinear": (1.65, 0.404),
        "ExoPath": (4.80, 0.200),
        "XLinear": (2.45, 0.230),
        "CrossLinear": (5.50, 0.273),
        "TimeXer": (12.05, 0.273),
        "iTransformer": (14.0, 0.309),
        "PatchTST": (57.0, 0.328),
        "TimeMixer": (71.0, 0.245),
        "TiDE": (192.0, 0.404),
    }

    text_align = {
        "DLinear": ("left", "center"),
        "ExoPath": ("left", "center"),
        "XLinear": ("left", "center"),
        "CrossLinear": ("center", "bottom"),
        "TimeXer": ("center", "bottom"),
        "iTransformer": ("center", "bottom"),
        "PatchTST": ("left", "bottom"),
        "TimeMixer": ("left", "center"),
        "TiDE": ("right", "center"),
    }

    for _, row in df.iterrows():
        name = row[col_model]
        x = float(row[col_time])
        y = float(row[col_mse])

        if name not in label_pos:
            continue

        tx, ty = label_pos[name]
        ha, va = text_align.get(name, ("center", "center"))

        label_text = f"{name}\n{row[col_mem]:.2f}GB, {row[col_time]:.2f}ms"

        ax.annotate(
            label_text,
            xy=(x, y),
            xytext=(tx, ty),
            textcoords="data",
            ha=ha,
            va=va,
            fontsize=8.7,
            fontweight="bold",
            color=colors.get(name, "black"),
            arrowprops=dict(
                arrowstyle="-",
                lw=0.65,
                color="0.35",
                alpha=0.25,
                shrinkA=4,
                shrinkB=4,
            ),
            zorder=5,
        )

    # ============================================================
    # Memory footprint inset
    # 位置：左上偏中
    # 风格：你现在想保留的虚线框
    # ============================================================
    box_x, box_y = 0.28, 0.73
    box_w, box_h = 0.32, 0.20

    rect = Rectangle(
        (box_x, box_y),
        box_w,
        box_h,
        transform=ax.transAxes,
        fill=False,
        linewidth=0.9,
        linestyle=(0, (3, 2)),
        edgecolor="0.55",
        zorder=1,
    )
    ax.add_patch(rect)

    legend_mems = np.array([0.1, 1.0, 3.0], dtype=float)
    # Use exactly the same memory-to-area mapping as the main scatter.
    legend_sizes = bubble_area_per_gb * legend_mems
    legend_xs = [box_x + 0.075, box_x + 0.155, box_x + 0.255]
    legend_y = box_y + 0.105

    for xv, ms, s in zip(legend_xs, legend_mems, legend_sizes):
        ax.scatter(
            xv,
            legend_y,
            s=s,
            transform=ax.transAxes,
            color="#BFBFBF",
            alpha=0.55,
            edgecolors="none",
            zorder=2,
        )
        ax.text(
            xv,
            legend_y,
            f"{ms:.1f}GB",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=8,
            color="0.35",
            zorder=3,
        )

    ax.text(
        box_x + box_w / 2,
        box_y + 0.035,
        "Memory Footprint",
        transform=ax.transAxes,
        ha="right",
        va="center",
        fontsize=9,
        color="0.45",
        zorder=3,
    )

    # ============================================================
    # Axes
    # ============================================================
    ax.set_xscale("log")
    ax.set_xlabel("Training Time (ms/iter)")
    ax.set_ylabel("MSE")
    ax.set_title("Model Efficiency on ECL", pad=8)

    # 根据实际数据自适应，但留一些边界避免文字出界
    x_min = df[col_time].min()
    x_max = df[col_time].max()
    y_min = df[col_mse].min()
    y_max = df[col_mse].max()

    ax.set_xlim(max(1.5, x_min * 0.8), x_max * 1.65)
    ax.set_ylim(y_min - 0.035, y_max + 0.04)

    ax.grid(
        True,
        which="major",
        axis="both",
        linestyle="--",
        linewidth=0.5,
        alpha=0.25,
    )
    ax.set_axisbelow(True)

    for spine in ax.spines.values():
        spine.set_linewidth(0.9)
        spine.set_color("0.35")

    plt.tight_layout()

    # ============================================================
    # Save
    # ============================================================
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    pdf_path = figures_dir / "fig7_efficiency_ecl.pdf"
    png_path = figures_dir / "fig7_efficiency_ecl.png"

    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=600, bbox_inches="tight")
    plt.close(fig)

    return [pdf_path, png_path]

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--figures_dir", type=Path, default=FIGURES_DIR)
    parser.add_argument("--allow_missing", action="store_true")
    args = parser.parse_args()
    jobs = [plot_figure3, plot_figure4, plot_figure5, plot_figure7]
    generated: List[Path] = []
    missing: List[str] = []
    for job in jobs:
        try:
            generated.extend(job(args.results_dir, args.figures_dir))
        except (FileNotFoundError, ValueError) as exc:
            if not args.allow_missing:
                raise
            missing.append(f"{job.__name__}: {exc}")
    for path in generated:
        print(path)
    if missing:
        print("Skipped figures:")
        for message in missing:
            print(f"- {message}")


if __name__ == "__main__":
    main()
