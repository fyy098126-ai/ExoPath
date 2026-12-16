"""Shared, non-model utilities for the appendix sensitivity experiments.

The helpers in this file only configure experiments, evaluate checkpoints,
merge audit rows, and format figures.  They never modify model forward logic.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import matplotlib as mpl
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
    build_experiment,
    checkpoint_for_setting,
    count_parameters,
    evaluate_loader,
    find_checkpoint,
    get_data,
    load_checkpoint,
)
from rank_sensitivity import TrackingEarlyStopping, track_best_epoch  # noqa: E402


RESULTS_DIR = REPO_ROOT / "results" / "appendix_analysis"
FIGURES_DIR = REPO_ROOT / "figures" / "appendix_analysis"
APPENDIX_CHECKPOINTS = RESULTS_DIR / "checkpoints"


def checkpoint_record_path(checkpoint: Path | str) -> str:
    """Store a repository-relative checkpoint path for portable audit CSVs."""
    resolved = Path(checkpoint).resolve()
    try:
        return resolved.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return str(resolved)


def train_or_load(
    args,
    setting: str,
    *,
    train_missing: bool,
    allow_cpu_training: bool,
):
    """Restore one checkpoint or train it with validation-based selection.

    Every appendix sensitivity study follows the same checkpoint and audit
    protocol through this single implementation.
    """
    checkpoint = find_checkpoint(None, args, setting)
    best_epoch = float("nan")
    training_seconds = float("nan")
    exp = build_experiment(args)

    if checkpoint is None:
        expected = checkpoint_for_setting(args, setting)
        if not train_missing:
            raise FileNotFoundError(
                f"Missing checkpoint: {expected}. Re-run with --train_missing."
            )
        if not torch.cuda.is_available() and not allow_cpu_training:
            raise RuntimeError(
                "Formal appendix sensitivity training requires CUDA. "
                "Use --allow_cpu_training only for an intentional CPU run."
            )
        with track_best_epoch():
            started = time.perf_counter()
            exp.train(setting)
            training_seconds = time.perf_counter() - started
        tracker = TrackingEarlyStopping.last_instance
        best_epoch = int(tracker.best_epoch if tracker else 0)
        checkpoint = checkpoint_for_setting(args, setting)
        if not checkpoint.is_file():
            raise FileNotFoundError(
                f"Trainer finished without creating checkpoint: {checkpoint}"
            )
    else:
        load_checkpoint(exp.model, checkpoint, exp.device)

    return (
        exp,
        Path(checkpoint).resolve(),
        best_epoch,
        training_seconds,
    )


def configure_publication_style() -> None:
    """Use a compact Times-like style suitable for an SCI paper."""
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 8.2,
            "axes.labelsize": 9.2,
            "axes.titlesize": 9.0,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 7.8,
            "axes.linewidth": 0.8,
            "axes.edgecolor": "#20252A",
            "axes.axisbelow": True,
            "lines.linewidth": 1.5,
            "lines.markersize": 4.4,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.width": 0.75,
            "ytick.major.width": 0.75,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.transparent": False,
        }
    )


def train_and_evaluate(
    args,
    setting: str,
    train_missing: bool,
    allow_cpu_training: bool,
) -> Dict:
    """Train/load one configuration and return finite validation/test metrics."""
    exp, checkpoint, best_epoch, training_seconds = train_or_load(
        args,
        setting,
        train_missing=train_missing,
        allow_cpu_training=allow_cpu_training,
    )
    _, validation_loader = get_data(exp, "val")
    _, test_loader = get_data(exp, "test")
    validation_mse, validation_mae = evaluate_loader(
        exp.model, validation_loader, args, exp.device
    )
    test_mse, test_mae = evaluate_loader(exp.model, test_loader, args, exp.device)
    values = np.asarray(
        [validation_mse, validation_mae, test_mse, test_mae], dtype=float
    )
    if not np.isfinite(values).all():
        raise FloatingPointError(
            "A configuration produced NaN/Inf metrics; its checkpoint must not "
            f"enter a paper figure: {checkpoint}"
        )
    return {
        "validation_MSE": float(validation_mse),
        "validation_MAE": float(validation_mae),
        "test_MSE": float(test_mse),
        "test_MAE": float(test_mae),
        "params": int(count_parameters(exp.model)),
        "best_epoch": best_epoch,
        "training_seconds": training_seconds,
        "checkpoint_path": checkpoint_record_path(checkpoint),
    }


def merge_audit_rows(
    path: Path,
    new_rows: Iterable[Dict],
    key_columns: Sequence[str],
    sort_columns: Sequence[str],
) -> pd.DataFrame:
    """Upsert rows so a long server sweep can be resumed safely."""
    new_frame = pd.DataFrame(list(new_rows))
    if path.is_file():
        old_frame = pd.read_csv(path)
        combined = pd.concat([old_frame, new_frame], ignore_index=True, sort=False)
        # ``groupby.last`` selects the newest non-null value column by column.
        # Thus resuming from an existing checkpoint refreshes its metrics but
        # does not erase the original training time with the NaN returned by a
        # checkpoint-only run.
        combined = combined.groupby(
            list(key_columns), as_index=False, sort=False, dropna=False
        ).last()
    else:
        combined = new_frame.drop_duplicates(list(key_columns), keep="last")
    combined = combined.sort_values(list(sort_columns)).reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(path, index=False, encoding="utf-8-sig")
    return combined


def require_complete_grid(
    frame: pd.DataFrame,
    key_columns: Sequence[str],
    expected_keys: Iterable[Sequence],
) -> None:
    observed = {
        tuple(row)
        for row in frame.loc[:, list(key_columns)].itertuples(index=False, name=None)
    }
    expected = {tuple(row) for row in expected_keys}
    missing = sorted(expected - observed, key=lambda row: tuple(map(str, row)))
    if missing:
        preview = ", ".join(map(str, missing[:8]))
        remainder = "" if len(missing) <= 8 else f" ... (+{len(missing) - 8})"
        raise ValueError(f"Incomplete result grid; missing {preview}{remainder}")


def set_data_dependent_ylim(ax: plt.Axes, values: Sequence[float]) -> None:
    values = np.asarray(values, dtype=float)
    low, high = float(values.min()), float(values.max())
    span = max(high - low, max(abs(low), abs(high), 1e-6) * 0.025)
    padding = max(0.002, 0.14 * span)
    # All callers plot non-negative error metrics.  Clamp the lower boundary
    # at zero so tight ranges never create meaningless negative MSE ticks.
    ax.set_ylim(max(0.0, low - padding), high + padding)


def finish_axes(ax: plt.Axes) -> None:
    ax.grid(axis="y", color="#D8DEE5", linestyle="--", linewidth=0.55, alpha=0.65)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", direction="out", width=0.75, length=3.0)
    ax.set_axisbelow(True)


def save_vector_and_png(fig: plt.Figure, stem: str) -> List[Path]:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    paths: List[Path] = []
    for suffix, kwargs in (("pdf", {}), ("png", {"dpi": 600})):
        path = FIGURES_DIR / f"{stem}.{suffix}"
        fig.savefig(
            path,
            facecolor="white",
            transparent=False,
            bbox_inches="tight",
            pad_inches=0.02,
            **kwargs,
        )
        paths.append(path)
    return paths
