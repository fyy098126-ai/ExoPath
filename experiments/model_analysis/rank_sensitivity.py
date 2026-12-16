"""Figure 5: routing-rank sensitivity on ECL and Traffic.

The same rank grid is evaluated on two high-dimensional MS forecasting tasks.
Both validation and test metrics are retained for audit, while the paper figure
uses test MSE as a conventional sensitivity-analysis summary. The experiment
does not perform hyperparameter selection from the test curve.
"""

from __future__ import annotations

import argparse
import contextlib
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

from common import (
    CHECKPOINTS_DIR,
    RESULTS_DIR,
    SEED,
    build_experiment,
    checkpoint_for_setting,
    count_parameters,
    dataset_args,
    ensure_dirs,
    evaluate_loader,
    find_checkpoint,
    get_data,
    load_checkpoint,
    make_setting,
    require_seed,
    seed_everything,
    unwrap_model,
)


DATASETS = ["ECL", "Traffic"]
RANKS = [1, 4, 8, 16, 32, 64, 128]
PAPER_RANKS = {"ECL": 32, "Traffic": 16}
OUTPUT_NAME = "routing_rank_sensitivity_ecl_traffic_seed2025.csv"


class TrackingEarlyStopping:
    """Runtime-only wrapper installed around the existing EarlyStopping class."""

    last_instance = None

    def __init__(self, original_class, *args, **kwargs):
        self._inner = original_class(*args, **kwargs)
        self.epoch_calls = 0
        self.best_epoch = 0
        TrackingEarlyStopping.last_instance = self

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def __call__(self, val_loss, model, path):
        self.epoch_calls += 1
        val_loss = float(val_loss)
        if not np.isfinite(val_loss):
            # The original EarlyStopping treats comparisons with NaN as
            # false, enters its "improvement" branch, and overwrites the last
            # valid checkpoint with non-finite weights.  Analysis sweeps must
            # instead retain the best finite checkpoint.  This wrapper affects
            # only experiment bookkeeping; model forward logic is unchanged.
            if self._inner.best_score is None:
                raise FloatingPointError(
                    "Non-finite validation loss occurred before any valid "
                    "checkpoint was produced."
                )
            print(
                "Non-finite validation loss detected; stopping and retaining "
                "the best finite checkpoint."
            )
            self._inner.early_stop = True
            return
        score = -val_loss
        will_save = self._inner.best_score is None or (
            score >= self._inner.best_score + self._inner.delta
        )
        self._inner(val_loss, model, path)
        if will_save:
            self.best_epoch = self.epoch_calls


@contextlib.contextmanager
def track_best_epoch():
    import exp.exp_long_term_forecasting as exp_module

    original_class = exp_module.EarlyStopping

    def factory(*args, **kwargs):
        return TrackingEarlyStopping(original_class, *args, **kwargs)

    exp_module.EarlyStopping = factory
    TrackingEarlyStopping.last_instance = None
    try:
        yield
    finally:
        exp_module.EarlyStopping = original_class


def train_rank(args, setting: str, allow_cpu_training: bool):
    if not torch.cuda.is_available() and not allow_cpu_training:
        raise RuntimeError(
            "Formal routing-rank training requires CUDA. "
            "Use --allow_cpu_training only for debugging."
        )
    exp = build_experiment(args)
    if exp.device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(exp.device)
    with track_best_epoch():
        start = time.perf_counter()
        exp.train(setting)
        elapsed = time.perf_counter() - start
    tracker = TrackingEarlyStopping.last_instance
    peak_gb = (
        torch.cuda.max_memory_allocated(exp.device) / (1024**3)
        if exp.device.type == "cuda"
        else float("nan")
    )
    total_iters = int(getattr(exp, "total_train_iters", 0))
    return exp, {
        "total_training_seconds": elapsed,
        "training_time_per_iter_ms": (elapsed / total_iters * 1000.0) if total_iters else float("nan"),
        "training_time_definition": "trainer wall clock / (completed epochs * train steps); includes epoch-end validation",
        "peak_memory_gb": peak_gb,
        "best_epoch": int(tracker.best_epoch if tracker is not None else 0),
        "training_epochs_completed": int(getattr(exp, "actual_train_epochs", 0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    parser.add_argument("--pred_len", type=int, default=96, choices=[96])
    parser.add_argument("--seed", type=int, default=SEED, choices=[SEED])
    parser.add_argument("--ranks", type=int, nargs="+", default=RANKS)
    parser.add_argument(
        "--checkpoint_pattern",
        default=None,
        help=(
            "Optional path with {dataset}, {dataset_lower}, and {rank} "
            "placeholders for pre-trained checkpoints."
        ),
    )
    parser.add_argument("--train_if_missing", action="store_true", default=True)
    parser.add_argument("--no_train_if_missing", action="store_false", dest="train_if_missing")
    parser.add_argument("--allow_cpu_training", action="store_true")
    cli = parser.parse_args()
    require_seed(cli.seed)
    if cli.datasets != DATASETS:
        raise ValueError(
            f"The paper protocol fixes datasets to {DATASETS}; received {cli.datasets}."
        )
    if cli.ranks != RANKS:
        raise ValueError(f"The paper protocol fixes ranks to {RANKS}; received {cli.ranks}.")
    seed_everything(cli.seed)
    ensure_dirs()

    output_path = RESULTS_DIR / OUTPUT_NAME
    history_frames: List[pd.DataFrame] = []
    if output_path.exists():
        history_frames.append(pd.read_csv(output_path))

    # Reuse completed formal ECL rows from the earlier ECL-only protocol. The
    # CPU pilot uses a different filename/namespace and is intentionally ignored.
    legacy_ecl_path = RESULTS_DIR / "ecl_rank_sensitivity_rank64_protocol_seed2025.csv"
    if legacy_ecl_path.exists():
        legacy_ecl = pd.read_csv(legacy_ecl_path)
        legacy_ecl["dataset"] = "ECL"
        history_frames.append(legacy_ecl)
    history = (
        pd.concat(history_frames, ignore_index=True, sort=False)
        if history_frames
        else pd.DataFrame()
    )
    rows: List[Dict] = []

    for dataset in DATASETS:
        for rank in RANKS:
            seed_everything(SEED)
            args = dataset_args(dataset, rank=rank)
            dataset_key = dataset.lower()
            if dataset == "ECL":
                checkpoint_namespace = "ecl_rank_sensitivity_rank64_protocol"
            else:
                checkpoint_namespace = f"{dataset_key}_rank_sensitivity_multidataset"
            args.checkpoints = str(CHECKPOINTS_DIR / checkpoint_namespace)
            base_model_id = args.model_id
            args.model_id = f"{base_model_id}_rank{rank}_seed2025"
            setting = make_setting(args)
            explicit = (
                cli.checkpoint_pattern.format(
                    dataset=dataset,
                    dataset_lower=dataset_key,
                    rank=rank,
                )
                if cli.checkpoint_pattern
                else None
            )
            checkpoint = find_checkpoint(explicit, args, setting)
            metadata: Dict = {}

            previous_rows = pd.DataFrame()
            if not history.empty and {"dataset", "rank"}.issubset(history.columns):
                previous_rows = history[
                    (history["dataset"].astype(str).str.casefold() == dataset.casefold())
                    & (pd.to_numeric(history["rank"], errors="coerce") == rank)
                ]
            checkpoint_is_complete = checkpoint is not None and (
                explicit is not None or not previous_rows.empty
            )

            if not checkpoint_is_complete:
                if not cli.train_if_missing:
                    raise FileNotFoundError(
                        f"Missing or incomplete {dataset} rank-{rank} checkpoint. "
                        "Supply --checkpoint_pattern or train it."
                    )
                exp, metadata = train_rank(args, setting, cli.allow_cpu_training)
                checkpoint = checkpoint_for_setting(args, setting)
            else:
                exp = build_experiment(args)
                load_checkpoint(exp.model, checkpoint, exp.device)
                previous = previous_rows.iloc[-1]
                for key in (
                    "training_time_per_iter_ms",
                    "training_time_definition",
                    "peak_memory_gb",
                    "best_epoch",
                    "training_epochs_completed",
                    "total_training_seconds",
                ):
                    if key in previous and pd.notna(previous[key]):
                        metadata[key] = previous[key]

            _, val_loader = get_data(exp, "val")
            _, test_loader = get_data(exp, "test")
            val_mse, val_mae = evaluate_loader(exp.model, val_loader, args, exp.device)
            test_mse, test_mae = evaluate_loader(exp.model, test_loader, args, exp.device)
            core = unwrap_model(exp.model)
            router_params = count_parameters(core.exo_router)
            full_router_params = 2 * int(core.c_in_router) ** 2
            rows.append(
                {
                    "seed": SEED,
                    "dataset": dataset,
                    "rank": rank,
                    "effective_rank": int(core.exo_router.rank),
                    "router_context_width": int(core.c_in_router),
                    "rank_ratio": float(core.exo_router.rank / core.c_in_router),
                    "paper_rank": PAPER_RANKS[dataset],
                    "is_paper_rank": rank == PAPER_RANKS[dataset],
                    "validation_MSE": val_mse,
                    "validation_MAE": val_mae,
                    "test_MSE": test_mse,
                    "test_MAE": test_mae,
                    "MSE": test_mse,
                    "MAE": test_mae,
                    "params": count_parameters(exp.model),
                    "router_params": router_params,
                    "router_parameter_fraction_of_full": (
                        router_params / full_router_params
                    ),
                    "training_time_per_iter_ms": metadata.get(
                        "training_time_per_iter_ms", float("nan")
                    ),
                    "training_time_per_iter": metadata.get(
                        "training_time_per_iter_ms", float("nan")
                    ),
                    "training_time_unit": "ms/iter",
                    "training_time_definition": metadata.get(
                        "training_time_definition",
                        "not available from supplied checkpoint",
                    ),
                    "peak_memory_gb": metadata.get("peak_memory_gb", float("nan")),
                    "best_epoch": metadata.get("best_epoch", float("nan")),
                    "training_epochs_completed": metadata.get(
                        "training_epochs_completed", float("nan")
                    ),
                    "total_training_seconds": metadata.get(
                        "total_training_seconds", float("nan")
                    ),
                    "checkpoint_path": str(Path(checkpoint).resolve()),
                }
            )
            # Persist each completed configuration so the Traffic sweep can be
            # resumed safely after interruption.
            pd.DataFrame(rows).sort_values(["dataset", "rank"]).to_csv(
                output_path, index=False, encoding="utf-8-sig"
            )

    result = pd.DataFrame(rows).sort_values(["dataset", "rank"])
    result.to_csv(output_path, index=False, encoding="utf-8-sig")

    from plot_all import plot_figure5

    figure_paths = plot_figure5(RESULTS_DIR)
    print(result.to_string(index=False))
    print(output_path)
    for path in figure_paths:
        print(path)


if __name__ == "__main__":
    main()
