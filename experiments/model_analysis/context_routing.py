"""Figure 4: exogenous-to-target routing contribution on Weather.

For each latent feature, LVR applies the locally linear pre-sigmoid operator

    a_j = W_up D_j W_down m_j,

where D_j is induced by the observed ReLU activation pattern (dropout is the
identity in evaluation mode).  Because the router is bias-free, the target-row
logit can be decomposed exactly into source-specific terms.  This script plots
only the historical exogenous-source terms; the target-query source is retained
when checking exact reconstruction but is not displayed as exogenous context.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from common import (
    RESULTS_DIR,
    SEED,
    add_common_checkpoint_args,
    cropped_prediction,
    dataset_args,
    ensure_dirs,
    get_data,
    make_setting,
    prepare_batch,
    read_variable_names,
    require_or_train_checkpoint,
    require_seed,
    seed_everything,
    unwrap_model,
)


# The source-wise einsum and the two Linear layers evaluate mathematically
# equivalent sums in different orders. CUDA float32 accumulation can therefore
# differ by a few ulps even when the decomposition is correct.
RECONSTRUCTION_RTOL = 2e-5
RECONSTRUCTION_ATOL = 2e-5
RELATIVE_EPSILON = 1e-12


def variable_display_name(original_name: str) -> str:
    """Remove only a trailing unit from a dataset-provided Weather name."""
    return re.sub(r"\s*\([^()]*\)\s*$", "", str(original_name)).strip()


@torch.no_grad()
def collect_source_contributions(exp, args):
    """Decompose the actual target-side LVR logit by context source."""
    _, loader = get_data(exp, "test")
    core = unwrap_model(exp.model)
    contribution_batches: List[torch.Tensor] = []
    replay_errors: List[float] = []
    reconstruction_errors: List[float] = []

    if core.features != "MS" or core.out_dim != 1 or core.exo_dim <= 0:
        raise RuntimeError("Figure 4 requires MS forecasting with one endogenous target.")

    def router_hook(module, inputs, output):
        if module.training:
            raise RuntimeError("Routing contributions must be measured in eval mode.")

        # joint_context_t: [B, d, C_router]
        joint_context_t = inputs[0]
        h_down = module.down(joint_context_t)  # [B, d, r]
        h = module.dropout(F.relu(h_down))
        logits = module.up(h)  # [B, d, C_router]
        replay = torch.sigmoid(logits)
        replay_error = torch.max(torch.abs(replay - output)).item()
        replay_errors.append(replay_error)
        if not torch.allclose(replay, output, rtol=1e-6, atol=1e-7):
            raise RuntimeError(
                f"LVR replay disagrees with the real output (max error={replay_error})."
            )

        # In eval mode Dropout is the identity. D is therefore the diagonal
        # operator induced by the observed ReLU activation pattern.
        active = (h_down > 0).to(dtype=joint_context_t.dtype)  # [B, d, r]
        down_weight = module.down.weight  # [r, C_router]
        target_up = module.up.weight[-1, :]  # [r]

        # Effective source-to-target path coefficient for every sample,
        # latent feature, and context source: [B, d, C_router].
        source_path = torch.einsum(
            "r,bdr,rc->bdc", target_up, active, down_weight
        )
        signed_contribution = source_path * joint_context_t

        # Exactness check: summing all source contributions must reconstruct
        # the actual target-row pre-sigmoid routing logit.
        reconstructed_target_logit = signed_contribution.sum(dim=-1)
        actual_target_logit = logits[:, :, -1]
        reconstruction_error = torch.max(
            torch.abs(reconstructed_target_logit - actual_target_logit)
        ).item()
        reconstruction_errors.append(reconstruction_error)
        if not torch.allclose(
            reconstructed_target_logit,
            actual_target_logit,
            rtol=RECONSTRUCTION_RTOL,
            atol=RECONSTRUCTION_ATOL,
        ):
            raise RuntimeError(
                "Source contributions do not reconstruct the target routing logit "
                f"(max error={reconstruction_error})."
            )

        # The final source is the conditioned endogenous query. Figure 4 shows
        # only the exogenous-to-target contribution, averaged over features.
        exogenous_contribution = signed_contribution[:, :, : core.exo_dim]
        contribution_batches.append(
            exogenous_contribution.abs().mean(dim=1).detach().cpu()
        )  # [B, N_exo]

    handle = core.exo_router.register_forward_hook(router_hook)
    squared_error = 0.0
    absolute_error = 0.0
    count = 0
    try:
        exp.model.eval()
        for batch in loader:
            pred, true = cropped_prediction(
                exp.model, prepare_batch(batch, args, exp.device), args
            )
            squared_error += torch.sum((pred - true) ** 2).item()
            absolute_error += torch.sum(torch.abs(pred - true)).item()
            count += true.numel()
    finally:
        handle.remove()

    contributions = torch.cat(contribution_batches, dim=0).numpy()
    if contributions.shape != (len(loader.dataset), core.exo_dim):
        raise RuntimeError(
            f"Contribution capture has shape {contributions.shape}; expected "
            f"({len(loader.dataset)}, {core.exo_dim})."
        )
    return (
        contributions,
        squared_error / count,
        absolute_error / count,
        max(replay_errors),
        max(reconstruction_errors),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="Weather", choices=["Weather"])
    parser.add_argument("--pred_len", type=int, default=96, choices=[96])
    parser.add_argument("--num_windows", type=int, default=20)
    add_common_checkpoint_args(parser, train_default=True)
    cli = parser.parse_args()
    require_seed(cli.seed)
    if cli.num_windows != 20:
        raise ValueError("The paper protocol fixes Figure 4 to 20 windows.")
    seed_everything(cli.seed)
    ensure_dirs()

    args = dataset_args("Weather")
    setting = make_setting(args, "model_analysis_routing_contribution_seed2025")
    exp, checkpoint, _ = require_or_train_checkpoint(
        args,
        cli.checkpoint,
        setting,
        cli.train_if_missing,
        cli.allow_cpu_training,
    )
    core = unwrap_model(exp.model)
    variable_names, target_name = read_variable_names(args)
    if len(variable_names) != core.exo_dim:
        raise RuntimeError(
            f"Weather header has {len(variable_names)} exogenous variables, "
            f"model expects {core.exo_dim}."
        )

    (
        all_contributions,
        baseline_mse,
        baseline_mae,
        replay_error,
        reconstruction_error,
    ) = collect_source_contributions(exp, args)

    n_samples = all_contributions.shape[0]
    selected_indices = np.linspace(0, n_samples - 1, cli.num_windows, dtype=int)
    if len(np.unique(selected_indices)) != cli.num_windows:
        raise RuntimeError("Unable to select 20 distinct uniformly spaced test windows.")

    # Estimate the display order from the complete test set so it is not
    # determined by the 20 windows selected for visualization.
    all_routing_raw = all_contributions.T
    all_column_sums = all_routing_raw.sum(axis=0, keepdims=True)
    if not np.isfinite(all_routing_raw).all() or np.min(all_routing_raw) < 0.0:
        raise RuntimeError("Full-test routing contributions must be finite and non-negative.")
    if np.any(all_column_sums <= 0.0):
        raise RuntimeError("At least one test window has zero total routing contribution.")
    all_routing_relative = all_routing_raw / (
        all_column_sums + RELATIVE_EPSILON
    )
    mean_relative = all_routing_relative.mean(axis=1)
    variable_order = np.argsort(-mean_relative, kind="stable")
    sorted_positions = np.empty(core.exo_dim, dtype=int)
    sorted_positions[variable_order] = np.arange(1, core.exo_dim + 1)

    # Stored as [exogenous variable, uniformly selected forecast window].
    routing_raw = all_contributions[selected_indices].T
    column_sums = routing_raw.sum(axis=0, keepdims=True)
    if not np.isfinite(routing_raw).all() or np.min(routing_raw) < 0.0:
        raise RuntimeError("Raw routing contributions must be finite and non-negative.")
    if np.any(column_sums <= 0.0):
        raise RuntimeError("At least one selected window has zero total routing contribution.")
    routing_relative = routing_raw / (column_sums + RELATIVE_EPSILON)
    if not np.allclose(
        routing_relative.sum(axis=0),
        np.ones(cli.num_windows),
        rtol=1e-6,
        atol=1e-7,
    ):
        raise RuntimeError("Column-wise relative routing contributions do not sum to one.")
    display_names = [variable_display_name(name) for name in variable_names]
    if len(set(display_names)) != len(display_names):
        raise RuntimeError(
            "Removing unit suffixes produced duplicate Weather display names; "
            "retain fuller dataset names before plotting."
        )

    selected_rows: List[Dict] = []
    for window_order, sample_index in enumerate(selected_indices):
        selected_rows.append(
            {
                "seed": SEED,
                "window_label": f"W{window_order + 1}",
                "selection_order": window_order + 1,
                "test_sample_index": int(sample_index),
                "selection_rule": "np.linspace(0, len(test_set)-1, 20, dtype=int)",
            }
        )

    window_columns = [f"W{i}" for i in range(1, cli.num_windows + 1)]

    def matrix_frame(matrix: np.ndarray, quantity: str) -> pd.DataFrame:
        rows: List[Dict] = []
        for variable_index, (original_name, display_name) in enumerate(
            zip(variable_names, display_names)
        ):
            row = {
                "seed": SEED,
                "original_index": variable_index + 1,
                "original_name": original_name,
                "display_name": display_name,
                "target_name": target_name,
                "analysis_quantity": quantity,
            }
            row.update(
                {
                    column: float(value)
                    for column, value in zip(window_columns, matrix[variable_index])
                }
            )
            rows.append(row)
        return pd.DataFrame(rows)

    order_rows = [
        {
            "seed": SEED,
            "original_index": variable_index + 1,
            "original_name": variable_names[variable_index],
            "display_name": display_names[variable_index],
            "mean_relative_contribution": float(mean_relative[variable_index]),
            "sorted_position": int(sorted_positions[variable_index]),
            "ordering_rule": (
                "descending mean relative contribution over complete test set; "
                "stable ties"
            ),
        }
        for variable_index in range(core.exo_dim)
    ]
    audit_row = {
        "seed": SEED,
        "dataset": "Weather",
        "target_name": target_name,
        "number_of_exogenous_variables": core.exo_dim,
        "number_of_selected_windows": cli.num_windows,
        "relative_normalization_epsilon": RELATIVE_EPSILON,
        "baseline_test_MSE": baseline_mse,
        "baseline_test_MAE": baseline_mae,
        "lvr_replay_max_abs_error": replay_error,
        "target_logit_reconstruction_max_abs_error": reconstruction_error,
        "checkpoint_path": str(Path(checkpoint).resolve()),
    }

    raw_npy = RESULTS_DIR / "fig4_routing_raw.npy"
    raw_csv = RESULTS_DIR / "fig4_routing_raw.csv"
    relative_npy = RESULTS_DIR / "fig4_routing_relative.npy"
    relative_csv = RESULTS_DIR / "fig4_routing_relative.csv"
    selected_path = RESULTS_DIR / "fig4_selected_windows.csv"
    order_path = RESULTS_DIR / "fig4_variable_order.csv"
    audit_path = RESULTS_DIR / "fig4_routing_audit.csv"
    pd.DataFrame(selected_rows).to_csv(selected_path, index=False, encoding="utf-8-sig")
    np.save(raw_npy, routing_raw)
    matrix_frame(
        routing_raw,
        "mean absolute exogenous-to-target pre-sigmoid logit contribution",
    ).to_csv(raw_csv, index=False, encoding="utf-8-sig")
    np.save(relative_npy, routing_relative)
    matrix_frame(
        routing_relative,
        "column-normalized relative routing contribution",
    ).to_csv(relative_csv, index=False, encoding="utf-8-sig")
    pd.DataFrame(order_rows).to_csv(order_path, index=False, encoding="utf-8-sig")
    pd.DataFrame([audit_row]).to_csv(audit_path, index=False, encoding="utf-8-sig")

    from plot_all import plot_figure4

    figure_paths = plot_figure4(RESULTS_DIR)
    print(f"baseline_MSE={baseline_mse:.10f}; baseline_MAE={baseline_mae:.10f}")
    print(f"LVR replay max error={replay_error:.3e}")
    print(f"Target-logit contribution reconstruction max error={reconstruction_error:.3e}")
    for path in (
        raw_npy,
        raw_csv,
        relative_npy,
        relative_csv,
        selected_path,
        order_path,
        audit_path,
        *figure_paths,
    ):
        print(path)


if __name__ == "__main__":
    main()
