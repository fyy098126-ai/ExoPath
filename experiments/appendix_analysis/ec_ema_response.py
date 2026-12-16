"""Figure 3: response of EC-EMA to exogenous variation on EPF-DE."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

_REPO_ROOT = next(
    parent for parent in Path(__file__).resolve().parents
    if (parent / "run.py").is_file() and (parent / "models").is_dir()
)
import sys
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from experiments.model_analysis.common import (
    REPO_ROOT,
    RESULTS_DIR,
    SEED,
    add_common_checkpoint_args,
    cropped_prediction,
    dataset_args,
    ensure_dirs,
    exact_equal_frequency_bins,
    get_data,
    make_setting,
    prepare_batch,
    require_or_train_checkpoint,
    require_seed,
    seed_everything,
    unwrap_model,
)

R1_12_RESULTS_DIR = REPO_ROOT / "response" / "r1-12" / "results"
R1_12_FIGURES_DIR = REPO_ROOT / "response" / "r1-12" / "figures"


@torch.no_grad()
def collect_samples(exp, args, checkpoint: Path) -> pd.DataFrame:
    _, test_loader = get_data(exp, "test")
    core = unwrap_model(exp.model)
    records: List[Dict] = []
    next_index = 0

    def decomposition_hook(module, inputs, output):
        nonlocal next_index
        normalized_input = inputs[0]
        trend_all, residual_all = output
        out_dim = int(module.out_dim)
        exo_dim = int(module.exo_dim)
        batch_size = normalized_input.shape[0]

        if exo_dim <= 0:
            raise RuntimeError("EC-EMA response requires the MS exogenous setting.")
        exogenous = normalized_input[:, :, :-out_dim]
        nu = torch.abs(exogenous[:, 1:, :] - exogenous[:, :-1, :]).mean(dim=(1, 2))
        # Exact analysis-side replay of the trained smoothing-rate formula.
        alpha = torch.sigmoid(
            module.base_alpha_logits.unsqueeze(0)
            - module.vol_sensitivity * nu.unsqueeze(1).detach()
        )

        endogenous_trend = trend_all[:, :, -out_dim:]
        endogenous_residual = residual_all[:, :, -out_dim:]
        trend_energy = endogenous_trend.square().sum(dim=(1, 2))
        residual_energy = endogenous_residual.square().sum(dim=(1, 2))
        ratio = residual_energy / (trend_energy + residual_energy + 1e-8)
        reconstruction_error = (
            normalized_input - (trend_all + residual_all)
        ).abs().flatten(1).max(dim=1).values

        for local in range(batch_size):
            records.append(
                {
                    "seed": SEED,
                    "sample_index": next_index + local,
                    "nu": float(nu[local].cpu()),
                    "alpha": float(alpha[local].mean().cpu()),
                    "residual_energy_ratio": float(ratio[local].cpu()),
                    "decomposition_reconstruction_max_abs_error": float(
                        reconstruction_error[local].cpu()
                    ),
                    "checkpoint_path": str(checkpoint),
                }
            )
        next_index += batch_size

    handle = core.decomp.register_forward_hook(decomposition_hook)
    try:
        exp.model.eval()
        for batch in test_loader:
            prepared = prepare_batch(batch, args, exp.device)
            # A complete real forward triggers the unchanged decomposition.
            cropped_prediction(exp.model, prepared, args)
    finally:
        handle.remove()

    if len(records) != len(test_loader.dataset):
        raise RuntimeError(
            f"Captured {len(records)} samples, expected {len(test_loader.dataset)}."
        )
    return pd.DataFrame(records)


def summarize_quantiles(samples: pd.DataFrame) -> pd.DataFrame:
    samples = samples.copy()
    samples["quantile_index"] = exact_equal_frequency_bins(samples["nu"].to_numpy(), 5)
    samples["quantile"] = samples["quantile_index"].map(lambda value: f"Q{value}")
    rho_alpha = float(spearmanr(samples["nu"], samples["alpha"]).statistic)
    rho_energy = float(
        spearmanr(samples["nu"], samples["residual_energy_ratio"]).statistic
    )
    rows = []
    for index in range(1, 6):
        group = samples[samples["quantile_index"] == index]
        rows.append(
            {
                "seed": SEED,
                "quantile": f"Q{index}",
                "sample_count": int(len(group)),
                "nu_mean": float(group["nu"].mean()),
                "nu_std": float(group["nu"].std(ddof=1)),
                "alpha_mean": float(group["alpha"].mean()),
                "alpha_std": float(group["alpha"].std(ddof=1)),
                "residual_energy_ratio_mean": float(group["residual_energy_ratio"].mean()),
                "residual_energy_ratio_std": float(group["residual_energy_ratio"].std(ddof=1)),
                "spearman_nu_alpha": rho_alpha,
                "spearman_nu_residual_energy_ratio": rho_energy,
            }
        )
    return samples, pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="DE", choices=["DE"])
    parser.add_argument("--pred_len", type=int, default=24, choices=[24])
    add_common_checkpoint_args(parser, train_default=True)
    cli = parser.parse_args()
    require_seed(cli.seed)
    seed_everything(cli.seed)
    ensure_dirs()

    args = dataset_args("DE")
    setting = make_setting(args, "model_analysis_ec_ema_seed2025")
    exp, checkpoint, _ = require_or_train_checkpoint(
        args,
        cli.checkpoint,
        setting,
        cli.train_if_missing,
        cli.allow_cpu_training,
    )
    samples = collect_samples(exp, args, checkpoint)
    samples, quantiles = summarize_quantiles(samples)

    sample_path = R1_12_RESULTS_DIR / "ec_ema_de_samples_seed2025.csv"
    quantile_path = R1_12_RESULTS_DIR / "ec_ema_de_quantiles_seed2025.csv"
    samples.to_csv(sample_path, index=False, encoding="utf-8-sig")
    quantiles.to_csv(quantile_path, index=False, encoding="utf-8-sig")

    from experiments.model_analysis.plot_all import plot_figure3

    figure_paths = plot_figure3(R1_12_RESULTS_DIR, R1_12_FIGURES_DIR)
    print(quantiles.to_string(index=False))
    print(sample_path)
    print(quantile_path)
    for path in figure_paths:
        print(path)


if __name__ == "__main__":
    main()

