"""Augment the existing Fig. 3 EC-EMA samples with final-forecast errors.

This is a read-only extraction utility for Reviewer 1, Comment 12.  It does
not retrain the model and does not regenerate the original descriptor or RER
values.  It reads ``response/r1-12/results/ec_ema_de_samples_seed2025.csv``
and uses the already-preserved Fig. 3 checkpoint only to append per-window
MSE/MAE from the final combined forecast.  Thus the original Fig. 3 evidence
remains auditable while the new Q1--Q5 prediction-error evidence is added.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch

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
    build_experiment,
    cropped_prediction,
    dataset_args,
    get_data,
    load_checkpoint,
    prepare_batch,
)


R1_12_RESULTS_DIR = REPO_ROOT / "response" / "r1-12" / "results"
DEFAULT_SAMPLES = R1_12_RESULTS_DIR / "ec_ema_de_samples_seed2025.csv"
DEFAULT_CHECKPOINT = (
    RESULTS_DIR / "checkpoints" /
    "long_term_forecast_DE_MS_168_24_sl168_pl24_0_model_analysis_ec_ema_seed2025" /
    "checkpoint.pth"
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", default=str(DEFAULT_SAMPLES))
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output_dir", default=str(R1_12_RESULTS_DIR))
    parser.add_argument(
        "--max_batches", type=int, default=None,
        help="Optional smoke-test limit; omit for the complete test set.",
    )
    parser.add_argument(
        "--parameters_only", action="store_true",
        help="Extract a and gamma without running test-set inference.",
    )
    args = parser.parse_args()

    samples_path = Path(args.samples).expanduser().resolve()
    checkpoint = Path(args.checkpoint).expanduser().resolve()
    if not samples_path.is_file():
        raise SystemExit(f"Missing existing Fig. 3 samples: {samples_path}")
    if not checkpoint.is_file():
        raise SystemExit(f"Missing Fig. 3 checkpoint: {checkpoint}")

    samples = pd.read_csv(samples_path)
    required = {"sample_index", "quantile", "nu", "alpha", "residual_energy_ratio"}
    missing = required.difference(samples.columns)
    if missing:
        raise SystemExit(f"Existing samples are missing columns: {sorted(missing)}")

    cfg = dataset_args("DE", model="ExoPath")
    use_cuda = args.device.startswith("cuda") and torch.cuda.is_available()
    cfg.use_gpu = int(use_cuda)
    cfg.device = torch.device(args.device if use_cuda else "cpu")
    cfg.num_workers = 0
    exp = build_experiment(cfg)
    load_checkpoint(exp.model, checkpoint, exp.device)
    exp.model.eval()

    core = exp.model.module if hasattr(exp.model, "module") else exp.model
    if not hasattr(core, "decomp"):
        raise RuntimeError("The loaded checkpoint has no decomposition module")
    if not hasattr(core.decomp, "base_alpha_logits"):
        raise RuntimeError("The checkpoint has no base_alpha_logits parameter")

    parameter_row = {
        "dataset": "DE", "features": "MS", "seed": 2025,
        "a_values": ";".join(
            str(float(x)) for x in core.decomp.base_alpha_logits.detach().cpu().reshape(-1)
        ),
        "a_mean": float(core.decomp.base_alpha_logits.detach().mean().cpu()),
        "gamma": (
            float(core.decomp.vol_sensitivity.detach().reshape(-1)[0].cpu())
            if hasattr(core.decomp, "vol_sensitivity")
            else float("nan")
        ),
        "checkpoint": str(checkpoint),
        "source_samples": str(samples_path),
        "interpretation": (
            "alpha monotonicity is formula-implied; forecast errors provide "
            "data-dependent evidence"
        ),
    }
    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    parameter_path = output_dir / "ec_ema_de_parameters_seed2025.csv"
    pd.DataFrame([parameter_row]).to_csv(
        parameter_path, index=False, encoding="utf-8-sig"
    )
    if args.parameters_only:
        print(pd.DataFrame([parameter_row]).to_string(index=False))
        print(f"[OK] {parameter_path}")
        return

    errors = []
    _, loader = get_data(exp, "test")
    offset = 0
    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            if args.max_batches is not None and batch_index >= args.max_batches:
                break
            pred, true = cropped_prediction(
                exp.model, prepare_batch(batch, cfg, exp.device), cfg
            )
            mse = (pred - true).square().mean(dim=(1, 2)).cpu().tolist()
            mae = (pred - true).abs().mean(dim=(1, 2)).cpu().tolist()
            for local, (mse_value, mae_value) in enumerate(zip(mse, mae)):
                errors.append({
                    "sample_index": offset + local,
                    "forecast_MSE": float(mse_value),
                    "forecast_MAE": float(mae_value),
                })
            offset += len(mse)

    error_frame = pd.DataFrame(errors)
    samples_for_merge = samples
    if args.max_batches is not None:
        # A smoke test intentionally covers only a prefix of the test loader.
        # Keep the partial output explicit rather than treating missing rows as
        # a successful complete extraction.
        samples_for_merge = samples[samples["sample_index"].isin(error_frame["sample_index"])]
    merged = samples_for_merge.merge(
        error_frame, on="sample_index", how="left", validate="one_to_one"
    )
    if merged["forecast_MSE"].isna().any():
        raise RuntimeError("Not all existing Fig. 3 windows were matched to test predictions")
    # The historical Fig. 3 CSV was produced in an earlier checkout and may
    # contain a stale embedded checkpoint path.  Keep it for provenance but
    # record the checkpoint and scale used for these newly computed errors.
    merged["forecast_checkpoint_path"] = str(checkpoint)
    merged["window_alignment"] = (
        "sample_index order/count matched the current chronological test loader; "
        "labels for errors came from the current test loader"
    )
    merged["error_scale"] = "original scale after model RevIN denormalization"

    quantiles = (
        merged.groupby("quantile", sort=False)
        .agg(
            sample_count=("sample_index", "size"),
            nu_mean=("nu", "mean"), nu_std=("nu", "std"),
            alpha_mean=("alpha", "mean"), alpha_std=("alpha", "std"),
            residual_energy_ratio_mean=("residual_energy_ratio", "mean"),
            residual_energy_ratio_std=("residual_energy_ratio", "std"),
            forecast_MSE_mean=("forecast_MSE", "mean"),
            forecast_MSE_std=("forecast_MSE", "std"),
            forecast_MAE_mean=("forecast_MAE", "mean"),
            forecast_MAE_std=("forecast_MAE", "std"),
        )
        .reset_index()
    )
    params = pd.DataFrame([parameter_row])
    merged_path = output_dir / "ec_ema_de_samples_with_forecast_error_seed2025.csv"
    quantile_path = output_dir / "ec_ema_de_quantiles_with_forecast_error_seed2025.csv"
    parameter_path = output_dir / "ec_ema_de_parameters_seed2025.csv"
    alignment_path = output_dir / "ec_ema_de_alignment_seed2025.csv"
    pd.DataFrame([{
        "dataset": "DE", "features": "MS", "seq_len": 168, "pred_len": 24,
        "seed": 2025, "test_window_count": len(error_frame),
        "existing_fig3_window_count": len(samples),
        "counts_match": len(error_frame) == len(samples),
        "forecast_checkpoint_path": str(checkpoint),
        "source_samples_path": str(samples_path),
        "split_protocol": "chronological EPF test split from current data provider",
        "alignment": "sample_index order/count matched; current test labels used",
        "error_scale": "original scale after model RevIN denormalization",
    }]).to_csv(alignment_path, index=False, encoding="utf-8-sig")
    merged.to_csv(merged_path, index=False, encoding="utf-8-sig")
    quantiles.to_csv(quantile_path, index=False, encoding="utf-8-sig")
    params.to_csv(parameter_path, index=False, encoding="utf-8-sig")
    print(quantiles.to_string(index=False))
    print(f"[OK] {merged_path}")
    print(f"[OK] {quantile_path}")
    print(f"[OK] {parameter_path}")
    print(f"[OK] {alignment_path}")


if __name__ == "__main__":
    main()
