"""Checkpoint-only EC-EMA mechanism diagnostics.

This script is intentionally separate from the 4.3 architecture-ablation
table.  It audits the learned EC-EMA response and the predictive evidence in
the five exogenous-variation quantiles.  It never trains, calls
``optimizer.step()``, or changes a checkpoint.

For every test window we replay the implementation in ``ExoGuidedEMA``:

    nu = mean(abs(x_exo[t] - x_exo[t-1]))
    alpha = sigmoid(a - gamma * stop_gradient(nu))

The reported quantile MSE/MAE is computed from the final combined forecast,
not from a branch or from DBLoss.  The ``a`` column is the learned
``base_alpha_logits`` value (one value per target channel in M mode and one
value in MS/EPF-MS), while ``gamma`` is ``vol_sensitivity``.
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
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
    exact_equal_frequency_bins,
    get_data,
    load_checkpoint,
    prepare_batch,
    unwrap_model,
)


R1_12_RESULTS_DIR = REPO_ROOT / "response" / "r1-12" / "results"
DATASETS = ("ECL", "ETTh1", "Traffic", "Weather", "BE", "DE", "FR", "NP", "PJM")
KNOWN_NON_EXOPATH = {
    "xlinear", "xlinearema", "xlinearecema", "crosslinear", "timexer",
}
KNOWN_ABLATION_DIRS = {
    "full", "learnable_ema", "learnable_exo_ema", "target_conditioned_ema",
    "wo_decomp", "wo_ebg", "wo_router", "trend_only_route",
    "symmetric_route", "learnable_branch_alloc", "wo_origin",
}


def _checkpoint_seed(path: Path) -> int | str:
    match = re.search(r"(?:^|[_/])seed(\d+)(?:[_/]|$)", str(path))
    return int(match.group(1)) if match else "unknown"


def _matches_path(path: Path, dataset: str, pred_len: int, features: str) -> bool:
    text = str(path).lower()
    ds = dataset.lower()
    return (
        (f"/{ds}/" in text or f"_{ds}_" in text or f"_{ds.lower()}_" in text)
        and (f"/h{pred_len}/" in text or f"_pl{pred_len}_" in text)
        and (f"/{features.lower()}/" in text)
    )


def discover_checkpoints(
    roots: Sequence[Path], dataset: str, pred_len: int, features: str,
    model: str,
) -> list[Path]:
    """Find plausible ExoPath checkpoints without treating other models as candidates."""
    found: list[Path] = []
    for root in roots:
        if root.is_file() and root.name == "checkpoint.pth":
            candidates = [root]
        elif root.exists():
            candidates = root.rglob("checkpoint.pth")
        else:
            continue
        for path in candidates:
            path = path.resolve()
            if not _matches_path(path, dataset, pred_len, features):
                continue
            lower_parts = {part.casefold() for part in path.parts}
            if lower_parts & KNOWN_NON_EXOPATH:
                continue
            # A path with an explicit ablation directory is accepted.  Legacy
            # ExoPath directories may have only ``MS``/``M`` in their path.
            if model == "ExoPathAblation" and not (
                lower_parts & KNOWN_ABLATION_DIRS
                or "reviewer1_comment1" in lower_parts
                or "reviewer2_comment" in "_".join(lower_parts)
            ):
                continue
            found.append(path)
    return sorted(set(found))


def _config(
    dataset: str, pred_len: int, model: str, ablation_mode: str,
    device_name: str, inference_batch_size: int,
) -> object:
    args = dataset_args(dataset, model=model)
    args.pred_len = int(pred_len)
    args.ablation_mode = ablation_mode
    args.num_workers = 0
    # This is an evaluation-only loader setting; it does not alter the
    # checkpoint or any training hyperparameter recorded in the experiment.
    args.batch_size = int(inference_batch_size)
    use_cuda = device_name.startswith("cuda") and torch.cuda.is_available()
    args.use_gpu = int(use_cuda)
    args.device = torch.device(device_name if use_cuda else "cpu")
    args.gpu = int(device_name.rsplit(":", 1)[-1]) if ":" in device_name else 0
    return args


def analyze_checkpoint(
    checkpoint: Path, dataset: str, pred_len: int, features: str,
    model_name: str, ablation_mode: str, device_name: str,
    max_batches: int | None, inference_batch_size: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    args = _config(
        dataset, pred_len, model_name, ablation_mode, device_name,
        inference_batch_size,
    )
    exp = build_experiment(args)
    load_checkpoint(exp.model, checkpoint, exp.device)
    exp.model.eval()
    core = unwrap_model(exp.model)
    decomp = core.decomp
    if not hasattr(decomp, "base_alpha_logits") or not hasattr(decomp, "vol_sensitivity"):
        raise RuntimeError("checkpoint/model has no EC-EMA parameters (a and gamma)")

    a_values = decomp.base_alpha_logits.detach().reshape(-1).float()
    gamma_value = float(decomp.vol_sensitivity.detach().reshape(-1)[0].cpu())
    out_dim = int(core.out_dim)
    seed = _checkpoint_seed(checkpoint)
    captured: dict[str, torch.Tensor] = {}

    def decomposition_hook(_module, inputs, output):
        x = inputs[0]
        exo_dim = int(core.exo_dim)
        if exo_dim <= 0:
            raise RuntimeError("EC-EMA mechanism diagnostics require features=MS")
        x_exo = x[:, :, :-out_dim]
        nu = torch.abs(x_exo[:, 1:, :] - x_exo[:, :-1, :]).mean(dim=(1, 2))
        alpha = torch.sigmoid(
            decomp.base_alpha_logits.unsqueeze(0)
            - decomp.vol_sensitivity * nu.unsqueeze(1).detach()
        )
        captured["nu"] = nu.detach()
        captured["alpha"] = alpha.detach()

    handle = decomp.register_forward_hook(decomposition_hook)
    rows: list[dict] = []
    try:
        _, loader = get_data(exp, "test")
        sample_index = 0
        with torch.inference_mode():
            for batch_index, batch in enumerate(loader):
                if max_batches is not None and batch_index >= max_batches:
                    break
                prepared = prepare_batch(batch, args, exp.device)
                captured.clear()
                pred, true = cropped_prediction(exp.model, prepared, args)
                if set(captured) != {"nu", "alpha"}:
                    raise RuntimeError("EC-EMA hook did not capture nu and alpha")
                batch_mse = (pred - true).square().mean(dim=(1, 2))
                batch_mae = (pred - true).abs().mean(dim=(1, 2))
                for local in range(pred.shape[0]):
                    rows.append({
                        "dataset": dataset,
                        "features": features,
                        "pred_len": int(pred_len),
                        "seed": seed,
                        "sample_index": sample_index + local,
                        "nu": float(captured["nu"][local].cpu()),
                        "alpha": float(captured["alpha"][local].mean().cpu()),
                        "mse": float(batch_mse[local].cpu()),
                        "mae": float(batch_mae[local].cpu()),
                        "a_mean": float(a_values.mean().cpu()),
                        "a_values": ";".join(f"{float(v):.10g}" for v in a_values.cpu()),
                        "gamma": gamma_value,
                        "checkpoint": str(checkpoint),
                        "split_protocol": "ETT: chronological 12/4/4 months; EPF/custom: chronological 70%/10%/20%",
                        "preprocessing": "train-fitted StandardScaler followed by model RevIN; no test fitting",
                    })
                sample_index += int(pred.shape[0])
    finally:
        handle.remove()
    if not rows:
        raise RuntimeError("test loader produced no windows")

    samples = pd.DataFrame(rows)
    samples["quantile_index"] = exact_equal_frequency_bins(samples["nu"].to_numpy(), 5)
    samples["quantile"] = samples["quantile_index"].map(lambda x: f"Q{x}")
    quantile_rows = []
    for index in range(1, 6):
        group = samples[samples["quantile_index"] == index]
        quantile_rows.append({
            "dataset": dataset, "features": features, "pred_len": int(pred_len),
            "seed": seed, "quantile": f"Q{index}", "sample_count": len(group),
            "nu_mean": group["nu"].mean(), "nu_std": group["nu"].std(ddof=1),
            "alpha_mean": group["alpha"].mean(), "alpha_std": group["alpha"].std(ddof=1),
            "mse_mean": group["mse"].mean(), "mse_std": group["mse"].std(ddof=1),
            "mae_mean": group["mae"].mean(), "mae_std": group["mae"].std(ddof=1),
            "a_mean": group["a_mean"].iloc[0], "gamma": group["gamma"].iloc[0],
            "checkpoint": str(checkpoint),
        })
    quantiles = pd.DataFrame(quantile_rows)
    parameters = pd.DataFrame([{
        "dataset": dataset, "features": features, "pred_len": int(pred_len),
        "seed": seed, "a_mean": float(a_values.mean().cpu()),
        "a_values": ";".join(f"{float(v):.10g}" for v in a_values.cpu()),
        "gamma": gamma_value, "out_dim": out_dim, "exo_dim": int(core.exo_dim),
        "checkpoint": str(checkpoint),
        "interpretation": "a and gamma are learned checkpoint parameters; Q1-Q5 alpha monotonicity is formula-implied when gamma>0",
    }])
    return samples, quantiles, parameters


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--pred_len", type=int, required=True)
    parser.add_argument("--features", default="MS", choices=["MS"])
    parser.add_argument("--model", default="ExoPathAblation", choices=["ExoPath", "ExoPathAblation"])
    parser.add_argument("--ablation_mode", default="full")
    parser.add_argument("--checkpoint", action="append", default=[])
    parser.add_argument("--checkpoint_root", action="append", default=[])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max_batches", type=int, default=None)
    parser.add_argument(
        "--inference_batch_size", type=int, default=256,
        help="Evaluation-only batch size; does not change model weights.",
    )
    parser.add_argument("--output_dir", default=str(R1_12_RESULTS_DIR))
    args = parser.parse_args()

    roots = [Path(path).expanduser() for path in args.checkpoint_root]
    checkpoints = [Path(path).expanduser().resolve() for path in args.checkpoint]
    if not checkpoints:
        if not roots:
            roots = [REPO_ROOT / "response", REPO_ROOT / "checkpoints"]
        checkpoints = discover_checkpoints(roots, args.dataset, args.pred_len, args.features, args.model)
    if not checkpoints:
        raise SystemExit("No matching checkpoint found; supply --checkpoint explicitly.")

    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    all_samples, all_quantiles, all_parameters = [], [], []
    for checkpoint in checkpoints:
        if not checkpoint.is_file():
            print(f"[SKIP] missing checkpoint: {checkpoint}")
            continue
        try:
            samples, quantiles, parameters = analyze_checkpoint(
                checkpoint, args.dataset, args.pred_len, args.features,
                args.model, args.ablation_mode, args.device, args.max_batches,
                args.inference_batch_size,
            )
        except Exception as exc:  # incompatible/partial checkpoints are not results
            print(f"[SKIP] {checkpoint}: {type(exc).__name__}: {exc}")
            continue
        stem = f"ec_ema_mechanism_{args.dataset}_{args.features}_h{args.pred_len}_seed{_checkpoint_seed(checkpoint)}"
        samples.to_csv(output_dir / f"{stem}_samples.csv", index=False, encoding="utf-8-sig")
        quantiles.to_csv(output_dir / f"{stem}_quantiles.csv", index=False, encoding="utf-8-sig")
        parameters.to_csv(output_dir / f"{stem}_parameters.csv", index=False, encoding="utf-8-sig")
        all_samples.append(samples)
        all_quantiles.append(quantiles)
        all_parameters.append(parameters)
        print(f"[OK] {checkpoint}")

    if not all_samples:
        raise SystemExit("No compatible EC-EMA checkpoint was successfully audited.")
    pd.concat(all_samples, ignore_index=True).to_csv(
        output_dir / f"ec_ema_mechanism_{args.dataset}_{args.features}_h{args.pred_len}_samples.csv",
        index=False, encoding="utf-8-sig",
    )
    pd.concat(all_quantiles, ignore_index=True).to_csv(
        output_dir / f"ec_ema_mechanism_{args.dataset}_{args.features}_h{args.pred_len}_quantiles.csv",
        index=False, encoding="utf-8-sig",
    )
    pd.concat(all_parameters, ignore_index=True).to_csv(
        output_dir / f"ec_ema_mechanism_{args.dataset}_{args.features}_h{args.pred_len}_parameters.csv",
        index=False, encoding="utf-8-sig",
    )


if __name__ == "__main__":
    main()
