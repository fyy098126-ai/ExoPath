"""R2-4 branch-alignment diagnostics.

This is a read-only analysis of existing Full ExoPath checkpoints.  It does
not train, call ``optimizer.step()``, or alter model parameters.  The script
uses the repository's normal checkpoint, dataset, RevIN, and model forward
path, then records the EC-EMA-aligned 2x2 branch cross-errors and matching
advantages:

* EC-EMA-aligned 2x2 branch cross-errors and matching advantages;

The reference trend starts at the actual last endogenous trend value produced
by the model's EC-EMA on the historical input.  For each window it uses the
actual target-side alpha used by EC-EMA and recursively consumes the future
target only after the model prediction has been produced.  Future targets are
therefore offline diagnostic references, never model inputs.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import torch

# The diagnostic entry point is stored in experiments/appendix_analysis, while
# its read-only numerical outputs remain under response/r2-4/results/.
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
    dataset_args,
    get_data,
    load_checkpoint,
    prepare_batch,
    unwrap_model,
)


SEED = 2025
OUT_DIM = 1
DATASETS = ("ECL", "Traffic", "Weather", "ETTh1", "DE")
R2_4_RESULTS_DIR = REPO_ROOT / "response" / "r2-4" / "results"


def _checkpoint_for(dataset: str) -> Path:
    if dataset == "DE":
        return RESULTS_DIR / "retained_checkpoints" / "DE" / "MS" / "L168_H24" / "full" / "seed2025" / "run_seed2025" / "checkpoint.pth"
    return RESULTS_DIR / "retained_checkpoints" / dataset / "MS" / "L96_H96" / "full" / "seed2025" / "run_seed2025" / "checkpoint.pth"


def _write_csv(path: Path, rows: list[Mapping[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _read_csv_rows(path: Path) -> list[dict[str, object]]:
    if not path.is_file():
        return []
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def _merge_rows(
    path: Path,
    new_rows: list[Mapping[str, object]],
    key_fields: tuple[str, ...],
) -> list[dict[str, object]]:
    """Merge a dataset subset without deleting rows from earlier runs."""
    merged: dict[tuple[str, ...], dict[str, object]] = {}
    for row in _read_csv_rows(path) + [dict(row) for row in new_rows]:
        key = tuple(str(row.get(field, "")) for field in key_fields)
        merged[key] = dict(row)
    return list(merged.values())


def _numeric(value: object) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, str) and value.strip():
        try:
            return float(value)
        except ValueError:
            return None
    return None


def _mean_std(values: Iterable[float]) -> tuple[float, float]:
    array = np.asarray(list(values), dtype=float)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return float("nan"), float("nan")
    return float(array.mean()), float(array.std(ddof=1 if array.size > 1 else 0))


def _group_summary(rows: list[Mapping[str, object]], group_key: str) -> list[dict[str, object]]:
    groups: dict[object, list[Mapping[str, object]]] = {}
    for row in rows:
        groups.setdefault(row[group_key], []).append(row)
    output: list[dict[str, object]] = []
    for group, group_rows in sorted(groups.items(), key=lambda item: str(item[0])):
        summary: dict[str, object] = {
            group_key: group,
            "n_windows": len(group_rows),
        }
        keys = set().union(*(row.keys() for row in group_rows))
        for key in sorted(keys):
            if key in {group_key, "window_id", "checkpoint"}:
                continue
            values: list[float] = []
            for row in group_rows:
                value = _numeric(row.get(key))
                if value is not None:
                    values.append(value)
            if values:
                mean, std = _mean_std(values)
                summary[f"{key}_mean"] = mean
                summary[f"{key}_std"] = std
        output.append(summary)
    return output


def _as_bh1(value: torch.Tensor, name: str, pred_len: int) -> torch.Tensor:
    """Normalize a hooked [B,1,H] head output to [B,H,1]."""
    if value.ndim != 3:
        raise RuntimeError(f"{name} hook returned {tuple(value.shape)}, expected 3-D output")
    if value.shape[1] == OUT_DIM and value.shape[2] == pred_len:
        value = value.transpose(1, 2)
    elif value.shape[1] == pred_len and value.shape[2] == OUT_DIM:
        value = value
    else:
        raise RuntimeError(
            f"{name} hook returned {tuple(value.shape)}; cannot map to [B,{pred_len},1]"
        )
    if value.shape[-1] != OUT_DIM or value.shape[1] != pred_len:
        raise RuntimeError(f"{name} is not [B,H,1] after normalization: {tuple(value.shape)}")
    return value


def _revin_normalize(raw: torch.Tensor, mean: torch.Tensor, stdev: torch.Tensor, core, out_dim: int) -> torch.Tensor:
    value = (raw - mean) / stdev
    if core.revin.affine:
        weight = core.revin.affine_weight[-out_dim:].reshape(1, 1, out_dim)
        bias = core.revin.affine_bias[-out_dim:].reshape(1, 1, out_dim)
        value = value * weight + bias
    return value


def _revin_inverse(normalized: torch.Tensor, mean: torch.Tensor, stdev: torch.Tensor, core, out_dim: int) -> torch.Tensor:
    value = normalized
    if core.revin.affine:
        weight = core.revin.affine_weight[-out_dim:].reshape(1, 1, out_dim)
        bias = core.revin.affine_bias[-out_dim:].reshape(1, 1, out_dim)
        value = (value - bias) / weight
    return value * stdev + mean


def _actual_alpha(core, normalized_input: torch.Tensor, out_dim: int) -> torch.Tensor:
    """Reproduce ExoGuidedEMA's target-side alpha for each window."""
    decomp = core.decomp
    if not hasattr(decomp, "base_alpha_logits"):
        raise RuntimeError("The loaded model does not expose EC-EMA base_alpha_logits")
    base = decomp.base_alpha_logits.reshape(1, out_dim)
    exo_dim = normalized_input.shape[-1] - out_dim
    if exo_dim > 0:
        if not hasattr(decomp, "vol_sensitivity"):
            raise RuntimeError("The loaded MS model does not expose EC-EMA vol_sensitivity")
        exo = normalized_input[:, :, :-out_dim]
        variation = (exo[:, 1:, :] - exo[:, :-1, :]).abs().mean(dim=(1, 2))
        logits = base - decomp.vol_sensitivity * variation.reshape(-1, 1)
    else:
        logits = base.expand(normalized_input.shape[0], -1)
    # ExoGuidedEMA casts the sigmoid result to float32 before recursing.
    return torch.sigmoid(logits).to(dtype=normalized_input.dtype)


def _reference_components(
    target_norm: torch.Tensor,
    trend_hist_last: torch.Tensor,
    alpha: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    state = trend_hist_last
    trend_values = []
    for index in range(target_norm.shape[1]):
        state = (1.0 - alpha) * state + alpha * target_norm[:, index, :]
        trend_values.append(state)
    trend_ref = torch.stack(trend_values, dim=1)
    residual_ref = target_norm - trend_ref
    reconstruction = float((trend_ref + residual_ref - target_norm).abs().max().cpu())
    return trend_ref, residual_ref, reconstruction


def _window_errors(pred: torch.Tensor, ref: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    delta = pred - ref
    return delta.square().mean(dim=(1, 2)), delta.abs().mean(dim=(1, 2))


def _run_dataset(cli, dataset: str) -> tuple[list[dict[str, object]], dict[str, object]]:
    checkpoint = _checkpoint_for(dataset)
    manifest: dict[str, object] = {
        "dataset": dataset,
        "features": "MS",
        "seq_len": 168 if dataset == "DE" else 96,
        "pred_len": 24 if dataset == "DE" else 96,
        "seed": SEED,
        "checkpoint_path": str(checkpoint.resolve()),
        "status": "pending",
    }
    if not checkpoint.is_file():
        manifest["status"] = "missing_checkpoint"
        manifest["error"] = "checkpoint.pth not found"
        return [], [], manifest

    args = dataset_args(dataset, model="ExoPath")
    args.seed = SEED
    args.ablation_mode = "full"
    if cli.inference_batch_size is not None:
        args.batch_size = cli.inference_batch_size
    requested_cuda = str(cli.device).startswith("cuda")
    args.use_gpu = int(requested_cuda and torch.cuda.is_available())
    args.device = torch.device(cli.device if args.use_gpu else "cpu")
    manifest.update(
        {
            "label_len": args.label_len,
            "d_model": args.d_model,
            "d_ff": args.d_ff,
            "num_groups": args.num_groups,
            "dropout": args.dropout,
            "dbloss_alpha": args.dbloss_alpha,
            "dbloss_beta": args.dbloss_beta,
        }
    )

    exp = build_experiment(args)
    load_checkpoint(exp.model, checkpoint.resolve(), exp.device)
    exp.model.eval()
    core = unwrap_model(exp.model)
    if args.features != "MS":
        raise RuntimeError(f"Expected MS analysis, got features={args.features}")

    captured: dict[str, torch.Tensor | tuple[torch.Tensor, torch.Tensor]] = {}

    def save_trend(_module, _inputs, output):
        captured["trend"] = output

    def save_residual(_module, _inputs, output):
        captured["residual"] = output

    def save_decomp(_module, _inputs, output):
        captured["decomp"] = output

    def save_revin(_module, inputs, output):
        if len(inputs) > 1 and inputs[1] == "denorm":
            captured["denorm"] = output

    handles = [
        core.trend_head.register_forward_hook(save_trend),
        core.seasonal_head.register_forward_hook(save_residual),
        core.decomp.register_forward_hook(save_decomp),
        core.revin.register_forward_hook(save_revin),
    ]
    cross_rows: list[dict[str, object]] = []
    window_offset = 0
    try:
        _, loader = get_data(exp, "test")
        with torch.inference_mode():
            for batch_index, batch in enumerate(loader):
                if cli.max_batches is not None and batch_index >= cli.max_batches:
                    break
                prepared = prepare_batch(batch, args, exp.device)
                batch_x, batch_y, batch_x_mark, batch_y_mark, dec_inp = prepared
                captured.clear()
                model_output = exp.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                if isinstance(model_output, tuple):
                    model_output = model_output[0]
                required = {"trend", "residual", "decomp", "denorm"}
                if not required.issubset(captured):
                    missing = sorted(required - set(captured))
                    raise RuntimeError(f"Missing diagnostic hooks: {missing}")

                trend_pred = _as_bh1(captured["trend"], "trend_head", args.pred_len)
                residual_pred = _as_bh1(captured["residual"], "seasonal_head", args.pred_len)
                denorm_hook = captured["denorm"]
                if not isinstance(denorm_hook, torch.Tensor):
                    raise RuntimeError("RevIN denorm hook did not return a tensor")
                denorm_model = denorm_hook[:, -args.pred_len:, -1:]
                model_output = model_output[:, -args.pred_len:, -1:]
                if trend_pred.shape != residual_pred.shape or trend_pred.shape[-1] != 1:
                    raise RuntimeError("Trend/residual hooks are not both [B,H,1]")

                mean = core.revin.mean[:, :, -1:]
                stdev = core.revin.stdev[:, :, -1:]
                target_raw = batch_y[:, -args.pred_len:, -1:]
                target_norm = _revin_normalize(target_raw, mean, stdev, core, OUT_DIM)
                normalized_input = _revin_normalize(batch_x, core.revin.mean, core.revin.stdev, core, batch_x.shape[-1])
                alpha = _actual_alpha(core, normalized_input, OUT_DIM)
                decomp_output = captured["decomp"]
                if not isinstance(decomp_output, tuple) or len(decomp_output) != 2:
                    raise RuntimeError("EC-EMA hook did not return (trend_all, residual_all)")
                trend_all, residual_all = decomp_output
                if trend_all.shape != residual_all.shape or trend_all.shape[-1] != batch_x.shape[-1]:
                    raise RuntimeError("EC-EMA trend/residual shapes are inconsistent")
                trend_hist_last = trend_all[:, -1, -1:]
                trend_ref, residual_ref, reference_reconstruction = _reference_components(
                    target_norm, trend_hist_last, alpha.reshape(-1, 1)
                )

                combined_norm = trend_pred + residual_pred
                combined_denorm = _revin_inverse(combined_norm, mean, stdev, core, OUT_DIM)
                branch_reconstruction = (combined_denorm - denorm_model).abs().amax(dim=(1, 2))
                model_output_reconstruction = (denorm_model - model_output).abs().amax(dim=(1, 2))
                if float(branch_reconstruction.max().cpu()) > 1e-4:
                    raise RuntimeError(
                        f"Branch sum does not reconstruct model forecast: {float(branch_reconstruction.max().cpu())}"
                    )

                tt_mse, tt_mae = _window_errors(trend_pred, trend_ref)
                rt_mse, rt_mae = _window_errors(residual_pred, trend_ref)
                tr_mse, tr_mae = _window_errors(trend_pred, residual_ref)
                rr_mse, rr_mae = _window_errors(residual_pred, residual_ref)
                trend_adv_mse = rt_mse - tt_mse
                trend_adv_mae = rt_mae - tt_mae
                residual_adv_mse = tr_mse - rr_mse
                residual_adv_mae = tr_mae - rr_mae

                for local_index in range(trend_pred.shape[0]):
                    global_index = window_offset + local_index
                    cross_rows.append(
                        {
                            "dataset": dataset,
                            "features": "MS",
                            "seq_len": args.seq_len,
                            "pred_len": args.pred_len,
                            "seed": SEED,
                            "window_id": global_index,
                            "batch_index": batch_index,
                            "alpha_i": float(alpha[local_index, 0].cpu()),
                            "trend_hist_last": float(trend_hist_last[local_index, 0].cpu()),
                            "trend_pred_to_trend_ref_MSE": float(tt_mse[local_index].cpu()),
                            "residual_pred_to_trend_ref_MSE": float(rt_mse[local_index].cpu()),
                            "trend_pred_to_residual_ref_MSE": float(tr_mse[local_index].cpu()),
                            "residual_pred_to_residual_ref_MSE": float(rr_mse[local_index].cpu()),
                            "trend_pred_to_trend_ref_MAE": float(tt_mae[local_index].cpu()),
                            "residual_pred_to_trend_ref_MAE": float(rt_mae[local_index].cpu()),
                            "trend_pred_to_residual_ref_MAE": float(tr_mae[local_index].cpu()),
                            "residual_pred_to_residual_ref_MAE": float(rr_mae[local_index].cpu()),
                            "trend_matching_advantage_MSE": float(trend_adv_mse[local_index].cpu()),
                            "trend_matching_advantage_MAE": float(trend_adv_mae[local_index].cpu()),
                            "residual_matching_advantage_MSE": float(residual_adv_mse[local_index].cpu()),
                            "residual_matching_advantage_MAE": float(residual_adv_mae[local_index].cpu()),
                            "branch_sum_reconstruction_max_abs": float(branch_reconstruction[local_index].cpu()),
                            "model_output_hook_reconstruction_max_abs": float(model_output_reconstruction[local_index].cpu()),
                            "reference_sum_reconstruction_max_abs": reference_reconstruction,
                            "checkpoint_path": str(checkpoint.resolve()),
                        }
                    )
                window_offset += int(trend_pred.shape[0])
        manifest["status"] = "ok"
        manifest["window_count"] = len(cross_rows)
        manifest["branch_reconstruction_max_abs"] = max(
            row["branch_sum_reconstruction_max_abs"] for row in cross_rows
        ) if cross_rows else float("nan")
        manifest["reference_reconstruction_max_abs"] = max(
            row["reference_sum_reconstruction_max_abs"] for row in cross_rows
        ) if cross_rows else float("nan")
    except Exception as exc:  # keep other datasets running
        manifest["status"] = "error"
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        cross_rows = []
    finally:
        for handle in handles:
            handle.remove()
    return cross_rows, manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--max_batches", type=int, default=None)
    parser.add_argument("--inference_batch_size", type=int, default=None)
    parser.add_argument("--output_dir", default=str(R2_4_RESULTS_DIR))
    parser.add_argument("--tag", default="seed2025")
    cli = parser.parse_args()
    if cli.max_batches is not None and cli.max_batches <= 0:
        parser.error("--max_batches must be positive")
    if cli.inference_batch_size is not None and cli.inference_batch_size <= 0:
        parser.error("--inference_batch_size must be positive")

    output_dir = Path(cli.output_dir).resolve()
    all_cross: list[dict[str, object]] = []
    manifests: list[dict[str, object]] = []
    for dataset in cli.datasets:
        print(f"[START] {dataset} checkpoint={_checkpoint_for(dataset)}")
        cross, manifest = _run_dataset(cli, dataset)
        all_cross.extend(cross)
        manifests.append(manifest)
        print(
            f"[{'OK' if manifest['status'] == 'ok' else 'SKIP'}] {dataset} "
            f"status={manifest['status']} windows={manifest.get('window_count', 0)} "
            f"reason={manifest.get('error', '')}"
        )

    cross_path = output_dir / f"r2_4_ec_ema_cross_errors_{cli.tag}.csv"
    manifest_path = output_dir / f"r2_4_checkpoint_manifest_{cli.tag}.csv"
    all_cross = _merge_rows(cross_path, all_cross, ("dataset", "seed", "window_id"))
    manifests = _merge_rows(manifest_path, manifests, ("dataset", "seed"))
    _write_csv(cross_path, all_cross)
    _write_csv(manifest_path, manifests)
    if all_cross:
        _write_csv(cross_path.with_name(cross_path.stem + "_summary.csv"), _group_summary(all_cross, "dataset"))
    print(f"[OK] cross-error rows: {len(all_cross)} -> {cross_path}")
    print(f"[OK] checkpoint manifest -> {manifest_path}")
    return 0 if all_cross else 1


if __name__ == "__main__":
    raise SystemExit(main())
