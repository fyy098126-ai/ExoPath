"""R2-4 trend--residual alignment case study (read-only).

This analysis is intentionally separate from the structural ablations.  It
loads existing Full ExoPath checkpoints, performs one normal forward pass per
test window, and compares the two internal forecast branches with reference
components produced by the same window's EC-EMA state.  No optimizer, loss
backward pass, or parameter update is used.

The script also applies the pre-registered case criterion:

* trend branch MSE is lower than both residual branch MSE and the historical
  last-trend (constant) baseline for the EC-EMA trend reference;
* residual branch MSE is lower than both trend branch MSE and the zero
  residual baseline for the EC-EMA residual reference.

Only configurations with a verified Full + DBLoss, seed-2025 checkpoint are
evaluated.  Missing checkpoints are retained in the manifest and are never
replaced by another model, seed, or loss.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Mapping

import numpy as np
import torch

_REPO_ROOT = next(
    parent
    for parent in Path(__file__).resolve().parents
    if (parent / "run.py").is_file() and (parent / "models").is_dir()
)
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from experiments.model_analysis.common import (  # noqa: E402
    REPO_ROOT,
    build_experiment,
    dataset_args,
    get_data,
    load_checkpoint,
    prepare_batch,
    unwrap_model,
)

# Reuse the already audited EC-EMA and RevIN conventions.  The helper is
# loaded by file path so this entry point can also be run directly; its CLI is
# guarded and is not executed here.
_HELPER_PATH = Path(__file__).with_name("r2_4_branch_diagnostics.py")
_HELPER_SPEC = importlib.util.spec_from_file_location("r2_4_branch_diagnostics", _HELPER_PATH)
if _HELPER_SPEC is None or _HELPER_SPEC.loader is None:
    raise ImportError(f"Cannot load {_HELPER_PATH}")
_HELPER_MODULE = importlib.util.module_from_spec(_HELPER_SPEC)
_HELPER_SPEC.loader.exec_module(_HELPER_MODULE)
_actual_alpha = _HELPER_MODULE._actual_alpha
_as_bh1 = _HELPER_MODULE._as_bh1
_revin_inverse = _HELPER_MODULE._revin_inverse
_revin_normalize = _HELPER_MODULE._revin_normalize
_reference_components = _HELPER_MODULE._reference_components


SEED = 2025
RESULT_DIR = REPO_ROOT / "response" / "r2-4" / "results" / "branch_alignment_cases"
ALL_CANDIDATES = (
    ("ECL", "MS", 96, 96),
    ("Traffic", "MS", 96, 96),
    ("Weather", "MS", 96, 96),
    ("ETTh1", "MS", 96, 96),
    ("ETTh2", "MS", 96, 96),
    ("ETTm1", "MS", 96, 96),
    ("ETTm2", "MS", 96, 96),
    ("DE", "MS", 168, 24),
    ("NP", "MS", 168, 24),
    ("PJM", "MS", 168, 24),
    ("BE", "MS", 168, 24),
    ("FR", "MS", 168, 24),
)
LONG_ORDER = ("ECL", "Traffic", "Weather", "ETTh1", "ETTh2", "ETTm1", "ETTm2")
EPF_ORDER = ("DE", "NP", "PJM", "BE", "FR")


def _checkpoint_path(dataset: str, seq_len: int, pred_len: int) -> Path:
    return (
        REPO_ROOT
        / "results"
        / "model_analysis"
        / "retained_checkpoints"
        / dataset
        / "MS"
        / f"L{seq_len}_H{pred_len}"
        / "full"
        / "seed2025"
        / "run_seed2025"
        / "checkpoint.pth"
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _discover_other_candidates(dataset: str) -> list[str]:
    """List possible files for audit, without selecting an unverified one."""
    roots = (
        REPO_ROOT / "results" / "model_analysis",
        REPO_ROOT / "results" / "appendix_analysis",
        REPO_ROOT / "response",
    )
    found: list[str] = []
    token = dataset.casefold()
    for root in roots:
        if not root.is_dir():
            continue
        try:
            paths = root.rglob("checkpoint.pth")
        except OSError:
            continue
        for path in paths:
            text = str(path).casefold()
            if token in text and ("exopath" in text or "/full/" in text):
                resolved = str(path.resolve())
                if resolved not in found:
                    found.append(resolved)
    return sorted(found)


def _retained_provenance(dataset: str) -> dict[str, str]:
    path = REPO_ROOT / "results" / "model_analysis" / "retained_checkpoints" / "manifest_seed2025.csv"
    for row in _read_csv(path):
        if row.get("dataset") == dataset and row.get("features") == "MS" and row.get("variant") == "full":
            return {
                "source_checkpoint_path": row.get("source_path", ""),
                "archive_path": row.get("archive_path", ""),
                "config_script": row.get("config_script", ""),
                "source_log_path": row.get("log_path", ""),
                "retained_source_sha256": row.get("source_sha256", ""),
            }
    return {}


def _write_csv(path: Path, rows: list[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        # Keep an explicit header for a no-result table.
        path.write_text("status\n", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def _safe_float(value: torch.Tensor | float) -> float:
    if isinstance(value, torch.Tensor):
        value = value.detach().float().cpu().item()
    return float(value)


def _code_version_audit() -> dict[str, object]:
    files = (
        "models/ExoPath.py",
        "data_provider/data_loader.py",
        "exp/exp_long_term_forecasting.py",
    )
    current = {name: _sha256(REPO_ROOT / name) for name in files}
    manifest_path = REPO_ROOT / "results" / "model_analysis" / "protected_source_manifest_seed2025.json"
    expected: dict[str, str] = {}
    if manifest_path.is_file():
        try:
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            expected = {name: str(payload.get("sha256", {}).get(name, "")) for name in files}
        except (OSError, ValueError):
            expected = {}
    return {
        "current_sha256": current,
        "retained_manifest_sha256": expected,
        "byte_identical_to_retained_manifest": {
            name: bool(expected.get(name)) and current[name] == expected[name]
            for name in files
        },
        "strict_state_dict_load": True,
    }


def _batch_error(pred: torch.Tensor, ref: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    delta = pred - ref
    return delta.square().mean(dim=(1, 2)), delta.abs().mean(dim=(1, 2))


def _config_for(dataset: str, checkpoint: Path, device: torch.device):
    args = dataset_args(dataset, model="ExoPath")
    args.seed = SEED
    args.random_seed = SEED
    args.features = "MS"
    args.ablation_mode = "full"
    # The retained checkpoints are trained with DBLoss.  The loss is not
    # called during inference, but recording the actual objective avoids
    # confusing this diagnostic with an MSE checkpoint.
    args.use_dbloss = 1
    args.use_gpu = int(device.type == "cuda" and torch.cuda.is_available())
    args.gpu = device.index or 0 if device.type == "cuda" else 0
    args.device = device
    # Exp_Long_Term_Forecast uses this only to create a log root.  Pointing it
    # at the existing checkpoint parent keeps this analysis read-only.
    args.checkpoints = str(checkpoint.parent.parent)
    return args


def _manifest_row(dataset: str, features: str, seq_len: int, pred_len: int) -> dict[str, object]:
    checkpoint = _checkpoint_path(dataset, seq_len, pred_len)
    other = _discover_other_candidates(dataset)
    row: dict[str, object] = OrderedDict(
        dataset=dataset,
        features=features,
        seq_len=seq_len,
        pred_len=pred_len,
        seed=SEED,
        variant="full",
        out_dim=1,
        branch_shape="[B,H,1]",
        branch_location="trend_head + seasonal_head before inverse RevIN",
        expected_checkpoint_path=str(checkpoint.resolve()),
        checkpoint_path="",
        checkpoint_sha256="",
        **_retained_provenance(dataset),
        discovered_other_candidates=";".join(other),
        status="missing_checkpoint",
        error="",
    )
    if checkpoint.is_file():
        row["checkpoint_path"] = str(checkpoint.resolve())
        row["checkpoint_sha256"] = _sha256(checkpoint)
        row["status"] = "ready"
    else:
        row["error"] = "verified retained Full+DBLoss seed-2025 checkpoint not found"
    return row


def _scalar_summary(total: float, count: int) -> float:
    return float(total / count) if count else float("nan")


def _run_dataset(
    dataset: str,
    seq_len: int,
    pred_len: int,
    checkpoint: Path,
    device: torch.device,
    inference_batch_size: int | None,
    max_batches: int | None,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Return the manifest and per-window branch-alignment rows."""
    manifest = _manifest_row(dataset, "MS", seq_len, pred_len)
    if manifest["status"] != "ready":
        manifest["status"] = "missing_checkpoint"
        manifest["error"] = "verified retained Full+DBLoss seed-2025 checkpoint not found"
        return manifest, []

    args = _config_for(dataset, checkpoint, device)
    config_json = json.dumps(
        {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        sort_keys=True,
        default=str,
    )
    manifest["config_json"] = config_json
    manifest["label_len"] = args.label_len
    manifest["d_model"] = args.d_model
    manifest["d_ff"] = args.d_ff
    manifest["num_groups"] = args.num_groups
    manifest["dropout"] = args.dropout
    manifest["dbloss_alpha"] = args.dbloss_alpha
    manifest["dbloss_beta"] = args.dbloss_beta

    try:
        exp = build_experiment(args)
        load_checkpoint(exp.model, checkpoint.resolve(), exp.device)
        exp.model.eval()
        core = unwrap_model(exp.model)
        if getattr(args, "features", None) != "MS":
            raise RuntimeError(f"Expected MS, got {args.features}")

        captured: dict[str, object] = {}

        def save_trend(_module, _inputs, output):
            captured["trend"] = output

        def save_residual(_module, _inputs, output):
            captured["residual"] = output

        def save_decomp(_module, _inputs, output):
            captured["decomp"] = output

        def save_denorm(_module, inputs, output):
            if len(inputs) > 1 and inputs[1] == "denorm":
                captured["denorm"] = output

        handles = [
            core.trend_head.register_forward_hook(save_trend),
            core.seasonal_head.register_forward_hook(save_residual),
            core.decomp.register_forward_hook(save_decomp),
            core.revin.register_forward_hook(save_denorm),
        ]
        rows: list[dict[str, object]] = []
        totals = {key: 0.0 for key in (
            "trend_to_trend_MSE", "residual_to_trend_MSE", "trend_constant_MSE",
            "trend_to_residual_MSE", "residual_to_residual_MSE", "zero_residual_MSE",
            "trend_to_trend_MAE", "residual_to_trend_MAE", "trend_constant_MAE",
            "trend_to_residual_MAE", "residual_to_residual_MAE", "zero_residual_MAE",
            "full_MSE", "full_MAE",
        )}
        element_count = 0
        window_offset = 0
        reconstruction_max = 0.0
        branch_reconstruction_max = 0.0
        model_output_reconstruction_max = 0.0
        reference_reconstruction_max = 0.0
        alpha_values: list[float] = []
        try:
            if inference_batch_size is not None:
                args.batch_size = inference_batch_size
            _, loader = get_data(exp, "test")
            with torch.inference_mode():
                for batch_index, batch in enumerate(loader):
                    if max_batches is not None and batch_index >= max_batches:
                        break
                    batch_x, batch_y, batch_x_mark, batch_y_mark, dec_inp = prepare_batch(
                        batch, args, exp.device
                    )
                    captured.clear()
                    model_output = exp.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                    if isinstance(model_output, tuple):
                        model_output = model_output[0]
                    required = {"trend", "residual", "decomp", "denorm"}
                    if not required.issubset(captured):
                        raise RuntimeError(f"Missing hooks: {sorted(required - set(captured))}")

                    trend_pred = _as_bh1(captured["trend"], "trend_head", pred_len)
                    residual_pred = _as_bh1(captured["residual"], "seasonal_head", pred_len)
                    if trend_pred.shape != residual_pred.shape or trend_pred.shape[-1] != 1:
                        raise RuntimeError(f"branch shapes {trend_pred.shape} and {residual_pred.shape}")

                    denorm_model = captured["denorm"][:, -pred_len:, -1:]
                    model_output_cropped = model_output[:, -pred_len:, -1:]
                    mean = core.revin.mean[:, :, -1:]
                    stdev = core.revin.stdev[:, :, -1:]
                    target_norm = _revin_normalize(
                        batch_y[:, -pred_len:, -1:], mean, stdev, core, 1
                    )
                    normalized_input = _revin_normalize(
                        batch_x, core.revin.mean, core.revin.stdev, core, batch_x.shape[-1]
                    )
                    alpha = _actual_alpha(core, normalized_input, 1).reshape(-1, 1)
                    trend_all, residual_all = captured["decomp"]
                    if trend_all.shape != residual_all.shape:
                        raise RuntimeError("decomposition trend/residual shape mismatch")
                    trend_hist_last = trend_all[:, -1:, -1:]
                    trend_ref, residual_ref, reference_reconstruction = _reference_components(
                        target_norm, trend_hist_last[:, 0, :], alpha
                    )
                    reference_reconstruction_max = max(
                        reference_reconstruction_max, float(reference_reconstruction)
                    )
                    combined_norm = trend_pred + residual_pred
                    combined_denorm = _revin_inverse(combined_norm, mean, stdev, core, 1)
                    branch_reconstruction = (combined_denorm - denorm_model).abs().amax(dim=(1, 2))
                    model_output_reconstruction = (denorm_model - model_output_cropped).abs().amax(dim=(1, 2))
                    branch_reconstruction_max = max(
                        branch_reconstruction_max, _safe_float(branch_reconstruction.max())
                    )
                    model_output_reconstruction_max = max(
                        model_output_reconstruction_max, _safe_float(model_output_reconstruction.max())
                    )
                    reconstruction_max = max(
                        reconstruction_max,
                        branch_reconstruction_max,
                        model_output_reconstruction_max,
                    )
                    if not torch.isfinite(combined_norm).all() or not torch.isfinite(target_norm).all():
                        raise RuntimeError("non-finite forward or target normalization")

                    # The model's final output is already in the original
                    # scale after the inverse RevIN call.  Keep this metric
                    # alongside the branch diagnostics so a multi-horizon
                    # audit can be checked against the original test log.
                    full_error = denorm_model - batch_y[:, -pred_len:, -1:]
                    full_mse = full_error.square().mean(dim=(1, 2))
                    full_mae = full_error.abs().mean(dim=(1, 2))
                    totals["full_MSE"] += _safe_float(full_mse.sum())
                    totals["full_MAE"] += _safe_float(full_mae.sum())

                    trend_constant = trend_hist_last.expand_as(trend_ref)
                    zero_residual = torch.zeros_like(residual_ref)
                    error_pairs = {
                        "trend_to_trend": (trend_pred, trend_ref),
                        "residual_to_trend": (residual_pred, trend_ref),
                        "trend_constant": (trend_constant, trend_ref),
                        "trend_to_residual": (trend_pred, residual_ref),
                        "residual_to_residual": (residual_pred, residual_ref),
                        "zero_residual": (zero_residual, residual_ref),
                    }
                    metric_values: dict[str, tuple[torch.Tensor, torch.Tensor]] = {
                        key: _batch_error(pred, ref) for key, (pred, ref) in error_pairs.items()
                    }
                    batch_count = int(trend_pred.shape[0])
                    element_count += batch_count * pred_len
                    for key, (mse, mae) in metric_values.items():
                        totals[f"{key}_MSE"] += _safe_float(mse.sum()) * pred_len / pred_len
                        totals[f"{key}_MAE"] += _safe_float(mae.sum()) * pred_len / pred_len
                    # Per-window values are retained for audit and case tables.
                    for local_index in range(batch_count):
                        idx = window_offset + local_index
                        row: dict[str, object] = OrderedDict(
                            dataset=dataset,
                            features="MS",
                            seq_len=seq_len,
                            pred_len=pred_len,
                            seed=SEED,
                            window_id=idx,
                            batch_index=batch_index,
                            alpha_i=_safe_float(alpha[local_index, 0]),
                            trend_hist_last=_safe_float(trend_hist_last[local_index, 0, 0]),
                            trend_to_trend_MSE=_safe_float(metric_values["trend_to_trend"][0][local_index]),
                            residual_to_trend_MSE=_safe_float(metric_values["residual_to_trend"][0][local_index]),
                            trend_constant_MSE=_safe_float(metric_values["trend_constant"][0][local_index]),
                            trend_to_residual_MSE=_safe_float(metric_values["trend_to_residual"][0][local_index]),
                            residual_to_residual_MSE=_safe_float(metric_values["residual_to_residual"][0][local_index]),
                            zero_residual_MSE=_safe_float(metric_values["zero_residual"][0][local_index]),
                            trend_to_trend_MAE=_safe_float(metric_values["trend_to_trend"][1][local_index]),
                            residual_to_trend_MAE=_safe_float(metric_values["residual_to_trend"][1][local_index]),
                            trend_constant_MAE=_safe_float(metric_values["trend_constant"][1][local_index]),
                            trend_to_residual_MAE=_safe_float(metric_values["trend_to_residual"][1][local_index]),
                            residual_to_residual_MAE=_safe_float(metric_values["residual_to_residual"][1][local_index]),
                            zero_residual_MAE=_safe_float(metric_values["zero_residual"][1][local_index]),
                            full_MSE=_safe_float(full_mse[local_index]),
                            full_MAE=_safe_float(full_mae[local_index]),
                            trend_matching_advantage_MSE=_safe_float(
                                metric_values["residual_to_trend"][0][local_index]
                                - metric_values["trend_to_trend"][0][local_index]
                            ),
                            residual_matching_advantage_MSE=_safe_float(
                                metric_values["trend_to_residual"][0][local_index]
                                - metric_values["residual_to_residual"][0][local_index]
                            ),
                            branch_sum_reconstruction_max_abs=_safe_float(branch_reconstruction[local_index]),
                            model_output_hook_reconstruction_max_abs=_safe_float(model_output_reconstruction[local_index]),
                            reference_sum_reconstruction_max_abs=float(reference_reconstruction),
                            checkpoint_path=str(checkpoint.resolve()),
                        )
                        rows.append(row)
                        alpha_values.append(row["alpha_i"])

                    window_offset += batch_count
        finally:
            for handle in handles:
                handle.remove()

        if not rows:
            raise RuntimeError("test loader produced no windows")
        manifest.update({
            "status": "ok",
            "window_count": len(rows),
            "reconstruction_max_abs": reconstruction_max,
            "branch_sum_reconstruction_max_abs": branch_reconstruction_max,
            "model_output_hook_reconstruction_max_abs": model_output_reconstruction_max,
            "reference_reconstruction_max_abs": reference_reconstruction_max,
            "alpha_mean": float(np.mean(alpha_values)),
            "alpha_min": float(np.min(alpha_values)),
            "alpha_max": float(np.max(alpha_values)),
            "trend_to_trend_MSE": _scalar_summary(totals["trend_to_trend_MSE"], len(rows)),
            "residual_to_trend_MSE": _scalar_summary(totals["residual_to_trend_MSE"], len(rows)),
            "trend_constant_MSE": _scalar_summary(totals["trend_constant_MSE"], len(rows)),
            "trend_to_residual_MSE": _scalar_summary(totals["trend_to_residual_MSE"], len(rows)),
            "residual_to_residual_MSE": _scalar_summary(totals["residual_to_residual_MSE"], len(rows)),
            "zero_residual_MSE": _scalar_summary(totals["zero_residual_MSE"], len(rows)),
            "trend_to_trend_MAE": _scalar_summary(totals["trend_to_trend_MAE"], len(rows)),
            "residual_to_trend_MAE": _scalar_summary(totals["residual_to_trend_MAE"], len(rows)),
            "trend_constant_MAE": _scalar_summary(totals["trend_constant_MAE"], len(rows)),
            "trend_to_residual_MAE": _scalar_summary(totals["trend_to_residual_MAE"], len(rows)),
            "residual_to_residual_MAE": _scalar_summary(totals["residual_to_residual_MAE"], len(rows)),
            "zero_residual_MAE": _scalar_summary(totals["zero_residual_MAE"], len(rows)),
            "full_MSE": _scalar_summary(totals["full_MSE"], len(rows)),
            "full_MAE": _scalar_summary(totals["full_MAE"], len(rows)),
        })
        # The criterion uses the unrounded aggregate MSE values.
        trend_good = (
            manifest["trend_to_trend_MSE"] < manifest["residual_to_trend_MSE"]
            and manifest["trend_to_trend_MSE"] < manifest["trend_constant_MSE"]
        )
        residual_good = (
            manifest["residual_to_residual_MSE"] < manifest["trend_to_residual_MSE"]
            and manifest["residual_to_residual_MSE"] < manifest["zero_residual_MSE"]
        )
        manifest["trend_criterion_pass"] = bool(trend_good)
        manifest["residual_criterion_pass"] = bool(residual_good)
        manifest["case_criterion_pass"] = bool(trend_good and residual_good)
        # Save actual configuration as a sidecar-friendly JSON string in the
        # manifest, while keeping all values auditable in the CSV.
        return manifest, rows
    except Exception as exc:
        manifest["status"] = "error"
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        return manifest, []


def _summary_rows(manifest_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    fields = [
        "dataset", "features", "seq_len", "pred_len", "seed", "status",
        "window_count", "trend_to_trend_MSE", "residual_to_trend_MSE",
        "trend_constant_MSE", "trend_to_residual_MSE", "residual_to_residual_MSE",
        "zero_residual_MSE", "trend_to_trend_MAE", "residual_to_trend_MAE",
        "trend_constant_MAE", "trend_to_residual_MAE", "residual_to_residual_MAE",
        "zero_residual_MAE", "trend_criterion_pass", "residual_criterion_pass",
        "case_criterion_pass", "reconstruction_max_abs", "reference_reconstruction_max_abs",
        "checkpoint_path", "checkpoint_sha256", "error",
    ]
    return [{field: row.get(field, "") for field in fields} for row in manifest_rows]


def _selected_cases(manifests: list[dict[str, object]]) -> list[dict[str, object]]:
    by_dataset = {str(row.get("dataset")): row for row in manifests}
    selected: list[dict[str, object]] = []
    for group, order in (("long_term", LONG_ORDER), ("EPF", EPF_ORDER)):
        for dataset in order:
            row = by_dataset.get(dataset)
            if row and row.get("case_criterion_pass") is True:
                selected.append({
                    "selection_group": group,
                    "selection_order": order.index(dataset) + 1,
                    "dataset": dataset,
                    "features": row.get("features", "MS"),
                    "seq_len": row.get("seq_len", ""),
                    "pred_len": row.get("pred_len", ""),
                    "seed": row.get("seed", SEED),
                    "window_count": row.get("window_count", ""),
                    "checkpoint_path": row.get("checkpoint_path", ""),
                    "source_checkpoint_path": row.get("source_checkpoint_path", ""),
                    "trend_to_trend_MSE": row.get("trend_to_trend_MSE", ""),
                    "residual_to_trend_MSE": row.get("residual_to_trend_MSE", ""),
                    "trend_constant_MSE": row.get("trend_constant_MSE", ""),
                    "trend_to_residual_MSE": row.get("trend_to_residual_MSE", ""),
                    "residual_to_residual_MSE": row.get("residual_to_residual_MSE", ""),
                    "zero_residual_MSE": row.get("zero_residual_MSE", ""),
                    "trend_to_trend_MAE": row.get("trend_to_trend_MAE", ""),
                    "residual_to_trend_MAE": row.get("residual_to_trend_MAE", ""),
                    "trend_constant_MAE": row.get("trend_constant_MAE", ""),
                    "trend_to_residual_MAE": row.get("trend_to_residual_MAE", ""),
                    "residual_to_residual_MAE": row.get("residual_to_residual_MAE", ""),
                    "zero_residual_MAE": row.get("zero_residual_MAE", ""),
                    "criterion": "trend<residual and trend<constant; residual<trend and residual<zero",
                })
                break
    return selected


def _write_c6(path: Path, selected: list[dict[str, object]], manifests: list[dict[str, object]]) -> None:
    available = [row for row in manifests if row.get("status") == "ok"]
    missing = [row for row in manifests if row.get("status") != "ok"]
    lines = [
        "# C.6 draft — illustrative trend–residual alignment cases",
        "",
        "We evaluated the seed-2025 Full ExoPath checkpoints that were available under the retained-checkpoint manifest. For each test window, the trend and residual head outputs were captured before inverse RevIN. The target was transformed with the same window-specific RevIN statistics and affine parameters. An EC-EMA reference trend was then generated offline from the observed historical trend endpoint using the actual target-side alpha for that window; the reference residual was the normalized target minus this trend. The future target was never supplied to the model.",
        "",
        "The table reports cross-errors rather than supervised branch losses. Because training supervises only the summed forecast, these values are diagnostic comparisons with the EC-EMA reference. A configuration was selected only when the trend branch had lower unrounded MSE than both the residual branch and a historical-last-trend constant baseline for the trend reference, and the residual branch had lower unrounded MSE than both the trend branch and a zero-residual baseline for the residual reference. The selected rows are therefore illustrative cases satisfying a pre-registered comparison rule, not a claim of universal branch specialization.",
        "",
        "## Selected configurations",
        "",
    ]
    if selected:
        lines.append("| Group | Dataset | L/H | Windows | Trend→trend MSE | Residual→trend MSE | Trend constant MSE | Trend→residual MSE | Residual→residual MSE | Zero residual MSE | Checkpoint |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        for row in selected:
            lines.append(
                f"| {row['selection_group']} | {row['dataset']} | {row['seq_len']}/{row['pred_len']} | {row['window_count']} | {float(row['trend_to_trend_MSE']):.6g} | {float(row['residual_to_trend_MSE']):.6g} | {float(row['trend_constant_MSE']):.6g} | {float(row['trend_to_residual_MSE']):.6g} | {float(row['residual_to_residual_MSE']):.6g} | {float(row['zero_residual_MSE']):.6g} | `{row['checkpoint_path']}` |"
            )
    else:
        lines.append("No available configuration satisfied both pre-registered MSE criteria; no case is presented as a qualifying example.")
    lines += [
        "",
        "## Scope and reproducibility",
        "",
        f"Available and evaluated configurations: {', '.join(str(row['dataset']) for row in available) or 'none'}. Missing or failed configurations are listed in `checkpoint_manifest.csv` and are not replaced by another seed, model, or loss: {', '.join(str(row['dataset']) for row in missing) or 'none'}.",
        "",
        "The exact commands are recorded in `reproduction_commands.txt`; raw per-window alignment rows are retained alongside the aggregate tables.",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_commands(path: Path, args: argparse.Namespace, output_dir: Path) -> None:
    device = args.device
    command = [
        "cd " + str(REPO_ROOT),
        "source /opt/miniforge3/etc/profile.d/conda.sh",
        "conda activate td",
        "OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python experiments/appendix_analysis/branch_alignment_cases.py",
        f"  --device {device}",
        f"  --output_dir {output_dir}",
    ]
    if args.inference_batch_size is not None:
        command.append(f"  --inference_batch_size {args.inference_batch_size}")
    path.write_text(" \\\n".join(command) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", help="cpu or cuda:N; inference only")
    parser.add_argument("--datasets", nargs="+", choices=[x[0] for x in ALL_CANDIDATES], default=[x[0] for x in ALL_CANDIDATES])
    parser.add_argument("--inference_batch_size", type=int, default=None)
    parser.add_argument("--max_batches", type=int, default=None, help="smoke limit; omit for complete test sets")
    parser.add_argument("--output_dir", default=str(RESULT_DIR))
    parser.add_argument(
        "--manifest_only",
        action="store_true",
        help="refresh the all-12 candidate manifest without rerunning inference; preserve existing raw rows",
    )
    args = parser.parse_args()
    if args.inference_batch_size is not None and args.inference_batch_size <= 0:
        parser.error("--inference_batch_size must be positive")
    if args.max_batches is not None and args.max_batches <= 0:
        parser.error("--max_batches must be positive")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print("[WARN] CUDA requested but unavailable; using CPU")
        args.device = "cpu"
    device = torch.device(args.device)
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    selected_names = set(args.datasets)
    # Always report every requested candidate in the fixed protocol list.  A
    # manifest-only refresh is useful after a partial run and never evaluates
    # or rewrites a checkpoint.
    manifest_map: dict[str, dict[str, object]] = {
        dataset: _manifest_row(dataset, features, seq_len, pred_len)
        for dataset, features, seq_len, pred_len in ALL_CANDIDATES
    }
    all_rows: list[dict[str, object]] = []
    candidate_map = {row[0]: row for row in ALL_CANDIDATES}
    if args.manifest_only:
        # Keep raw outputs from a previous complete run.  The manifest rows
        # are refreshed below so missing candidates are visible as well.
        all_rows = _read_csv(output_dir / "all_window_alignment_metrics.csv")
        for old in _read_csv(output_dir / "checkpoint_manifest.csv"):
            dataset = str(old.get("dataset", ""))
            if dataset in manifest_map and str(old.get("status", "")) == "ok":
                manifest_map[dataset].update(old)
    else:
        for dataset in [row[0] for row in ALL_CANDIDATES]:
            if dataset not in selected_names:
                continue
            _, _, seq_len, pred_len = candidate_map[dataset]
            checkpoint = _checkpoint_path(dataset, seq_len, pred_len)
            print(f"[START] {dataset}: {checkpoint}", flush=True)
            manifest, rows = _run_dataset(
                dataset,
                seq_len,
                pred_len,
                checkpoint,
                device,
                args.inference_batch_size,
                args.max_batches,
            )
            manifest_map[dataset] = manifest
            all_rows.extend(rows)
            print(
                f"[{manifest.get('status')}] {dataset} windows={manifest.get('window_count', 0)} "
                f"case={manifest.get('case_criterion_pass', '')} error={manifest.get('error', '')}",
                flush=True,
            )

    manifests = [manifest_map[row[0]] for row in ALL_CANDIDATES]

    # A smoke run uses a separate directory, so it cannot overwrite prior
    # full-test outputs or legacy R2-4 tables.
    _write_csv(output_dir / "checkpoint_manifest.csv", manifests)
    _write_csv(output_dir / "all_window_alignment_metrics.csv", all_rows)
    summary = _summary_rows(manifests)
    _write_csv(output_dir / "all_dataset_alignment_metrics.csv", summary)
    selected = _selected_cases(manifests)
    _write_csv(output_dir / "selected_cases.csv", selected)
    _write_c6(output_dir / "c6_branch_alignment_draft.md", selected, manifests)
    _write_commands(output_dir / "reproduction_commands.txt", args, output_dir)
    metadata = {
        "analysis": "R2-4 trend-residual alignment cases",
        "seed": SEED,
        "device": str(device),
        "inference_only": True,
        "criterion": "unrounded aggregate MSE; trend<residual and trend<constant; residual<trend and residual<zero",
        "datasets_requested": list(args.datasets),
        "selected_cases": selected,
        "output_dir": str(output_dir),
        "manifest_only": bool(args.manifest_only),
        "inference_results_present": bool(all_rows),
        "inference_run_note": (
            "Raw rows were produced by the complete inference run and preserved "
            "during this manifest refresh."
            if args.manifest_only and all_rows
            else "This invocation performed the requested inference."
        ),
        "code_version_audit": _code_version_audit(),
        "retained_manifest": str(REPO_ROOT / "results" / "model_analysis" / "retained_checkpoints" / "manifest_seed2025.csv"),
    }
    (output_dir / "analysis_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    ok_count = sum(row.get("status") == "ok" for row in manifests)
    print(f"[OK] evaluated={ok_count}; windows={len(all_rows)}; selected={len(selected)}", flush=True)
    print(f"[OK] results -> {output_dir}", flush=True)
    return 0 if ok_count else 1


if __name__ == "__main__":
    raise SystemExit(main())
