"""Discover and audit additional Full ExoPath/DBLoss checkpoints.

This is a read-only extension of ``branch_alignment_cases.py`` for R2-4.  It
does not train, call backward, call an optimiser, or alter source checkpoints.
The candidate inventory is built from the provenance CSVs under ``results``
and is deliberately stricter than a filename-only search:

* model is ExoPath, features are MS, seed is 2025, and ``use_dbloss=1``;
* the checkpoint and its original script are present;
* the shell-script configuration agrees with checkpoint tensor dimensions;
* duplicate archives are collapsed by SHA-256;
* the five previously completed R2-4 configurations are reused only after
  their checkpoint hash and complete per-window row counts match.

The default output directory is ``response/r2-4/results/branch_alignment_multihorizon``;
the existing tables under ``branch_alignment_cases`` are never overwritten.
``--max_batches 1`` is a smoke test; omit it for the complete test split.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import importlib.util
import json
import re
import shlex
import sys
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import torch


ROOT = next(
    parent
    for parent in Path(__file__).resolve().parents
    if (parent / "run.py").is_file() and (parent / "models").is_dir()
)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.model_analysis.common import dataset_args  # noqa: E402


# Import the already audited implementation.  Keeping the numerical routine
# in one place prevents the all-horizon extension from silently changing the
# branch/reference definitions used by the original R2-4 tables.
_BASE_PATH = Path(__file__).with_name("branch_alignment_cases.py")
_SPEC = importlib.util.spec_from_file_location("r2_4_branch_alignment_cases", _BASE_PATH)
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"Cannot import {_BASE_PATH}")
_BASE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_BASE)


SEED = 2025
OUTPUT_DEFAULT = ROOT / "response" / "r2-4" / "results" / "branch_alignment_cases_all_horizons"
FINAL_OUTPUT_DEFAULT = ROOT / "response" / "r2-4" / "results" / "branch_alignment_multihorizon"
LEGACY_RESULT_DIR = ROOT / "response" / "r2-4" / "results" / "branch_alignment_cases"


@dataclass
class Candidate:
    dataset: str
    features: str
    seq_len: int
    pred_len: int
    seed: int
    checkpoint: Path
    source_csv: str
    source_script: Path
    objective: str = "DBLoss"
    source_rows: list[dict[str, str]] = field(default_factory=list)
    sha256: str = ""
    aliases: list[str] = field(default_factory=list)
    args: Any = None
    state_shapes: dict[str, Any] = field(default_factory=dict)
    validation_status: str = "pending"
    validation_error: str = ""

    @property
    def key(self) -> tuple[str, str, int, int, int]:
        return (self.dataset, self.features, self.seq_len, self.pred_len, self.seed)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def _resolve_repo_path(value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    return path.resolve()


def _script_for(dataset: str, pred_len: int) -> Path:
    if dataset == "ECL":
        return ROOT / "script_val/exogenous_forecast/ECL" / f"electricity_MS_{pred_len}.sh"
    if dataset == "Traffic":
        return ROOT / "script_val/exogenous_forecast/Traffic" / f"traffic_MS_{pred_len}.sh"
    if dataset == "ETTh1":
        return ROOT / "script_val/exogenous_forecast/ETTh1" / f"ETTh1_MS_{pred_len}.sh"
    if dataset == "ETTh2":
        return ROOT / "script_val/exogenous_forecast/ETTh2" / f"ETTh2_MS_{pred_len}.sh"
    if dataset == "ETTm1":
        return ROOT / "script_val/exogenous_forecast/ETTm1" / f"ETTm1_MS_{pred_len}.sh"
    if dataset == "ETTm2":
        return ROOT / "script_val/exogenous_forecast/ETTm2" / f"ETTm2_MS_{pred_len}.sh"
    if dataset == "Weather":
        return ROOT / "script_val/exogenous_forecast/Weather" / f"weather_MS_{pred_len}.sh"
    if dataset in {"BE", "DE", "FR", "NP", "PJM"}:
        return ROOT / "script_val/exogenous_forecast/EPF" / f"{dataset}_MS_24.sh"
    raise ValueError(f"No script mapping for {dataset}")


def _extract_options(script: Path) -> dict[str, str | bool]:
    """Extract the one run.py command without executing the shell file."""
    text = script.read_text(encoding="utf-8-sig")
    text = re.sub(r"\\\s*\r?\n", " ", text)
    lines = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("export "):
            continue
        if re.search(r"(?:^|\s)run\.py(?:\s|$)", line):
            lines.append(line)
    if len(lines) != 1:
        raise ValueError(f"Expected one run.py command in {script}; found {len(lines)}")
    tokens = shlex.split(lines[0], posix=True)
    run_index = next((i for i, token in enumerate(tokens) if Path(token).name == "run.py"), None)
    if run_index is None:
        raise ValueError(f"run.py not found in {script}")
    options: dict[str, str | bool] = {}
    i = run_index + 1
    while i < len(tokens):
        token = tokens[i]
        if not token.startswith("--"):
            i += 1
            continue
        name = token[2:]
        if i + 1 < len(tokens) and not tokens[i + 1].startswith("--"):
            options[name] = tokens[i + 1]
            i += 2
        else:
            options[name] = True
            i += 1
    return options


def _cast_option(name: str, value: str | bool, current: Any) -> Any:
    if value is True:
        return True
    if isinstance(current, bool):
        return str(value).lower() not in {"0", "false", "no"}
    if isinstance(current, int) and not isinstance(current, bool):
        return int(float(str(value)))
    if isinstance(current, float):
        return float(str(value))
    return str(value)


def _args_from_script(candidate: Candidate):
    # ETTh2 shares the ETT-small data root with ETTh1 in dataset_args; every
    # task-specific field is overwritten from the actual script below.
    base_name = "ETTh1" if candidate.dataset == "ETTh2" else candidate.dataset
    args = dataset_args(base_name, model="ExoPath")
    options = _extract_options(candidate.source_script)
    for name, value in options.items():
        if not hasattr(args, name):
            # These options belong to other models or parser-only switches;
            # preserving them is unnecessary for ExoPath model construction.
            continue
        setattr(args, name, _cast_option(name, value, getattr(args, name)))
    # Paths in script_val are written for invocation from the repository root.
    if "root_path" in options:
        args.root_path = str(_resolve_repo_path(str(options["root_path"])))
    args.model = "ExoPath"
    args.features = "MS"
    args.seed = SEED
    args.random_seed = SEED
    args.use_dbloss = 1
    args.ablation_mode = "full"
    args.use_gpu = 0
    args.gpu = 0
    args.device = torch.device("cpu")
    args.checkpoints = str(candidate.checkpoint.parent.parent)
    return args


def _state_dict(payload: Any) -> Mapping[str, torch.Tensor]:
    if isinstance(payload, Mapping):
        for key in ("state_dict", "model_state_dict", "model"):
            if key in payload and isinstance(payload[key], Mapping):
                payload = payload[key]
                break
    if not isinstance(payload, Mapping):
        raise TypeError(f"unsupported checkpoint payload: {type(payload).__name__}")
    return payload


def _shape(value: Any) -> list[int] | None:
    return list(value.shape) if hasattr(value, "shape") else None


def _validate_candidate(candidate: Candidate) -> None:
    try:
        candidate.args = _args_from_script(candidate)
        if str(getattr(candidate.args, "features", "")) != "MS":
            raise ValueError(f"script features={getattr(candidate.args, 'features', None)!r}")
        if int(candidate.args.seq_len) != candidate.seq_len:
            raise ValueError(f"script seq_len={candidate.args.seq_len}, path={candidate.seq_len}")
        if int(candidate.args.pred_len) != candidate.pred_len:
            raise ValueError(f"script pred_len={candidate.args.pred_len}, path={candidate.pred_len}")
        if int(candidate.args.seed) != SEED:
            raise ValueError(f"script seed={candidate.args.seed}, expected {SEED}")
        payload = torch.load(candidate.checkpoint, map_location="cpu", weights_only=False)
        state = _state_dict(payload)
        required = (
            "trend_head.weight",
            "trend_extrapolator.lin1.weight",
            "ebg.0.weight",
            "exo_router.down.weight",
            "revin.affine_weight",
        )
        missing = [key for key in required if key not in state]
        if missing:
            raise ValueError(f"missing ExoPath keys: {missing}")
        shapes = {key: _shape(state[key]) for key in required}
        if shapes["trend_head.weight"][0] != candidate.pred_len:
            raise ValueError(
                f"trend_head horizon={shapes['trend_head.weight'][0]}, expected {candidate.pred_len}"
            )
        if shapes["trend_extrapolator.lin1.weight"][1] != candidate.seq_len:
            raise ValueError(
                f"trend_extrapolator input={shapes['trend_extrapolator.lin1.weight'][1]}, expected {candidate.seq_len}"
            )
        c_in = shapes["revin.affine_weight"][0]
        rank, router_c = shapes["exo_router.down.weight"]
        if router_c != c_in:
            raise ValueError(f"MS router input={router_c}, RevIN C={c_in}")
        if int(candidate.args.enc_in) != c_in:
            raise ValueError(f"script enc_in={candidate.args.enc_in}, checkpoint C={c_in}")
        if int(candidate.args.d_model) != shapes["trend_head.weight"][1]:
            raise ValueError(
                f"script d_model={candidate.args.d_model}, trend head={shapes['trend_head.weight'][1]}"
            )
        ebg_hidden = shapes["ebg.0.weight"][0]
        expected_ebg = int(candidate.args.d_ff) or int(candidate.args.d_model) * 4
        if ebg_hidden != expected_ebg:
            raise ValueError(f"script d_ff={candidate.args.d_ff}, checkpoint EBG={ebg_hidden}")
        expected_rank = min(int(candidate.args.num_groups), c_in)
        if expected_rank != rank:
            raise ValueError(f"script rank={candidate.args.num_groups}, checkpoint rank={rank}")
        candidate.state_shapes = {
            **shapes,
            "C": c_in,
            "out_dim": 1,
            "exo_dim": c_in - 1,
            "router_rank": rank,
            "d_model": shapes["trend_head.weight"][1],
            "ebg_hidden": ebg_hidden,
        }
        candidate.validation_status = "ready"
    except Exception as exc:  # inventory must preserve the reason, not guess
        candidate.validation_status = "invalid"
        candidate.validation_error = f"{type(exc).__name__}: {exc}"


def _add_candidate(
    candidates: list[Candidate],
    row: dict[str, str],
    source_csv: Path,
    source_script: Path | None = None,
) -> None:
    dataset = str(row.get("dataset", "")).strip()
    if dataset == "EPF-DE":
        dataset = "DE"
    model = str(row.get("model", "")).strip()
    features = str(row.get("features", "")).strip()
    seed_text = row.get("seed", "")
    objective = str(row.get("training_objective", "")).strip()
    use_dbloss = str(row.get("use_dbloss", "")).strip()
    if not (dataset and model == "ExoPath" and features == "MS"):
        return
    if seed_text and int(float(seed_text)) != SEED:
        return
    if objective and objective.casefold() != "dbloss":
        return
    if use_dbloss and int(float(use_dbloss)) != 1:
        return
    checkpoint_value = str(row.get("checkpoint_path", "")).strip()
    if not checkpoint_value:
        return
    checkpoint = _resolve_repo_path(checkpoint_value)
    if not checkpoint.is_file():
        return
    try:
        seq_len = int(float(row.get("lookback", row.get("seq_len", "0"))))
        pred_len = int(float(row.get("pred_len", "0")))
    except ValueError:
        return
    if not seq_len or not pred_len:
        return
    if source_script is None:
        script_value = str(row.get("configuration_source", "")).strip()
        source_script = _resolve_repo_path(script_value) if script_value else _script_for(dataset, pred_len)
    if not source_script.is_file():
        return
    candidates.append(
        Candidate(
            dataset=dataset,
            features=features,
            seq_len=seq_len,
            pred_len=pred_len,
            seed=SEED,
            checkpoint=checkpoint,
            source_csv=str(source_csv.resolve()),
            source_script=source_script.resolve(),
            source_rows=[row],
        )
    )


def discover_candidates() -> tuple[list[Candidate], list[dict[str, str]]]:
    """Return deduplicated valid-provenance candidates and exclusion notes."""
    records: list[Candidate] = []
    source_files = [
        ROOT / "results/appendix_analysis/training_objective_multihorizon_seed2025.csv",
        ROOT / "results/appendix_analysis/training_objective_analysis_seed2025.csv",
    ]
    for source_csv in source_files:
        for row in _read_csv(source_csv):
            _add_candidate(records, row, source_csv)

    # The lookback table documents the only retained ETTh1 Full checkpoint.
    # It is included only at L=96 because this R2-4 protocol fixes L=96 for
    # long-term datasets; other lookback values are a different experiment.
    lookback_csv = ROOT / "results/appendix_analysis/lookback_generalization_multimodel_seed2025.csv"
    for row in _read_csv(lookback_csv):
        if str(row.get("model", "")) != "ExoPath" or str(row.get("features", "")) != "MS":
            continue
        if int(float(row.get("lookback", "0"))) != 96 or int(float(row.get("pred_len", "0"))) != 96:
            continue
        row = dict(row)
        row["use_dbloss"] = "1"
        row["training_objective"] = "DBLoss"
        dataset = str(row.get("dataset", ""))
        _add_candidate(records, row, lookback_csv, _script_for(dataset, 96))

    # Also include the source paths from the retained manifest.  Hash-based
    # deduplication below collapses these aliases to the provenance record
    # with the most specific objective CSV.
    retained = ROOT / "results/model_analysis/retained_checkpoints/manifest_seed2025.csv"
    for row in _read_csv(retained):
        if row.get("variant") != "full" or row.get("features") != "MS":
            continue
        source = row.get("source_path", "")
        if not source:
            continue
        pseudo = {
            "dataset": row.get("dataset", ""),
            "model": "ExoPath",
            "features": "MS",
            "seed": row.get("seed", "2025"),
            "training_objective": "DBLoss",
            "use_dbloss": "1",
            "lookback": row.get("seq_len", ""),
            "pred_len": row.get("pred_len", ""),
            "checkpoint_path": source,
        }
        script = _resolve_repo_path(row.get("config_script", "")) if row.get("config_script") else None
        _add_candidate(records, pseudo, retained, script)

    # First collapse exact file duplicates, then collapse aliases by content.
    by_hash: dict[str, Candidate] = {}
    aliases_by_hash: dict[str, list[str]] = {}
    for candidate in records:
        candidate.sha256 = _sha256(candidate.checkpoint)
        alias = str(candidate.checkpoint.resolve())
        if candidate.sha256 in by_hash:
            existing = by_hash[candidate.sha256]
            existing.source_rows.extend(candidate.source_rows)
            aliases_by_hash.setdefault(candidate.sha256, []).append(alias)
            continue
        by_hash[candidate.sha256] = candidate
        aliases_by_hash.setdefault(candidate.sha256, [])
    candidates = list(by_hash.values())
    for candidate in candidates:
        primary = str(candidate.checkpoint.resolve())
        candidate.aliases = sorted(
            alias for alias in set(aliases_by_hash.get(candidate.sha256, [])) if alias != primary
        )
        _validate_candidate(candidate)
    candidates.sort(key=lambda c: (c.dataset, c.seq_len, c.pred_len, str(c.checkpoint)))

    # A compact inventory of all checkpoint files helps explain why other
    # files are not silently treated as R2-4 Full checkpoints.
    selected_paths = {str(path.resolve()) for c in candidates for path in [c.checkpoint] + [Path(x) for x in c.aliases]}
    excluded: list[dict[str, str]] = []
    for path in sorted((ROOT / "results").rglob("checkpoint.pth")):
        if str(path.resolve()) in selected_paths:
            continue
        text = str(path).casefold()
        reason = "not in provenance-backed Full ExoPath DBLoss seed2025 MS candidate set"
        if "exopath" not in text and "/full/" not in text:
            reason = "path does not identify a Full ExoPath checkpoint"
        elif "/m/" in text:
            reason = "features=M"
        elif any(token in text for token in ("mse", "sens_", "sensitivity", "dmodel", "capacity", "missing", "visual")):
            reason = "MSE or sensitivity/missing-value/visualization experiment"
        excluded.append({"checkpoint_path": str(path.resolve()), "reason": reason})
    return candidates, excluded


def _candidate_manifest(candidate: Candidate) -> dict[str, object]:
    args = candidate.args
    source_test_mse = ""
    source_test_mae = ""
    # Provenance tables contain the original test metrics.  They are used
    # only as a cross-check for reused diagnostic rows; new inference still
    # computes Full MSE/MAE directly from the model output.
    for source_row in candidate.source_rows:
        if source_row.get("test_MSE", "") not in (None, ""):
            source_test_mse = source_row.get("test_MSE", "")
        if source_row.get("test_MAE", "") not in (None, ""):
            source_test_mae = source_row.get("test_MAE", "")
        if source_test_mse != "" and source_test_mae != "":
            break
    return OrderedDict(
        dataset=candidate.dataset,
        features=candidate.features,
        seq_len=candidate.seq_len,
        pred_len=candidate.pred_len,
        seed=candidate.seed,
        variant="full",
        model="ExoPath",
        training_objective="DBLoss",
        use_dbloss=1,
        source_csv=candidate.source_csv,
        source_script=str(candidate.source_script),
        checkpoint_path=str(candidate.checkpoint.resolve()),
        checkpoint_sha256=candidate.sha256,
        provenance_test_MSE=source_test_mse,
        provenance_test_MAE=source_test_mae,
        duplicate_alias_count=len(candidate.aliases),
        duplicate_aliases=";".join(candidate.aliases),
        validation_status=candidate.validation_status,
        validation_error=candidate.validation_error,
        enc_in=getattr(args, "enc_in", "") if args is not None else "",
        d_model=getattr(args, "d_model", "") if args is not None else "",
        d_ff=getattr(args, "d_ff", "") if args is not None else "",
        num_groups=getattr(args, "num_groups", "") if args is not None else "",
        state_shapes=json.dumps(candidate.state_shapes, sort_keys=True),
    )


def _write_csv(path: Path, rows: list[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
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


def _same_candidate(row: Mapping[str, object], candidate: Candidate) -> bool:
    """Match a stored result to a candidate without relying on filenames."""
    try:
        return (
            str(row.get("dataset", "")) == candidate.dataset
            and str(row.get("features", "")) == candidate.features
            and int(float(row.get("seq_len", 0))) == candidate.seq_len
            and int(float(row.get("pred_len", 0))) == candidate.pred_len
            and int(float(row.get("seed", 0))) == candidate.seed
            and str(row.get("checkpoint_sha256", "")) == candidate.sha256
        )
    except (TypeError, ValueError):
        return False


def _is_true(value: object) -> bool:
    return value is True or str(value).strip().casefold() in {"1", "true", "yes"}


def _rewrite_rows_for_candidate(
    rows: list[dict[str, str]], candidate: Candidate, source: str
) -> list[dict[str, object]]:
    """Copy stored rows while making the selected checkpoint explicit."""
    rewritten: list[dict[str, object]] = []
    for old in rows:
        row: dict[str, object] = dict(old)
        row.update(
            {
                "dataset": candidate.dataset,
                "features": candidate.features,
                "seq_len": candidate.seq_len,
                "pred_len": candidate.pred_len,
                "seed": candidate.seed,
                "checkpoint_path": str(candidate.checkpoint.resolve()),
                "checkpoint_sha256": candidate.sha256,
                "result_source": source,
            }
        )
        rewritten.append(row)
    return rewritten


def _stored_bundle(
    candidate: Candidate, output: Path
) -> tuple[dict[str, object], list[dict[str, object]], str] | None:
    """Return a complete prior result, preferring the new directory.

    The legacy five configurations are deliberately reused only when their
    checkpoint SHA-256 matches the discovered candidate.  A manifest-only or
    smoke output is never treated as a complete result.
    """
    locations = (
        (output, "reused_existing_multihorizon"),
        (LEGACY_RESULT_DIR, "reused_existing_r2_4"),
    )
    for root, source in locations:
        summary_rows = _read_csv(root / "all_dataset_alignment_metrics.csv")
        summary = next((row for row in summary_rows if _same_candidate(row, candidate)), None)
        if summary is None or str(summary.get("status", "")).casefold() != "ok":
            continue
        # A current-directory result must explicitly say it covered the full
        # split.  The legacy directory predates that field and is known to be
        # complete for the five original configurations.
        if root == output:
            runtime = next(
                (row for row in _read_csv(root / "runtime_manifest.csv") if _same_candidate(row, candidate)),
                {},
            )
            if runtime and str(runtime.get("inference_max_batches", "")).casefold() not in {"", "complete", "none"}:
                continue
        window_rows = [
            row
            for row in _read_csv(root / "all_window_alignment_metrics.csv")
            if str(row.get("dataset", "")) == candidate.dataset
            and int(float(row.get("seq_len", 0))) == candidate.seq_len
            and int(float(row.get("pred_len", 0))) == candidate.pred_len
            and int(float(row.get("seed", 0))) == candidate.seed
        ]
        try:
            expected_windows = int(float(summary.get("window_count", 0)))
        except (TypeError, ValueError):
            expected_windows = 0
        if expected_windows <= 0 or len(window_rows) != expected_windows:
            continue
        # The legacy aggregate predates these explicit reconstruction fields;
        # recover them from its retained per-window rows without rerunning the
        # model.
        for field in ("branch_sum_reconstruction_max_abs", "model_output_hook_reconstruction_max_abs"):
            if not summary.get(field):
                values = []
                for row in window_rows:
                    try:
                        values.append(float(row.get(field, 0.0)))
                    except (TypeError, ValueError):
                        pass
                if values:
                    summary[field] = max(values)
        return (
            dict(summary),
            _rewrite_rows_for_candidate(window_rows, candidate, source),
            source,
        )
    return None


def _apply_stored_summary(
    candidate: Candidate,
    summary: Mapping[str, object],
    source: str,
) -> dict[str, object]:
    """Merge a stored diagnostic summary with current provenance metadata."""
    manifest = _candidate_manifest(candidate)
    # Keep all diagnostic numbers from the completed prior run, but never
    # retain its stale path or hash.
    for key, value in summary.items():
        if key not in {"checkpoint_path", "checkpoint_sha256", "dataset", "features", "seq_len", "pred_len", "seed"}:
            manifest[key] = value
    manifest.update(
        {
            "dataset": candidate.dataset,
            "features": candidate.features,
            "seq_len": candidate.seq_len,
            "pred_len": candidate.pred_len,
            "seed": candidate.seed,
            "checkpoint_path": str(candidate.checkpoint.resolve()),
            "checkpoint_sha256": candidate.sha256,
            "status": "ok",
            "result_source": source,
            "error": "",
        }
    )
    # The legacy table predates direct Full MSE/MAE fields.  Fall back to the
    # original provenance test metrics, explicitly marking the provenance
    # source in the manifest.
    legacy_metric_sources: list[str] = []
    if not manifest.get("full_MSE"):
        manifest["full_MSE"] = manifest.get("provenance_test_MSE", "")
        legacy_metric_sources.append("provenance test_MSE")
    if not manifest.get("full_MAE"):
        manifest["full_MAE"] = manifest.get("provenance_test_MAE", "")
        legacy_metric_sources.append("provenance test_MAE")
    if legacy_metric_sources:
        manifest["full_metric_source"] = ", ".join(legacy_metric_sources) + " (legacy diagnostic reuse)"
    return manifest


def _select_cases(manifests: list[Mapping[str, object]]) -> list[dict[str, object]]:
    """Select at most two qualifying configurations from different datasets."""
    selected: list[dict[str, object]] = []
    seen_datasets: set[str] = set()
    rows = sorted(
        (
            row
            for row in manifests
            if str(row.get("status", "")).casefold() == "ok" and _is_true(row.get("case_criterion_pass"))
        ),
        key=lambda row: (str(row.get("dataset", "")), int(float(row.get("pred_len", 0) or 0)), int(float(row.get("seq_len", 0) or 0))),
    )
    for row in rows:
        dataset = str(row.get("dataset", ""))
        if dataset in seen_datasets:
            continue
        seen_datasets.add(dataset)
        selected.append(
            {
                "selection_rank": len(selected) + 1,
                "dataset": dataset,
                "features": row.get("features", "MS"),
                "seq_len": row.get("seq_len", ""),
                "pred_len": row.get("pred_len", ""),
                "seed": row.get("seed", SEED),
                "window_count": row.get("window_count", ""),
                "checkpoint_path": row.get("checkpoint_path", ""),
                "checkpoint_sha256": row.get("checkpoint_sha256", ""),
                "full_MSE": row.get("full_MSE", ""),
                "full_MAE": row.get("full_MAE", ""),
                "trend_to_trend_MSE": row.get("trend_to_trend_MSE", ""),
                "residual_to_trend_MSE": row.get("residual_to_trend_MSE", ""),
                "trend_constant_MSE": row.get("trend_constant_MSE", ""),
                "trend_to_residual_MSE": row.get("trend_to_residual_MSE", ""),
                "residual_to_residual_MSE": row.get("residual_to_residual_MSE", ""),
                "zero_residual_MSE": row.get("zero_residual_MSE", ""),
                "trend_criterion_pass": row.get("trend_criterion_pass", ""),
                "residual_criterion_pass": row.get("residual_criterion_pass", ""),
                "case_criterion_pass": row.get("case_criterion_pass", ""),
            }
        )
        if len(selected) >= 2:
            break
    return selected


def _run_candidate(candidate: Candidate, device: torch.device, batch_size: int | None, max_batches: int | None):
    """Use the original numerical routine with a candidate-specific config."""
    # ``_run_dataset`` is deliberately reused rather than copied.  Its
    # temporary hooks and reference construction are the same as the audited
    # first R2-4 analysis.  These scoped replacements only provide the
    # checkpoint/config for one candidate and are restored immediately.
    original_checkpoint_path = _BASE._checkpoint_path
    original_manifest_row = _BASE._manifest_row
    original_config_for = _BASE._config_for
    base_manifest = _candidate_manifest(candidate)

    def checkpoint_path(_dataset: str, _seq: int, _pred: int) -> Path:
        return candidate.checkpoint

    def manifest_row(_dataset: str, _features: str, _seq: int, _pred: int) -> dict[str, object]:
        row = dict(base_manifest)
        row.update(
            {
                "expected_checkpoint_path": str(candidate.checkpoint.resolve()),
                "checkpoint_path": str(candidate.checkpoint.resolve()),
                "status": "ready",
                "error": "",
                "out_dim": 1,
                "branch_shape": "[B,H,1]",
                "branch_location": "trend_head + seasonal_head before inverse RevIN",
                "source_checkpoint_path": str(candidate.checkpoint.resolve()),
            }
        )
        return row

    def config_for(_dataset: str, checkpoint: Path, actual_device: torch.device):
        args = copy.deepcopy(candidate.args)
        args.device = actual_device
        args.use_gpu = int(actual_device.type == "cuda" and torch.cuda.is_available())
        args.gpu = actual_device.index or 0 if actual_device.type == "cuda" else 0
        args.checkpoints = str(checkpoint.parent.parent)
        return args

    _BASE._checkpoint_path = checkpoint_path
    _BASE._manifest_row = manifest_row
    _BASE._config_for = config_for
    try:
        return _BASE._run_dataset(
            candidate.dataset,
            candidate.seq_len,
            candidate.pred_len,
            candidate.checkpoint,
            device,
            batch_size,
            max_batches,
        )
    finally:
        _BASE._checkpoint_path = original_checkpoint_path
        _BASE._manifest_row = original_manifest_row
        _BASE._config_for = original_config_for


def _write_report(
    output: Path,
    manifests: list[dict[str, object]],
    excluded: list[dict[str, str]],
    smoke: bool,
    manifest_only: bool,
    selected: list[dict[str, object]] | None = None,
) -> None:
    ready = [row for row in manifests if row.get("validation_status") == "ready"]
    lines = [
        "# R2-4 multi-horizon Full ExoPath checkpoint audit",
        "",
        "This directory was generated by `branch_alignment_all_horizons.py`. It searches only existing files under `results/`; it never trains or changes a checkpoint.",
        "",
        f"Candidate configurations after provenance, shape, and SHA-256 checks: **{len(ready)}**.",
        f"Inference mode: **{'discovery only' if manifest_only else ('smoke (max_batches supplied)' if smoke else 'complete test split')}**.",
        "",
        "The valid set is Full ExoPath + DBLoss + MS + seed 2025. Configurations with M features, another model, MSE, sensitivity/capacity/missing-value studies, or an unverified source are excluded.",
        "",
        "## Valid checkpoints",
        "",
        "| Dataset | L/H | Checkpoint | Source script | State shape summary |",
        "|---|---:|---|---|---|",
    ]
    for row in ready:
        lines.append(
            f"| {row.get('dataset')} | {row.get('seq_len')}/{row.get('pred_len')} | `{row.get('checkpoint_path')}` | `{row.get('source_script')}` | `{row.get('state_shapes')}` |"
        )
    lines += [
        "",
        "`checkpoint_manifest.csv` records all accepted configurations and duplicate aliases. `excluded_checkpoint_inventory.csv` records checkpoint files not admitted to this R2-4 set.",
        "",
        "Metrics in `all_dataset_alignment_metrics.csv` are diagnostic comparisons with the EC-EMA reference; they are not supervised branch losses.",
        "",
        "`result_source=reused_existing_r2_4` denotes one of the five previously completed configurations reused after SHA-256 matching; other rows are newly evaluated in this run.",
        "",
        "## Qualifying illustrative configurations",
        "",
    ]
    selected = selected or []
    if selected:
        lines += [
            "| Rank | Dataset | L/H | Windows | Full MSE | Trend→trend | Residual→trend | Trend constant | Trend→residual | Residual→residual | Zero residual |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in selected:
            lines.append(
                f"| {row.get('selection_rank')} | {row.get('dataset')} | {row.get('seq_len')}/{row.get('pred_len')} | {row.get('window_count')} | {row.get('full_MSE')} | {row.get('trend_to_trend_MSE')} | {row.get('residual_to_trend_MSE')} | {row.get('trend_constant_MSE')} | {row.get('trend_to_residual_MSE')} | {row.get('residual_to_residual_MSE')} | {row.get('zero_residual_MSE')} |"
            )
    else:
        lines.append("No available configuration satisfied both pre-registered unrounded-MSE criteria; no case is selected.")
    lines += [
        "",
        "## Candidate inventory",
        "",
    ]
    (output / "audit_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", help="cpu or cuda:N; inference only")
    parser.add_argument("--inference_batch_size", type=int, default=None)
    parser.add_argument("--max_batches", type=int, default=None, help="smoke limit; omit for full test sets")
    parser.add_argument(
        "--output_dir",
        default=str(FINAL_OUTPUT_DEFAULT),
        help="new result directory; legacy five-case results are reused by SHA-256",
    )
    parser.add_argument("--manifest_only", action="store_true", help="discover/validate only; do not run inference")
    args = parser.parse_args()
    if args.inference_batch_size is not None and args.inference_batch_size <= 0:
        parser.error("--inference_batch_size must be positive")
    if args.max_batches is not None and args.max_batches <= 0:
        parser.error("--max_batches must be positive")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print("[WARN] CUDA requested but unavailable; using CPU", flush=True)
        args.device = "cpu"
    device = torch.device(args.device)
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)

    candidates, excluded = discover_candidates()
    manifests = [_candidate_manifest(candidate) for candidate in candidates]
    _write_csv(output / "checkpoint_manifest.csv", manifests)
    _write_csv(output / "excluded_checkpoint_inventory.csv", excluded)
    print(f"[DISCOVERY] accepted={sum(c.validation_status == 'ready' for c in candidates)}; invalid={sum(c.validation_status != 'ready' for c in candidates)}; excluded_files={len(excluded)}", flush=True)
    for candidate in candidates:
        print(
            f"[{'READY' if candidate.validation_status == 'ready' else 'INVALID'}] "
            f"{candidate.dataset} MS L={candidate.seq_len} H={candidate.pred_len} "
            f"{candidate.checkpoint}",
            flush=True,
        )

    all_manifests: list[dict[str, object]] = []
    all_window: list[dict[str, object]] = []
    if not args.manifest_only:
        for candidate in candidates:
            if candidate.validation_status != "ready":
                invalid = _candidate_manifest(candidate)
                invalid.update({"status": "invalid", "error": candidate.validation_error})
                all_manifests.append(invalid)
                continue
            stored = _stored_bundle(candidate, output)
            if stored is not None and args.max_batches is None:
                stored_summary, rows, source = stored
                manifest = _apply_stored_summary(candidate, stored_summary, source)
                manifest["inference_device"] = "not rerun (stored complete result)"
                manifest["inference_batch_size"] = "stored"
                manifest["inference_max_batches"] = "complete"
                print(
                    f"[REUSE] {candidate.dataset} L={candidate.seq_len} H={candidate.pred_len} source={source}",
                    flush=True,
                )
            else:
                print(f"[START] {candidate.dataset} L={candidate.seq_len} H={candidate.pred_len}", flush=True)
                runtime, rows = _run_candidate(
                    candidate, device, args.inference_batch_size, args.max_batches
                )
                # Candidate metadata supplies verified provenance; runtime
                # fields (including Full MSE/MAE) take precedence.
                manifest = _candidate_manifest(candidate)
                manifest.update(runtime)
                manifest["status"] = manifest.get("status", "error")
                manifest["inference_device"] = str(device)
                manifest["inference_batch_size"] = args.inference_batch_size or "default"
                manifest["inference_max_batches"] = "complete" if args.max_batches is None else args.max_batches
                manifest["result_source"] = "new_inference"
                if manifest.get("status") == "ok":
                    manifest["full_metric_source"] = "direct inverse-RevIN output vs raw test target"
            all_manifests.append(manifest)
            all_window.extend(rows)
            print(
                f"[{manifest.get('status')}] {candidate.dataset} L={candidate.seq_len} H={candidate.pred_len} "
                f"windows={manifest.get('window_count', 0)} error={manifest.get('error', '')}",
                flush=True,
            )
    else:
        all_manifests = []
        for row in manifests:
            pending = dict(row)
            pending["status"] = "pending_not_evaluated"
            pending["result_source"] = "not_run"
            all_manifests.append(pending)

    _write_csv(output / "runtime_manifest.csv", all_manifests)
    _write_csv(output / "all_window_alignment_metrics.csv", all_window)
    # Keep all rows, including different horizons, as independent
    # configurations; never average horizons here.
    selected = [] if args.manifest_only else _select_cases(all_manifests)
    summary_fields = [
        "dataset", "features", "seq_len", "pred_len", "seed", "model", "training_objective",
        "status", "window_count", "trend_to_trend_MSE", "residual_to_trend_MSE",
        "trend_constant_MSE", "trend_to_residual_MSE", "residual_to_residual_MSE", "zero_residual_MSE",
        "trend_to_trend_MAE", "residual_to_trend_MAE", "trend_constant_MAE", "trend_to_residual_MAE",
        "residual_to_residual_MAE", "zero_residual_MAE", "trend_criterion_pass", "residual_criterion_pass",
        "case_criterion_pass", "full_MSE", "full_MAE", "full_metric_source",
        "reconstruction_max_abs", "branch_sum_reconstruction_max_abs",
        "model_output_hook_reconstruction_max_abs", "reference_reconstruction_max_abs", "checkpoint_path",
        "checkpoint_sha256", "result_source", "inference_device", "inference_batch_size",
        "inference_max_batches", "provenance_test_MSE", "provenance_test_MAE", "error",
    ]
    _write_csv(output / "all_dataset_alignment_metrics.csv", [
        {field: row.get(field, "") for field in summary_fields} for row in all_manifests
    ])
    _write_csv(output / "selected_cases.csv", selected)
    _write_report(
        output,
        manifests if args.manifest_only else all_manifests,
        excluded,
        args.max_batches is not None,
        args.manifest_only,
        selected,
    )
    metadata = {
        "analysis": "R2-4 multi-horizon branch alignment",
        "seed": SEED,
        "device": str(device),
        "inference_only": True,
        "manifest_only": bool(args.manifest_only),
        "max_batches": args.max_batches,
        "candidate_count": len(candidates),
        "ready_count": sum(c.validation_status == "ready" for c in candidates),
        "completed_count": sum(str(row.get("status", "")).casefold() == "ok" for row in all_manifests),
        "reused_count": sum(str(row.get("result_source", "")).startswith("reused_") for row in all_manifests),
        "selected_case_count": len(selected),
        "results_root": str((ROOT / "results").resolve()),
        "output_dir": str(output),
        "source_csvs": [str(path.resolve()) for path in (ROOT / "results/appendix_analysis").glob("*training_objective*seed2025.csv")],
    }
    (output / "analysis_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8"
    )
    print(f"[OK] output={output}", flush=True)
    return 0 if candidates else 1


if __name__ == "__main__":
    raise SystemExit(main())
