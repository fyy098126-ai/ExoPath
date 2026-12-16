#!/usr/bin/env python3
"""Extract learned EC-EMA ``a`` and ``gamma`` from retained checkpoints only."""
from __future__ import annotations

import csv
from pathlib import Path

import torch

ROOT = next(
    parent for parent in Path(__file__).resolve().parents
    if (parent / "run.py").is_file() and (parent / "models").is_dir()
)
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from experiments.model_analysis.common import build_experiment, dataset_args, load_checkpoint, unwrap_model

MANIFEST = ROOT / "results/model_analysis/retained_checkpoints/manifest_seed2025.csv"
OUT = ROOT / "response/r1-12/results/ec_ema_parameters_seed2025_all_full_ms.csv"


def main() -> None:
    rows = []
    with MANIFEST.open(encoding="utf-8-sig", newline="") as f:
        for item in csv.DictReader(f):
            if item.get("status") != "archived":
                continue
            if item.get("variant") != "full" or item.get("features") != "MS":
                continue
            checkpoint = Path(item["archive_path"])
            args = dataset_args(item["dataset"], model="ExoPath")
            args.device = torch.device("cpu")
            args.use_gpu = 0
            args.num_workers = 0
            exp = build_experiment(args)
            load_checkpoint(exp.model, checkpoint, torch.device("cpu"))
            core = unwrap_model(exp.model)
            decomp = core.decomp
            a = decomp.base_alpha_logits.detach().cpu().reshape(-1).tolist()
            gamma = float(decomp.vol_sensitivity.detach().cpu().reshape(-1)[0])
            rows.append({
                "dataset": item["dataset"], "features": item["features"],
                "seq_len": item["seq_len"], "pred_len": item["pred_len"],
                "seed": item["seed"], "a": ";".join(f"{x:.10g}" for x in a),
                "a_mean": sum(a) / len(a), "gamma": gamma,
                "checkpoint_path": str(checkpoint),
                "source_path": item["source_path"],
            })
    if not rows:
        raise SystemExit("No archived Full-MS checkpoints in manifest")
    with OUT.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    print(*rows, sep="\n")
    print(f"[OK] {OUT}")


if __name__ == "__main__":
    main()
