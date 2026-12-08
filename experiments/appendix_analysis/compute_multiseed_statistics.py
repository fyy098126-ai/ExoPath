"""Compute reproducibility statistics from the five-seed stability audit.

This script intentionally does not manufacture model-comparison p-values.  The
current audit contains one model (ExoPath) for each configuration, so it can
report seed-level uncertainty (mean, sample SD, and a t-based 95% CI), while a
paired significance test requires the same seeds for two or more models.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev


# Exact two-sided 95% t critical value for n=5 (df=4).
T_CRIT_95_DF4 = 2.7764451051977987


def _num(values: list[str]) -> list[float]:
    return [float(value) for value in values if value not in ("", None)]


def _stats(values: list[float]) -> dict[str, float]:
    n = len(values)
    avg = mean(values)
    sd = stdev(values) if n > 1 else 0.0
    sem = sd / math.sqrt(n) if n else float("nan")
    half = T_CRIT_95_DF4 * sem if n == 5 else float("nan")
    return {
        "n": n,
        "mean": avg,
        "std": sd,
        "ci95_low": avg - half if math.isfinite(half) else float("nan"),
        "ci95_high": avg + half if math.isfinite(half) else float("nan"),
        "cv_percent": 100.0 * sd / avg if avg else float("nan"),
        "min": min(values),
        "max": max(values),
    }


def _fmt(value: float, digits: int = 6) -> str:
    return "nan" if not math.isfinite(value) else f"{value:.{digits}f}"


def compute(input_path: Path, output_csv: Path, output_md: Path) -> None:
    with input_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"No rows found in {input_path}")

    required = {"dataset", "features", "seq_len", "pred_len", "seed", "test_MSE", "test_MAE"}
    missing = required.difference(rows[0])
    if missing:
        raise ValueError(f"Missing columns in {input_path}: {sorted(missing)}")

    groups: dict[tuple[str, ...], list[dict[str, str]]] = defaultdict(list)
    group_keys = ("dataset", "features", "seq_len", "pred_len", "use_dbloss", "dbloss_alpha", "dbloss_beta")
    for row in rows:
        groups[tuple(row.get(key, "") for key in group_keys)].append(row)

    output_rows: list[dict[str, str]] = []
    for key, group in sorted(groups.items(), key=lambda item: tuple(str(x) for x in item[0])):
        metadata = dict(zip(group_keys, key))
        mse = _stats(_num([row["test_MSE"] for row in group]))
        mae = _stats(_num([row["test_MAE"] for row in group]))
        seeds = sorted(int(row["seed"]) for row in group)
        out = {
            **metadata,
            "n": str(len(group)),
            "seeds": ",".join(str(seed) for seed in seeds),
        }
        for prefix, stats in (("MSE", mse), ("MAE", mae)):
            for name in ("mean", "std", "ci95_low", "ci95_high", "cv_percent", "min", "max"):
                out[f"{prefix}_{name}"] = _fmt(stats[name])
            out[f"{prefix}_mean_pm_std"] = f"{stats['mean']:.6f} +/- {stats['std']:.6f}"
        output_rows.append(out)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = list(output_rows[0])
    with output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output_rows)

    lines = [
        "# Five-seed uncertainty statistics",
        "",
        f"Source: `{input_path}`",
        "",
        "The table reports sample SD and a two-sided 95% t confidence interval "
        "over seeds 2021--2025 (df=4). MSE and MAE are computed separately.",
        "",
        "A between-model significance test is not reported here because this "
        "audit contains only ExoPath results. Valid paired Wilcoxon or paired-t "
        "tests require the same five seeds for each comparison model.",
        "",
        "| Dataset | Mode | H | MSE (mean ± SD) | MSE 95% CI | MAE (mean ± SD) | MAE 95% CI |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in output_rows:
        lines.append(
            f"| {row['dataset']} | {row['features']} | {row['pred_len']} | "
            f"{row['MSE_mean_pm_std']} | [{row['MSE_ci95_low']}, {row['MSE_ci95_high']}] | "
            f"{row['MAE_mean_pm_std']} | [{row['MAE_ci95_low']}, {row['MAE_ci95_high']}] |"
        )
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("results/appendix_analysis/run_to_run_stability_5seeds.csv"),
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("results/appendix_analysis/run_to_run_stability_inference_5seeds.csv"),
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=Path("results/appendix_analysis/run_to_run_stability_inference_5seeds.md"),
    )
    args = parser.parse_args()
    compute(args.input, args.output_csv, args.output_md)
    print(f"wrote {args.output_csv}")
    print(f"wrote {args.output_md}")


if __name__ == "__main__":
    main()
