"""Five-seed stability study driven by the reported ``script_val`` commands.

The runner reads the main-paper shell scripts, executes their ``run.py``
command without editing the source script, and changes only ``--seed`` and
the ``--model_id`` suffix.  Consequently every dataset keeps the exact
reported optimizer, architecture, DBLoss, batch-size, and stopping settings.

Successful runs are appended immediately to a resumable audit CSV. The final
paper tables report test MSE/MAE mean and sample standard deviation over seeds
2021, 2022, 2023, 2024 and 2025 for every MS dataset/prediction-length script; no
checkpoint is required after testing.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.appendix_analysis.sensitivity_protocol import (  # noqa: E402
    RESULTS_DIR,
    configure_publication_style,
    finish_axes,
    merge_audit_rows,
    save_vector_and_png,
    set_data_dependent_ylim,
)


SEEDS = (2021, 2022, 2023, 2024, 2025)
SCRIPT_ROOT = REPO_ROOT / "script_val" / "exogenous_forecast"
DEFAULT_SCRIPTS = tuple(
    path.relative_to(REPO_ROOT)
    for path in sorted(SCRIPT_ROOT.rglob("*_MS_*.sh"), key=lambda item: item.as_posix())
)
RESULT_PATH = RESULTS_DIR / "run_to_run_stability.csv"
SHARD_DIR = RESULTS_DIR / "run_to_run_stability_shards"
SUMMARY_PATH = RESULTS_DIR / "run_to_run_stability_summary.csv"
TABLE_PATH = RESULTS_DIR / "table_appendix_run_to_run_stability.tex"
MSE_TABLE_PATH = RESULTS_DIR / "run_to_run_stability_mse_table.csv"
MAE_TABLE_PATH = RESULTS_DIR / "run_to_run_stability_mae_table.csv"
LOG_DIR = RESULTS_DIR / "logs" / "run_to_run_stability"

DATASET_ORDER = (
    "ETTh1",
    "ETTh2",
    "ETTm1",
    "ECL",
    "Traffic",
    "Weather",
    "NP",
    "BE",
    "DE",
    "FR",
    "PJM",
)

METRIC_PATTERN = re.compile(
    r"mse:\s*(?P<mse>[-+0-9.eE]+)\s*,\s*mae:\s*(?P<mae>[-+0-9.eE]+)"
)


def _resolve_script(path: Path | str) -> Path:
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = REPO_ROOT / candidate
    candidate = candidate.resolve()
    try:
        candidate.relative_to(REPO_ROOT.resolve())
    except ValueError as exc:
        raise ValueError(f"Script must be inside the repository: {candidate}") from exc
    if not candidate.is_file():
        raise FileNotFoundError(candidate)
    return candidate


def _script_record_path(path: Path) -> str:
    return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()


def _extract_run_command(script: Path) -> List[str]:
    text = script.read_text(encoding="utf-8-sig")
    # Shell continuations are joined before comments and environment lines are
    # discarded.  The official scripts currently contain one run.py command.
    text = re.sub(r"\\\s*\r?\n", " ", text)
    candidates = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("export "):
            continue
        if re.search(r"(?:^|\s)run\.py(?:\s|$)", line):
            candidates.append(line)
    if len(candidates) != 1:
        raise ValueError(
            f"Expected exactly one run.py command in {script}; found {len(candidates)}."
        )
    tokens = shlex.split(candidates[0], posix=True)
    run_index = next(
        (index for index, token in enumerate(tokens) if Path(token).name == "run.py"),
        None,
    )
    if run_index is None:
        raise ValueError(f"Could not locate run.py in {script}")
    # Use the interpreter of this runner while retaining flags after run.py.
    unbuffered = "-u" in tokens[:run_index]
    return [sys.executable] + (["-u"] if unbuffered else []) + tokens[run_index:]


def _option_value(command: Sequence[str], option: str) -> str:
    try:
        index = command.index(option)
    except ValueError as exc:
        raise ValueError(f"Required option {option} is absent from the script command.") from exc
    if index + 1 >= len(command):
        raise ValueError(f"Option {option} has no value.")
    return str(command[index + 1])


def _replace_option(command: List[str], option: str, value: object) -> None:
    try:
        index = command.index(option)
    except ValueError:
        command.extend([option, str(value)])
    else:
        if index + 1 >= len(command):
            raise ValueError(f"Option {option} has no value.")
        command[index + 1] = str(value)


def _dataset_label(command: Sequence[str]) -> str:
    data_path = Path(_option_value(command, "--data_path")).stem
    aliases = {
        "electricity": "ECL",
        "weather": "Weather",
        "traffic": "Traffic",
        "etth1": "ETTh1",
        "etth2": "ETTh2",
        "ettm1": "ETTm1",
        "ettm2": "ETTm2",
        "np": "NP",
        "be": "BE",
        "de": "DE",
        "fr": "FR",
        "pjm": "PJM",
    }
    return aliases.get(data_path.lower(), data_path)


def _base_metadata(script: Path) -> Dict:
    command = _extract_run_command(script)
    if _option_value(command, "--model") != "ExoPath":
        raise ValueError(f"Stability protocol requires ExoPath: {script}")
    if int(_option_value(command, "--is_training")) != 1:
        raise ValueError(f"Stability protocol requires --is_training 1: {script}")
    if _option_value(command, "--features") != "MS":
        raise ValueError(f"Stability protocol requires --features MS: {script}")
    return {
        "script_path": _script_record_path(script),
        "script_sha256": hashlib.sha256(script.read_bytes()).hexdigest(),
        "dataset": _dataset_label(command),
        "features": _option_value(command, "--features"),
        "seq_len": int(_option_value(command, "--seq_len")),
        "pred_len": int(_option_value(command, "--pred_len")),
        "base_model_id": _option_value(command, "--model_id"),
        "use_dbloss": int(_option_value(command, "--use_dbloss")),
        "dbloss_alpha": float(_option_value(command, "--dbloss_alpha")),
        "dbloss_beta": float(_option_value(command, "--dbloss_beta")),
    }


def _seeded_command(script: Path, seed: int) -> Tuple[List[str], Dict]:
    original = _extract_run_command(script)
    command = list(original)
    metadata = _base_metadata(script)
    base_model_id = re.sub(r"_seed\d+$", "", metadata["base_model_id"])
    seeded_model_id = f"{base_model_id}_seed{seed}"
    _replace_option(command, "--seed", seed)
    _replace_option(command, "--model_id", seeded_model_id)
    masked_original = list(original)
    _replace_option(masked_original, "--seed", "<seed>")
    _replace_option(masked_original, "--model_id", "<model_id>")
    masked_seeded = list(command)
    _replace_option(masked_seeded, "--seed", "<seed>")
    _replace_option(masked_seeded, "--model_id", "<model_id>")
    if masked_original != masked_seeded:
        raise RuntimeError("The seeded command changed options other than seed/model_id.")
    metadata["model_id"] = seeded_model_id
    metadata["seed"] = int(seed)
    return command, metadata


def _shard_path(name: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("--shard accepts only letters, digits, '_' and '-'.")
    return SHARD_DIR / f"{name}.csv"


def _existing_keys(
    scripts: Sequence[Path], result_path: Path = RESULT_PATH
) -> set[Tuple[str, int]]:
    """Return only rows produced by the current version of each source script."""
    if not result_path.is_file():
        return set()
    frame = pd.read_csv(result_path)
    required = {"script_path", "script_sha256", "seed"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Existing stability CSV has an incompatible schema: {result_path}")
    current_hashes = {
        _script_record_path(script): hashlib.sha256(script.read_bytes()).hexdigest()
        for script in scripts
    }
    valid = frame[
        frame["script_path"].map(current_hashes).eq(frame["script_sha256"])
    ]
    return {
        (str(row.script_path), int(row.seed))
        for row in valid.itertuples()
    }


def _run_one(script: Path, seed: int, dry_run: bool) -> Dict | None:
    command, metadata = _seeded_command(script, seed)
    printable = shlex.join(command)
    print(
        f"[stability] dataset={metadata['dataset']} seed={seed} "
        f"script={metadata['script_path']}"
    )
    print(printable)
    if dry_run:
        return None

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"{metadata['base_model_id']}_seed{seed}.log"
    environment = os.environ.copy()
    environment["PYTHONUNBUFFERED"] = "1"
    started = time.perf_counter()
    output_lines: List[str] = []
    with log_path.open("w", encoding="utf-8") as log_file:
        process = subprocess.Popen(
            command,
            cwd=REPO_ROOT,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="")
            log_file.write(line)
            output_lines.append(line)
        return_code = process.wait()
    elapsed = time.perf_counter() - started
    if return_code != 0:
        raise RuntimeError(
            f"Main experiment failed with exit code {return_code}. See {log_path}"
        )

    matches = list(METRIC_PATTERN.finditer("".join(output_lines)))
    if not matches:
        raise ValueError(f"No final test MSE/MAE found in {log_path}")
    final = matches[-1]
    row = {
        **metadata,
        "test_MSE": float(final.group("mse")),
        "test_MAE": float(final.group("mae")),
        "elapsed_seconds": float(elapsed),
        "log_path": log_path.resolve().relative_to(REPO_ROOT.resolve()).as_posix(),
    }
    values = np.asarray([row["test_MSE"], row["test_MAE"]], dtype=float)
    if not np.isfinite(values).all() or np.any(values < 0.0):
        raise FloatingPointError(f"Invalid test metrics parsed from {log_path}: {values}")
    return row


def _selected_frame(frame: pd.DataFrame, scripts: Sequence[Path], seeds: Sequence[int]) -> pd.DataFrame:
    required = {"script_path", "script_sha256", "seed"}
    if not required.issubset(frame.columns):
        raise ValueError(
            f"Stability CSV lacks required columns: {sorted(required - set(frame.columns))}"
        )
    script_paths = [_script_record_path(path) for path in scripts]
    selected = frame[
        frame["script_path"].isin(script_paths)
        & pd.to_numeric(frame["seed"]).astype(int).isin([int(seed) for seed in seeds])
    ].copy()
    expected = {(path, int(seed)) for path in script_paths for seed in seeds}
    observed = {
        (str(row.script_path), int(row.seed))
        for row in selected.itertuples()
    }
    missing = sorted(expected - observed)
    if missing:
        preview = ", ".join(f"{path}:seed{seed}" for path, seed in missing[:6])
        raise ValueError(f"Incomplete three-seed grid; missing {preview}")
    if selected.duplicated(["script_path", "seed"]).any():
        raise ValueError("Duplicate script/seed rows found in stability CSV.")
    current_hashes = {
        _script_record_path(script): hashlib.sha256(script.read_bytes()).hexdigest()
        for script in scripts
    }
    expected_hashes = selected["script_path"].map(current_hashes)
    stale = selected[~expected_hashes.eq(selected["script_sha256"])]
    if not stale.empty:
        preview = ", ".join(
            f"{row.script_path}:seed{int(row.seed)}" for row in stale.head(6).itertuples()
        )
        raise ValueError(f"Stability CSV contains results from changed scripts: {preview}")
    return selected.sort_values(["dataset", "pred_len", "seed"]).reset_index(drop=True)


def _validated_csv_frame(frame: pd.DataFrame, seeds: Sequence[int]) -> pd.DataFrame:
    """Validate and return the complete audit CSV without reading source scripts.

    This path is intentionally independent of the current ``script_val`` files.
    It is used only to regenerate derived tables from an already completed audit
    CSV; training and provenance checks continue to use ``_selected_frame``.
    """
    required = {
        "script_path",
        "dataset",
        "features",
        "seq_len",
        "pred_len",
        "seed",
        "test_MSE",
        "test_MAE",
    }
    missing_columns = sorted(required.difference(frame.columns))
    if missing_columns:
        raise ValueError(f"Stability CSV lacks required columns: {missing_columns}")

    selected = frame.copy()
    selected["seed"] = pd.to_numeric(selected["seed"], errors="raise").astype(int)
    selected["seq_len"] = pd.to_numeric(
        selected["seq_len"], errors="raise"
    ).astype(int)
    selected["pred_len"] = pd.to_numeric(
        selected["pred_len"], errors="raise"
    ).astype(int)
    for metric in ("test_MSE", "test_MAE"):
        selected[metric] = pd.to_numeric(selected[metric], errors="raise")

    expected_seeds = {int(seed) for seed in seeds}
    observed_seeds = set(selected["seed"].unique())
    if observed_seeds != expected_seeds:
        raise ValueError(
            "Stability CSV seed set does not match the requested five seeds: "
            f"observed={sorted(observed_seeds)}, expected={sorted(expected_seeds)}"
        )

    key_columns = ["script_path", "seed"]
    duplicate = selected.duplicated(key_columns, keep=False)
    if duplicate.any():
        rows = selected.loc[duplicate, key_columns].drop_duplicates().head(6)
        preview = ", ".join(
            f"{row.script_path}:seed{int(row.seed)}" for row in rows.itertuples()
        )
        raise ValueError(f"Duplicate script/seed rows found in stability CSV: {preview}")

    metric_values = selected[["test_MSE", "test_MAE"]].to_numpy(dtype=float)
    if not np.isfinite(metric_values).all() or np.any(metric_values < 0.0):
        raise ValueError("Stability CSV contains invalid or negative MSE/MAE values.")

    task_columns = ["script_path", "dataset", "features", "seq_len", "pred_len"]
    coverage = selected.groupby(task_columns, dropna=False)["seed"].agg(
        rows="size", unique_seeds="nunique"
    )
    incomplete = coverage[
        (coverage["rows"] != len(expected_seeds))
        | (coverage["unique_seeds"] != len(expected_seeds))
    ]
    if not incomplete.empty:
        preview = ", ".join(
            f"{index[1]}/H={index[4]}"
            for index in incomplete.index[:6]
        )
        raise ValueError(f"Incomplete three-seed tasks in stability CSV: {preview}")

    return selected.sort_values(["dataset", "pred_len", "seed"]).reset_index(drop=True)


def merge_shards() -> Path:
    """Merge disjoint worker CSVs into the canonical 145-run audit CSV."""
    shard_paths = sorted(SHARD_DIR.glob("*.csv"))
    if not shard_paths:
        raise FileNotFoundError(f"No stability shard CSVs found under {SHARD_DIR}")
    frames = [pd.read_csv(path) for path in shard_paths]
    combined = pd.concat(frames, ignore_index=True, sort=False)
    key_columns = ["script_path", "seed"]
    duplicate = combined.duplicated(key_columns, keep=False)
    if duplicate.any():
        rows = combined.loc[duplicate, key_columns].drop_duplicates().head(6)
        preview = ", ".join(
            f"{row.script_path}:seed{int(row.seed)}" for row in rows.itertuples()
        )
        raise ValueError(
            "Shard assignments overlap; each script/seed must belong to one worker: "
            + preview
        )
    merge_audit_rows(
        RESULT_PATH,
        combined.to_dict(orient="records"),
        key_columns=key_columns,
        sort_columns=["dataset", "pred_len", "seed"],
    )
    print(f"Merged {len(combined)} shard rows from {len(shard_paths)} files.")
    return RESULT_PATH


def summarize(frame: pd.DataFrame) -> pd.DataFrame:
    group_columns = ["script_path", "dataset", "features", "seq_len", "pred_len"]
    summary = (
        frame.groupby(group_columns, as_index=False)
        .agg(
            runs=("seed", "nunique"),
            mean_test_MSE=("test_MSE", "mean"),
            std_test_MSE=("test_MSE", lambda values: values.std(ddof=1)),
            min_test_MSE=("test_MSE", "min"),
            max_test_MSE=("test_MSE", "max"),
            mean_test_MAE=("test_MAE", "mean"),
            std_test_MAE=("test_MAE", lambda values: values.std(ddof=1)),
        )
        .sort_values(["dataset", "pred_len"])
        .reset_index(drop=True)
    )
    summary["MSE_CV_percent"] = (
        100.0 * summary["std_test_MSE"] / summary["mean_test_MSE"]
    )
    if not summary["runs"].eq(len(SEEDS)).all():
        raise ValueError("Every dataset/horizon summary must contain exactly five seeds.")
    order = {name: index for index, name in enumerate(DATASET_ORDER)}
    summary["_dataset_order"] = summary["dataset"].map(
        lambda name: order.get(str(name), len(order))
    )
    summary = (
        summary.sort_values(["_dataset_order", "pred_len"])
        .drop(columns="_dataset_order")
        .reset_index(drop=True)
    )
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(SUMMARY_PATH, index=False, encoding="utf-8-sig")
    _write_paper_tables(summary)
    return summary


def _formatted_wide_table(summary: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Create a compact CSV with one row per dataset and one column per H."""
    mean_column = f"mean_test_{metric}"
    std_column = f"std_test_{metric}"
    horizons = sorted(pd.to_numeric(summary["pred_len"]).astype(int).unique())
    rows = []
    for dataset in DATASET_ORDER:
        part = summary[summary["dataset"].eq(dataset)].copy()
        if part.empty:
            continue
        row = {
            "Dataset": dataset,
            "Lookback": "/".join(
                str(value)
                for value in sorted(pd.to_numeric(part["seq_len"]).astype(int).unique())
            ),
        }
        indexed = part.set_index("pred_len")
        for horizon in horizons:
            if horizon not in indexed.index:
                row[f"H={horizon}"] = "--"
                continue
            record = indexed.loc[horizon]
            if isinstance(record, pd.DataFrame):
                raise ValueError(f"Duplicate {dataset}/H={horizon} summary rows.")
            row[f"H={horizon}"] = (
                f"{float(record[mean_column]):.4f} ± "
                f"{float(record[std_column]):.4f}"
            )
        rows.append(row)
    return pd.DataFrame(rows)


def _latex_cell(mean: float, std: float) -> str:
    return f"{mean:.4f} $\\pm$ {std:.4f}"


def _write_paper_tables(summary: pd.DataFrame) -> None:
    """Write compact CSVs and a paper-ready mean-plus-minus-std table."""
    _formatted_wide_table(summary, "MSE").to_csv(
        MSE_TABLE_PATH, index=False, encoding="utf-8-sig"
    )
    _formatted_wide_table(summary, "MAE").to_csv(
        MAE_TABLE_PATH, index=False, encoding="utf-8-sig"
    )

    horizons = sorted(pd.to_numeric(summary["pred_len"]).astype(int).unique())
    column_spec = "ll" + "c" * len(horizons)
    lines = [
        rf"\begin{{tabular}}{{{column_spec}}}",
        r"\toprule",
        "Dataset & Metric & "
        + " & ".join(f"$H={horizon}$" for horizon in horizons)
        + r" \\",
        r"\midrule",
    ]
    observed_datasets = set(summary["dataset"].astype(str))
    datasets = [name for name in DATASET_ORDER if name in observed_datasets]
    for dataset_index, dataset in enumerate(datasets):
        part = summary[summary["dataset"].eq(dataset)].set_index("pred_len")
        for metric_index, metric in enumerate(("MSE", "MAE")):
            cells = []
            for horizon in horizons:
                if horizon not in part.index:
                    cells.append("--")
                    continue
                row = part.loc[horizon]
                cells.append(
                    _latex_cell(
                        float(row[f"mean_test_{metric}"]),
                        float(row[f"std_test_{metric}"]),
                    )
                )
            dataset_cell = dataset if metric_index == 0 else ""
            lines.append(f"{dataset_cell} & {metric} & " + " & ".join(cells) + r" \\")
        if dataset_index < len(datasets) - 1:
            lines.append(r"\midrule")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    TABLE_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot(frame: pd.DataFrame, summary: pd.DataFrame) -> List[Path]:
    if len(summary) > 8:
        raise ValueError(
            "A stability figure with more than eight dataset/horizon tasks is "
            "not publication-readable; use the generated paper table instead."
        )
    configure_publication_style()
    ordered = summary.reset_index(drop=True)
    figure_width = max(3.45, 0.95 * len(ordered) + 1.0)
    fig, ax = plt.subplots(figsize=(figure_width, 2.48), constrained_layout=False)
    colors = ["#3B78B4", "#E9782D", "#4C9B63", "#8A6BBE", "#A56A5B"]
    point_handle = None
    mean_handle = None
    bounds: List[float] = []

    for index, row in enumerate(ordered.itertuples()):
        part = frame[frame["script_path"].eq(row.script_path)].sort_values("seed")
        values = part["test_MSE"].astype(float).to_numpy()
        offsets = np.linspace(-0.11, 0.11, len(values))
        point_handle = ax.scatter(
            index + offsets,
            values,
            s=17,
            color=colors[index % len(colors)],
            alpha=0.72,
            edgecolors="white",
            linewidths=0.35,
            zorder=3,
            label="Individual seeds" if index == 0 else None,
        )
        mean_handle = ax.errorbar(
            index,
            float(row.mean_test_MSE),
            yerr=float(row.std_test_MSE),
            fmt="D",
            markersize=4.2,
            color="#20252A",
            markerfacecolor="white",
            markeredgewidth=0.8,
            capsize=2.2,
            elinewidth=1.0,
            zorder=4,
            label=r"Mean $\pm$ std" if index == 0 else None,
        )
        bounds.extend(values.tolist())
        bounds.extend(
            [
                float(row.mean_test_MSE - row.std_test_MSE),
                float(row.mean_test_MSE + row.std_test_MSE),
            ]
        )

    labels = [
        str(row.dataset)
        if int(row.pred_len) == 96
        else f"{row.dataset}\n$H={int(row.pred_len)}$"
        for row in ordered.itertuples()
    ]
    ax.set_xticks(np.arange(len(ordered)), labels)
    ax.set_ylabel("Test MSE")
    ax.margins(x=0.16)
    set_data_dependent_ylim(ax, bounds)
    finish_axes(ax)
    if point_handle is not None and mean_handle is not None:
        ax.legend(
            [point_handle, mean_handle],
            ["Individual seeds", r"Mean $\pm$ std"],
            frameon=False,
            ncol=2,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.01),
            columnspacing=1.1,
            handletextpad=0.4,
        )
    fig.subplots_adjust(left=0.17, right=0.985, bottom=0.18, top=0.82)
    paths = save_vector_and_png(fig, "fig_appendix_run_to_run_stability")
    plt.close(fig)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--scripts",
        nargs="+",
        default=None,
        help=(
            "Optional explicit main-experiment scripts. By default, discover "
            "every *_MS_*.sh under script_val/exogenous_forecast."
        ),
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help="Optional dataset filter for staged/resumable server runs.",
    )
    parser.add_argument(
        "--prediction_lengths",
        type=int,
        nargs="+",
        default=None,
        help="Optional prediction-length filter for staged runs.",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument(
        "--shard",
        default=None,
        help="Write this worker to an independent named CSV for parallel execution.",
    )
    parser.add_argument(
        "--merge_shards",
        action="store_true",
        help="Merge completed worker CSVs and generate the complete paper tables.",
    )
    parser.add_argument(
        "--run_missing",
        action="store_true",
        help="Execute missing script/seed pairs. Existing successful rows are skipped.",
    )
    parser.add_argument("--rerun_existing", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument(
        "--plot_only",
        action="store_true",
        help="Do not train; generate summary CSVs and the LaTeX table.",
    )
    parser.add_argument(
        "--summarize_csv",
        action="store_true",
        help=(
            "Regenerate summary/MSE/MAE tables directly from the completed "
            "run_to_run_stability.csv without parsing current scripts."
        ),
    )
    parser.add_argument(
        "--make_figure",
        action="store_true",
        help="Optional only for at most eight explicitly selected tasks.",
    )
    cli = parser.parse_args()

    seeds = [int(seed) for seed in cli.seeds]
    if tuple(seeds) != SEEDS:
        raise ValueError(
            "Main-paper run-to-run stability requires seeds 2021, 2022, 2023, 2024 and 2025."
        )

    if cli.summarize_csv:
        incompatible = (
            cli.merge_shards
            or cli.shard
            or cli.run_missing
            or cli.rerun_existing
            or cli.dry_run
            or cli.plot_only
            or cli.datasets is not None
            or cli.prediction_lengths is not None
            or cli.scripts is not None
        )
        if incompatible:
            raise ValueError(
                "Use --summarize_csv alone with seeds 2021, 2022, 2023, 2024 and 2025; "
                "do not combine it with script, training, shard, or filter options."
            )
        if not RESULT_PATH.is_file():
            raise FileNotFoundError(f"Missing stability CSV: {RESULT_PATH}")
        selected = _validated_csv_frame(pd.read_csv(RESULT_PATH), seeds)
        summary = summarize(selected)
        print(summary.to_string(index=False))
        print(RESULT_PATH)
        print(SUMMARY_PATH)
        print(MSE_TABLE_PATH)
        print(MAE_TABLE_PATH)
        print(TABLE_PATH)
        return

    if cli.merge_shards and (
        cli.shard
        or cli.run_missing
        or cli.rerun_existing
        or cli.dry_run
        or cli.plot_only
        or cli.datasets is not None
        or cli.prediction_lengths is not None
        or cli.scripts is not None
    ):
        raise ValueError("Use --merge_shards alone; do not combine it with worker options.")
    if cli.merge_shards:
        merge_shards()
        cli.plot_only = True

    source_scripts = cli.scripts or [str(path) for path in DEFAULT_SCRIPTS]
    scripts = [_resolve_script(path) for path in source_scripts]
    if cli.datasets is not None:
        wanted_datasets = {str(name) for name in cli.datasets}
        scripts = [
            script
            for script in scripts
            if _base_metadata(script)["dataset"] in wanted_datasets
        ]
    if cli.prediction_lengths is not None:
        wanted_horizons = {int(value) for value in cli.prediction_lengths}
        scripts = [
            script
            for script in scripts
            if int(_base_metadata(script)["pred_len"]) in wanted_horizons
        ]
    if not scripts:
        raise ValueError("No MS script matches the requested filters.")
    if cli.rerun_existing and not cli.run_missing:
        raise ValueError("--rerun_existing must be combined with --run_missing.")
    if cli.shard and cli.plot_only:
        raise ValueError("A worker --shard cannot be combined with --plot_only.")
    active_result_path = _shard_path(cli.shard) if cli.shard else RESULT_PATH

    # Parse and validate every source script before launching a long run.
    for script in scripts:
        _base_metadata(script)

    if cli.dry_run:
        for script in scripts:
            for seed in seeds:
                _run_one(script, seed, dry_run=True)
        return

    if not cli.plot_only:
        if not cli.run_missing:
            raise ValueError("Use --run_missing to launch training, or --plot_only after it finishes.")
        completed = _existing_keys(scripts, active_result_path)
        for script in scripts:
            script_key = _script_record_path(script)
            for seed in seeds:
                key = (script_key, int(seed))
                if key in completed and not cli.rerun_existing:
                    print(f"[skip] already complete: {script_key}, seed={seed}")
                    continue
                row = _run_one(script, seed, dry_run=False)
                assert row is not None
                merge_audit_rows(
                    active_result_path,
                    [row],
                    key_columns=["script_path", "seed"],
                    sort_columns=["dataset", "pred_len", "seed"],
                )
                completed.add(key)

    if not active_result_path.is_file():
        raise FileNotFoundError(
            f"Missing stability CSV: {active_result_path}. Run with --run_missing first."
        )
    selected = _selected_frame(pd.read_csv(active_result_path), scripts, seeds)
    if cli.shard:
        print(selected.to_string(index=False))
        print(f"Completed shard: {active_result_path}")
        return
    summary = summarize(selected)
    outputs = plot(selected, summary) if cli.make_figure else []
    print(selected.to_string(index=False))
    print(summary.to_string(index=False))
    print(active_result_path)
    print(SUMMARY_PATH)
    print(MSE_TABLE_PATH)
    print(MAE_TABLE_PATH)
    print(TABLE_PATH)
    for path in outputs:
        print(path)


if __name__ == "__main__":
    main()
