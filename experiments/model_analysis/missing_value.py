"""Figure 6 (§4.4.4): effect of historical exogenous context availability.

Final protocol:
- Dataset: ECL only.
- Setting: MS, L=96, H=96.
- Availability/corruption intervention: test-time only, no retraining.
- Missing ratios: 0%, 10%, 30%, 50%.
- Replacement strategies: zero and Gaussian N(0,1).

ECL is intentionally used because it provides the strongest stress test for
historical exogenous information: 320 exogenous variables assist one target.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd
import torch

from experiments.appendix_analysis.appendix_common import (
    APPENDIX_RESULTS,
    MISSING_DATASET,
    SEED,
    checkpoint_record_path,
    exopath_args,
    train_or_load,
)
from common import get_data, prepare_batch, cropped_prediction, seed_everything

DEFAULT_RATIOS = (0.0, 0.1, 0.3, 0.5)
DEFAULT_STRATEGIES = ("zero", "gaussian")

def _experiment_seed(strategy: str, ratio: float) -> int:
    stable = sum(ord(ch) for ch in strategy)
    return SEED + stable + int(round(ratio * 10000))

def corrupt_exogenous(
    x: torch.Tensor,
    *,
    ratio: float,
    strategy: str,
    generator: torch.Generator,
):
    if not 0.0 <= ratio <= 1.0:
        raise ValueError(f"Missing ratio must be in [0,1], got {ratio}")

    out = x.clone()
    if ratio == 0.0:
        return out

    # In the repository's MS convention the target is the last channel.
    exogenous = out[..., :-1]

    mask = (
        torch.rand(
            exogenous.shape,
            device=exogenous.device,
            generator=generator,
        )
        < ratio
    )

    if strategy == "zero":
        replacement = torch.zeros_like(exogenous)
    elif strategy == "gaussian":
        replacement = torch.randn(
            exogenous.shape,
            device=exogenous.device,
            dtype=exogenous.dtype,
            generator=generator,
        )
    else:
        raise ValueError(f"Unknown strategy {strategy!r}")

    exogenous.copy_(torch.where(mask, replacement, exogenous))
    return out

@torch.no_grad()
def evaluate(exp, loader, args, *, ratio: float, strategy: str):
    exp.model.eval()
    generator = torch.Generator(device=exp.device)
    generator.manual_seed(_experiment_seed(strategy, ratio))

    squared_error = 0.0
    absolute_error = 0.0
    count = 0

    for batch in loader:
        prepared = list(prepare_batch(batch, args, exp.device))
        prepared[0] = corrupt_exogenous(
            prepared[0],
            ratio=ratio,
            strategy=strategy,
            generator=generator,
        )
        pred, true = cropped_prediction(exp.model, tuple(prepared), args)

        squared_error += torch.sum((pred - true) ** 2).item()
        absolute_error += torch.sum(torch.abs(pred - true)).item()
        count += true.numel()

    if count == 0:
        raise RuntimeError("Empty test loader.")

    return squared_error / count, absolute_error / count

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ratios", nargs="+", type=float, default=list(DEFAULT_RATIOS))
    parser.add_argument("--strategies", nargs="+", default=list(DEFAULT_STRATEGIES))
    cli = parser.parse_args()

    args = exopath_args(MISSING_DATASET, features="MS", seq_len=96, pred_len=96)
    args.model_id = f"{MISSING_DATASET}_MS_96_96_ExoPath_missing_seed{SEED}"

    exp, checkpoint, _ = train_or_load(args)
    _, test_loader = get_data(exp, "test")

    rows = []
    for strategy in cli.strategies:
        for ratio in cli.ratios:
            seed_everything(SEED)
            mse, mae = evaluate(
                exp,
                test_loader,
                args,
                ratio=float(ratio),
                strategy=strategy,
            )
            row = {
                "seed": SEED,
                "dataset": MISSING_DATASET,
                "features": "MS",
                "seq_len": 96,
                "pred_len": 96,
                "strategy": strategy,
                "missing_ratio": float(ratio),
                "MSE": mse,
                "MAE": mae,
                "checkpoint": checkpoint_record_path(checkpoint),
            }
            rows.append(row)
            print(row)

    frame = pd.DataFrame(rows)

    clean = (
        frame[frame["missing_ratio"] == 0.0]
        .set_index("strategy")["MSE"]
        .to_dict()
    )
    frame["relative_MSE"] = [
        row.MSE / clean[row.strategy]
        for row in frame.itertuples()
    ]

    path = APPENDIX_RESULTS / "missing_history_ecl_ms96_seed2025.csv"
    frame.to_csv(path, index=False)
    print(path)

if __name__ == "__main__":
    main()
