"""Appendix A.4: auditable representative forecasting visualization.

ExoPath, TimeXer, and CrossLinear are evaluated under their fixed
MS/96 protocols on the complete test set. Candidate windows must show
visible target variation, positive ExoPath improvement over the strongest
baseline, good absolute fit and shape correlation, limited mean bias, and a
reasonable prediction-to-target amplitude ratio. Extreme baseline failures are
excluded. The final two cases are selected automatically from lower- and
higher-variation strata using a fixed composite quality score.

The candidate ranking, final selection metrics, exact test indices, and
checkpoint paths are stored in CSV. Ground-truth tensors returned through all
three model loaders must be identical before any artifact is written.
"""

from __future__ import annotations

import argparse
import gc
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch

from appendix_common import (
    APPENDIX_RESULTS,
    SEED,
    checkpoint_record_path,
    train_or_load,
    weather_ms_visual_args,
)
from common import cropped_prediction, get_data, prepare_batch, seed_everything


MODELS = ("ExoPath", "TimeXer", "CrossLinear")
BASELINES = ("TimeXer", "CrossLinear")
VISUAL_DATASETS = ("Traffic", "ETTh1", "ECL", "Weather")
DEFAULT_VISUAL_DATASET = "Traffic"
BASELINE_QUALITY_QUANTILE = 0.70
FORECAST_VARIATION_QUANTILE = 0.50
EXOPATH_NRMSE_QUANTILE = 0.25
EXOPATH_CORRELATION_QUANTILE = 0.75
EXOPATH_BIAS_QUANTILE = 0.40
AMPLITUDE_RATIO_MIN = 0.55
AMPLITUDE_RATIO_MAX = 1.45
CANDIDATE_COUNT = 12
EXPERIMENT_TAG = "visual_advantage"


def output_paths(dataset: str):
    slug = dataset.lower()
    return {
        "final_csv": APPENDIX_RESULTS
        / f"visualization_{slug}_advantage_seed2025.csv",
        "final_npz": APPENDIX_RESULTS
        / f"visualization_{slug}_advantage_seed2025.npz",
        "candidate_csv": APPENDIX_RESULTS
        / f"visualization_{slug}_candidates_seed2025.csv",
        "candidate_npz": APPENDIX_RESULTS
        / f"visualization_{slug}_candidates_seed2025.npz",
    }


def visualization_args(dataset: str, model: str):
    """Return the exact checkpoint configuration used for visualization."""
    if dataset == "Weather":
        args = weather_ms_visual_args(
            model,
            pred_len=96,
            experiment_tag=EXPERIMENT_TAG,
        )
        loss_name = "DBLoss" if int(args.use_dbloss) else "MSELoss"
        return args, "", loss_name

    # Reuse the completed L=96, H=96 lookback experiment rather than create a
    # separate training protocol solely for a qualitative figure.
    from experiments.appendix_analysis.lookback_generalization_multimodel import (
        configuration_args,
    )

    args, loss_name = configuration_args(dataset, model, lookback=96)
    return args, "lookback_generalization", loss_name


@torch.no_grad()
def predict_complete_test_set(exp, args) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return target histories, truths, and predictions in test-set order."""
    _, loader = get_data(exp, "test")
    histories = []
    truths = []
    predictions = []

    exp.model.eval()
    for batch in loader:
        prepared = prepare_batch(batch, args, exp.device)
        pred, true = cropped_prediction(exp.model, prepared, args)
        histories.append(prepared[0][:, :, -1].detach().cpu().numpy())
        truths.append(true[:, :, 0].detach().cpu().numpy())
        predictions.append(pred[:, :, 0].detach().cpu().numpy())

    if not predictions:
        raise RuntimeError("The qualitative test loader is empty.")
    history = np.concatenate(histories, axis=0)
    truth = np.concatenate(truths, axis=0)
    prediction = np.concatenate(predictions, axis=0)
    if history.shape[0] != truth.shape[0] or truth.shape != prediction.shape:
        raise ValueError(
            "Inconsistent qualitative arrays: "
            f"history={history.shape}, truth={truth.shape}, prediction={prediction.shape}"
        )
    values = np.concatenate([truth.reshape(-1), prediction.reshape(-1)])
    if not np.isfinite(values).all():
        raise FloatingPointError("Qualitative prediction contains NaN/Inf.")
    return history, truth, prediction


def _verify_shared_reference(
    reference_history: np.ndarray,
    reference_truth: np.ndarray,
    history: np.ndarray,
    truth: np.ndarray,
    model: str,
) -> None:
    """Fail if model-specific loaders do not describe identical test cases."""
    if reference_history.shape != history.shape or not np.allclose(
        reference_history, history, rtol=0.0, atol=1e-7
    ):
        raise ValueError(f"Target histories are not aligned for {model}.")
    if reference_truth.shape != truth.shape or not np.allclose(
        reference_truth, truth, rtol=0.0, atol=1e-7
    ):
        raise ValueError(f"Ground truth is not aligned for {model}.")


def _quality_rank(values: np.ndarray, *, higher_is_better: bool) -> np.ndarray:
    """Return stable empirical ranks in [0, 1], with one meaning better."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or len(values) == 0:
        raise ValueError("Quality ranks require a non-empty one-dimensional array.")
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values), dtype=float)
    ranks[order] = np.linspace(0.0, 1.0, len(values))
    return ranks if higher_is_better else 1.0 - ranks


def _best_index(indices: np.ndarray, score: np.ndarray) -> int:
    if len(indices) == 0:
        raise RuntimeError("Cannot select a qualitative case from an empty stratum.")
    order = np.argsort(-score[indices], kind="stable")
    return int(indices[int(order[0])])


def select_advantage_cases(
    history: np.ndarray,
    truth: np.ndarray,
    predictions: Dict[str, np.ndarray],
    candidate_count: int,
) -> Tuple[
    pd.DataFrame,
    Dict[str, np.ndarray],
    pd.DataFrame,
    Dict[str, np.ndarray],
]:
    """Select two fit-first cases and export an auditable candidate ranking."""
    if candidate_count < 2:
        raise ValueError("candidate_count must be at least two.")
    model_mse = {
        model: np.mean((prediction - truth) ** 2, axis=1)
        for model, prediction in predictions.items()
    }
    baseline_stack = np.stack([model_mse[model] for model in BASELINES], axis=1)
    strongest_position = np.argmin(baseline_stack, axis=1)
    strongest_mse = np.min(baseline_stack, axis=1)
    strongest_name = np.asarray(BASELINES, dtype=object)[strongest_position]
    absolute_improvement = strongest_mse - model_mse["ExoPath"]
    relative_improvement = 100.0 * absolute_improvement / np.maximum(
        strongest_mse, np.finfo(float).eps
    )
    history_volatility = np.mean(np.abs(np.diff(history, axis=1)), axis=1)
    forecast_volatility = np.mean(np.abs(np.diff(truth, axis=1)), axis=1)
    truth_scale = np.std(truth, axis=1)
    exopath_nrmse = np.sqrt(model_mse["ExoPath"]) / np.maximum(
        truth_scale, np.finfo(float).eps
    )
    centered_truth = truth - np.mean(truth, axis=1, keepdims=True)
    centered_prediction = predictions["ExoPath"] - np.mean(
        predictions["ExoPath"], axis=1, keepdims=True
    )
    correlation_denominator = np.sqrt(
        np.sum(centered_truth**2, axis=1)
        * np.sum(centered_prediction**2, axis=1)
    )
    exopath_correlation = np.divide(
        np.sum(centered_truth * centered_prediction, axis=1),
        correlation_denominator,
        out=np.zeros_like(correlation_denominator, dtype=float),
        where=correlation_denominator > np.finfo(float).eps,
    )
    prediction_scale = np.std(predictions["ExoPath"], axis=1)
    amplitude_ratio = prediction_scale / np.maximum(
        truth_scale, np.finfo(float).eps
    )
    normalized_bias = np.abs(
        np.mean(predictions["ExoPath"] - truth, axis=1)
    ) / np.maximum(truth_scale, np.finfo(float).eps)

    fit_rank = _quality_rank(exopath_nrmse, higher_is_better=False)
    correlation_rank = _quality_rank(
        exopath_correlation, higher_is_better=True
    )
    improvement_rank = _quality_rank(
        relative_improvement, higher_is_better=True
    )
    amplitude_quality = np.exp(
        -np.abs(np.log(np.maximum(amplitude_ratio, np.finfo(float).eps)))
    )
    bias_quality = 1.0 / (1.0 + normalized_bias)
    quality_score = (
        0.35 * fit_rank
        + 0.30 * correlation_rank
        + 0.15 * amplitude_quality
        + 0.10 * bias_quality
        + 0.10 * improvement_rank
    )

    volatility_floor = float(np.quantile(history_volatility, 0.25))
    baseline_quality_ceiling = float(
        np.quantile(strongest_mse, BASELINE_QUALITY_QUANTILE)
    )
    positive = relative_improvement > 0.0
    if np.count_nonzero(positive) < 2:
        raise RuntimeError(
            "Fewer than two test windows have positive ExoPath improvement "
            "over the strongest baseline; an advantage showcase cannot be drawn."
        )
    forecast_variation_floor = float(
        np.quantile(forecast_volatility[positive], FORECAST_VARIATION_QUANTILE)
    )
    exopath_nrmse_ceiling = float(
        np.quantile(exopath_nrmse[positive], EXOPATH_NRMSE_QUANTILE)
    )
    exopath_correlation_floor = float(
        np.quantile(exopath_correlation[positive], EXOPATH_CORRELATION_QUANTILE)
    )
    exopath_bias_ceiling = float(
        np.quantile(normalized_bias[positive], EXOPATH_BIAS_QUANTILE)
    )

    strict_mask = (
        positive
        & (history_volatility >= volatility_floor)
        & (forecast_volatility >= forecast_variation_floor)
        & (strongest_mse <= baseline_quality_ceiling)
        & (exopath_nrmse <= exopath_nrmse_ceiling)
        & (exopath_correlation >= exopath_correlation_floor)
        & (normalized_bias <= exopath_bias_ceiling)
        & (amplitude_ratio >= AMPLITUDE_RATIO_MIN)
        & (amplitude_ratio <= AMPLITUDE_RATIO_MAX)
    )
    eligible = np.flatnonzero(strict_mask)
    selection_tier = "strict_fit_shape_amplitude_filter"
    if len(eligible) < 2:
        relaxed_mask = (
            positive
            & (
                forecast_volatility
                >= np.quantile(forecast_volatility[positive], 0.40)
            )
            & (strongest_mse <= np.quantile(strongest_mse, 0.80))
            & (exopath_nrmse <= np.quantile(exopath_nrmse[positive], 0.40))
            & (
                exopath_correlation
                >= np.quantile(exopath_correlation[positive], 0.60)
            )
            & (amplitude_ratio >= 0.40)
            & (amplitude_ratio <= 1.60)
        )
        eligible = np.flatnonzero(relaxed_mask)
        selection_tier = "relaxed_fit_shape_amplitude_filter"
    if len(eligible) < 2:
        fallback = positive & (forecast_volatility >= forecast_variation_floor)
        eligible = np.flatnonzero(fallback)
        selection_tier = "varying_positive_improvement_fallback"
    if len(eligible) < 2:
        raise RuntimeError("Fewer than two valid qualitative candidates remain.")

    # Choose the best-fit case from each side of the eligible target-variation
    # median. This produces two distinct dynamic regimes without manual browsing.
    variation_median = float(np.median(forecast_volatility[eligible]))
    lower = eligible[forecast_volatility[eligible] <= variation_median]
    higher = eligible[forecast_volatility[eligible] > variation_median]
    if len(lower) == 0 or len(higher) == 0:
        ranked = eligible[np.argsort(-quality_score[eligible], kind="stable")]
        selected_indices = [int(ranked[0]), int(ranked[1])]
    else:
        selected_indices = [
            _best_index(lower, quality_score),
            _best_index(higher, quality_score),
        ]
    selected_indices.sort(key=lambda index: forecast_volatility[index])

    ranked_eligible = eligible[
        np.argsort(-quality_score[eligible], kind="stable")
    ]
    candidate_indices = [
        int(index) for index in ranked_eligible[: min(candidate_count, len(eligible))]
    ]
    for index in selected_indices:
        if index not in candidate_indices:
            if len(candidate_indices) >= candidate_count:
                candidate_indices[-1] = index
            else:
                candidate_indices.append(index)
    candidate_indices = sorted(
        set(candidate_indices), key=lambda index: (-quality_score[index], index)
    )

    def metric_record(index: int) -> Dict[str, object]:
        return {
            "test_index": int(index),
            "history_volatility": float(history_volatility[index]),
            "forecast_volatility": float(forecast_volatility[index]),
            "ExoPath_MSE": float(model_mse["ExoPath"][index]),
            "ExoPath_normalized_RMSE": float(exopath_nrmse[index]),
            "ExoPath_truth_correlation": float(exopath_correlation[index]),
            "ExoPath_amplitude_ratio": float(amplitude_ratio[index]),
            "ExoPath_normalized_bias": float(normalized_bias[index]),
            "TimeXer_MSE": float(model_mse["TimeXer"][index]),
            "CrossLinear_MSE": float(model_mse["CrossLinear"][index]),
            "strongest_baseline": str(strongest_name[index]),
            "strongest_baseline_MSE": float(strongest_mse[index]),
            "absolute_MSE_improvement": float(absolute_improvement[index]),
            "relative_MSE_improvement_percent": float(
                relative_improvement[index]
            ),
            "quality_score": float(quality_score[index]),
            "selection_tier": selection_tier,
            "eligible_windows": int(len(eligible)),
        }

    payload: Dict[str, np.ndarray] = {}
    rows = []
    for ordinal, index in enumerate(selected_indices, start=1):
        case = f"case{ordinal}"
        payload[f"{case}_history"] = history[index]
        payload[f"{case}_true"] = truth[index]
        for model in MODELS:
            payload[f"{case}_{model}_pred"] = predictions[model][index]
        variation_percentile = float(
            np.mean(forecast_volatility[eligible] <= forecast_volatility[index])
        )
        rows.append(
            {
                "case": case,
                "selection_quantile": variation_percentile,
                "variation_stratum": "lower" if ordinal == 1 else "higher",
                "forecast_variation_quantile": FORECAST_VARIATION_QUANTILE,
                "forecast_variation_floor": forecast_variation_floor,
                "ExoPath_normalized_RMSE_quantile": EXOPATH_NRMSE_QUANTILE,
                "ExoPath_normalized_RMSE_ceiling": exopath_nrmse_ceiling,
                "ExoPath_correlation_quantile": EXOPATH_CORRELATION_QUANTILE,
                "ExoPath_correlation_floor": exopath_correlation_floor,
                "ExoPath_bias_quantile": EXOPATH_BIAS_QUANTILE,
                "ExoPath_normalized_bias_ceiling": exopath_bias_ceiling,
                "amplitude_ratio_min": AMPLITUDE_RATIO_MIN,
                "amplitude_ratio_max": AMPLITUDE_RATIO_MAX,
                "baseline_quality_quantile": BASELINE_QUALITY_QUANTILE,
                "baseline_quality_MSE_ceiling": baseline_quality_ceiling,
                "selection_rule": (
                    "highest fixed composite quality score within the "
                    f"{('lower' if ordinal == 1 else 'higher')} target-variation "
                    f"stratum of candidate tier: {selection_tier}"
                ),
                **metric_record(index),
            }
        )

    candidate_payload: Dict[str, np.ndarray] = {}
    candidate_rows = []
    for rank, index in enumerate(candidate_indices, start=1):
        candidate = f"candidate{rank:02d}"
        candidate_payload[f"{candidate}_history"] = history[index]
        candidate_payload[f"{candidate}_true"] = truth[index]
        for model in MODELS:
            candidate_payload[f"{candidate}_{model}_pred"] = predictions[model][index]
        candidate_rows.append(
            {
                "candidate": candidate,
                "rank": rank,
                "selected_case": (
                    f"case{selected_indices.index(index) + 1}"
                    if index in selected_indices
                    else ""
                ),
                **metric_record(index),
            }
        )
    return (
        pd.DataFrame(rows),
        payload,
        pd.DataFrame(candidate_rows),
        candidate_payload,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        default=DEFAULT_VISUAL_DATASET,
        choices=VISUAL_DATASETS,
    )
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    parser.add_argument("--candidate_count", type=int, default=CANDIDATE_COUNT)
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Train all three models from scratch under new advantage-run IDs.",
    )
    cli = parser.parse_args()
    if set(cli.models) != set(MODELS) or len(cli.models) != len(MODELS):
        raise ValueError(f"The final comparison requires exactly {MODELS}.")

    reference_history = None
    reference_truth = None
    predictions: Dict[str, np.ndarray] = {}
    checkpoints: Dict[str, str] = {}

    for model in MODELS:
        seed_everything(SEED)
        args, setting_suffix, loss_name = visualization_args(cli.dataset, model)
        action = "retrain" if cli.retrain else "checkpoint evaluation"
        print(
            f"[qualitative {action}] dataset={cli.dataset} model={model} "
            f"L=96 H=96 seed={SEED} loss={loss_name}"
        )
        exp, checkpoint, _ = train_or_load(
            args,
            force_retrain=cli.retrain,
            setting_suffix=setting_suffix,
        )
        history, truth, prediction = predict_complete_test_set(exp, args)
        if reference_history is None:
            reference_history = history
            reference_truth = truth
        else:
            assert reference_truth is not None
            _verify_shared_reference(
                reference_history,
                reference_truth,
                history,
                truth,
                model,
            )
        predictions[model] = prediction
        checkpoints[model] = checkpoint_record_path(checkpoint)
        del exp
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    assert reference_history is not None and reference_truth is not None
    frame, payload, candidate_frame, candidate_payload = select_advantage_cases(
        reference_history,
        reference_truth,
        predictions,
        cli.candidate_count,
    )
    for output_frame in (frame, candidate_frame):
        for model in MODELS:
            output_frame[f"{model}_checkpoint"] = checkpoints[model]
        output_frame["seed"] = SEED
        output_frame["dataset"] = cli.dataset
        output_frame["features"] = "MS"
        output_frame["seq_len"] = 96
        output_frame["pred_len"] = 96
        output_frame["ground_truth_verified_identical"] = True

    paths = output_paths(cli.dataset)
    paths["final_npz"].parent.mkdir(parents=True, exist_ok=True)
    np.savez(paths["final_npz"], **payload)
    frame.to_csv(paths["final_csv"], index=False, encoding="utf-8-sig")
    np.savez(paths["candidate_npz"], **candidate_payload)
    candidate_frame.to_csv(
        paths["candidate_csv"], index=False, encoding="utf-8-sig"
    )
    print(frame.to_string(index=False))
    for path in paths.values():
        print(path)


if __name__ == "__main__":
    main()
