from __future__ import annotations

from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from statsmodels.stats.contingency_tables import mcnemar

from src.inference.router import (
    RouterConfig,
    add_routing_columns,
    compute_routing_metrics,
)


def _as_numpy_array(values: Sequence[Any]) -> np.ndarray:
    return np.asarray(list(values))


def _validate_same_length(*arrays: Sequence[Any]) -> None:
    lengths = [len(array) for array in arrays]

    if not lengths:
        raise ValueError("At least one array is required.")

    if len(set(lengths)) != 1:
        raise ValueError(f"All arrays must have the same length, got {lengths}.")

    if lengths[0] == 0:
        raise ValueError("Input arrays must not be empty.")


def bootstrap_macro_f1_difference(
    y_true: Sequence[Any],
    y_pred_a: Sequence[Any],
    y_pred_b: Sequence[Any],
    n_bootstrap: int = 1000,
    seed: int = 42,
    confidence_level: float = 0.95,
) -> dict[str, float | int]:
    """
    Bootstrap confidence interval for Macro F1 difference.

    Delta definition:
        delta = macro_f1(model_a) - macro_f1(model_b)

    Returns:
    - macro_f1_a
    - macro_f1_b
    - delta_observed
    - delta_mean
    - ci_low
    - ci_high
    - p_value
    """
    _validate_same_length(y_true, y_pred_a, y_pred_b)

    if n_bootstrap <= 0:
        raise ValueError(f"n_bootstrap must be positive, got {n_bootstrap}.")

    if not 0 < confidence_level < 1:
        raise ValueError(
            f"confidence_level must be in (0, 1), got {confidence_level}."
        )

    y_true_array = _as_numpy_array(y_true)
    y_pred_a_array = _as_numpy_array(y_pred_a)
    y_pred_b_array = _as_numpy_array(y_pred_b)

    rng = np.random.default_rng(seed)
    n_samples = len(y_true_array)

    macro_f1_a = float(
        f1_score(y_true_array, y_pred_a_array, average="macro", zero_division=0)
    )
    macro_f1_b = float(
        f1_score(y_true_array, y_pred_b_array, average="macro", zero_division=0)
    )
    delta_observed = float(macro_f1_a - macro_f1_b)

    bootstrap_deltas = np.empty(n_bootstrap, dtype=np.float64)

    for bootstrap_index in range(n_bootstrap):
        indices = rng.integers(0, n_samples, size=n_samples)

        sample_true = y_true_array[indices]
        sample_pred_a = y_pred_a_array[indices]
        sample_pred_b = y_pred_b_array[indices]

        sample_f1_a = f1_score(
            sample_true,
            sample_pred_a,
            average="macro",
            zero_division=0,
        )
        sample_f1_b = f1_score(
            sample_true,
            sample_pred_b,
            average="macro",
            zero_division=0,
        )

        bootstrap_deltas[bootstrap_index] = float(sample_f1_a - sample_f1_b)

    alpha = 1.0 - confidence_level
    ci_low = float(np.percentile(bootstrap_deltas, 100 * alpha / 2))
    ci_high = float(np.percentile(bootstrap_deltas, 100 * (1 - alpha / 2)))
    delta_mean = float(np.mean(bootstrap_deltas))

    # Two-sided bootstrap sign p-value around zero.
    p_left = float(np.mean(bootstrap_deltas <= 0))
    p_right = float(np.mean(bootstrap_deltas >= 0))
    p_value = float(min(1.0, 2.0 * min(p_left, p_right)))

    return {
        "n_samples": int(n_samples),
        "n_bootstrap": int(n_bootstrap),
        "confidence_level": float(confidence_level),
        "macro_f1_a": macro_f1_a,
        "macro_f1_b": macro_f1_b,
        "delta_observed": delta_observed,
        "delta_mean": delta_mean,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_value": p_value,
    }


def mcnemar_test(
    y_true: Sequence[Any],
    y_pred_a: Sequence[Any],
    y_pred_b: Sequence[Any],
    exact: bool = True,
    correction: bool = True,
) -> dict[str, Any]:
    """
    McNemar test for paired correct/incorrect model outcomes.

    Contingency table layout:
        [[both_correct, a_correct_b_wrong],
         [a_wrong_b_correct, both_wrong]]

    b = a_correct_b_wrong
    c = a_wrong_b_correct
    """
    _validate_same_length(y_true, y_pred_a, y_pred_b)

    y_true_array = _as_numpy_array(y_true)
    y_pred_a_array = _as_numpy_array(y_pred_a)
    y_pred_b_array = _as_numpy_array(y_pred_b)

    correct_a = y_pred_a_array == y_true_array
    correct_b = y_pred_b_array == y_true_array

    both_correct = int(np.sum(correct_a & correct_b))
    a_correct_b_wrong = int(np.sum(correct_a & ~correct_b))
    a_wrong_b_correct = int(np.sum(~correct_a & correct_b))
    both_wrong = int(np.sum(~correct_a & ~correct_b))

    table = np.array(
        [
            [both_correct, a_correct_b_wrong],
            [a_wrong_b_correct, both_wrong],
        ],
        dtype=int,
    )

    result = mcnemar(
        table,
        exact=exact,
        correction=correction,
    )

    statistic = result.statistic
    statistic_value = float(statistic) if statistic is not None else float("nan")

    return {
        "n_samples": int(len(y_true_array)),
        "table": table.tolist(),
        "both_correct": both_correct,
        "a_correct_b_wrong": a_correct_b_wrong,
        "a_wrong_b_correct": a_wrong_b_correct,
        "both_wrong": both_wrong,
        "statistic": statistic_value,
        "p_value": float(result.pvalue),
        "exact": bool(exact),
        "correction": bool(correction),
    }


def _mean_ci(values: list[float], confidence_level: float) -> tuple[float, float, float]:
    array = np.asarray(values, dtype=np.float64)
    array = array[~np.isnan(array)]

    if array.size == 0:
        return float("nan"), float("nan"), float("nan")

    alpha = 1.0 - confidence_level

    return (
        float(np.mean(array)),
        float(np.percentile(array, 100 * alpha / 2)),
        float(np.percentile(array, 100 * (1 - alpha / 2))),
    )


def bootstrap_routing_metrics(
    predictions_df: pd.DataFrame,
    threshold_values: Iterable[float] = (0.50, 0.60, 0.70, 0.80, 0.90),
    n_bootstrap: int = 1000,
    seed: int = 42,
    confidence_level: float = 0.95,
    base_config: RouterConfig | None = None,
) -> pd.DataFrame:
    """
    Bootstrap CI for routing metrics over confidence thresholds.

    Required columns:
    - confidence
    - is_correct
    - blur_score
    - brightness_mean
    - brightness_std

    Returns one row per threshold with mean and CI columns.
    """
    required_columns = {
        "confidence",
        "is_correct",
        "blur_score",
        "brightness_mean",
        "brightness_std",
    }
    missing_columns = required_columns - set(predictions_df.columns)

    if missing_columns:
        raise ValueError(
            f"predictions_df is missing required columns: {sorted(missing_columns)}"
        )

    if len(predictions_df) == 0:
        raise ValueError("predictions_df must not be empty.")

    if n_bootstrap <= 0:
        raise ValueError(f"n_bootstrap must be positive, got {n_bootstrap}.")

    if not 0 < confidence_level < 1:
        raise ValueError(
            f"confidence_level must be in (0, 1), got {confidence_level}."
        )

    base_config = base_config or RouterConfig()
    rng = np.random.default_rng(seed)

    predictions_df = predictions_df.reset_index(drop=True)
    n_samples = len(predictions_df)

    rows: list[dict[str, Any]] = []

    for threshold in threshold_values:
        threshold = float(threshold)

        threshold_config = RouterConfig(
            min_confidence=threshold,
            min_blur_score=base_config.min_blur_score,
            min_brightness=base_config.min_brightness,
            max_brightness=base_config.max_brightness,
            min_contrast=base_config.min_contrast,
        )

        coverage_values: list[float] = []
        manual_review_rate_values: list[float] = []
        accepted_accuracy_values: list[float] = []
        error_rate_values: list[float] = []

        for _ in range(n_bootstrap):
            indices = rng.integers(0, n_samples, size=n_samples)
            sample_df = predictions_df.iloc[indices].copy()

            routed_df = add_routing_columns(
                predictions_df=sample_df,
                config=threshold_config,
            )
            metrics = compute_routing_metrics(routed_df)

            coverage_values.append(float(metrics["coverage"]))
            manual_review_rate_values.append(float(metrics["manual_review_rate"]))

            accepted_accuracy = metrics["accepted_accuracy"]
            error_rate_after_routing = metrics["error_rate_after_routing"]

            accepted_accuracy_values.append(
                float(accepted_accuracy)
                if accepted_accuracy is not None
                else float("nan")
            )
            error_rate_values.append(
                float(error_rate_after_routing)
                if error_rate_after_routing is not None
                else float("nan")
            )

        coverage_mean, coverage_ci_low, coverage_ci_high = _mean_ci(
            coverage_values,
            confidence_level,
        )
        review_mean, review_ci_low, review_ci_high = _mean_ci(
            manual_review_rate_values,
            confidence_level,
        )
        accepted_mean, accepted_ci_low, accepted_ci_high = _mean_ci(
            accepted_accuracy_values,
            confidence_level,
        )
        error_mean, error_ci_low, error_ci_high = _mean_ci(
            error_rate_values,
            confidence_level,
        )

        rows.append(
            {
                "min_confidence": threshold,
                "n_samples": int(n_samples),
                "n_bootstrap": int(n_bootstrap),
                "confidence_level": float(confidence_level),
                "coverage_mean": coverage_mean,
                "coverage_ci_low": coverage_ci_low,
                "coverage_ci_high": coverage_ci_high,
                "manual_review_rate_mean": review_mean,
                "manual_review_rate_ci_low": review_ci_low,
                "manual_review_rate_ci_high": review_ci_high,
                "accepted_accuracy_mean": accepted_mean,
                "accepted_accuracy_ci_low": accepted_ci_low,
                "accepted_accuracy_ci_high": accepted_ci_high,
                "error_rate_after_routing_mean": error_mean,
                "error_rate_after_routing_ci_low": error_ci_low,
                "error_rate_after_routing_ci_high": error_ci_high,
            }
        )

    return pd.DataFrame(rows)


def align_prediction_dataframes(
    predictions_a: pd.DataFrame,
    predictions_b: pd.DataFrame,
    suffix_a: str = "_a",
    suffix_b: str = "_b",
) -> pd.DataFrame:
    """
    Align two prediction CSV DataFrames by sample_id.

    Required columns:
    - sample_id
    - true_label
    - predicted_label
    """
    required_columns = {"sample_id", "true_label", "predicted_label"}

    missing_a = required_columns - set(predictions_a.columns)
    missing_b = required_columns - set(predictions_b.columns)

    if missing_a:
        raise ValueError(f"predictions_a missing columns: {sorted(missing_a)}")

    if missing_b:
        raise ValueError(f"predictions_b missing columns: {sorted(missing_b)}")

    aligned = predictions_a.merge(
        predictions_b,
        on="sample_id",
        how="inner",
        suffixes=(suffix_a, suffix_b),
        validate="one_to_one",
    )

    if aligned.empty:
        raise ValueError("No overlapping sample_id values between prediction files.")

    true_a = aligned[f"true_label{suffix_a}"].astype(str)
    true_b = aligned[f"true_label{suffix_b}"].astype(str)

    if not true_a.equals(true_b):
        mismatch_count = int((true_a != true_b).sum())
        raise ValueError(
            f"Aligned predictions have mismatched true labels: {mismatch_count} rows."
        )

    return aligned
