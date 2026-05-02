import numpy as np
import pandas as pd
import pytest

from src.evaluation.statistical_tests import (
    align_prediction_dataframes,
    bootstrap_macro_f1_difference,
    bootstrap_routing_metrics,
    mcnemar_test,
)


def test_bootstrap_macro_f1_difference_returns_ci():
    y_true = ["A", "A", "B", "B", "C", "C"]
    y_pred_a = ["A", "A", "B", "B", "C", "A"]
    y_pred_b = ["A", "B", "B", "A", "C", "A"]

    result = bootstrap_macro_f1_difference(
        y_true=y_true,
        y_pred_a=y_pred_a,
        y_pred_b=y_pred_b,
        n_bootstrap=50,
        seed=42,
    )

    assert result["n_samples"] == 6
    assert result["n_bootstrap"] == 50
    assert "delta_observed" in result
    assert "ci_low" in result
    assert "ci_high" in result
    assert result["ci_low"] <= result["ci_high"]
    assert 0.0 <= result["p_value"] <= 1.0


def test_mcnemar_test_counts_disagreements():
    y_true = ["A", "B", "C", "D"]
    y_pred_a = ["A", "B", "C", "A"]
    y_pred_b = ["A", "A", "C", "D"]

    result = mcnemar_test(
        y_true=y_true,
        y_pred_a=y_pred_a,
        y_pred_b=y_pred_b,
        exact=True,
    )

    assert result["n_samples"] == 4
    assert result["both_correct"] == 2
    assert result["a_correct_b_wrong"] == 1
    assert result["a_wrong_b_correct"] == 1
    assert result["both_wrong"] == 0
    assert 0.0 <= result["p_value"] <= 1.0


def test_bootstrap_routing_metrics_returns_threshold_rows():
    predictions_df = pd.DataFrame(
        {
            "confidence": [0.95, 0.75, 0.55, 0.35],
            "is_correct": [1, 1, 0, 0],
            "blur_score": [100.0, 100.0, 100.0, 100.0],
            "brightness_mean": [120.0, 120.0, 120.0, 120.0],
            "brightness_std": [40.0, 40.0, 40.0, 40.0],
        }
    )

    result = bootstrap_routing_metrics(
        predictions_df=predictions_df,
        threshold_values=[0.50, 0.70],
        n_bootstrap=20,
        seed=42,
    )

    assert result["min_confidence"].tolist() == [0.50, 0.70]
    assert result.shape[0] == 2

    expected_columns = {
        "coverage_mean",
        "coverage_ci_low",
        "coverage_ci_high",
        "manual_review_rate_mean",
        "accepted_accuracy_mean",
        "error_rate_after_routing_mean",
    }

    assert expected_columns.issubset(set(result.columns))


def test_align_prediction_dataframes():
    predictions_a = pd.DataFrame(
        {
            "sample_id": ["s1", "s2"],
            "true_label": ["A", "B"],
            "predicted_label": ["A", "A"],
        }
    )
    predictions_b = pd.DataFrame(
        {
            "sample_id": ["s2", "s1"],
            "true_label": ["B", "A"],
            "predicted_label": ["B", "A"],
        }
    )

    aligned = align_prediction_dataframes(predictions_a, predictions_b)

    assert aligned.shape[0] == 2
    assert "predicted_label_a" in aligned.columns
    assert "predicted_label_b" in aligned.columns


def test_align_prediction_dataframes_rejects_label_mismatch():
    predictions_a = pd.DataFrame(
        {
            "sample_id": ["s1"],
            "true_label": ["A"],
            "predicted_label": ["A"],
        }
    )
    predictions_b = pd.DataFrame(
        {
            "sample_id": ["s1"],
            "true_label": ["B"],
            "predicted_label": ["B"],
        }
    )

    with pytest.raises(ValueError):
        align_prediction_dataframes(predictions_a, predictions_b)


def test_bootstrap_macro_f1_difference_rejects_empty_input():
    with pytest.raises(ValueError):
        bootstrap_macro_f1_difference([], [], [], n_bootstrap=10)


def test_bootstrap_routing_metrics_rejects_missing_columns():
    predictions_df = pd.DataFrame({"confidence": [0.9]})

    with pytest.raises(ValueError):
        bootstrap_routing_metrics(predictions_df, n_bootstrap=10)
