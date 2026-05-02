import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, f1_score

from src.evaluation.metrics import (
    build_classification_report_df,
    build_predictions_dataframe,
    compute_classification_metrics,
    compute_top_k_accuracy,
)


def test_metrics_match_sklearn():
    y_true = [0, 1, 1, 2, 2, 2]
    y_pred = [0, 1, 0, 2, 1, 2]

    metrics = compute_classification_metrics(y_true=y_true, y_pred=y_pred)

    assert metrics["accuracy"] == pytest.approx(accuracy_score(y_true, y_pred))
    assert metrics["macro_f1"] == pytest.approx(
        f1_score(y_true, y_pred, average="macro", zero_division=0)
    )
    assert metrics["weighted_f1"] == pytest.approx(
        f1_score(y_true, y_pred, average="weighted", zero_division=0)
    )


def test_top_k_accuracy():
    y_true = [0, 1, 2]
    probabilities = np.array(
        [
            [0.8, 0.1, 0.1],
            [0.4, 0.3, 0.3],
            [0.1, 0.6, 0.3],
        ]
    )

    top1 = compute_top_k_accuracy(y_true=y_true, probabilities=probabilities, k=1)
    top2 = compute_top_k_accuracy(y_true=y_true, probabilities=probabilities, k=2)

    assert top1 == pytest.approx(1 / 3)
    assert top2 == pytest.approx(2 / 3)


def test_classification_report_df_has_expected_columns():
    y_true = [0, 1, 1, 2]
    y_pred = [0, 1, 2, 2]
    class_names = ["A", "B", "C"]

    report_df = build_classification_report_df(
        y_true=y_true,
        y_pred=y_pred,
        class_names=class_names,
    )

    assert list(report_df.columns) == [
        "class_name",
        "precision",
        "recall",
        "f1",
        "support",
    ]
    assert report_df["class_name"].tolist() == class_names
    assert report_df.shape[0] == 3


def test_build_predictions_dataframe_with_quality_features():
    sample_ids = ["s1", "s2"]
    y_true = [0, 1]
    y_pred = [0, 0]
    probabilities = np.array(
        [
            [0.9, 0.1],
            [0.7, 0.3],
        ]
    )
    class_names = ["A", "B"]

    quality_df = pd.DataFrame(
        {
            "sample_id": ["s1", "s2"],
            "blur_score": [100.0, 80.0],
            "brightness_mean": [120.0, 130.0],
            "brightness_std": [40.0, 35.0],
        }
    )

    predictions_df = build_predictions_dataframe(
        experiment_id="unit_test",
        split="test",
        sample_ids=sample_ids,
        y_true=y_true,
        y_pred=y_pred,
        probabilities=probabilities,
        class_names=class_names,
        quality_features=quality_df,
    )

    assert list(predictions_df.columns) == [
        "experiment_id",
        "sample_id",
        "split",
        "true_label",
        "predicted_label",
        "confidence",
        "is_correct",
        "blur_score",
        "brightness_mean",
        "brightness_std",
        "route",
        "route_reason",
    ]

    assert predictions_df["experiment_id"].tolist() == ["unit_test", "unit_test"]
    assert predictions_df["true_label"].tolist() == ["A", "B"]
    assert predictions_df["predicted_label"].tolist() == ["A", "A"]
    assert predictions_df["confidence"].tolist() == pytest.approx([0.9, 0.7])
    assert predictions_df["is_correct"].tolist() == [1, 0]
    assert predictions_df["blur_score"].tolist() == pytest.approx([100.0, 80.0])


def test_build_predictions_dataframe_rejects_length_mismatch():
    with pytest.raises(ValueError):
        build_predictions_dataframe(
            experiment_id="bad",
            split="test",
            sample_ids=["s1"],
            y_true=[0, 1],
            y_pred=[0, 1],
            probabilities=np.array([[0.9, 0.1], [0.2, 0.8]]),
            class_names=["A", "B"],
        )
