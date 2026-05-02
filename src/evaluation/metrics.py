from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_recall_fscore_support,
)


def compute_top_k_accuracy(
    y_true: Sequence[int],
    probabilities: np.ndarray,
    k: int = 2,
) -> float:
    """
    Compute top-k accuracy from class probabilities.

    Args:
        y_true: True integer labels.
        probabilities: Array of shape (n_samples, n_classes).
        k: Number of top predictions to consider.

    Returns:
        Top-k accuracy.
    """
    y_true_array = np.asarray(y_true, dtype=np.int64)
    probabilities_array = np.asarray(probabilities)

    if probabilities_array.ndim != 2:
        raise ValueError(
            f"probabilities must be 2D, got shape {probabilities_array.shape}"
        )

    if len(y_true_array) != probabilities_array.shape[0]:
        raise ValueError(
            "y_true and probabilities must have the same number of samples."
        )

    if probabilities_array.shape[0] == 0:
        raise ValueError("Cannot compute top-k accuracy on empty inputs.")

    if k <= 0:
        raise ValueError(f"k must be positive, got {k}.")

    k = min(k, probabilities_array.shape[1])

    top_k_predictions = np.argsort(probabilities_array, axis=1)[:, -k:]
    correct = [
        true_label in top_k_predictions[row_index]
        for row_index, true_label in enumerate(y_true_array)
    ]

    return float(np.mean(correct))


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    probabilities: Optional[np.ndarray] = None,
) -> dict[str, Optional[float]]:
    """
    Compute main classification metrics.

    Main project metric:
    - macro_f1
    """
    if len(y_true) == 0:
        raise ValueError("Cannot compute metrics on empty y_true.")

    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length.")

    metrics: dict[str, Optional[float]] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "top2_accuracy": None,
    }

    if probabilities is not None:
        metrics["top2_accuracy"] = compute_top_k_accuracy(
            y_true=y_true,
            probabilities=probabilities,
            k=2,
        )

    return metrics


def build_classification_report_df(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: Sequence[str],
) -> pd.DataFrame:
    """
    Build per-class classification report DataFrame.

    Output columns:
    - class_name
    - precision
    - recall
    - f1
    - support
    """
    labels = list(range(len(class_names)))

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        zero_division=0,
    )

    return pd.DataFrame(
        {
            "class_name": list(class_names),
            "precision": precision.astype(float),
            "recall": recall.astype(float),
            "f1": f1.astype(float),
            "support": support.astype(int),
        }
    )


def build_sklearn_classification_report_df(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: Sequence[str],
) -> pd.DataFrame:
    """
    Build sklearn-style classification_report DataFrame.

    This is useful for manual inspection because it includes macro avg,
    weighted avg, and accuracy rows.
    """
    labels = list(range(len(class_names)))

    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=list(class_names),
        output_dict=True,
        zero_division=0,
    )

    return pd.DataFrame(report).transpose().reset_index(names="label")


def build_predictions_dataframe(
    experiment_id: str,
    split: str,
    sample_ids: Sequence[str],
    y_true: Sequence[int],
    y_pred: Sequence[int],
    probabilities: np.ndarray,
    class_names: Sequence[str],
    quality_features: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Build predictions DataFrame with the canonical project columns.

    Required output columns:
    - experiment_id
    - sample_id
    - split
    - true_label
    - predicted_label
    - confidence
    - is_correct
    - blur_score
    - brightness_mean
    - brightness_std
    - route
    - route_reason
    """
    if len(sample_ids) != len(y_true) or len(y_true) != len(y_pred):
        raise ValueError("sample_ids, y_true and y_pred must have the same length.")

    probabilities_array = np.asarray(probabilities)

    if probabilities_array.ndim != 2:
        raise ValueError(
            f"probabilities must be 2D, got shape {probabilities_array.shape}"
        )

    if probabilities_array.shape[0] != len(y_true):
        raise ValueError(
            "probabilities and y_true must have the same number of samples."
        )

    confidence = probabilities_array.max(axis=1)

    idx_to_class = {index: class_name for index, class_name in enumerate(class_names)}

    predictions_df = pd.DataFrame(
        {
            "experiment_id": experiment_id,
            "sample_id": list(sample_ids),
            "split": split,
            "true_label": [idx_to_class[int(label)] for label in y_true],
            "predicted_label": [idx_to_class[int(label)] for label in y_pred],
            "confidence": confidence.astype(float),
            "is_correct": [
                int(int(true_label) == int(predicted_label))
                for true_label, predicted_label in zip(y_true, y_pred)
            ],
        }
    )

    if quality_features is not None:
        quality_subset = quality_features.copy()
        predictions_df = predictions_df.merge(
            quality_subset,
            on="sample_id",
            how="left",
        )

    for column in ["blur_score", "brightness_mean", "brightness_std"]:
        if column not in predictions_df.columns:
            predictions_df[column] = np.nan

    if "route" not in predictions_df.columns:
        predictions_df["route"] = None

    if "route_reason" not in predictions_df.columns:
        predictions_df["route_reason"] = None

    canonical_columns = [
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

    return predictions_df[canonical_columns]


# Backward-compatible aliases for older project scripts.
compute_metrics = compute_classification_metrics
get_classification_report_df = build_classification_report_df
