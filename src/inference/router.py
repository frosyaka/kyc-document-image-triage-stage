from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.data.quality import is_low_quality


AUTO_PROCESS = "auto_process"
MANUAL_REVIEW = "manual_review"

ACCEPTED = "accepted"
LOW_IMAGE_SHARPNESS = "low_image_sharpness"
TOO_DARK = "too_dark"
TOO_BRIGHT = "too_bright"
LOW_CONTRAST = "low_contrast"
LOW_MODEL_CONFIDENCE = "low_model_confidence"


@dataclass(frozen=True)
class RouterConfig:
    """
    Configuration for manual review routing.

    Thresholds:
    - min_confidence: minimum model confidence for auto-processing
    - min_blur_score: minimum Laplacian variance
    - min_brightness: lower brightness bound
    - max_brightness: upper brightness bound
    - min_contrast: minimum grayscale std
    """
    min_confidence: float = 0.70
    min_blur_score: float = 50.0
    min_brightness: float = 30.0
    max_brightness: float = 235.0
    min_contrast: float = 10.0

    @classmethod
    def from_dicts(
        cls,
        routing_config: Optional[dict[str, Any]] = None,
        quality_config: Optional[dict[str, Any]] = None,
    ) -> "RouterConfig":
        routing_config = routing_config or {}
        quality_config = quality_config or {}

        return cls(
            min_confidence=float(routing_config.get("min_confidence", 0.70)),
            min_blur_score=float(quality_config.get("min_blur_score", 50.0)),
            min_brightness=float(quality_config.get("min_brightness", 30.0)),
            max_brightness=float(quality_config.get("max_brightness", 235.0)),
            min_contrast=float(quality_config.get("min_contrast", 10.0)),
        )

    def to_dict(self) -> dict[str, float]:
        return {
            "min_confidence": float(self.min_confidence),
            "min_blur_score": float(self.min_blur_score),
            "min_brightness": float(self.min_brightness),
            "max_brightness": float(self.max_brightness),
            "min_contrast": float(self.min_contrast),
        }


def route_prediction(
    confidence: float,
    quality_features: dict[str, Any],
    config: RouterConfig,
) -> tuple[str, str]:
    """
    Route one prediction into auto_process or manual_review.

    Quality checks run before confidence checks.
    """
    low_quality, quality_reason = is_low_quality(
        features=quality_features,
        config=config,
    )

    if low_quality:
        return MANUAL_REVIEW, quality_reason

    if float(confidence) < float(config.min_confidence):
        return MANUAL_REVIEW, LOW_MODEL_CONFIDENCE

    return AUTO_PROCESS, ACCEPTED


def add_routing_columns(
    predictions_df: pd.DataFrame,
    config: RouterConfig,
) -> pd.DataFrame:
    """
    Add route and route_reason columns to predictions DataFrame.

    Required columns:
    - confidence
    - blur_score
    - brightness_mean
    - brightness_std
    """
    required_columns = {
        "confidence",
        "blur_score",
        "brightness_mean",
        "brightness_std",
    }
    missing_columns = required_columns - set(predictions_df.columns)

    if missing_columns:
        raise ValueError(
            f"Predictions DataFrame is missing required routing columns: "
            f"{sorted(missing_columns)}"
        )

    routed_df = predictions_df.copy()

    routes: list[str] = []
    route_reasons: list[str] = []

    for _, row in routed_df.iterrows():
        quality_features = {
            "blur_score": row["blur_score"],
            "brightness_mean": row["brightness_mean"],
            "brightness_std": row["brightness_std"],
        }

        route, reason = route_prediction(
            confidence=float(row["confidence"]),
            quality_features=quality_features,
            config=config,
        )

        routes.append(route)
        route_reasons.append(reason)

    routed_df["route"] = routes
    routed_df["route_reason"] = route_reasons

    return routed_df


def compute_routing_metrics(predictions_df: pd.DataFrame) -> dict[str, Any]:
    """
    Compute routing metrics.

    Required columns:
    - route
    - route_reason
    - is_correct

    Metrics:
    - coverage: fraction routed to auto_process
    - manual_review_rate: fraction routed to manual_review
    - accepted_accuracy: accuracy among auto_process samples
    - error_rate_after_routing: 1 - accepted_accuracy
    """
    required_columns = {"route", "route_reason", "is_correct"}
    missing_columns = required_columns - set(predictions_df.columns)

    if missing_columns:
        raise ValueError(
            f"Predictions DataFrame is missing required routing metric columns: "
            f"{sorted(missing_columns)}"
        )

    total = int(len(predictions_df))

    if total == 0:
        raise ValueError("Cannot compute routing metrics on empty predictions_df.")

    route_counts = {
        str(key): int(value)
        for key, value in predictions_df["route"].value_counts(dropna=False).items()
    }
    route_reason_counts = {
        str(key): int(value)
        for key, value in predictions_df["route_reason"]
        .value_counts(dropna=False)
        .items()
    }

    accepted_df = predictions_df[predictions_df["route"] == AUTO_PROCESS]
    manual_review_df = predictions_df[predictions_df["route"] == MANUAL_REVIEW]

    accepted_count = int(len(accepted_df))
    manual_review_count = int(len(manual_review_df))

    coverage = accepted_count / total
    manual_review_rate = manual_review_count / total

    if accepted_count > 0:
        accepted_accuracy = float(accepted_df["is_correct"].astype(int).mean())
        error_rate_after_routing = float(1.0 - accepted_accuracy)
    else:
        accepted_accuracy = None
        error_rate_after_routing = None

    overall_accuracy = float(predictions_df["is_correct"].astype(int).mean())

    return {
        "num_samples": total,
        "coverage": float(coverage),
        "manual_review_rate": float(manual_review_rate),
        "accepted_accuracy": accepted_accuracy,
        "error_rate_after_routing": error_rate_after_routing,
        "overall_accuracy": overall_accuracy,
        "auto_process_count": accepted_count,
        "manual_review_count": manual_review_count,
        "route_counts": route_counts,
        "route_reason_counts": route_reason_counts,
    }
    
def compute_threshold_routing_table(
    predictions_df: pd.DataFrame,
    thresholds: list[float] | tuple[float, ...] = (0.50, 0.60, 0.70, 0.80, 0.90),
    base_config: RouterConfig | None = None,
) -> pd.DataFrame:
    """
    Compute routing metrics for multiple confidence thresholds.

    Quality thresholds stay fixed. Only min_confidence changes.
    """
    base_config = base_config or RouterConfig()

    rows: list[dict[str, Any]] = []

    for threshold in thresholds:
        threshold_config = RouterConfig(
            min_confidence=float(threshold),
            min_blur_score=base_config.min_blur_score,
            min_brightness=base_config.min_brightness,
            max_brightness=base_config.max_brightness,
            min_contrast=base_config.min_contrast,
        )

        routed_df = add_routing_columns(
            predictions_df=predictions_df,
            config=threshold_config,
        )

        metrics = compute_routing_metrics(routed_df)

        rows.append(
            {
                "min_confidence": float(threshold),
                "num_samples": metrics["num_samples"],
                "coverage": metrics["coverage"],
                "manual_review_rate": metrics["manual_review_rate"],
                "accepted_accuracy": metrics["accepted_accuracy"],
                "error_rate_after_routing": metrics["error_rate_after_routing"],
                "overall_accuracy": metrics["overall_accuracy"],
                "auto_process_count": metrics["auto_process_count"],
                "manual_review_count": metrics["manual_review_count"],
            }
        )

    return pd.DataFrame(rows)
