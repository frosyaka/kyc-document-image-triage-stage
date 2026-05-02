import pandas as pd
import pytest

from src.inference.router import (
    AUTO_PROCESS,
    MANUAL_REVIEW,
    RouterConfig,
    add_routing_columns,
    compute_routing_metrics,
    route_prediction,
)


def _good_quality_features():
    return {
        "blur_score": 100.0,
        "brightness_mean": 120.0,
        "brightness_std": 40.0,
    }


def test_router_low_confidence_goes_to_manual_review():
    config = RouterConfig(min_confidence=0.70)

    route, reason = route_prediction(
        confidence=0.40,
        quality_features=_good_quality_features(),
        config=config,
    )

    assert route == MANUAL_REVIEW
    assert reason == "low_model_confidence"


def test_router_high_confidence_good_quality_auto_accepts():
    config = RouterConfig(min_confidence=0.70)

    route, reason = route_prediction(
        confidence=0.95,
        quality_features=_good_quality_features(),
        config=config,
    )

    assert route == AUTO_PROCESS
    assert reason == "accepted"


def test_router_low_blur_goes_to_manual_review():
    config = RouterConfig(min_blur_score=50.0)

    features = _good_quality_features()
    features["blur_score"] = 1.0

    route, reason = route_prediction(
        confidence=0.95,
        quality_features=features,
        config=config,
    )

    assert route == MANUAL_REVIEW
    assert reason == "low_image_sharpness"


def test_router_dark_image_goes_to_manual_review():
    config = RouterConfig(min_brightness=30.0)

    features = _good_quality_features()
    features["brightness_mean"] = 5.0

    route, reason = route_prediction(
        confidence=0.95,
        quality_features=features,
        config=config,
    )

    assert route == MANUAL_REVIEW
    assert reason == "too_dark"


def test_router_bright_image_goes_to_manual_review():
    config = RouterConfig(max_brightness=235.0)

    features = _good_quality_features()
    features["brightness_mean"] = 250.0

    route, reason = route_prediction(
        confidence=0.95,
        quality_features=features,
        config=config,
    )

    assert route == MANUAL_REVIEW
    assert reason == "too_bright"


def test_router_low_contrast_goes_to_manual_review():
    config = RouterConfig(min_contrast=10.0)

    features = _good_quality_features()
    features["brightness_std"] = 1.0

    route, reason = route_prediction(
        confidence=0.95,
        quality_features=features,
        config=config,
    )

    assert route == MANUAL_REVIEW
    assert reason == "low_contrast"


def test_add_routing_columns():
    predictions_df = pd.DataFrame(
        {
            "experiment_id": ["exp", "exp"],
            "sample_id": ["s1", "s2"],
            "split": ["test", "test"],
            "true_label": ["A", "B"],
            "predicted_label": ["A", "A"],
            "confidence": [0.95, 0.30],
            "is_correct": [1, 0],
            "blur_score": [100.0, 100.0],
            "brightness_mean": [120.0, 120.0],
            "brightness_std": [40.0, 40.0],
        }
    )

    routed_df = add_routing_columns(
        predictions_df=predictions_df,
        config=RouterConfig(min_confidence=0.70),
    )

    assert routed_df["route"].tolist() == [AUTO_PROCESS, MANUAL_REVIEW]
    assert routed_df["route_reason"].tolist() == ["accepted", "low_model_confidence"]


def test_add_routing_columns_rejects_missing_required_columns():
    predictions_df = pd.DataFrame(
        {
            "confidence": [0.95],
            "blur_score": [100.0],
        }
    )

    with pytest.raises(ValueError):
        add_routing_columns(
            predictions_df=predictions_df,
            config=RouterConfig(),
        )


def test_compute_routing_metrics():
    predictions_df = pd.DataFrame(
        {
            "route": [
                AUTO_PROCESS,
                AUTO_PROCESS,
                MANUAL_REVIEW,
                MANUAL_REVIEW,
            ],
            "route_reason": [
                "accepted",
                "accepted",
                "low_model_confidence",
                "too_dark",
            ],
            "is_correct": [1, 0, 1, 0],
        }
    )

    metrics = compute_routing_metrics(predictions_df)

    assert metrics["num_samples"] == 4
    assert metrics["coverage"] == 0.5
    assert metrics["manual_review_rate"] == 0.5
    assert metrics["accepted_accuracy"] == 0.5
    assert metrics["error_rate_after_routing"] == 0.5
    assert metrics["overall_accuracy"] == 0.5
    assert metrics["auto_process_count"] == 2
    assert metrics["manual_review_count"] == 2
    assert metrics["route_counts"][AUTO_PROCESS] == 2
    assert metrics["route_counts"][MANUAL_REVIEW] == 2
    assert metrics["route_reason_counts"]["accepted"] == 2


def test_compute_routing_metrics_no_auto_process():
    predictions_df = pd.DataFrame(
        {
            "route": [MANUAL_REVIEW, MANUAL_REVIEW],
            "route_reason": ["low_model_confidence", "too_dark"],
            "is_correct": [1, 0],
        }
    )

    metrics = compute_routing_metrics(predictions_df)

    assert metrics["coverage"] == 0.0
    assert metrics["manual_review_rate"] == 1.0
    assert metrics["accepted_accuracy"] is None
    assert metrics["error_rate_after_routing"] is None


def test_router_config_from_dicts():
    config = RouterConfig.from_dicts(
        routing_config={"min_confidence": 0.8},
        quality_config={
            "min_blur_score": 70.0,
            "min_brightness": 40.0,
            "max_brightness": 220.0,
            "min_contrast": 15.0,
        },
    )

    assert config.min_confidence == 0.8
    assert config.min_blur_score == 70.0
    assert config.min_brightness == 40.0
    assert config.max_brightness == 220.0
    assert config.min_contrast == 15.0

from src.inference.router import compute_threshold_routing_table


def test_compute_threshold_routing_table():
    predictions_df = pd.DataFrame(
        {
            "confidence": [0.95, 0.75, 0.55, 0.35],
            "is_correct": [1, 1, 0, 0],
            "blur_score": [100.0, 100.0, 100.0, 100.0],
            "brightness_mean": [120.0, 120.0, 120.0, 120.0],
            "brightness_std": [40.0, 40.0, 40.0, 40.0],
        }
    )

    table = compute_threshold_routing_table(
        predictions_df=predictions_df,
        thresholds=[0.50, 0.70, 0.90],
        base_config=RouterConfig(
            min_confidence=0.70,
            min_blur_score=50.0,
            min_brightness=30.0,
            max_brightness=235.0,
            min_contrast=10.0,
        ),
    )

    assert table["min_confidence"].tolist() == [0.50, 0.70, 0.90]
    assert table["coverage"].tolist() == [0.75, 0.5, 0.25]
    assert table["manual_review_rate"].tolist() == [0.25, 0.5, 0.75]
    assert table["auto_process_count"].tolist() == [3, 2, 1]
    assert table["manual_review_count"].tolist() == [1, 2, 3]