from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from src.models.baselines import (
    HOGConfig,
    compute_quality_side_features,
    decision_scores_to_confidence,
    extract_hog_quality_features,
)


def test_hog_quality_feature_vector_is_numeric(tmp_path: Path) -> None:
    image_path = tmp_path / "doc.png"
    Image.new("RGB", (96, 128), color=(240, 240, 240)).save(image_path)

    features = extract_hog_quality_features(
        image_path,
        HOGConfig(resize_height=64, resize_width=64),
    )

    assert features.ndim == 1
    assert features.shape[0] > 4
    assert np.isfinite(features).all()


def test_quality_side_features_are_numeric() -> None:
    gray = np.full((32, 48), fill_value=128, dtype=np.uint8)
    features = compute_quality_side_features(gray)

    assert features.shape == (4,)
    assert np.isfinite(features).all()


def test_decision_scores_to_confidence_shape() -> None:
    scores = np.asarray([[1.0, 2.0, 0.5], [3.0, 1.0, 0.0]])
    confidence = decision_scores_to_confidence(scores)

    assert confidence.shape == (2,)
    assert np.all(confidence >= 0.0)
    assert np.all(confidence <= 1.0)
