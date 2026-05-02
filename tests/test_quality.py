import numpy as np
from PIL import Image

from src.data.quality import (
    compute_aspect_ratio,
    compute_blur_score,
    compute_brightness_stats,
    compute_quality_features,
    compute_resolution,
    is_low_quality,
)


def test_quality_features_are_numeric(tmp_path):
    image_path = tmp_path / "document.png"

    image = Image.new("RGB", (120, 80), color=(180, 180, 180))
    image.save(image_path)

    features = compute_quality_features(image_path)

    assert isinstance(features["blur_score"], float)
    assert isinstance(features["brightness_mean"], float)
    assert isinstance(features["brightness_std"], float)
    assert isinstance(features["width"], int)
    assert isinstance(features["height"], int)
    assert isinstance(features["aspect_ratio"], float)

    assert features["width"] == 120
    assert features["height"] == 80
    assert features["aspect_ratio"] == 1.5


def test_compute_resolution_and_aspect_ratio_from_pil():
    image = Image.new("RGB", (200, 100), color=(255, 255, 255))

    width, height = compute_resolution(image)
    aspect_ratio = compute_aspect_ratio(image)

    assert width == 200
    assert height == 100
    assert aspect_ratio == 2.0


def test_compute_brightness_stats_for_dark_image():
    image = Image.new("RGB", (64, 64), color=(10, 10, 10))

    brightness_mean, brightness_std = compute_brightness_stats(image)

    assert brightness_mean == 10.0
    assert brightness_std == 0.0


def test_compute_blur_score_returns_float():
    array = np.zeros((64, 64, 3), dtype=np.uint8)
    array[16:48, 16:48] = 255

    blur_score = compute_blur_score(array)

    assert isinstance(blur_score, float)
    assert blur_score >= 0.0


def test_is_low_quality_low_blur():
    features = {
        "blur_score": 1.0,
        "brightness_mean": 120.0,
        "brightness_std": 40.0,
    }
    config = {
        "min_blur_score": 50.0,
        "min_brightness": 30.0,
        "max_brightness": 235.0,
        "min_contrast": 10.0,
    }

    low_quality, reason = is_low_quality(features, config)

    assert low_quality is True
    assert reason == "low_image_sharpness"


def test_is_low_quality_too_dark():
    features = {
        "blur_score": 100.0,
        "brightness_mean": 10.0,
        "brightness_std": 40.0,
    }
    config = {
        "min_blur_score": 50.0,
        "min_brightness": 30.0,
        "max_brightness": 235.0,
        "min_contrast": 10.0,
    }

    low_quality, reason = is_low_quality(features, config)

    assert low_quality is True
    assert reason == "too_dark"


def test_is_low_quality_too_bright():
    features = {
        "blur_score": 100.0,
        "brightness_mean": 250.0,
        "brightness_std": 40.0,
    }
    config = {
        "min_blur_score": 50.0,
        "min_brightness": 30.0,
        "max_brightness": 235.0,
        "min_contrast": 10.0,
    }

    low_quality, reason = is_low_quality(features, config)

    assert low_quality is True
    assert reason == "too_bright"


def test_is_low_quality_low_contrast():
    features = {
        "blur_score": 100.0,
        "brightness_mean": 120.0,
        "brightness_std": 2.0,
    }
    config = {
        "min_blur_score": 50.0,
        "min_brightness": 30.0,
        "max_brightness": 235.0,
        "min_contrast": 10.0,
    }

    low_quality, reason = is_low_quality(features, config)

    assert low_quality is True
    assert reason == "low_contrast"


def test_is_low_quality_accepts_good_image_features():
    features = {
        "blur_score": 100.0,
        "brightness_mean": 120.0,
        "brightness_std": 40.0,
    }
    config = {
        "min_blur_score": 50.0,
        "min_brightness": 30.0,
        "max_brightness": 235.0,
        "min_contrast": 10.0,
    }

    low_quality, reason = is_low_quality(features, config)

    assert low_quality is False
    assert reason == "accepted"
