from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image


ImageInput = str | Path | Image.Image | np.ndarray


def _load_image_as_rgb_array(image: ImageInput) -> np.ndarray:
    """
    Load image-like input and return RGB uint8 numpy array.

    Supported inputs:
    - path string
    - pathlib.Path
    - PIL.Image.Image
    - numpy.ndarray
    """
    if isinstance(image, (str, Path)):
        image_path = Path(image)

        if not image_path.exists():
            raise FileNotFoundError(f"Image file not found: {image_path}")

        with Image.open(image_path) as pil_image:
            return np.asarray(pil_image.convert("RGB"))

    if isinstance(image, Image.Image):
        return np.asarray(image.convert("RGB"))

    if isinstance(image, np.ndarray):
        array = image

        if array.ndim == 2:
            return cv2.cvtColor(array.astype(np.uint8), cv2.COLOR_GRAY2RGB)

        if array.ndim == 3 and array.shape[2] == 4:
            return array[:, :, :3].astype(np.uint8)

        if array.ndim == 3 and array.shape[2] == 3:
            return array.astype(np.uint8)

        raise ValueError(
            f"Unsupported numpy image shape: {array.shape}. "
            "Expected HxW, HxWx3, or HxWx4."
        )

    raise TypeError(
        f"Unsupported image input type: {type(image)}. "
        "Expected path, PIL image, or numpy array."
    )


def _to_grayscale(image: ImageInput) -> np.ndarray:
    rgb_array = _load_image_as_rgb_array(image)
    return cv2.cvtColor(rgb_array, cv2.COLOR_RGB2GRAY)


def compute_blur_score(image: ImageInput) -> float:
    """
    Compute blur/sharpness score using variance of Laplacian.

    Lower values usually indicate blurrier images.
    """
    gray = _to_grayscale(image)
    blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()

    return float(blur_score)


def compute_brightness_stats(image: ImageInput) -> tuple[float, float]:
    """
    Compute brightness mean and brightness std on grayscale image.
    """
    gray = _to_grayscale(image)

    return float(gray.mean()), float(gray.std())


def compute_resolution(image: ImageInput) -> tuple[int, int]:
    """
    Return image resolution as (width, height).
    """
    rgb_array = _load_image_as_rgb_array(image)
    height, width = rgb_array.shape[:2]

    return int(width), int(height)


def compute_aspect_ratio(image: ImageInput) -> float:
    """
    Compute width / height aspect ratio.
    """
    width, height = compute_resolution(image)

    if height == 0:
        raise ValueError("Image height is zero; cannot compute aspect ratio.")

    return float(width / height)


def compute_quality_features(image_path: str | Path) -> dict[str, float | int]:
    """
    Compute canonical image quality features for routing/evaluation.

    Output keys:
    - blur_score
    - brightness_mean
    - brightness_std
    - width
    - height
    - aspect_ratio
    """
    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(f"Image file not found: {image_path}")

    blur_score = compute_blur_score(image_path)
    brightness_mean, brightness_std = compute_brightness_stats(image_path)
    width, height = compute_resolution(image_path)
    aspect_ratio = compute_aspect_ratio(image_path)

    return {
        "blur_score": float(blur_score),
        "brightness_mean": float(brightness_mean),
        "brightness_std": float(brightness_std),
        "width": int(width),
        "height": int(height),
        "aspect_ratio": float(aspect_ratio),
    }


def _get_threshold(config: Any, name: str, default: float) -> float:
    """
    Read threshold from dict-like or object-like config.
    """
    if config is None:
        return float(default)

    if isinstance(config, dict):
        return float(config.get(name, default))

    return float(getattr(config, name, default))


def is_low_quality(
    features: dict[str, Any],
    config: Any,
) -> tuple[bool, str]:
    """
    Apply quality gate rules.

    Returns:
        (is_low_quality, reason)

    Reasons:
    - low_image_sharpness
    - too_dark
    - too_bright
    - low_contrast
    - accepted
    """
    min_blur_score = _get_threshold(config, "min_blur_score", 50.0)
    min_brightness = _get_threshold(config, "min_brightness", 30.0)
    max_brightness = _get_threshold(config, "max_brightness", 235.0)
    min_contrast = _get_threshold(config, "min_contrast", 10.0)

    blur_score = float(features.get("blur_score", 0.0))
    brightness_mean = float(features.get("brightness_mean", 0.0))
    brightness_std = float(features.get("brightness_std", 0.0))

    if blur_score < min_blur_score:
        return True, "low_image_sharpness"

    if brightness_mean < min_brightness:
        return True, "too_dark"

    if brightness_mean > max_brightness:
        return True, "too_bright"

    if brightness_std < min_contrast:
        return True, "low_contrast"

    return False, "accepted"
