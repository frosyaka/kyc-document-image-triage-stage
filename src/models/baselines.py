from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from tqdm import tqdm


@dataclass(frozen=True)
class HOGConfig:
    resize_height: int = 128
    resize_width: int = 128
    orientations: int = 9
    pixels_per_cell: tuple[int, int] = (8, 8)
    cells_per_block: tuple[int, int] = (2, 2)
    block_norm: str = "L2-Hys"


@dataclass(frozen=True)
class BaselineTrainingConfig:
    class_weight: str | None = "balanced"
    max_iter: int = 5000
    random_state: int = 42


def parse_hog_config(config: dict[str, Any]) -> HOGConfig:
    baseline_cfg = config.get("baseline", {})
    hog_cfg = baseline_cfg.get("hog", {})

    pixels_per_cell = tuple(hog_cfg.get("pixels_per_cell", [8, 8]))
    cells_per_block = tuple(hog_cfg.get("cells_per_block", [2, 2]))

    if len(pixels_per_cell) != 2:
        raise ValueError("baseline.hog.pixels_per_cell must contain exactly two integers")
    if len(cells_per_block) != 2:
        raise ValueError("baseline.hog.cells_per_block must contain exactly two integers")

    return HOGConfig(
        resize_height=int(baseline_cfg.get("resize_height", 128)),
        resize_width=int(baseline_cfg.get("resize_width", 128)),
        orientations=int(hog_cfg.get("orientations", 9)),
        pixels_per_cell=(int(pixels_per_cell[0]), int(pixels_per_cell[1])),
        cells_per_block=(int(cells_per_block[0]), int(cells_per_block[1])),
        block_norm=str(hog_cfg.get("block_norm", "L2-Hys")),
    )


def parse_baseline_training_config(config: dict[str, Any]) -> BaselineTrainingConfig:
    classifier_cfg = config.get("baseline", {}).get("classifier", {})
    class_weight = classifier_cfg.get("class_weight", "balanced")
    if class_weight in {"none", "None", "null"}:
        class_weight = None

    return BaselineTrainingConfig(
        class_weight=class_weight,
        max_iter=int(classifier_cfg.get("max_iter", 5000)),
        random_state=int(config.get("seed", 42)),
    )


def read_grayscale_image(image_path: str | Path) -> np.ndarray:
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image file not found: {path}")

    with Image.open(path) as image:
        image = image.convert("L")
        return np.asarray(image, dtype=np.uint8)


def compute_quality_side_features(gray: np.ndarray) -> np.ndarray:
    if gray.ndim != 2:
        raise ValueError(f"Expected a 2D grayscale image, got shape={gray.shape}")

    height, width = gray.shape
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness_mean = float(gray.mean())
    brightness_std = float(gray.std())
    aspect_ratio = float(width / height) if height > 0 else 0.0

    return np.asarray(
        [brightness_mean, brightness_std, aspect_ratio, blur_score],
        dtype=np.float32,
    )


def _create_hog_descriptor(config: HOGConfig) -> cv2.HOGDescriptor:
    cell_height, cell_width = config.pixels_per_cell
    block_cells_y, block_cells_x = config.cells_per_block

    win_size = (config.resize_width, config.resize_height)
    block_size = (cell_width * block_cells_x, cell_height * block_cells_y)
    block_stride = (cell_width, cell_height)
    cell_size = (cell_width, cell_height)

    if config.resize_width % cell_width != 0 or config.resize_height % cell_height != 0:
        raise ValueError(
            "HOG resize dimensions must be divisible by pixels_per_cell. "
            f"Got resize_width={config.resize_width}, resize_height={config.resize_height}, "
            f"pixels_per_cell={config.pixels_per_cell}."
        )

    return cv2.HOGDescriptor(
        _winSize=win_size,
        _blockSize=block_size,
        _blockStride=block_stride,
        _cellSize=cell_size,
        _nbins=config.orientations,
    )


def extract_hog_quality_features(
    image_path: str | Path,
    config: HOGConfig,
    hog_descriptor: cv2.HOGDescriptor | None = None,
) -> np.ndarray:
    gray = read_grayscale_image(image_path)
    quality_features = compute_quality_side_features(gray)

    resized = cv2.resize(
        gray,
        (config.resize_width, config.resize_height),
        interpolation=cv2.INTER_AREA,
    )
    descriptor = hog_descriptor or _create_hog_descriptor(config)
    hog_features = descriptor.compute(resized)
    if hog_features is None:
        raise RuntimeError(f"OpenCV HOG feature extraction failed for image: {image_path}")

    hog_features = hog_features.reshape(-1).astype(np.float32)
    return np.concatenate([hog_features, quality_features], axis=0)


def extract_feature_matrix(
    df: pd.DataFrame,
    config: HOGConfig,
    image_path_column: str = "image_path",
    show_progress: bool = True,
) -> np.ndarray:
    if image_path_column not in df.columns:
        raise ValueError(f"DataFrame is missing image path column: {image_path_column}")

    descriptor = _create_hog_descriptor(config)
    iterator = df[image_path_column].tolist()
    if show_progress:
        iterator = tqdm(iterator, desc="Extracting HOG features")

    features = [
        extract_hog_quality_features(path, config=config, hog_descriptor=descriptor)
        for path in iterator
    ]
    return np.vstack(features).astype(np.float32)


def build_hog_linear_svc_pipeline(config: BaselineTrainingConfig) -> Pipeline:
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                LinearSVC(
                    class_weight=config.class_weight,
                    max_iter=config.max_iter,
                    random_state=config.random_state,
                    dual="auto",
                ),
            ),
        ]
    )


def decision_scores_to_confidence(decision_scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(decision_scores, dtype=np.float64)

    if scores.ndim == 1:
        scores = np.stack([-scores, scores], axis=1)

    shifted = scores - scores.max(axis=1, keepdims=True)
    exp_scores = np.exp(shifted)
    probabilities = exp_scores / exp_scores.sum(axis=1, keepdims=True)
    return probabilities.max(axis=1).astype(np.float32)
