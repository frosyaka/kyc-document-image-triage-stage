from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from PIL import Image

from src.data.dataset import DocumentImageDataset
from src.data.transforms import build_eval_transforms


def _write_rgb_image(path: Path, size: tuple[int, int] = (80, 120)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", size=size, color=(240, 240, 240))
    image.save(path)


def test_dataset_returns_tensor_and_label(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)

    image_path = tmp_path / "data" / "raw" / "sample.png"
    _write_rgb_image(image_path)

    split_path = tmp_path / "data" / "processed" / "splits.csv"
    split_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "sample_id": "sample_001",
                "image_path": "data/raw/sample.png",
                "label": "Letter",
                "label_id": 3,
                "split": "train",
            }
        ]
    ).to_csv(split_path, index=False)

    dataset = DocumentImageDataset(
        split_file=split_path,
        split="train",
        transform=build_eval_transforms(image_size=64),
        validate_paths=True,
    )

    sample = dataset[0]

    assert len(dataset) == 1
    assert set(sample.keys()) == {"image", "label", "sample_id"}
    assert isinstance(sample["image"], torch.Tensor)
    assert sample["image"].shape == (3, 64, 64)
    assert sample["label"] == 3
    assert sample["sample_id"] == "sample_001"
    assert dataset.class_to_idx == {"Letter": 3}


def test_dataset_filters_requested_split(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)

    train_image = tmp_path / "data" / "raw" / "train.png"
    test_image = tmp_path / "data" / "raw" / "test.png"
    _write_rgb_image(train_image)
    _write_rgb_image(test_image)

    split_path = tmp_path / "data" / "processed" / "splits.csv"
    split_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "sample_id": "train_001",
                "image_path": "data/raw/train.png",
                "label": "Letter",
                "label_id": 0,
                "split": "train",
            },
            {
                "sample_id": "test_001",
                "image_path": "data/raw/test.png",
                "label": "Email",
                "label_id": 1,
                "split": "test",
            },
        ]
    ).to_csv(split_path, index=False)

    dataset = DocumentImageDataset(split_file=split_path, split="test")
    sample = dataset[0]

    assert len(dataset) == 1
    assert sample["sample_id"] == "test_001"
    assert sample["label"] == 1
    assert sample["image"].shape[0] == 3
