from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset

REQUIRED_SPLIT_COLUMNS = {"sample_id", "image_path", "label", "label_id", "split"}

SPLIT_ALIASES = {
    "val": "validation",
    "valid": "validation",
    "dev": "validation",
}


def normalize_split_name(split: str) -> str:
    """Normalize split aliases to canonical split names."""
    normalized = split.lower().strip()
    return SPLIT_ALIASES.get(normalized, normalized)


class DocumentImageDataset(Dataset[dict[str, Any]]):
    """PyTorch Dataset for document image classification.

    Expected columns:
    - sample_id
    - image_path
    - label
    - label_id
    - split

    The dataset can be initialized from either:
    - split_file: path to splits.csv
    - dataframe: already loaded pandas DataFrame

    Returned sample:
    {
        "image": Tensor[C, H, W],
        "label": int,
        "sample_id": str,
    }
    """

    def __init__(
        self,
        split_file: str | Path | None = None,
        split: str = "train",
        transform: Callable[[Image.Image], Tensor] | None = None,
        validate_paths: bool = False,
        dataframe: pd.DataFrame | None = None,
    ) -> None:
        if split_file is None and dataframe is None:
            raise ValueError("Either split_file or dataframe must be provided.")

        if split_file is not None and dataframe is not None:
            raise ValueError("Provide only one of split_file or dataframe, not both.")

        self.split_file = Path(split_file) if split_file is not None else None
        self.split = normalize_split_name(split)
        self.transform = transform

        if dataframe is not None:
            df = dataframe.copy()
        else:
            assert self.split_file is not None
            if not self.split_file.exists():
                raise FileNotFoundError(f"Split file not found: {self.split_file}")
            df = pd.read_csv(self.split_file)

        missing_columns = REQUIRED_SPLIT_COLUMNS.difference(df.columns)
        if missing_columns:
            raise ValueError(
                f"Dataset dataframe is missing required columns: {sorted(missing_columns)}. "
                f"Expected columns: {sorted(REQUIRED_SPLIT_COLUMNS)}"
            )

        df = df.copy()
        df["split"] = df["split"].astype(str).map(normalize_split_name)
        available_splits = sorted(df["split"].unique().tolist())

        df = df[df["split"] == self.split].copy().reset_index(drop=True)
        if df.empty:
            raise ValueError(
                f"No rows found for split={split!r}. "
                f"Normalized split={self.split!r}. "
                f"Available splits: {available_splits}"
            )

        df["sample_id"] = df["sample_id"].astype(str)
        df["image_path"] = df["image_path"].astype(str)
        df["label"] = df["label"].astype(str)
        df["label_id"] = df["label_id"].astype(int)

        self.df = df

        class_rows = (
            self.df[["label", "label_id"]]
            .drop_duplicates()
            .sort_values("label_id")
            .reset_index(drop=True)
        )

        self.class_to_idx: dict[str, int] = dict(
            zip(class_rows["label"].tolist(), class_rows["label_id"].tolist(), strict=True)
        )
        self.idx_to_class: dict[int, str] = {
            idx: class_name for class_name, idx in self.class_to_idx.items()
        }
        self.classes: list[str] = [
            self.idx_to_class[idx] for idx in sorted(self.idx_to_class)
        ]

        if validate_paths:
            missing_paths = [
                str(path)
                for path in self.df["image_path"].map(self._resolve_image_path)
                if not path.exists()
            ]
            if missing_paths:
                preview = missing_paths[:5]
                raise FileNotFoundError(
                    f"Found {len(missing_paths)} missing image files. "
                    f"First missing paths: {preview}"
                )

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.df.iloc[index]
        image_path = self._resolve_image_path(row["image_path"])

        if not image_path.exists():
            raise FileNotFoundError(f"Image file not found: {image_path}")

        with Image.open(image_path) as image:
            image = image.convert("RGB")

            if self.transform is not None:
                image_tensor = self.transform(image)
            else:
                image_tensor = _pil_to_tensor(image)

        return {
            "image": image_tensor,
            "label": int(row["label_id"]),
            "sample_id": str(row["sample_id"]),
        }

    @staticmethod
    def _resolve_image_path(path_value: str | Path) -> Path:
        path = Path(path_value)
        if path.is_absolute():
            return path
        return Path.cwd() / path


def _pil_to_tensor(image: Image.Image) -> Tensor:
    """Convert RGB PIL image to float tensor in [0, 1] without torchvision transforms."""
    array = np.asarray(image, dtype=np.float32) / 255.0

    if array.ndim == 2:
        array = np.expand_dims(array, axis=-1)

    array = np.transpose(array, (2, 0, 1))
    return torch.from_numpy(array)