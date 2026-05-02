from __future__ import annotations

import logging
from pathlib import Path
from typing import Final

import pandas as pd
from PIL import Image
from tqdm import tqdm

LOGGER = logging.getLogger(__name__)

SUPPORTED_DATASETS: Final[set[str]] = {"tobacco3482"}
HF_DATASET_NAME: Final[str] = "maveriq/tobacco3482"
DEFAULT_OUTPUT_DIR: Final[Path] = Path("data/raw/tobacco3482")


def _relative_to_cwd(path: Path) -> str:
    """Return a stable project-relative path when possible."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def _safe_image_id(index: int) -> str:
    return f"tobacco3482_{index:05d}"


def _get_label_names(dataset) -> list[str]:
    label_feature = dataset.features.get("label")
    if label_feature is None or not hasattr(label_feature, "names"):
        raise ValueError(
            "Expected the Hugging Face dataset to expose a ClassLabel feature named 'label'."
        )
    return list(label_feature.names)


def download_tobacco3482(
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    overwrite: bool = False,
    split: str = "train",
) -> Path:
    """Download Tobacco3482 from Hugging Face and materialize images locally.

    The Hugging Face dataset is stored as parquet/image records. This function writes
    the images into a class-folder layout and creates a manifest CSV:

    data/raw/tobacco3482/manifest.csv

    Manifest columns:
    - sample_id
    - image_path
    - label
    - label_id
    """
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "The 'datasets' package is required to download Tobacco3482. "
            "Install project dependencies with: python -m pip install -r requirements.txt"
        ) from exc

    output_path = Path(output_dir)
    manifest_path = output_path / "manifest.csv"

    if manifest_path.exists() and not overwrite:
        LOGGER.info("Dataset manifest already exists: %s", manifest_path)
        LOGGER.info("Use --overwrite to recreate the local dataset files.")
        return manifest_path

    output_path.mkdir(parents=True, exist_ok=True)

    LOGGER.info("Loading Hugging Face dataset: %s split=%s", HF_DATASET_NAME, split)
    dataset = load_dataset(HF_DATASET_NAME, split=split)
    label_names = _get_label_names(dataset)

    records: list[dict[str, str | int]] = []

    for index, row in enumerate(tqdm(dataset, desc="Saving Tobacco3482 images")):
        sample_id = _safe_image_id(index)
        label_id = int(row["label"])
        label = label_names[label_id]

        image = row["image"]
        if not isinstance(image, Image.Image):
            raise TypeError(
                f"Expected PIL.Image.Image in row['image'], got {type(image).__name__}"
            )

        class_dir = output_path / label
        class_dir.mkdir(parents=True, exist_ok=True)

        image_path = class_dir / f"{sample_id}.png"
        if overwrite or not image_path.exists():
            image.convert("RGB").save(image_path)

        records.append(
            {
                "sample_id": sample_id,
                "image_path": _relative_to_cwd(image_path),
                "label": label,
                "label_id": label_id,
            }
        )

    manifest_df = pd.DataFrame.from_records(records)
    manifest_df = manifest_df.sort_values("sample_id").reset_index(drop=True)
    manifest_df.to_csv(manifest_path, index=False)

    LOGGER.info("Saved %d images to %s", len(manifest_df), output_path)
    LOGGER.info("Saved manifest to %s", manifest_path)

    return manifest_path


def download_dataset(
    dataset_name: str,
    output_dir: str | Path | None = None,
    overwrite: bool = False,
) -> Path:
    normalized_name = dataset_name.lower().strip()

    if normalized_name not in SUPPORTED_DATASETS:
        supported = ", ".join(sorted(SUPPORTED_DATASETS))
        raise ValueError(f"Unsupported dataset: {dataset_name}. Supported datasets: {supported}")

    if normalized_name == "tobacco3482":
        return download_tobacco3482(
            output_dir=output_dir or DEFAULT_OUTPUT_DIR,
            overwrite=overwrite,
        )

    raise AssertionError("Unreachable dataset dispatch branch.")
