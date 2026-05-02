from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

LOGGER = logging.getLogger(__name__)

EXPECTED_COLUMNS = ["sample_id", "image_path", "label", "label_id"]
SPLIT_COLUMNS = ["sample_id", "image_path", "label", "label_id", "split"]


def _relative_to_cwd(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def _load_manifest(input_dir: Path) -> pd.DataFrame:
    manifest_path = input_dir / "manifest.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Manifest not found: {manifest_path}. "
            "Run scripts\\download_data.py first or provide an input folder containing manifest.csv."
        )

    df = pd.read_csv(manifest_path)
    missing = [column for column in EXPECTED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Manifest is missing required columns: {missing}")

    df = df[EXPECTED_COLUMNS].copy()
    df["sample_id"] = df["sample_id"].astype(str)
    df["image_path"] = df["image_path"].astype(str)
    df["label"] = df["label"].astype(str)
    df["label_id"] = df["label_id"].astype(int)

    return df.sort_values("sample_id").reset_index(drop=True)


def _validate_split_ratios(train_size: float, validation_size: float, test_size: float) -> None:
    ratios = {
        "train_size": train_size,
        "validation_size": validation_size,
        "test_size": test_size,
    }
    for name, value in ratios.items():
        if value <= 0 or value >= 1:
            raise ValueError(f"{name} must be in the open interval (0, 1), got {value}")

    total = train_size + validation_size + test_size
    if abs(total - 1.0) > 1e-9:
        raise ValueError(
            "Split ratios must sum to 1.0. "
            f"Got train+validation+test={total:.6f}"
        )


def _validate_class_counts(df: pd.DataFrame) -> None:
    class_counts = df["label"].value_counts()
    min_count = int(class_counts.min())
    if min_count < 3:
        raise ValueError(
            "Each class needs at least 3 samples for train/validation/test stratification. "
            f"Minimum class count is {min_count}. Counts: {class_counts.to_dict()}"
        )


def create_stratified_split(
    input_dir: str | Path,
    output_path: str | Path,
    seed: int = 42,
    train_size: float = 0.70,
    validation_size: float = 0.15,
    test_size: float = 0.15,
    overwrite: bool = False,
) -> Path:
    """Create a deterministic stratified train/validation/test split CSV.

    The output CSV has columns:
    sample_id,image_path,label,label_id,split
    """
    _validate_split_ratios(train_size, validation_size, test_size)

    input_path = Path(input_dir)
    split_output_path = Path(output_path)

    if split_output_path.exists() and not overwrite:
        LOGGER.info("Split file already exists: %s", split_output_path)
        LOGGER.info("Use --overwrite to recreate it.")
        return split_output_path

    df = _load_manifest(input_path)
    _validate_class_counts(df)

    train_df, temp_df = train_test_split(
        df,
        train_size=train_size,
        random_state=seed,
        stratify=df["label_id"],
        shuffle=True,
    )

    validation_fraction_of_temp = validation_size / (validation_size + test_size)
    validation_df, test_df = train_test_split(
        temp_df,
        train_size=validation_fraction_of_temp,
        random_state=seed,
        stratify=temp_df["label_id"],
        shuffle=True,
    )

    train_df = train_df.copy()
    validation_df = validation_df.copy()
    test_df = test_df.copy()

    train_df["split"] = "train"
    validation_df["split"] = "validation"
    test_df["split"] = "test"

    split_df = pd.concat([train_df, validation_df, test_df], axis=0, ignore_index=True)
    split_df = split_df[SPLIT_COLUMNS].sort_values("sample_id").reset_index(drop=True)

    split_output_path.parent.mkdir(parents=True, exist_ok=True)
    split_df.to_csv(split_output_path, index=False)

    LOGGER.info("Saved split file to %s", split_output_path)
    LOGGER.info("Split counts: %s", split_df["split"].value_counts().to_dict())
    LOGGER.info(
        "Class counts by split:\n%s",
        split_df.groupby(["split", "label"]).size().unstack(fill_value=0).to_string(),
    )

    return split_output_path


def summarize_split(split_path: str | Path) -> dict[str, object]:
    path = Path(split_path)
    if not path.exists():
        raise FileNotFoundError(f"Split file not found: {path}")

    df = pd.read_csv(path)
    missing = [column for column in SPLIT_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Split file is missing required columns: {missing}")

    return {
        "num_samples": int(len(df)),
        "split_counts": df["split"].value_counts().to_dict(),
        "class_counts_by_split": df.groupby(["split", "label"]).size().unstack(fill_value=0),
    }
