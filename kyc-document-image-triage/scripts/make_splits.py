from __future__ import annotations

import argparse
import logging
from pathlib import Path

from src.data.make_splits import create_stratified_split, summarize_split


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a deterministic stratified train/validation/test split."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/tobacco3482"),
        help="Input dataset directory containing manifest.csv.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/splits.csv"),
        help="Output split CSV path.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for splitting.")
    parser.add_argument("--train-size", type=float, default=0.70, help="Train split ratio.")
    parser.add_argument(
        "--validation-size", type=float, default=0.15, help="Validation split ratio."
    )
    parser.add_argument("--test-size", type=float, default=0.15, help="Test split ratio.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite an existing split file.",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args()

    split_path = create_stratified_split(
        input_dir=args.input,
        output_path=args.output,
        seed=args.seed,
        train_size=args.train_size,
        validation_size=args.validation_size,
        test_size=args.test_size,
        overwrite=args.overwrite,
    )

    summary = summarize_split(split_path)
    logging.info("Split file is ready: %s", split_path)
    logging.info("Number of samples: %s", summary["num_samples"])
    logging.info("Split counts: %s", summary["split_counts"])
    logging.info("Class counts by split:\n%s", summary["class_counts_by_split"])


if __name__ == "__main__":
    main()
