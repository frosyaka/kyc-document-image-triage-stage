from __future__ import annotations

import argparse
import logging
from pathlib import Path

from src.data.download import DEFAULT_OUTPUT_DIR, download_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download and materialize supported document image datasets."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="tobacco3482",
        choices=["tobacco3482"],
        help="Dataset name to download.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Output directory for raw dataset files.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Recreate local image files and manifest if they already exist.",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args()

    manifest_path = download_dataset(
        dataset_name=args.dataset,
        output_dir=args.output,
        overwrite=args.overwrite,
    )

    logging.info("Dataset is ready. Manifest: %s", manifest_path)


if __name__ == "__main__":
    main()
