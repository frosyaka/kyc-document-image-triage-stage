from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.transforms import get_eval_transforms
from src.evaluation.gradcam import (
    attach_image_paths,
    ensure_gradcam_available,
    run_gradcam_for_examples,
    select_gradcam_examples,
)
from src.models.factory import build_model
from src.utils.device import get_device, get_device_info

LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Grad-CAM visual explainability for CNN checkpoints."
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to model checkpoint, for example artifacts/models/resnet18_frozen/best.pt",
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        default=None,
        help=(
            "Optional path to predictions CSV. "
            "If omitted, defaults to artifacts/predictions/{split}_predictions_{experiment_name}.csv"
        ),
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "validation", "test", "val"],
        help="Dataset split used to select predictions.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Preferred device: cpu or cuda.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/gradcam"),
        help="Output directory for Grad-CAM figures.",
    )
    parser.add_argument(
        "--max-examples-per-group",
        type=int,
        default=4,
        help="Maximum number of examples per category.",
    )

    return parser.parse_args()


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def _require_file(path: Path, description: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{description} not found: {path}")


def _normalize_split(split: str) -> str:
    normalized = split.strip().lower()
    if normalized == "val":
        return "validation"
    return normalized


def _load_checkpoint(checkpoint_path: Path) -> dict:
    return torch.load(checkpoint_path, map_location="cpu", weights_only=False)


def _resolve_predictions_path(
    checkpoint: dict,
    checkpoint_path: Path,
    split: str,
    explicit_predictions_path: Path | None,
) -> Path:
    if explicit_predictions_path is not None:
        return explicit_predictions_path

    config = checkpoint.get("config", {})
    experiment_name = config.get("experiment_name", checkpoint_path.parent.name)
    return Path("artifacts") / "predictions" / f"{split}_predictions_{experiment_name}.csv"


def _build_model_from_checkpoint(checkpoint: dict) -> tuple[torch.nn.Module, str, dict[str, int]]:
    config = checkpoint.get("config", {})
    model_config = config.get("model", {})
    class_to_idx = checkpoint.get("class_to_idx")

    if not class_to_idx:
        raise ValueError("Checkpoint is missing class_to_idx.")

    architecture = model_config.get("architecture")
    if architecture is None:
        raise ValueError("Checkpoint config is missing model.architecture.")

    model = build_model(
        architecture=architecture,
        num_classes=len(class_to_idx),
        pretrained=False,
        freeze_backbone=bool(model_config.get("freeze_backbone", True)),
        unfreeze_layers=model_config.get("unfreeze_layers", []),
        unfreeze_last_n_blocks=model_config.get("unfreeze_last_n_blocks"),
        dropout=float(model_config.get("dropout", 0.2)),
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    return model, architecture, class_to_idx


def main() -> None:
    setup_logging()
    args = parse_args()

    try:
        ensure_gradcam_available()
    except ImportError as error:
        raise SystemExit(str(error)) from error

    split = _normalize_split(args.split)

    _require_file(args.checkpoint, "Checkpoint")
    checkpoint = _load_checkpoint(args.checkpoint)

    config = checkpoint.get("config", {})
    experiment_name = config.get("experiment_name", args.checkpoint.parent.name)

    predictions_path = _resolve_predictions_path(
        checkpoint=checkpoint,
        checkpoint_path=args.checkpoint,
        split=split,
        explicit_predictions_path=args.predictions,
    )
    _require_file(predictions_path, "Predictions CSV")

    data_config = config.get("data", {})
    split_file = Path(data_config.get("split_file", "data/processed/splits.csv"))
    _require_file(split_file, "Split file")

    device = get_device(args.device)

    LOGGER.info("Running Grad-CAM for experiment: %s", experiment_name)
    LOGGER.info("Checkpoint: %s", args.checkpoint)
    LOGGER.info("Predictions CSV: %s", predictions_path)
    LOGGER.info("Split file: %s", split_file)
    LOGGER.info("Split: %s", split)
    LOGGER.info("Device: %s", device)
    LOGGER.info("Device info: %s", get_device_info())

    predictions_df = pd.read_csv(predictions_path)
    if "split" in predictions_df.columns:
        predictions_df = predictions_df[predictions_df["split"].astype(str).str.lower() == split].copy()

    if predictions_df.empty:
        raise ValueError(
            f"No prediction rows found for split={split} in {predictions_path}"
        )

    splits_df = pd.read_csv(split_file)
    splits_df["split"] = splits_df["split"].astype(str).str.lower()

    predictions_df = attach_image_paths(
        predictions_df=predictions_df,
        splits_df=splits_df,
    )

    examples_by_group = select_gradcam_examples(
        predictions_df=predictions_df,
        max_examples_per_group=args.max_examples_per_group,
    )

    total_selected = sum(len(items) for items in examples_by_group.values())
    LOGGER.info("Selected %d total Grad-CAM examples.", total_selected)
    for category, items in examples_by_group.items():
        LOGGER.info("  %s: %d", category, len(items))

    if total_selected == 0:
        raise ValueError("No Grad-CAM examples were selected from predictions CSV.")

    model, architecture, class_to_idx = _build_model_from_checkpoint(checkpoint)
    model = model.to(device)
    model.eval()

    image_size = int(data_config.get("image_size", 224))
    transform = get_eval_transforms(image_size=image_size)

    output_dir = args.output_dir / experiment_name
    output_dir.mkdir(parents=True, exist_ok=True)

    saved_paths = run_gradcam_for_examples(
        model=model,
        architecture=architecture,
        class_to_idx=class_to_idx,
        transform=transform,
        examples_by_group=examples_by_group,
        output_dir=output_dir,
        device=device,
    )

    LOGGER.info("Saved %d Grad-CAM files.", len(saved_paths))
    LOGGER.info("Output directory: %s", output_dir)
    for path in saved_paths:
        LOGGER.info("Saved Grad-CAM: %s", path)


if __name__ == "__main__":
    main()