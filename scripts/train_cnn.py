from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import DocumentImageDataset
from src.models.cnn import count_parameters, count_trainable_parameters
from src.models.factory import build_model
from src.training.losses import build_loss, compute_class_weights
from src.training.train_loop import train_model
from src.utils.config import load_config
from src.utils.device import get_device, get_device_info
from src.utils.seed import set_seed

try:
    from src.data.transforms import get_eval_transforms, get_train_transforms
except ImportError:
    from src.data.transforms import build_eval_transforms, build_train_transforms

    def get_train_transforms(image_size: int = 224):
        return build_train_transforms(image_size=image_size)

    def get_eval_transforms(image_size: int = 224):
        return build_eval_transforms(image_size=image_size)


LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a CNN document classifier from YAML config."
    )

    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to YAML config, e.g. configs/resnet18_frozen.yaml",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=["cpu", "cuda"],
        help="Device override. If omitted, auto-select cuda if available.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override number of epochs from config.",
    )
    parser.add_argument(
        "--max-train-batches",
        type=int,
        default=None,
        help="Limit number of training batches per epoch for smoke tests.",
    )
    parser.add_argument(
        "--max-val-batches",
        type=int,
        default=None,
        help="Limit number of validation batches per epoch for smoke tests.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="Override DataLoader num_workers. On Windows, 0 is safest.",
    )
    parser.add_argument(
        "--no-tqdm",
        action="store_true",
        help="Disable tqdm progress bars.",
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


def _get_training_labels(split_file: Path, split_name: str = "train") -> list[int]:
    splits_df = pd.read_csv(split_file)

    if "split" not in splits_df.columns:
        raise ValueError(f"Split file is missing required column: split")

    if "label_id" not in splits_df.columns:
        raise ValueError(f"Split file is missing required column: label_id")

    labels = splits_df.loc[splits_df["split"] == split_name, "label_id"].astype(int)

    if labels.empty:
        raise ValueError(f"No labels found for split={split_name} in {split_file}")

    return labels.tolist()


def _get_class_to_idx(split_file: Path) -> dict[str, int]:
    splits_df = pd.read_csv(split_file)

    required_columns = {"label", "label_id"}
    missing_columns = required_columns - set(splits_df.columns)
    if missing_columns:
        raise ValueError(
            f"Split file is missing required columns: {sorted(missing_columns)}"
        )

    class_df = (
        splits_df[["label", "label_id"]]
        .drop_duplicates()
        .sort_values("label_id")
        .reset_index(drop=True)
    )

    return {
        str(row["label"]): int(row["label_id"])
        for _, row in class_df.iterrows()
    }


def _build_dataset(
    split_file: Path,
    split: str,
    transform: Any,
) -> DocumentImageDataset:
    """
    Build DocumentImageDataset.

    Expected primary constructor:
        DocumentImageDataset(split_file=..., split=..., transform=...)

    The project handoff mentioned that dataframe support may exist, but the
    split_file constructor is the canonical path for the pipeline.
    """
    return DocumentImageDataset(
        split_file=split_file,
        split=split,
        transform=transform,
    )


def _build_optimizer(
    model: nn.Module,
    training_config: dict[str, Any],
) -> AdamW:
    """
    Build AdamW optimizer.

    Supports either:
    - single lr for all trainable params;
    - param groups with lr_backbone and lr_head for partial fine-tuning.
    """
    lr = float(training_config.get("lr", 1e-3))
    weight_decay = float(training_config.get("weight_decay", 1e-4))

    lr_backbone = training_config.get("lr_backbone")
    lr_head = training_config.get("lr_head")

    trainable_named_parameters = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]

    if not trainable_named_parameters:
        raise ValueError("Model has no trainable parameters.")

    if lr_backbone is None and lr_head is None:
        return AdamW(
            [parameter for _, parameter in trainable_named_parameters],
            lr=lr,
            weight_decay=weight_decay,
        )

    lr_backbone = float(lr_backbone if lr_backbone is not None else lr)
    lr_head = float(lr_head if lr_head is not None else lr)

    head_prefixes = ("fc.", "classifier.")
    head_parameters = [
        parameter
        for name, parameter in trainable_named_parameters
        if name.startswith(head_prefixes)
    ]
    backbone_parameters = [
        parameter
        for name, parameter in trainable_named_parameters
        if not name.startswith(head_prefixes)
    ]

    parameter_groups: list[dict[str, Any]] = []

    if backbone_parameters:
        parameter_groups.append(
            {
                "params": backbone_parameters,
                "lr": lr_backbone,
                "weight_decay": weight_decay,
            }
        )

    if head_parameters:
        parameter_groups.append(
            {
                "params": head_parameters,
                "lr": lr_head,
                "weight_decay": weight_decay,
            }
        )

    if not parameter_groups:
        raise ValueError("No optimizer parameter groups were created.")

    return AdamW(parameter_groups)


def _build_scheduler(
    optimizer: AdamW,
    training_config: dict[str, Any],
) -> Optional[ReduceLROnPlateau]:
    scheduler_name = str(training_config.get("scheduler", "reduce_on_plateau")).lower()

    if scheduler_name in {"none", "null", "false"}:
        return None

    if scheduler_name not in {"reduce_on_plateau", "reducelronplateau"}:
        raise ValueError(
            f"Unsupported scheduler: {scheduler_name}. "
            "Supported schedulers: reduce_on_plateau, none."
        )

    return ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=float(training_config.get("scheduler_factor", 0.5)),
        patience=int(training_config.get("scheduler_patience", 2)),
    )


def main() -> None:
    setup_logging()
    args = parse_args()

    config = load_config(args.config)

    experiment_name = config.get("experiment_name")
    if not experiment_name:
        raise ValueError("Config must contain experiment_name.")

    seed = int(config.get("seed", 42))
    set_seed(seed)

    data_config = config.get("data", {})
    model_config = config.get("model", {})
    training_config = config.get("training", {})

    split_file = Path(data_config.get("split_file", "data/processed/splits.csv"))
    _require_file(split_file, "Split file")

    image_size = int(data_config.get("image_size", 224))
    num_classes = int(data_config.get("num_classes", 10))

    batch_size = int(training_config.get("batch_size", 32))
    num_workers = (
        int(args.num_workers)
        if args.num_workers is not None
        else int(training_config.get("num_workers", 0))
    )

    epochs = (
        int(args.epochs)
        if args.epochs is not None
        else int(training_config.get("epochs", 10))
    )

    device = get_device(args.device)

    LOGGER.info("Training CNN experiment: %s", experiment_name)
    LOGGER.info("Config: %s", args.config)
    LOGGER.info("Device: %s", device)
    LOGGER.info("Device info: %s", get_device_info())
    LOGGER.info("Seed: %d", seed)
    LOGGER.info("Image size: %d", image_size)
    LOGGER.info("Batch size: %d", batch_size)
    LOGGER.info("Epochs: %d", epochs)
    LOGGER.info("num_workers: %d", num_workers)

    train_transform = get_train_transforms(image_size=image_size)
    val_transform = get_eval_transforms(image_size=image_size)

    train_dataset = _build_dataset(
        split_file=split_file,
        split="train",
        transform=train_transform,
    )
    val_dataset = _build_dataset(
        split_file=split_file,
        split="validation",
        transform=val_transform,
    )

    pin_memory = device.type == "cuda"

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    class_to_idx = _get_class_to_idx(split_file)

    LOGGER.info("Train samples: %d", len(train_dataset))
    LOGGER.info("Validation samples: %d", len(val_dataset))
    LOGGER.info("Classes: %s", class_to_idx)

    model = build_model(
        architecture=model_config.get("architecture", "resnet18"),
        num_classes=num_classes,
        pretrained=bool(model_config.get("pretrained", True)),
        freeze_backbone=bool(model_config.get("freeze_backbone", True)),
        unfreeze_layers=model_config.get("unfreeze_layers", None),
        unfreeze_last_n_blocks=model_config.get("unfreeze_last_n_blocks", None),
        dropout=float(model_config.get("dropout", 0.2)),
    )

    LOGGER.info("Model architecture: %s", model_config.get("architecture", "resnet18"))
    LOGGER.info("Total parameters: %d", count_parameters(model))
    LOGGER.info("Trainable parameters: %d", count_trainable_parameters(model))

    model = model.to(device)

    use_class_weights = bool(training_config.get("use_class_weights", False))
    class_weights = None

    if use_class_weights:
        train_labels = _get_training_labels(split_file, split_name="train")
        class_weights = compute_class_weights(
            labels=train_labels,
            num_classes=num_classes,
        )
        LOGGER.info("Using class weights: %s", class_weights.tolist())

    criterion = build_loss(
        loss_name=str(training_config.get("loss", "cross_entropy")),
        class_weights=class_weights,
        device=device,
    )

    optimizer = _build_optimizer(
        model=model,
        training_config=training_config,
    )

    scheduler = _build_scheduler(
        optimizer=optimizer,
        training_config=training_config,
    )

    checkpoint_dir = Path("artifacts") / "models" / str(experiment_name)
    monitor = str(training_config.get("monitor", "val_macro_f1"))

    result = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        num_epochs=epochs,
        checkpoint_dir=checkpoint_dir,
        class_to_idx=class_to_idx,
        config=config,
        monitor=monitor,
        early_stopping_patience=training_config.get(
            "early_stopping_patience",
            None,
        ),
        min_delta=float(training_config.get("min_delta", 0.0)),
        use_tqdm=not args.no_tqdm,
        max_train_batches=args.max_train_batches,
        max_val_batches=args.max_val_batches,
    )

    LOGGER.info("Training finished.")
    LOGGER.info("Best epoch: %s", result["best_epoch"])
    LOGGER.info("Best score: %.6f", result["best_score"])
    LOGGER.info("Best checkpoint: %s", result["best_checkpoint_path"])
    LOGGER.info("Last checkpoint: %s", result["last_checkpoint_path"])


if __name__ == "__main__":
    main()
