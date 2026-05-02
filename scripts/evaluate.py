from __future__ import annotations

import argparse
import json
import logging
import sqlite3
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import DocumentImageDataset
from src.data.quality import compute_quality_features
from src.evaluation.confusion import save_confusion_matrix_plot
from src.evaluation.metrics import (
    build_classification_report_df,
    build_predictions_dataframe,
    compute_classification_metrics,
)
from src.inference.router import (
    RouterConfig,
    add_routing_columns,
    compute_routing_metrics,
    compute_threshold_routing_table,
)
from src.models.factory import build_model
from src.training.checkpointing import load_checkpoint
from src.training.losses import build_loss
from src.utils.device import get_device, get_device_info
from src.utils.seed import set_seed

try:
    from src.data.transforms import get_eval_transforms
except ImportError:
    from src.data.transforms import build_eval_transforms

    def get_eval_transforms(image_size: int = 224):
        return build_eval_transforms(image_size=image_size)


LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained CNN document classifier checkpoint."
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to checkpoint, e.g. artifacts/models/resnet18_frozen/best.pt",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "validation", "val", "test"],
        help="Dataset split to evaluate.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=["cpu", "cuda"],
        help="Device override.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override evaluation batch size.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="Override DataLoader num_workers.",
    )
    parser.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help="Limit number of batches for smoke tests.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/predictions"),
        help="Directory for predictions CSV.",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=Path("reports"),
        help="Directory for reports.",
    )
    parser.add_argument(
        "--sqlite-path",
        type=Path,
        default=None,
        help="Override SQLite path. If omitted, uses config logging.sqlite_path.",
    )
    parser.add_argument(
        "--no-sqlite",
        action="store_true",
        help="Disable SQLite logging.",
    )

    return parser.parse_args()


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def _normalize_split_name(split: str) -> str:
    split_normalized = split.strip().lower()

    if split_normalized in {"val", "valid", "dev"}:
        return "validation"

    return split_normalized


def _require_file(path: Path, description: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{description} not found: {path}")


def _get_experiment_name(checkpoint: dict[str, Any], checkpoint_path: Path) -> str:
    config = checkpoint.get("config", {})
    experiment_name = config.get("experiment_name")

    if experiment_name:
        return str(experiment_name)

    if checkpoint_path.parent.name:
        return checkpoint_path.parent.name

    return checkpoint_path.stem


def _get_class_names(checkpoint: dict[str, Any]) -> list[str]:
    class_to_idx = checkpoint.get("class_to_idx")

    if not class_to_idx:
        raise ValueError("Checkpoint is missing non-empty class_to_idx.")

    return [
        class_name
        for class_name, _ in sorted(
            class_to_idx.items(),
            key=lambda item: int(item[1]),
        )
    ]


def _build_dataset(
    split_file: Path,
    split: str,
    transform: Any,
) -> DocumentImageDataset:
    return DocumentImageDataset(
        split_file=split_file,
        split=split,
        transform=transform,
    )


def _collect_quality_features(
    split_file: Path,
    split: str,
    sample_ids: list[str],
) -> pd.DataFrame:
    splits_df = pd.read_csv(split_file)
    split_df = splits_df[splits_df["split"] == split].copy()

    required_columns = {"sample_id", "image_path"}
    missing_columns = required_columns - set(split_df.columns)

    if missing_columns:
        raise ValueError(
            "Split file is missing required columns for quality features: "
            f"{sorted(missing_columns)}"
        )

    sample_id_set = set(sample_ids)
    split_df = split_df[split_df["sample_id"].astype(str).isin(sample_id_set)]

    rows: list[dict[str, Any]] = []

    for _, row in tqdm(
        split_df.iterrows(),
        total=len(split_df),
        desc="Computing quality features",
    ):
        sample_id = str(row["sample_id"])
        image_path = Path(row["image_path"])

        features = compute_quality_features(image_path)
        features["sample_id"] = sample_id

        rows.append(features)

    if not rows:
        raise ValueError("No quality features were computed.")

    quality_df = pd.DataFrame(rows)

    keep_columns = [
        "sample_id",
        "blur_score",
        "brightness_mean",
        "brightness_std",
        "width",
        "height",
        "aspect_ratio",
    ]

    existing_columns = [
        column for column in keep_columns if column in quality_df.columns
    ]

    return quality_df[existing_columns]


def _run_inference(
    model: torch.nn.Module,
    dataloader: DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
    max_batches: Optional[int] = None,
) -> dict[str, Any]:
    if max_batches is not None and max_batches <= 0:
        raise ValueError(f"max_batches must be positive or None, got {max_batches}.")

    model.eval()

    total_loss = 0.0
    total_samples = 0

    sample_ids: list[str] = []
    y_true: list[int] = []
    y_pred: list[int] = []
    probabilities_list: list[np.ndarray] = []

    with torch.inference_mode():
        for batch_index, batch in enumerate(tqdm(dataloader, desc="Evaluating")):
            if max_batches is not None and batch_index >= max_batches:
                break

            images = batch["image"].to(device)
            labels = batch["label"].to(device).long()

            logits = model(images)
            loss = criterion(logits, labels)

            probabilities = torch.softmax(logits, dim=1)
            predictions = torch.argmax(probabilities, dim=1)

            batch_size = labels.size(0)
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size

            batch_sample_ids = batch["sample_id"]
            if isinstance(batch_sample_ids, tuple):
                batch_sample_ids = list(batch_sample_ids)

            sample_ids.extend([str(sample_id) for sample_id in batch_sample_ids])
            y_true.extend(labels.detach().cpu().tolist())
            y_pred.extend(predictions.detach().cpu().tolist())
            probabilities_list.extend(probabilities.detach().cpu().numpy())

    if total_samples == 0:
        raise ValueError("Evaluation dataloader produced zero samples.")

    probabilities_array = np.asarray(probabilities_list)

    return {
        "loss": total_loss / total_samples,
        "sample_ids": sample_ids,
        "y_true": y_true,
        "y_pred": y_pred,
        "probabilities": probabilities_array,
    }


def _ensure_experiment_row(
    sqlite_path: Path,
    experiment_id: str,
    config: dict[str, Any],
    device: torch.device,
) -> None:
    """
    Insert experiment row if it does not exist.

    This fallback uses parameterized SQL and matches the project schema.
    """
    model_config = config.get("model", {})
    data_config = config.get("data", {})
    training_config = config.get("training", {})
    augmentation_config = config.get("augmentations", {})

    freeze_backbone = bool(model_config.get("freeze_backbone", True))
    unfreeze_layers = model_config.get("unfreeze_layers", None)
    unfreeze_last_n_blocks = model_config.get("unfreeze_last_n_blocks", None)

    if freeze_backbone and not unfreeze_layers and not unfreeze_last_n_blocks:
        training_strategy = "frozen_backbone"
    elif freeze_backbone:
        training_strategy = "partial_finetune"
    else:
        training_strategy = "full_finetune"

    with sqlite3.connect(sqlite_path) as connection:
        connection.execute(
            """
            INSERT OR IGNORE INTO experiments (
                experiment_id,
                created_at,
                model_name,
                backbone,
                training_strategy,
                image_size,
                batch_size,
                optimizer,
                learning_rate,
                weight_decay,
                scheduler,
                augmentations,
                seed,
                device,
                notes
            )
            VALUES (
                ?,
                datetime('now'),
                ?,
                ?,
                ?,
                ?,
                ?,
                ?,
                ?,
                ?,
                ?,
                ?,
                ?,
                ?,
                ?
            )
            """,
            (
                experiment_id,
                str(model_config.get("architecture", experiment_id)),
                str(model_config.get("architecture", "")),
                training_strategy,
                int(data_config.get("image_size", 224)),
                int(training_config.get("batch_size", 32)),
                str(training_config.get("optimizer", "adamw")),
                float(training_config.get("lr", 0.0)),
                float(training_config.get("weight_decay", 0.0)),
                str(training_config.get("scheduler", "")),
                json.dumps(augmentation_config, ensure_ascii=False),
                int(config.get("seed", 42)),
                str(device),
                "Inserted by scripts/evaluate.py if missing.",
            ),
        )


def _log_metrics_to_sqlite(
    sqlite_path: Path,
    experiment_id: str,
    split: str,
    metrics: dict[str, Any],
    loss: float,
) -> None:
    with sqlite3.connect(sqlite_path) as connection:
        connection.execute(
            """
            INSERT INTO metrics (
                experiment_id,
                split,
                accuracy,
                macro_f1,
                weighted_f1,
                top2_accuracy,
                loss
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                experiment_id,
                split,
                metrics.get("accuracy"),
                metrics.get("macro_f1"),
                metrics.get("weighted_f1"),
                metrics.get("top2_accuracy"),
                loss,
            ),
        )


def _log_class_metrics_to_sqlite(
    sqlite_path: Path,
    experiment_id: str,
    split: str,
    class_report_df: pd.DataFrame,
) -> None:
    rows = []

    for _, row in class_report_df.iterrows():
        rows.append(
            (
                experiment_id,
                split,
                str(row["class_name"]),
                float(row["precision"]),
                float(row["recall"]),
                float(row["f1"]),
                int(row["support"]),
            )
        )

    with sqlite3.connect(sqlite_path) as connection:
        connection.executemany(
            """
            INSERT INTO class_metrics (
                experiment_id,
                split,
                class_name,
                precision,
                recall,
                f1,
                support
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )


def _log_predictions_to_sqlite(
    sqlite_path: Path,
    predictions_df: pd.DataFrame,
) -> None:
    rows = []

    for _, row in predictions_df.iterrows():
        rows.append(
            (
                str(row["experiment_id"]),
                str(row["sample_id"]),
                str(row["split"]),
                str(row["true_label"]),
                str(row["predicted_label"]),
                float(row["confidence"]),
                int(row["is_correct"]),
                None if pd.isna(row["blur_score"]) else float(row["blur_score"]),
                None
                if pd.isna(row["brightness_mean"])
                else float(row["brightness_mean"]),
                None
                if pd.isna(row["brightness_std"])
                else float(row["brightness_std"]),
                None if pd.isna(row["route"]) else str(row["route"]),
                None if pd.isna(row["route_reason"]) else str(row["route_reason"]),
            )
        )

    with sqlite3.connect(sqlite_path) as connection:
        connection.executemany(
            """
            INSERT INTO predictions (
                experiment_id,
                sample_id,
                split,
                true_label,
                predicted_label,
                confidence,
                is_correct,
                blur_score,
                brightness_mean,
                brightness_std,
                route,
                route_reason
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )


def _init_db_if_available(sqlite_path: Path) -> None:
    try:
        from src.storage.db import init_db

        init_db(sqlite_path)
    except Exception as error:
        LOGGER.warning(
            "Could not initialize SQLite through src.storage.db.init_db: %s",
            error,
        )


def _log_to_sqlite(
    sqlite_path: Path,
    experiment_id: str,
    split: str,
    config: dict[str, Any],
    device: torch.device,
    metrics: dict[str, Any],
    loss: float,
    class_report_df: pd.DataFrame,
    predictions_df: pd.DataFrame,
) -> None:
    sqlite_path.parent.mkdir(parents=True, exist_ok=True)

    _init_db_if_available(sqlite_path)

    _ensure_experiment_row(
        sqlite_path=sqlite_path,
        experiment_id=experiment_id,
        config=config,
        device=device,
    )
    _log_metrics_to_sqlite(
        sqlite_path=sqlite_path,
        experiment_id=experiment_id,
        split=split,
        metrics=metrics,
        loss=loss,
    )
    _log_class_metrics_to_sqlite(
        sqlite_path=sqlite_path,
        experiment_id=experiment_id,
        split=split,
        class_report_df=class_report_df,
    )
    _log_predictions_to_sqlite(
        sqlite_path=sqlite_path,
        predictions_df=predictions_df,
    )

    LOGGER.info("Logged evaluation to SQLite: %s", sqlite_path)


def main() -> None:
    setup_logging()
    args = parse_args()

    split = _normalize_split_name(args.split)

    _require_file(args.checkpoint, "Checkpoint")

    checkpoint = load_checkpoint(
        path=args.checkpoint,
        model=None,
        optimizer=None,
        map_location="cpu",
    )

    config = checkpoint.get("config", {})
    if not config:
        raise ValueError("Checkpoint does not contain config.")

    seed = int(config.get("seed", 42))
    set_seed(seed)

    experiment_id = _get_experiment_name(
        checkpoint=checkpoint,
        checkpoint_path=args.checkpoint,
    )

    data_config = config.get("data", {})
    model_config = config.get("model", {})
    training_config = config.get("training", {})
    logging_config = config.get("logging", {})

    split_file = Path(data_config.get("split_file", "data/processed/splits.csv"))
    _require_file(split_file, "Split file")

    image_size = int(data_config.get("image_size", 224))
    num_classes = int(data_config.get("num_classes", 10))

    class_names = _get_class_names(checkpoint)

    if len(class_names) != num_classes:
        LOGGER.warning(
            "num_classes from config is %d, but checkpoint class_to_idx has %d classes.",
            num_classes,
            len(class_names),
        )
        num_classes = len(class_names)

    batch_size = (
        int(args.batch_size)
        if args.batch_size is not None
        else int(training_config.get("batch_size", 32))
    )
    num_workers = (
        int(args.num_workers)
        if args.num_workers is not None
        else int(training_config.get("num_workers", 0))
    )

    device = get_device(args.device)

    LOGGER.info("Evaluating experiment: %s", experiment_id)
    LOGGER.info("Checkpoint: %s", args.checkpoint)
    LOGGER.info("Split: %s", split)
    LOGGER.info("Device: %s", device)
    LOGGER.info("Device info: %s", get_device_info())
    LOGGER.info("Batch size: %d", batch_size)
    LOGGER.info("num_workers: %d", num_workers)

    transform = get_eval_transforms(image_size=image_size)

    dataset = _build_dataset(
        split_file=split_file,
        split=split,
        transform=transform,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )

    model = build_model(
        architecture=model_config.get("architecture", "resnet18"),
        num_classes=num_classes,
        pretrained=False,
        freeze_backbone=bool(model_config.get("freeze_backbone", True)),
        unfreeze_layers=model_config.get("unfreeze_layers", None),
        unfreeze_last_n_blocks=model_config.get("unfreeze_last_n_blocks", None),
        dropout=float(model_config.get("dropout", 0.2)),
    )

    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model = model.to(device)

    criterion = build_loss(
        loss_name=str(training_config.get("loss", "cross_entropy")),
        class_weights=None,
        device=device,
    )

    inference_result = _run_inference(
        model=model,
        dataloader=dataloader,
        criterion=criterion,
        device=device,
        max_batches=args.max_batches,
    )

    metrics = compute_classification_metrics(
        y_true=inference_result["y_true"],
        y_pred=inference_result["y_pred"],
        probabilities=inference_result["probabilities"],
    )

    class_report_df = build_classification_report_df(
        y_true=inference_result["y_true"],
        y_pred=inference_result["y_pred"],
        class_names=class_names,
    )

    quality_df = _collect_quality_features(
        split_file=split_file,
        split=split,
        sample_ids=inference_result["sample_ids"],
    )

    predictions_df = build_predictions_dataframe(
        experiment_id=experiment_id,
        split=split,
        sample_ids=inference_result["sample_ids"],
        y_true=inference_result["y_true"],
        y_pred=inference_result["y_pred"],
        probabilities=inference_result["probabilities"],
        class_names=class_names,
        quality_features=quality_df,
    )

    router_config = RouterConfig.from_dicts(
        routing_config=config.get("routing", {}),
        quality_config=config.get("quality_gate", {}),
    )
    predictions_df = add_routing_columns(predictions_df, router_config)

    routing_metrics = compute_routing_metrics(predictions_df)
    routing_metrics = {
        "experiment_id": experiment_id,
        "split": split,
        **routing_metrics,
    }

    threshold_table_df = compute_threshold_routing_table(
        predictions_df=predictions_df,
        thresholds=[0.50, 0.60, 0.70, 0.80, 0.90],
        base_config=router_config,
    )
    threshold_table_df.insert(0, "experiment_id", experiment_id)
    threshold_table_df.insert(1, "split", split)

    LOGGER.info("Routing metrics: %s", routing_metrics)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    reports_dir = args.reports_dir
    figures_dir = reports_dir / "figures"

    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    predictions_output_path = (
        args.output_dir / f"{split}_predictions_{experiment_id}.csv"
    )
    class_report_output_path = (
        reports_dir / f"classification_report_{experiment_id}.csv"
    )
    confusion_matrix_output_path = (
        figures_dir / f"confusion_matrix_{experiment_id}.png"
    )
    routing_metrics_output_path = (
        reports_dir / f"routing_metrics_{experiment_id}_{split}.json"
    )
    threshold_table_output_path = (
        reports_dir / f"routing_threshold_table_{experiment_id}_{split}.csv"
    )

    predictions_df.to_csv(predictions_output_path, index=False)
    class_report_df.to_csv(class_report_output_path, index=False)

    with open(routing_metrics_output_path, "w", encoding="utf-8") as file:
        json.dump(
            routing_metrics,
            file,
            indent=2,
            ensure_ascii=False,
        )

    threshold_table_df.to_csv(threshold_table_output_path, index=False)

    save_confusion_matrix_plot(
        y_true=inference_result["y_true"],
        y_pred=inference_result["y_pred"],
        class_names=class_names,
        output_path=confusion_matrix_output_path,
        normalize=False,
        title=f"Confusion Matrix - {experiment_id} - {split}",
    )

    LOGGER.info("Evaluation metrics: %s", metrics)
    LOGGER.info("Evaluation loss: %.6f", inference_result["loss"])
    LOGGER.info("Saved predictions: %s", predictions_output_path)
    LOGGER.info("Saved class report: %s", class_report_output_path)
    LOGGER.info("Saved confusion matrix: %s", confusion_matrix_output_path)
    LOGGER.info("Saved routing metrics: %s", routing_metrics_output_path)
    LOGGER.info("Saved routing threshold table: %s", threshold_table_output_path)

    sqlite_path = (
        args.sqlite_path
        if args.sqlite_path is not None
        else Path(logging_config.get("sqlite_path", "artifacts/experiments.sqlite"))
    )

    if not args.no_sqlite:
        _log_to_sqlite(
            sqlite_path=sqlite_path,
            experiment_id=experiment_id,
            split=split,
            config=config,
            device=device,
            metrics=metrics,
            loss=float(inference_result["loss"]),
            class_report_df=class_report_df,
            predictions_df=predictions_df,
        )
    else:
        LOGGER.info("SQLite logging disabled by --no-sqlite.")


if __name__ == "__main__":
    main()