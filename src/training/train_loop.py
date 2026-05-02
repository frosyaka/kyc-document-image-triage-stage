from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.optim import Optimizer
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.training.checkpointing import get_checkpoint_paths, save_checkpoint
from src.training.validate import validate

LOGGER = logging.getLogger(__name__)


def _extract_batch(
    batch: dict[str, Any],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    if "image" not in batch:
        raise KeyError("Batch is missing required key: 'image'")

    if "label" not in batch:
        raise KeyError("Batch is missing required key: 'label'")

    images = batch["image"].to(device)
    labels = batch["label"].to(device).long()

    return images, labels


def _strip_val_prefix(metric_name: str) -> str:
    if metric_name.startswith("val_"):
        return metric_name[len("val_") :]
    return metric_name


def _get_current_lr(optimizer: Optimizer) -> float:
    return float(optimizer.param_groups[0]["lr"])


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: Optimizer,
    device: torch.device,
    epoch: Optional[int] = None,
    use_tqdm: bool = True,
    max_train_batches: Optional[int] = None,
) -> dict[str, float]:
    """
    Run one training epoch.

    The dataloader is expected to yield dictionaries with:
    - image
    - label
    """
    if max_train_batches is not None and max_train_batches <= 0:
        raise ValueError(
            f"max_train_batches must be positive or None, got {max_train_batches}."
        )

    model.train()

    total_loss = 0.0
    total_samples = 0

    all_true: list[int] = []
    all_pred: list[int] = []

    iterator = dataloader
    if use_tqdm:
        description = f"Train epoch {epoch}" if epoch is not None else "Train"
        iterator = tqdm(dataloader, desc=description)

    for batch_index, batch in enumerate(iterator):
        if max_train_batches is not None and batch_index >= max_train_batches:
            break

        images, labels = _extract_batch(batch, device)

        optimizer.zero_grad(set_to_none=True)

        logits = model(images)
        loss = criterion(logits, labels)

        loss.backward()
        optimizer.step()

        predictions = torch.argmax(logits, dim=1)

        batch_size = labels.size(0)
        total_loss += float(loss.item()) * batch_size
        total_samples += batch_size

        all_true.extend(labels.detach().cpu().tolist())
        all_pred.extend(predictions.detach().cpu().tolist())

    if total_samples == 0:
        raise ValueError("Training dataloader is empty.")

    accuracy = accuracy_score(all_true, all_pred)
    macro_f1 = f1_score(all_true, all_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(all_true, all_pred, average="weighted", zero_division=0)

    return {
        "loss": total_loss / total_samples,
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
    }


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    optimizer: Optimizer,
    device: torch.device,
    num_epochs: int,
    checkpoint_dir: str | Path,
    class_to_idx: dict[str, int],
    config: dict[str, Any],
    scheduler: Optional[Any] = None,
    monitor: str = "val_macro_f1",
    early_stopping_patience: Optional[int] = None,
    min_delta: float = 0.0,
    use_tqdm: bool = True,
    max_train_batches: Optional[int] = None,
    max_val_batches: Optional[int] = None,
) -> dict[str, Any]:
    """
    Full supervised training loop.

    Saves:
    - last.pt every epoch
    - best.pt when monitored validation metric improves

    Default monitor:
    - val_macro_f1
    """
    if num_epochs <= 0:
        raise ValueError(f"num_epochs must be positive, got {num_epochs}.")

    checkpoint_directory = Path(checkpoint_dir)
    checkpoint_directory.mkdir(parents=True, exist_ok=True)

    checkpoint_paths = get_checkpoint_paths(checkpoint_directory)

    monitor_key = _strip_val_prefix(monitor)
    best_score = float("-inf")
    best_epoch = 0
    epochs_without_improvement = 0

    history: list[dict[str, Any]] = []

    model.to(device)

    for epoch in range(1, num_epochs + 1):
        train_metrics = train_one_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
            use_tqdm=use_tqdm,
            max_train_batches=max_train_batches,
        )

        val_metrics = validate(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device,
            max_val_batches=max_val_batches,
        )

        if monitor_key not in val_metrics:
            raise KeyError(
                f"Monitor metric '{monitor}' resolved to '{monitor_key}', "
                f"but validation metrics contain only: {sorted(val_metrics.keys())}"
            )

        monitored_value = float(val_metrics[monitor_key])

        if scheduler is not None:
            if isinstance(scheduler, ReduceLROnPlateau):
                scheduler.step(monitored_value)
            else:
                scheduler.step()

        current_lr = _get_current_lr(optimizer)

        epoch_record = {
            "epoch": epoch,
            "lr": current_lr,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "train_macro_f1": train_metrics["macro_f1"],
            "train_weighted_f1": train_metrics["weighted_f1"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_weighted_f1": val_metrics["weighted_f1"],
        }

        history.append(epoch_record)

        LOGGER.info(
            "Epoch %d/%d | "
            "train_loss=%.4f train_macro_f1=%.4f | "
            "val_loss=%.4f val_macro_f1=%.4f | lr=%.6g",
            epoch,
            num_epochs,
            epoch_record["train_loss"],
            epoch_record["train_macro_f1"],
            epoch_record["val_loss"],
            epoch_record["val_macro_f1"],
            current_lr,
        )

        improved = monitored_value > best_score + min_delta

        if improved:
            best_score = monitored_value
            best_epoch = epoch
            epochs_without_improvement = 0

            save_checkpoint(
                path=checkpoint_paths["best"],
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                best_val_macro_f1=best_score,
                class_to_idx=class_to_idx,
                config=config,
                extra={
                    "history": history,
                    "monitor": monitor,
                },
            )

            LOGGER.info(
                "Saved new best checkpoint: %s | %s=%.6f",
                checkpoint_paths["best"],
                monitor,
                best_score,
            )
        else:
            epochs_without_improvement += 1

        save_checkpoint(
            path=checkpoint_paths["last"],
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            best_val_macro_f1=best_score,
            class_to_idx=class_to_idx,
            config=config,
            extra={
                "history": history,
                "monitor": monitor,
            },
        )

        if (
            early_stopping_patience is not None
            and epochs_without_improvement >= early_stopping_patience
        ):
            LOGGER.info(
                "Early stopping triggered after %d epochs without improvement.",
                epochs_without_improvement,
            )
            break

    return {
        "history": history,
        "best_score": best_score,
        "best_epoch": best_epoch,
        "best_checkpoint_path": str(checkpoint_paths["best"]),
        "last_checkpoint_path": str(checkpoint_paths["last"]),
    }
