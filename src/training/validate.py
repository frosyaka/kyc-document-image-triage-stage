from __future__ import annotations

from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader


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


def validate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    max_val_batches: Optional[int] = None,
) -> dict[str, Any]:
    """
    Run validation/evaluation loop.

    Returns:
    - loss
    - accuracy
    - macro_f1
    - weighted_f1
    - y_true
    - y_pred
    - confidence
    - probabilities
    """
    if max_val_batches is not None and max_val_batches <= 0:
        raise ValueError(
            f"max_val_batches must be positive or None, got {max_val_batches}."
        )

    model.eval()

    total_loss = 0.0
    total_samples = 0

    all_true: list[int] = []
    all_pred: list[int] = []
    all_confidence: list[float] = []
    all_probabilities: list[np.ndarray] = []

    with torch.inference_mode():
        for batch_index, batch in enumerate(dataloader):
            if max_val_batches is not None and batch_index >= max_val_batches:
                break

            images, labels = _extract_batch(batch, device)

            logits = model(images)
            loss = criterion(logits, labels)

            probabilities = torch.softmax(logits, dim=1)
            confidence, predictions = torch.max(probabilities, dim=1)

            batch_size = labels.size(0)
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size

            all_true.extend(labels.detach().cpu().tolist())
            all_pred.extend(predictions.detach().cpu().tolist())
            all_confidence.extend(confidence.detach().cpu().tolist())
            all_probabilities.extend(probabilities.detach().cpu().numpy())

    if total_samples == 0:
        raise ValueError("Validation dataloader is empty.")

    accuracy = accuracy_score(all_true, all_pred)
    macro_f1 = f1_score(all_true, all_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(all_true, all_pred, average="weighted", zero_division=0)

    return {
        "loss": total_loss / total_samples,
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "y_true": all_true,
        "y_pred": all_pred,
        "confidence": all_confidence,
        "probabilities": np.asarray(all_probabilities),
    }
