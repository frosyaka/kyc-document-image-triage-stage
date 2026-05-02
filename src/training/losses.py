from __future__ import annotations

from collections.abc import Sequence
from typing import Optional

import numpy as np
import torch
import torch.nn as nn


def compute_class_weights(
    labels: Sequence[int],
    num_classes: int,
) -> torch.Tensor:
    """
    Compute inverse-frequency class weights for CrossEntropyLoss.

    Formula:
        weight_c = n_samples / (num_classes * count_c)

    Missing classes receive weight 0.0.
    """
    if num_classes <= 1:
        raise ValueError(f"num_classes must be > 1, got {num_classes}.")

    labels_array = np.asarray(labels, dtype=np.int64)

    if labels_array.size == 0:
        raise ValueError("Cannot compute class weights from empty labels.")

    counts = np.bincount(labels_array, minlength=num_classes).astype(np.float64)
    total = counts.sum()

    weights = np.zeros(num_classes, dtype=np.float32)

    nonzero_mask = counts > 0
    weights[nonzero_mask] = total / (num_classes * counts[nonzero_mask])

    return torch.tensor(weights, dtype=torch.float32)


def build_cross_entropy_loss(
    class_weights: Optional[torch.Tensor] = None,
    device: Optional[torch.device] = None,
) -> nn.CrossEntropyLoss:
    """
    Build CrossEntropyLoss.

    If class_weights are provided, they are moved to device.
    """
    if class_weights is not None and device is not None:
        class_weights = class_weights.to(device)

    return nn.CrossEntropyLoss(weight=class_weights)


def build_loss(
    loss_name: str = "cross_entropy",
    class_weights: Optional[torch.Tensor] = None,
    device: Optional[torch.device] = None,
) -> nn.Module:
    """
    Build training loss by name.

    Supported:
    - cross_entropy
    - ce
    """
    normalized_name = loss_name.strip().lower()

    if normalized_name in {"cross_entropy", "ce", "crossentropyloss"}:
        return build_cross_entropy_loss(
            class_weights=class_weights,
            device=device,
        )

    raise ValueError(
        f"Unsupported loss: {loss_name}. Supported losses: cross_entropy."
    )
