from __future__ import annotations

from collections.abc import Iterable
from typing import Optional

import torch.nn as nn

from src.models.cnn import build_mobilenetv3_small, build_resnet18


def build_model(
    architecture: str,
    num_classes: int,
    pretrained: bool = True,
    freeze_backbone: bool = True,
    unfreeze_layers: Optional[Iterable[str]] = None,
    unfreeze_last_n_blocks: Optional[int] = None,
    dropout: float = 0.2,
) -> nn.Module:
    """
    Build a torchvision CNN model for document classification.

    Supported architectures:
    - resnet18
    - mobilenetv3_small
    - mobilenet_v3_small
    - mobilenetv3-small
    """
    architecture_normalized = architecture.strip().lower()

    if num_classes <= 1:
        raise ValueError(f"num_classes must be > 1, got {num_classes}.")

    if not 0 <= dropout < 1:
        raise ValueError(f"dropout must be in [0, 1), got {dropout}.")

    if architecture_normalized == "resnet18":
        return build_resnet18(
            num_classes=num_classes,
            pretrained=pretrained,
            freeze_backbone=freeze_backbone,
            unfreeze_layers=unfreeze_layers,
            dropout=dropout,
        )

    if architecture_normalized in {
        "mobilenetv3_small",
        "mobilenet_v3_small",
        "mobilenetv3-small",
    }:
        return build_mobilenetv3_small(
            num_classes=num_classes,
            pretrained=pretrained,
            freeze_backbone=freeze_backbone,
            unfreeze_last_n_blocks=unfreeze_last_n_blocks,
            dropout=dropout,
        )

    raise ValueError(
        f"Unsupported architecture: {architecture}. "
        "Supported architectures: resnet18, mobilenetv3_small."
    )
