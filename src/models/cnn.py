from __future__ import annotations

from collections.abc import Iterable
from typing import Optional

import torch.nn as nn
from torchvision.models import (
    MobileNet_V3_Small_Weights,
    ResNet18_Weights,
    mobilenet_v3_small,
    resnet18,
)


def _set_requires_grad(module: nn.Module, requires_grad: bool) -> None:
    """Enable or disable gradients for all parameters in a module."""
    for parameter in module.parameters():
        parameter.requires_grad = requires_grad


def _replace_resnet_classifier(
    model: nn.Module,
    num_classes: int,
    dropout: float,
) -> nn.Module:
    """Replace ResNet final fully connected classifier."""
    in_features = model.fc.in_features

    if dropout > 0:
        model.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
    else:
        model.fc = nn.Linear(in_features, num_classes)

    return model


def _replace_mobilenetv3_classifier(
    model: nn.Module,
    num_classes: int,
    dropout: float,
) -> nn.Module:
    """Replace MobileNetV3-Small classifier head."""
    if not hasattr(model, "classifier"):
        raise ValueError("Expected MobileNetV3 model to have a classifier attribute.")

    classifier = model.classifier

    if len(classifier) < 1:
        raise ValueError("MobileNetV3 classifier is unexpectedly empty.")

    last_layer = classifier[-1]
    if not isinstance(last_layer, nn.Linear):
        raise ValueError(
            "Expected the last MobileNetV3 classifier layer to be nn.Linear, "
            f"got {type(last_layer)}."
        )

    in_features = last_layer.in_features

    for layer in classifier:
        if isinstance(layer, nn.Dropout):
            layer.p = dropout

    classifier[-1] = nn.Linear(in_features, num_classes)
    model.classifier = classifier

    return model


def build_resnet18(
    num_classes: int,
    pretrained: bool = True,
    freeze_backbone: bool = True,
    unfreeze_layers: Optional[Iterable[str]] = None,
    dropout: float = 0.2,
) -> nn.Module:
    """
    Build ResNet18 for document image classification.

    Modes:
    - frozen backbone:
        freeze_backbone=True, unfreeze_layers=[]
    - partial fine-tuning:
        freeze_backbone=True, unfreeze_layers=["layer4"]
    - full fine-tuning:
        freeze_backbone=False
    """
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)

    if freeze_backbone:
        _set_requires_grad(model, False)
    else:
        _set_requires_grad(model, True)

    model = _replace_resnet_classifier(
        model=model,
        num_classes=num_classes,
        dropout=dropout,
    )

    # The classifier head must always be trainable.
    _set_requires_grad(model.fc, True)

    if freeze_backbone and unfreeze_layers:
        valid_layers = {"conv1", "bn1", "layer1", "layer2", "layer3", "layer4"}

        for layer_name in unfreeze_layers:
            if layer_name not in valid_layers:
                raise ValueError(
                    f"Unknown ResNet18 layer for unfreezing: {layer_name}. "
                    f"Valid options: {sorted(valid_layers)}"
                )

            layer = getattr(model, layer_name)
            _set_requires_grad(layer, True)

    return model


def build_mobilenetv3_small(
    num_classes: int,
    pretrained: bool = True,
    freeze_backbone: bool = True,
    unfreeze_last_n_blocks: Optional[int] = None,
    dropout: float = 0.2,
) -> nn.Module:
    """
    Build MobileNetV3-Small for document image classification.

    Modes:
    - frozen feature extractor:
        freeze_backbone=True, unfreeze_last_n_blocks=0
    - partial fine-tuning:
        freeze_backbone=True, unfreeze_last_n_blocks=N
    - full fine-tuning:
        freeze_backbone=False
    """
    weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    model = mobilenet_v3_small(weights=weights)

    if freeze_backbone:
        _set_requires_grad(model.features, False)
    else:
        _set_requires_grad(model, True)

    if freeze_backbone and unfreeze_last_n_blocks:
        if unfreeze_last_n_blocks < 0:
            raise ValueError("unfreeze_last_n_blocks must be non-negative.")

        num_blocks = len(model.features)
        if unfreeze_last_n_blocks > num_blocks:
            raise ValueError(
                f"Cannot unfreeze {unfreeze_last_n_blocks} MobileNetV3 blocks; "
                f"model has only {num_blocks} feature blocks."
            )

        for block in model.features[-unfreeze_last_n_blocks:]:
            _set_requires_grad(block, True)

    model = _replace_mobilenetv3_classifier(
        model=model,
        num_classes=num_classes,
        dropout=dropout,
    )

    # The classifier head must always be trainable.
    _set_requires_grad(model.classifier, True)

    return model


def count_parameters(model: nn.Module) -> int:
    """Count all parameters."""
    return sum(parameter.numel() for parameter in model.parameters())


def count_trainable_parameters(model: nn.Module) -> int:
    """Count trainable parameters only."""
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
