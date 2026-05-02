import torch
import torch.nn as nn

from src.models.cnn import count_trainable_parameters
from src.models.factory import build_model


def test_resnet18_frozen_forward_shape():
    model = build_model(
        architecture="resnet18",
        num_classes=10,
        pretrained=False,
        freeze_backbone=True,
        unfreeze_layers=[],
        dropout=0.2,
    )

    model.eval()

    x = torch.randn(2, 3, 224, 224)

    with torch.inference_mode():
        y = model(x)

    assert y.shape == (2, 10)


def test_resnet18_partial_finetune_forward_shape():
    model = build_model(
        architecture="resnet18",
        num_classes=10,
        pretrained=False,
        freeze_backbone=True,
        unfreeze_layers=["layer4"],
        dropout=0.2,
    )

    model.eval()

    x = torch.randn(2, 3, 224, 224)

    with torch.inference_mode():
        y = model(x)

    assert y.shape == (2, 10)


def test_resnet18_partial_finetune_has_more_trainable_params_than_frozen():
    frozen_model = build_model(
        architecture="resnet18",
        num_classes=10,
        pretrained=False,
        freeze_backbone=True,
        unfreeze_layers=[],
        dropout=0.2,
    )

    finetune_model = build_model(
        architecture="resnet18",
        num_classes=10,
        pretrained=False,
        freeze_backbone=True,
        unfreeze_layers=["layer4"],
        dropout=0.2,
    )

    assert count_trainable_parameters(finetune_model) > count_trainable_parameters(
        frozen_model
    )


def test_mobilenetv3_small_forward_shape():
    model = build_model(
        architecture="mobilenetv3_small",
        num_classes=10,
        pretrained=False,
        freeze_backbone=True,
        unfreeze_last_n_blocks=2,
        dropout=0.2,
    )

    model.eval()

    x = torch.randn(2, 3, 224, 224)

    with torch.inference_mode():
        y = model(x)

    assert y.shape == (2, 10)


def test_loss_is_finite():
    model = build_model(
        architecture="resnet18",
        num_classes=10,
        pretrained=False,
        freeze_backbone=True,
        unfreeze_layers=[],
        dropout=0.2,
    )

    model.train()

    x = torch.randn(2, 3, 224, 224)
    labels = torch.tensor([0, 1], dtype=torch.long)

    logits = model(x)
    loss = nn.CrossEntropyLoss()(logits, labels)

    assert torch.isfinite(loss)

def test_resnet18_frozen_requires_grad_flags():
    model = build_model(
        architecture="resnet18",
        num_classes=10,
        pretrained=False,
        freeze_backbone=True,
        unfreeze_layers=[],
        dropout=0.2,
    )

    backbone_parameters = [
        parameter
        for name, parameter in model.named_parameters()
        if not name.startswith("fc.")
    ]

    head_parameters = [
        parameter
        for name, parameter in model.named_parameters()
        if name.startswith("fc.")
    ]

    assert backbone_parameters
    assert head_parameters
    assert all(not parameter.requires_grad for parameter in backbone_parameters)
    assert all(parameter.requires_grad for parameter in head_parameters)


def test_resnet18_layer4_unfrozen_requires_grad_flags():
    model = build_model(
        architecture="resnet18",
        num_classes=10,
        pretrained=False,
        freeze_backbone=True,
        unfreeze_layers=["layer4"],
        dropout=0.2,
    )

    layer4_parameters = [
        parameter
        for name, parameter in model.named_parameters()
        if name.startswith("layer4.")
    ]

    frozen_backbone_parameters = [
        parameter
        for name, parameter in model.named_parameters()
        if not name.startswith("layer4.") and not name.startswith("fc.")
    ]

    head_parameters = [
        parameter
        for name, parameter in model.named_parameters()
        if name.startswith("fc.")
    ]

    assert layer4_parameters
    assert frozen_backbone_parameters
    assert head_parameters

    assert all(parameter.requires_grad for parameter in layer4_parameters)
    assert all(not parameter.requires_grad for parameter in frozen_backbone_parameters)
    assert all(parameter.requires_grad for parameter in head_parameters)
