from __future__ import annotations

import torch
from PIL import Image

from src.data.transforms import TransformConfig, build_eval_transforms, build_train_transforms, build_transforms


def _make_image(size: tuple[int, int] = (96, 128)) -> Image.Image:
    return Image.new("RGB", size=size, color=(230, 230, 230))


def test_transforms_output_shape() -> None:
    transform = build_eval_transforms(image_size=64)
    output = transform(_make_image())

    assert isinstance(output, torch.Tensor)
    assert output.shape == (3, 64, 64)
    assert torch.isfinite(output).all()


def test_train_transforms_output_shape() -> None:
    transform = build_train_transforms(
        TransformConfig(
            image_size=64,
            resize_before_aug=72,
            random_rotation_degrees=3,
            random_affine_translate=0.03,
            random_affine_scale_min=0.95,
            random_affine_scale_max=1.05,
            brightness=0.15,
            contrast=0.15,
        )
    )
    output = transform(_make_image())

    assert isinstance(output, torch.Tensor)
    assert output.shape == (3, 64, 64)
    assert torch.isfinite(output).all()


def test_build_transforms_dispatches_by_split() -> None:
    train_transform = build_transforms(split="train", image_size=64)
    eval_transform = build_transforms(split="validation", image_size=64)

    assert train_transform(_make_image()).shape == (3, 64, 64)
    assert eval_transform(_make_image()).shape == (3, 64, 64)
