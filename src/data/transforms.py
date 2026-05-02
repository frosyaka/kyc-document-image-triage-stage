from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from torchvision import transforms
from torchvision.transforms import InterpolationMode

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class TransformConfig:
    """Configuration for document-safe image transforms."""

    image_size: int = 224
    resize_before_aug: int = 256
    random_rotation_degrees: float = 3.0
    random_affine_translate: float = 0.03
    random_affine_scale_min: float = 0.95
    random_affine_scale_max: float = 1.05
    brightness: float = 0.15
    contrast: float = 0.15
    mean: Sequence[float] = IMAGENET_MEAN
    std: Sequence[float] = IMAGENET_STD


def build_train_transforms(config: TransformConfig | None = None) -> transforms.Compose:
    """Build conservative train augmentations for document images.

    Documents are orientation- and layout-sensitive. Therefore this pipeline avoids:
    - horizontal flip;
    - vertical flip;
    - aggressive random crop;
    - CutMix;
    - MixUp;
    - uncontrolled RandAugment.
    """
    cfg = config or TransformConfig()

    return transforms.Compose(
        [
            transforms.Resize(
                (cfg.resize_before_aug, cfg.resize_before_aug),
                interpolation=InterpolationMode.BILINEAR,
            ),
            transforms.RandomRotation(
                degrees=cfg.random_rotation_degrees,
                interpolation=InterpolationMode.BILINEAR,
                fill=255,
            ),
            transforms.RandomAffine(
                degrees=0,
                translate=(cfg.random_affine_translate, cfg.random_affine_translate),
                scale=(cfg.random_affine_scale_min, cfg.random_affine_scale_max),
                interpolation=InterpolationMode.BILINEAR,
                fill=255,
            ),
            transforms.ColorJitter(
                brightness=cfg.brightness,
                contrast=cfg.contrast,
            ),
            transforms.Resize(
                (cfg.image_size, cfg.image_size),
                interpolation=InterpolationMode.BILINEAR,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=list(cfg.mean), std=list(cfg.std)),
        ]
    )


def build_eval_transforms(
    image_size: int = 224,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
) -> transforms.Compose:
    """Build deterministic validation/test transforms."""
    return transforms.Compose(
        [
            transforms.Resize(
                (image_size, image_size),
                interpolation=InterpolationMode.BILINEAR,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=list(mean), std=list(std)),
        ]
    )


def get_train_transforms(image_size: int = 224) -> transforms.Compose:
    """Public train transform API expected by the project checklist."""
    return build_train_transforms(TransformConfig(image_size=image_size))


def get_eval_transforms(image_size: int = 224) -> transforms.Compose:
    """Public eval transform API expected by the project checklist."""
    return build_eval_transforms(image_size=image_size)


def build_transforms(
    split: str,
    image_size: int = 224,
    config: TransformConfig | None = None,
) -> transforms.Compose:
    """Dispatch transforms by split name."""
    normalized_split = split.lower().strip()

    if normalized_split == "train":
        if config is None:
            config = TransformConfig(image_size=image_size)
        return build_train_transforms(config)

    if normalized_split in {"validation", "valid", "val", "dev", "test", "eval"}:
        return build_eval_transforms(image_size=image_size)

    raise ValueError(
        "Unsupported split for transforms. "
        "Expected one of: train, validation, valid, val, dev, test, eval. "
        f"Got: {split!r}"
    )