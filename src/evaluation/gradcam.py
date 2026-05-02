from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

LOGGER = logging.getLogger(__name__)

try:
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    _GRADCAM_AVAILABLE = True
    _GRADCAM_IMPORT_ERROR = None
except ImportError as error:  # pragma: no cover
    GradCAM = None
    show_cam_on_image = None
    ClassifierOutputTarget = None
    _GRADCAM_AVAILABLE = False
    _GRADCAM_IMPORT_ERROR = error


REQUIRED_PREDICTION_COLUMNS = {
    "sample_id",
    "true_label",
    "predicted_label",
    "confidence",
    "is_correct",
}


@dataclass
class GradCAMExample:
    sample_id: str
    image_path: Path
    true_label: str
    predicted_label: str
    confidence: float
    category: str
    route: str | None = None
    route_reason: str | None = None
    pair_name: str | None = None


def ensure_gradcam_available() -> None:
    if _GRADCAM_AVAILABLE:
        return

    raise ImportError(
        "Grad-CAM dependency is not installed. "
        "Install it with:\n"
        r".\.venv\Scripts\python.exe -m pip install grad-cam"
    ) from _GRADCAM_IMPORT_ERROR


def validate_predictions_df(predictions_df: pd.DataFrame) -> None:
    missing_columns = REQUIRED_PREDICTION_COLUMNS - set(predictions_df.columns)
    if missing_columns:
        raise ValueError(
            f"Predictions DataFrame is missing required columns: {sorted(missing_columns)}"
        )


def attach_image_paths(
    predictions_df: pd.DataFrame,
    splits_df: pd.DataFrame,
) -> pd.DataFrame:
    required_split_columns = {"sample_id", "image_path"}
    missing_split_columns = required_split_columns - set(splits_df.columns)
    if missing_split_columns:
        raise ValueError(
            f"Splits DataFrame is missing required columns: {sorted(missing_split_columns)}"
        )

    merged = predictions_df.merge(
        splits_df[["sample_id", "image_path"]],
        on="sample_id",
        how="left",
        validate="one_to_one",
    )

    missing_paths = merged["image_path"].isna().sum()
    if missing_paths > 0:
        raise ValueError(
            f"Failed to attach image_path for {missing_paths} prediction rows."
        )

    return merged


def _normalize_architecture_name(architecture: str) -> str:
    return architecture.strip().lower().replace("-", "_")


def get_target_layers(model: torch.nn.Module, architecture: str) -> list[torch.nn.Module]:
    normalized_architecture = _normalize_architecture_name(architecture)

    if normalized_architecture == "resnet18":
        if not hasattr(model, "layer4"):
            raise ValueError("Model does not have layer4 required for ResNet18 Grad-CAM.")
        return [model.layer4[-1]]

    if normalized_architecture in {"mobilenet_v3_small", "mobilenetv3_small"}:
        if not hasattr(model, "features"):
            raise ValueError(
                "Model does not have features required for MobileNetV3-Small Grad-CAM."
            )
        return [model.features[-1]]

    raise ValueError(
        f"Grad-CAM target layer selection is not implemented for architecture: {architecture}"
    )


def select_gradcam_examples(
    predictions_df: pd.DataFrame,
    max_examples_per_group: int = 4,
) -> dict[str, list[GradCAMExample]]:
    validate_predictions_df(predictions_df)

    if "image_path" not in predictions_df.columns:
        raise ValueError(
            "Predictions DataFrame must contain image_path before selecting Grad-CAM examples."
        )

    examples: dict[str, list[GradCAMExample]] = {
        "correct_high_confidence": [],
        "wrong_high_confidence": [],
        "low_confidence": [],
        "top_confused_pair": [],
    }

    working_df = predictions_df.copy()
    working_df["confidence"] = working_df["confidence"].astype(float)
    working_df["is_correct"] = working_df["is_correct"].astype(int)

    correct_high = (
        working_df[working_df["is_correct"] == 1]
        .sort_values("confidence", ascending=False)
        .head(max_examples_per_group)
    )

    wrong_high = (
        working_df[working_df["is_correct"] == 0]
        .sort_values("confidence", ascending=False)
        .head(max_examples_per_group)
    )

    low_conf = working_df.sort_values("confidence", ascending=True).head(max_examples_per_group)

    examples["correct_high_confidence"] = _rows_to_examples(
        correct_high,
        category="correct_high_confidence",
    )
    examples["wrong_high_confidence"] = _rows_to_examples(
        wrong_high,
        category="wrong_high_confidence",
    )
    examples["low_confidence"] = _rows_to_examples(
        low_conf,
        category="low_confidence",
    )

    incorrect_df = working_df[working_df["is_correct"] == 0].copy()
    if not incorrect_df.empty:
        confused_pairs = (
            incorrect_df.groupby(["true_label", "predicted_label"])
            .size()
            .reset_index(name="count")
            .sort_values(["count", "true_label", "predicted_label"], ascending=[False, True, True])
        )

        if not confused_pairs.empty:
            top_pair = confused_pairs.iloc[0]
            pair_true = str(top_pair["true_label"])
            pair_pred = str(top_pair["predicted_label"])
            pair_name = f"{pair_true}_as_{pair_pred}"

            top_pair_examples = (
                incorrect_df[
                    (incorrect_df["true_label"] == pair_true)
                    & (incorrect_df["predicted_label"] == pair_pred)
                ]
                .sort_values("confidence", ascending=False)
                .head(max_examples_per_group)
            )

            examples["top_confused_pair"] = _rows_to_examples(
                top_pair_examples,
                category="top_confused_pair",
                pair_name=pair_name,
            )

    return examples


def _rows_to_examples(
    rows: pd.DataFrame,
    category: str,
    pair_name: str | None = None,
) -> list[GradCAMExample]:
    examples: list[GradCAMExample] = []

    for _, row in rows.iterrows():
        examples.append(
            GradCAMExample(
                sample_id=str(row["sample_id"]),
                image_path=Path(str(row["image_path"])),
                true_label=str(row["true_label"]),
                predicted_label=str(row["predicted_label"]),
                confidence=float(row["confidence"]),
                category=category,
                route=str(row["route"]) if "route" in row and pd.notna(row["route"]) else None,
                route_reason=(
                    str(row["route_reason"])
                    if "route_reason" in row and pd.notna(row["route_reason"])
                    else None
                ),
                pair_name=pair_name,
            )
        )

    return examples


def load_image_and_tensor(
    image_path: Path,
    transform,
) -> tuple[np.ndarray, torch.Tensor]:
    """
    Load image and return:
    - RGB image resized to model input size as float array in [0, 1]
    - transformed tensor with batch dimension

    The RGB image must have the same spatial size as the tensor because
    pytorch-grad-cam show_cam_on_image expects matching HxW.
    """
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0)

    input_height = int(tensor.shape[-2])
    input_width = int(tensor.shape[-1])

    display_image = image.resize((input_width, input_height))
    image_rgb = np.asarray(display_image).astype(np.float32) / 255.0

    return image_rgb, tensor

def _set_requires_grad(module: torch.nn.Module, requires_grad: bool) -> None:
    for parameter in module.parameters():
        parameter.requires_grad = requires_grad


def _get_requires_grad_state(module: torch.nn.Module) -> list[bool]:
    return [parameter.requires_grad for parameter in module.parameters()]


def _restore_requires_grad_state(
    module: torch.nn.Module,
    state: list[bool],
) -> None:
    parameters = list(module.parameters())

    if len(parameters) != len(state):
        raise ValueError("Cannot restore requires_grad state: parameter count changed.")

    for parameter, requires_grad in zip(parameters, state):
        parameter.requires_grad = requires_grad

def generate_gradcam_overlay(
    model: torch.nn.Module,
    architecture: str,
    input_tensor: torch.Tensor,
    rgb_image: np.ndarray,
    target_class_idx: int,
) -> np.ndarray:
    """
    Generate Grad-CAM overlay.

    Important for frozen backbones:
    Grad-CAM needs gradients for target layer activations. If the backbone is
    fully frozen and the input tensor does not require grad, pytorch-grad-cam
    receives grads=None. We therefore enable gradients for the input tensor and
    target layer parameters only during CAM generation, then restore the original
    requires_grad state.
    """
    ensure_gradcam_available()

    model.eval()
    target_layers = get_target_layers(model, architecture)
    targets = [ClassifierOutputTarget(target_class_idx)]

    # Grad-CAM needs gradients even during evaluation.
    input_tensor = input_tensor.clone().detach().requires_grad_(True)

    target_layer_states = [
        _get_requires_grad_state(layer)
        for layer in target_layers
    ]

    try:
        for layer in target_layers:
            _set_requires_grad(layer, True)

        with GradCAM(model=model, target_layers=target_layers) as cam:
            grayscale_cam = cam(
                input_tensor=input_tensor,
                targets=targets,
            )[0]

        overlay = show_cam_on_image(
            rgb_image,
            grayscale_cam,
            use_rgb=True,
        )

        return overlay

    finally:
        for layer, state in zip(target_layers, target_layer_states):
            _restore_requires_grad_state(layer, state)

def save_gradcam_figure(
    original_rgb: np.ndarray,
    overlay_rgb: np.ndarray,
    example: GradCAMExample,
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))

    axes[0].imshow(original_rgb)
    axes[0].set_title("Original image")
    axes[0].axis("off")

    axes[1].imshow(overlay_rgb)
    axes[1].set_title("Grad-CAM overlay")
    axes[1].axis("off")

    title_lines = [
        f"sample_id={example.sample_id}",
        f"true={example.true_label} | pred={example.predicted_label}",
        f"confidence={example.confidence:.4f}",
    ]

    if example.route is not None:
        title_lines.append(f"route={example.route}")

    if example.route_reason is not None:
        title_lines.append(f"reason={example.route_reason}")

    if example.pair_name is not None:
        title_lines.append(f"pair={example.pair_name}")

    fig.suptitle("\n".join(title_lines), fontsize=11)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    
def _safe_filename_part(value: str) -> str:
    return (
        str(value)
        .replace("/", "_")
        .replace("\\", "_")
        .replace(" ", "_")
        .replace(":", "_")
        .replace("|", "_")
    )

def run_gradcam_for_examples(
    model: torch.nn.Module,
    architecture: str,
    class_to_idx: dict[str, int],
    transform,
    examples_by_group: dict[str, list[GradCAMExample]],
    output_dir: Path,
    device: torch.device,
) -> list[Path]:
    ensure_gradcam_available()

    model.eval()
    saved_paths: list[Path] = []

    for category, examples in examples_by_group.items():
        for index, example in enumerate(examples, start=1):
            if example.predicted_label not in class_to_idx:
                LOGGER.warning(
                    "Skipping sample %s because predicted_label=%s is missing from class_to_idx.",
                    example.sample_id,
                    example.predicted_label,
                )
                continue

            rgb_image, input_tensor = load_image_and_tensor(
                image_path=example.image_path,
                transform=transform,
            )
            input_tensor = input_tensor.to(device)

            target_class_idx = int(class_to_idx[example.predicted_label])

            overlay = generate_gradcam_overlay(
                model=model,
                architecture=architecture,
                input_tensor=input_tensor,
                rgb_image=rgb_image,
                target_class_idx=target_class_idx,
            )

            safe_sample_id = _safe_filename_part(example.sample_id)
            safe_true_label = _safe_filename_part(example.true_label)
            safe_predicted_label = _safe_filename_part(example.predicted_label)
            safe_confidence = f"{example.confidence:.3f}".replace(".", "p")

            route_part = ""
            if example.route is not None:
                route_part = f"__route-{_safe_filename_part(example.route)}"

            filename = (
                f"{index:02d}"
                f"__sample-{safe_sample_id}"
                f"__true-{safe_true_label}"
                f"__pred-{safe_predicted_label}"
                f"__conf-{safe_confidence}"
                f"{route_part}.png"
            )

            category_dir = output_dir / category
            if category == "top_confused_pair" and example.pair_name is not None:
                category_dir = category_dir / example.pair_name

            output_path = category_dir / filename

            save_gradcam_figure(
                original_rgb=rgb_image,
                overlay_rgb=overlay,
                example=example,
                output_path=output_path,
            )
            saved_paths.append(output_path)

    return saved_paths