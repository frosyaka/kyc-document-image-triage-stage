from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn
from torch.optim import Optimizer


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: Optional[Optimizer] = None,
    epoch: int = 0,
    best_val_macro_f1: float = float("-inf"),
    class_to_idx: Optional[dict[str, int]] = None,
    config: Optional[dict[str, Any]] = None,
    extra: Optional[dict[str, Any]] = None,
) -> Path:
    """
    Save a training checkpoint.

    Required checkpoint fields for this project:
    - model_state_dict
    - optimizer_state_dict
    - epoch
    - best_val_macro_f1
    - class_to_idx
    - config
    """
    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint: dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "epoch": int(epoch),
        "best_val_macro_f1": float(best_val_macro_f1),
        "class_to_idx": class_to_idx or {},
        "config": config or {},
    }

    if optimizer is not None:
        checkpoint["optimizer_state_dict"] = optimizer.state_dict()

    if extra:
        checkpoint.update(extra)

    torch.save(checkpoint, checkpoint_path)

    return checkpoint_path


def load_checkpoint(
    path: str | Path,
    model: Optional[nn.Module] = None,
    optimizer: Optional[Optimizer] = None,
    map_location: str | torch.device = "cpu",
    strict: bool = True,
) -> dict[str, Any]:
    """
    Load a checkpoint.

    If model is provided, load model_state_dict.
    If optimizer is provided and optimizer_state_dict exists, load it.
    """
    checkpoint_path = Path(path)

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    try:
        checkpoint = torch.load(
            checkpoint_path,
            map_location=map_location,
            weights_only=False,
        )
    except TypeError:
        # Compatibility with older torch versions.
        checkpoint = torch.load(checkpoint_path, map_location=map_location)

    if "model_state_dict" not in checkpoint:
        raise KeyError(
            f"Invalid checkpoint: missing 'model_state_dict' in {checkpoint_path}"
        )

    if model is not None:
        model.load_state_dict(checkpoint["model_state_dict"], strict=strict)

    if optimizer is not None:
        optimizer_state = checkpoint.get("optimizer_state_dict")
        if optimizer_state is None:
            raise KeyError(
                f"Checkpoint does not contain optimizer_state_dict: {checkpoint_path}"
            )
        optimizer.load_state_dict(optimizer_state)

    return checkpoint


def get_checkpoint_paths(checkpoint_dir: str | Path) -> dict[str, Path]:
    """
    Return canonical best/last checkpoint paths for an experiment directory.
    """
    checkpoint_directory = Path(checkpoint_dir)
    return {
        "best": checkpoint_directory / "best.pt",
        "last": checkpoint_directory / "last.pt",
    }
