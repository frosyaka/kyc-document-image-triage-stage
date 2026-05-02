import logging
from typing import Any

import torch

logger = logging.getLogger(__name__)


def get_device(preferred: str | None = None, strict: bool = False) -> torch.device:
    """Return the requested torch device with a safe CUDA fallback.

    Args:
        preferred: None, "cpu", or "cuda".
        strict: If True, requesting CUDA without availability raises an error.
            If False, the function logs a warning and falls back to CPU.
    """
    if preferred is not None:
        preferred = preferred.lower().strip()

    if preferred not in {None, "cpu", "cuda"}:
        raise ValueError("preferred must be one of: None, 'cpu', 'cuda'")

    cuda_available = torch.cuda.is_available()

    if preferred == "cpu":
        return torch.device("cpu")

    if preferred == "cuda":
        if cuda_available:
            return torch.device("cuda")

        message = "CUDA was requested but is not available."
        if strict:
            raise RuntimeError(message)

        logger.warning("%s Falling back to CPU.", message)
        return torch.device("cpu")

    return torch.device("cuda" if cuda_available else "cpu")


def get_device_info() -> dict[str, Any]:
    """Return environment metadata for experiment tracking."""
    cuda_available = torch.cuda.is_available()

    info: dict[str, Any] = {
        "torch_version": torch.__version__,
        "cuda_available": cuda_available,
        "cuda_version": torch.version.cuda,
        "device_count": torch.cuda.device_count() if cuda_available else 0,
        "gpu_name": None,
    }

    if cuda_available:
        current_device = torch.cuda.current_device()
        info["gpu_name"] = torch.cuda.get_device_name(current_device)
        info["current_device_index"] = current_device

    return info
