from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn as nn

from src.models.factory import build_model
from src.training.checkpointing import load_checkpoint


@dataclass(frozen=True)
class BenchmarkResult:
    experiment_id: str
    checkpoint_path: str
    device: str
    batch_size: int
    num_warmup: int
    num_iterations: int
    num_samples: int
    image_size: int
    latency_ms_mean: float
    latency_ms_p50: float
    latency_ms_p95: float
    throughput_images_per_sec: float
    model_size_mb: float


def get_model_size_mb(checkpoint_path: str | Path) -> float:
    """
    Return checkpoint file size in MB.

    For this MVP, model_size_mb is based on the saved checkpoint file size.
    """
    path = Path(checkpoint_path)

    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    return float(path.stat().st_size / (1024 * 1024))


def synchronize_if_needed(device: torch.device) -> None:
    """
    Synchronize CUDA kernels before/after timing if using GPU.
    """
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def load_model_from_checkpoint(
    checkpoint_path: str | Path,
    device: torch.device,
) -> tuple[nn.Module, dict[str, Any], str, list[str]]:
    """
    Load checkpoint and rebuild model from checkpoint config.

    Returns:
    - model
    - checkpoint
    - experiment_id
    - class_names
    """
    checkpoint_path = Path(checkpoint_path)

    checkpoint = load_checkpoint(
        path=checkpoint_path,
        model=None,
        optimizer=None,
        map_location="cpu",
    )

    config = checkpoint.get("config", {})
    if not config:
        raise ValueError("Checkpoint does not contain config.")

    class_to_idx = checkpoint.get("class_to_idx", {})
    if not class_to_idx:
        raise ValueError("Checkpoint does not contain non-empty class_to_idx.")

    class_names = [
        class_name
        for class_name, _ in sorted(
            class_to_idx.items(),
            key=lambda item: int(item[1]),
        )
    ]

    experiment_id = str(config.get("experiment_name") or checkpoint_path.parent.name)

    data_config = config.get("data", {})
    model_config = config.get("model", {})

    num_classes = int(data_config.get("num_classes", len(class_names)))
    if num_classes != len(class_names):
        num_classes = len(class_names)

    model = build_model(
        architecture=model_config.get("architecture", "resnet18"),
        num_classes=num_classes,
        pretrained=False,
        freeze_backbone=bool(model_config.get("freeze_backbone", True)),
        unfreeze_layers=model_config.get("unfreeze_layers", None),
        unfreeze_last_n_blocks=model_config.get("unfreeze_last_n_blocks", None),
        dropout=float(model_config.get("dropout", 0.2)),
    )

    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device)
    model.eval()

    return model, checkpoint, experiment_id, class_names


def benchmark_model(
    model: nn.Module,
    checkpoint_path: str | Path,
    experiment_id: str,
    device: torch.device,
    batch_sizes: Iterable[int],
    image_size: int = 224,
    num_warmup: int = 10,
    num_iterations: int = 100,
) -> list[BenchmarkResult]:
    """
    Benchmark model inference using synthetic image tensors.

    Latency metrics are measured per batch forward pass.
    Throughput is measured in images/sec.
    """
    if image_size <= 0:
        raise ValueError(f"image_size must be positive, got {image_size}.")

    if num_warmup < 0:
        raise ValueError(f"num_warmup must be >= 0, got {num_warmup}.")

    if num_iterations <= 0:
        raise ValueError(f"num_iterations must be positive, got {num_iterations}.")

    batch_sizes = [int(batch_size) for batch_size in batch_sizes]

    if not batch_sizes:
        raise ValueError("batch_sizes must not be empty.")

    for batch_size in batch_sizes:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}.")

    model_size_mb = get_model_size_mb(checkpoint_path)

    results: list[BenchmarkResult] = []

    model.eval()

    for batch_size in batch_sizes:
        inputs = torch.randn(
            batch_size,
            3,
            image_size,
            image_size,
            device=device,
        )

        with torch.inference_mode():
            for _ in range(num_warmup):
                _ = model(inputs)

            synchronize_if_needed(device)

            latencies_ms: list[float] = []

            for _ in range(num_iterations):
                synchronize_if_needed(device)
                start_time = time.perf_counter()

                _ = model(inputs)

                synchronize_if_needed(device)
                end_time = time.perf_counter()

                latencies_ms.append((end_time - start_time) * 1000.0)

        latency_array = np.asarray(latencies_ms, dtype=np.float64)

        latency_ms_mean = float(np.mean(latency_array))
        latency_ms_p50 = float(np.percentile(latency_array, 50))
        latency_ms_p95 = float(np.percentile(latency_array, 95))

        total_time_seconds = float(np.sum(latency_array) / 1000.0)
        num_samples = int(batch_size * num_iterations)

        throughput = (
            float(num_samples / total_time_seconds)
            if total_time_seconds > 0
            else float("nan")
        )

        results.append(
            BenchmarkResult(
                experiment_id=experiment_id,
                checkpoint_path=str(Path(checkpoint_path)),
                device=str(device),
                batch_size=batch_size,
                num_warmup=int(num_warmup),
                num_iterations=int(num_iterations),
                num_samples=num_samples,
                image_size=int(image_size),
                latency_ms_mean=latency_ms_mean,
                latency_ms_p50=latency_ms_p50,
                latency_ms_p95=latency_ms_p95,
                throughput_images_per_sec=throughput,
                model_size_mb=model_size_mb,
            )
        )

    return results


def benchmark_checkpoint(
    checkpoint_path: str | Path,
    device: torch.device,
    batch_sizes: Iterable[int],
    image_size: int = 224,
    num_warmup: int = 10,
    num_iterations: int = 100,
) -> list[BenchmarkResult]:
    """
    Load model from checkpoint and run inference benchmark.
    """
    model, _, experiment_id, _ = load_model_from_checkpoint(
        checkpoint_path=checkpoint_path,
        device=device,
    )

    return benchmark_model(
        model=model,
        checkpoint_path=checkpoint_path,
        experiment_id=experiment_id,
        device=device,
        batch_sizes=batch_sizes,
        image_size=image_size,
        num_warmup=num_warmup,
        num_iterations=num_iterations,
    )


def benchmark_results_to_rows(
    results: list[BenchmarkResult],
) -> list[dict[str, Any]]:
    """
    Convert benchmark dataclass results into serializable dictionaries.
    """
    return [
        {
            "experiment_id": result.experiment_id,
            "checkpoint_path": result.checkpoint_path,
            "device": result.device,
            "batch_size": result.batch_size,
            "num_warmup": result.num_warmup,
            "num_iterations": result.num_iterations,
            "num_samples": result.num_samples,
            "image_size": result.image_size,
            "latency_ms_mean": result.latency_ms_mean,
            "latency_ms_p50": result.latency_ms_p50,
            "latency_ms_p95": result.latency_ms_p95,
            "throughput_images_per_sec": result.throughput_images_per_sec,
            "model_size_mb": result.model_size_mb,
        }
        for result in results
    ]
