from __future__ import annotations

import argparse
import logging
import sqlite3
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference.benchmark import (
    benchmark_checkpoint,
    benchmark_results_to_rows,
)
from src.utils.config import load_config
from src.utils.device import get_device, get_device_info
from src.utils.seed import set_seed

LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark CNN checkpoint inference latency and throughput."
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Path to model checkpoint. Overrides config checkpoint.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/benchmark.yaml"),
        help="Path to benchmark YAML config.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=["cpu", "cuda"],
        help="Device override.",
    )
    parser.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        default=None,
        help="Batch sizes to benchmark, e.g. --batch-sizes 1 8 32.",
    )
    parser.add_argument(
        "--num-warmup",
        "--warmup-iterations",
        dest="num_warmup",
        type=int,
        default=None,
        help="Number of warmup iterations.",
    )
    parser.add_argument(
        "--num-iterations",
        type=int,
        default=None,
        help="Number of timed iterations.",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=None,
        help="Input image size. Defaults to config or checkpoint data.image_size.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output CSV path. Overrides config output_csv.",
    )
    parser.add_argument(
        "--sqlite-path",
        type=Path,
        default=None,
        help="SQLite DB path. Overrides config sqlite_path.",
    )
    parser.add_argument(
        "--no-sqlite",
        action="store_true",
        help="Disable SQLite benchmark logging.",
    )

    return parser.parse_args()


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def _load_benchmark_config(config_path: Path) -> dict[str, Any]:
    if config_path.exists():
        return load_config(config_path)

    LOGGER.warning("Benchmark config not found, using CLI/default values: %s", config_path)
    return {}


def _require_checkpoint(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")


def _resolve_checkpoint(args: argparse.Namespace, config: dict[str, Any]) -> Path:
    if args.checkpoint is not None:
        return args.checkpoint

    checkpoint_from_config = config.get("checkpoint")

    if checkpoint_from_config is None:
        raise ValueError(
            "Checkpoint path is required. Pass --checkpoint or set checkpoint in config."
        )

    return Path(checkpoint_from_config)


def _resolve_batch_sizes(
    args: argparse.Namespace,
    config: dict[str, Any],
) -> list[int]:
    if args.batch_sizes is not None:
        return [int(value) for value in args.batch_sizes]

    return [int(value) for value in config.get("batch_sizes", [1, 8, 32])]


def _resolve_int(
    cli_value: int | None,
    config: dict[str, Any],
    key: str,
    default: int,
) -> int:
    if cli_value is not None:
        return int(cli_value)

    return int(config.get(key, default))


def _resolve_output_path(
    args: argparse.Namespace,
    config: dict[str, Any],
) -> Path:
    if args.output is not None:
        return args.output

    return Path(config.get("output_csv", "reports/latency_report.csv"))


def _resolve_sqlite_path(
    args: argparse.Namespace,
    config: dict[str, Any],
) -> Path:
    if args.sqlite_path is not None:
        return args.sqlite_path

    return Path(config.get("sqlite_path", "artifacts/experiments.sqlite"))


def _init_db_if_available(sqlite_path: Path) -> None:
    try:
        from src.storage.db import init_db

        init_db(sqlite_path)
    except Exception as error:
        LOGGER.warning(
            "Could not initialize SQLite through src.storage.db.init_db: %s",
            error,
        )


def _log_benchmarks_to_sqlite(
    sqlite_path: Path,
    rows: list[dict[str, Any]],
) -> None:
    sqlite_path.parent.mkdir(parents=True, exist_ok=True)
    _init_db_if_available(sqlite_path)

    values = [
        (
            row["experiment_id"],
            row["device"],
            int(row["batch_size"]),
            int(row["num_samples"]),
            float(row["latency_ms_mean"]),
            float(row["latency_ms_p50"]),
            float(row["latency_ms_p95"]),
            float(row["throughput_images_per_sec"]),
            float(row["model_size_mb"]),
        )
        for row in rows
    ]

    with sqlite3.connect(sqlite_path) as connection:
        connection.executemany(
            """
            INSERT INTO inference_benchmarks (
                experiment_id,
                device,
                batch_size,
                num_samples,
                latency_ms_mean,
                latency_ms_p50,
                latency_ms_p95,
                throughput_images_per_sec,
                model_size_mb
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            values,
        )

    LOGGER.info("Logged inference benchmarks to SQLite: %s", sqlite_path)


def main() -> None:
    setup_logging()
    args = parse_args()

    config = _load_benchmark_config(args.config)

    seed = int(config.get("seed", 42))
    set_seed(seed)

    checkpoint_path = _resolve_checkpoint(args, config)
    _require_checkpoint(checkpoint_path)

    batch_sizes = _resolve_batch_sizes(args, config)
    num_warmup = _resolve_int(args.num_warmup, config, "num_warmup", 10)
    num_iterations = _resolve_int(args.num_iterations, config, "num_iterations", 100)
    image_size = _resolve_int(args.image_size, config, "image_size", 224)

    output_path = _resolve_output_path(args, config)
    sqlite_path = _resolve_sqlite_path(args, config)

    device = get_device(args.device or config.get("device"))

    LOGGER.info("Running inference benchmark.")
    LOGGER.info("Checkpoint: %s", checkpoint_path)
    LOGGER.info("Device: %s", device)
    LOGGER.info("Device info: %s", get_device_info())
    LOGGER.info("Batch sizes: %s", batch_sizes)
    LOGGER.info("Image size: %d", image_size)
    LOGGER.info("Warmup iterations: %d", num_warmup)
    LOGGER.info("Timed iterations: %d", num_iterations)

    try:
        results = benchmark_checkpoint(
            checkpoint_path=checkpoint_path,
            device=device,
            batch_sizes=batch_sizes,
            image_size=image_size,
            num_warmup=num_warmup,
            num_iterations=num_iterations,
        )
    except RuntimeError as error:
        message = str(error).lower()

        if "out of memory" in message or "cuda" in message and "memory" in message:
            raise RuntimeError(
                "CUDA out-of-memory during inference benchmark. "
                "Try reducing --batch-sizes, for example: --batch-sizes 1 8, "
                "or run on CPU with --device cpu."
            ) from error

        raise

    rows = benchmark_results_to_rows(results)
    results_df = pd.DataFrame(rows)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(output_path, index=False)

    LOGGER.info("Saved latency report: %s", output_path)
    LOGGER.info("Benchmark results:\n%s", results_df.to_string(index=False))

    if not args.no_sqlite:
        try:
            _log_benchmarks_to_sqlite(
                sqlite_path=sqlite_path,
                rows=rows,
            )
        except Exception as error:
            LOGGER.warning(
                "SQLite benchmark logging failed, but CSV was saved successfully: %s",
                error,
            )
    else:
        LOGGER.info("SQLite logging disabled by --no-sqlite.")


if __name__ == "__main__":
    main()
