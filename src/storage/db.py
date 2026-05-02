from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

SCHEMA_PATH = Path(__file__).resolve().with_name("schema.sql")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _to_json_or_none(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _none_if_nan(value: Any) -> Any:
    if pd.isna(value):
        return None
    return value


def _connect(sqlite_path: str | Path) -> sqlite3.Connection:
    path = Path(sqlite_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA foreign_keys = ON;")
    return connection


def init_db(sqlite_path: str | Path, schema_path: str | Path | None = None) -> Path:
    """Initialize the SQLite database using the project schema.

    Parameters
    ----------
    sqlite_path:
        Target SQLite database path, for example ``artifacts/experiments.sqlite``.
    schema_path:
        Optional custom schema path. By default, uses ``src/storage/schema.sql``.
    """
    db_path = Path(sqlite_path)
    schema_file = Path(schema_path) if schema_path is not None else SCHEMA_PATH

    if not schema_file.exists():
        raise FileNotFoundError(f"SQLite schema file not found: {schema_file}")

    schema_sql = schema_file.read_text(encoding="utf-8")
    with _connect(db_path) as connection:
        connection.executescript(schema_sql)

    return db_path


def clear_experiment_records(sqlite_path: str | Path, experiment_id: str) -> None:
    """Delete an experiment and dependent rows for idempotent re-runs.

    Child tables are cleared before the parent table because the schema does
    not use ON DELETE CASCADE. All values are passed as SQL parameters.
    """
    init_db(sqlite_path)

    with _connect(sqlite_path) as connection:
        for table_name in (
            "predictions",
            "class_metrics",
            "metrics",
            "inference_benchmarks",
            "experiments",
        ):
            connection.execute(
                f"DELETE FROM {table_name} WHERE experiment_id = ?;",
                (experiment_id,),
            )

def insert_experiment(
    sqlite_path: str | Path,
    *,
    experiment_id: str,
    model_name: str,
    created_at: str | None = None,
    backbone: str | None = None,
    training_strategy: str | None = None,
    image_size: int | None = None,
    batch_size: int | None = None,
    optimizer: str | None = None,
    learning_rate: float | None = None,
    weight_decay: float | None = None,
    scheduler: str | None = None,
    augmentations: str | Mapping[str, Any] | Sequence[Any] | None = None,
    seed: int | None = None,
    device: str | None = None,
    notes: str | None = None,
    replace: bool = True,
) -> str:
    """Insert or replace one experiment row.

    All values are written through parameterized SQL. ``augmentations`` may be a
    dict/list and will be serialized to JSON.
    """
    init_db(sqlite_path)

    statement = """
        INSERT {conflict_clause} INTO experiments (
            experiment_id,
            created_at,
            model_name,
            backbone,
            training_strategy,
            image_size,
            batch_size,
            optimizer,
            learning_rate,
            weight_decay,
            scheduler,
            augmentations,
            seed,
            device,
            notes
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
    """.format(conflict_clause="OR REPLACE" if replace else "")

    params = (
        experiment_id,
        created_at or _utc_now_iso(),
        model_name,
        backbone,
        training_strategy,
        image_size,
        batch_size,
        optimizer,
        learning_rate,
        weight_decay,
        scheduler,
        _to_json_or_none(augmentations),
        seed,
        device,
        notes,
    )

    with _connect(sqlite_path) as connection:
        connection.execute(statement, params)

    return experiment_id


def insert_metrics(
    sqlite_path: str | Path,
    *,
    experiment_id: str,
    split: str,
    accuracy: float | None = None,
    macro_f1: float | None = None,
    weighted_f1: float | None = None,
    top2_accuracy: float | None = None,
    loss: float | None = None,
) -> int:
    """Insert one aggregate metrics row and return the SQLite row id."""
    init_db(sqlite_path)

    with _connect(sqlite_path) as connection:
        cursor = connection.execute(
            """
            INSERT INTO metrics (
                experiment_id,
                split,
                accuracy,
                macro_f1,
                weighted_f1,
                top2_accuracy,
                loss
            ) VALUES (?, ?, ?, ?, ?, ?, ?);
            """,
            (
                experiment_id,
                split,
                accuracy,
                macro_f1,
                weighted_f1,
                top2_accuracy,
                loss,
            ),
        )
        return int(cursor.lastrowid)


def _records_from_dataframe_or_sequence(data: pd.DataFrame | Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    if isinstance(data, pd.DataFrame):
        return data.to_dict(orient="records")
    return [dict(row) for row in data]


def insert_class_metrics(
    sqlite_path: str | Path,
    *,
    experiment_id: str,
    split: str,
    class_metrics: pd.DataFrame | Sequence[Mapping[str, Any]],
) -> int:
    """Insert per-class metrics rows.

    Accepted row keys:
    - class_name or label
    - precision
    - recall
    - f1, f1_score, or f1-score
    - support
    """
    init_db(sqlite_path)
    records = _records_from_dataframe_or_sequence(class_metrics)

    params: list[tuple[Any, ...]] = []
    for row in records:
        class_name = row.get("class_name", row.get("label"))
        if class_name is None:
            raise ValueError("Each class metric row must contain 'class_name' or 'label'.")

        params.append(
            (
                experiment_id,
                split,
                str(class_name),
                _none_if_nan(row.get("precision")),
                _none_if_nan(row.get("recall")),
                _none_if_nan(row.get("f1", row.get("f1_score", row.get("f1-score")))),
                int(row["support"]) if not pd.isna(row.get("support")) else None,
            )
        )

    with _connect(sqlite_path) as connection:
        connection.executemany(
            """
            INSERT INTO class_metrics (
                experiment_id,
                split,
                class_name,
                precision,
                recall,
                f1,
                support
            ) VALUES (?, ?, ?, ?, ?, ?, ?);
            """,
            params,
        )

    return len(params)


def insert_predictions(
    sqlite_path: str | Path,
    *,
    experiment_id: str,
    predictions: pd.DataFrame | Sequence[Mapping[str, Any]],
) -> int:
    """Insert prediction rows.

    Required row keys:
    - sample_id
    - split
    - true_label
    - predicted_label
    - confidence
    - is_correct

    Optional row keys:
    - blur_score
    - brightness_mean
    - brightness_std
    - route
    - route_reason

    If rows already contain ``experiment_id``, the explicit function argument is
    still used as the source of truth.
    """
    init_db(sqlite_path)
    records = _records_from_dataframe_or_sequence(predictions)

    required = {"sample_id", "split", "true_label", "predicted_label", "confidence", "is_correct"}
    params: list[tuple[Any, ...]] = []

    for row in records:
        missing = required.difference(row)
        if missing:
            raise ValueError(f"Prediction row is missing required keys: {sorted(missing)}")

        params.append(
            (
                experiment_id,
                str(row["sample_id"]),
                str(row["split"]),
                str(row["true_label"]),
                str(row["predicted_label"]),
                float(row["confidence"]),
                int(bool(row["is_correct"])),
                _none_if_nan(row.get("blur_score")),
                _none_if_nan(row.get("brightness_mean")),
                _none_if_nan(row.get("brightness_std")),
                _none_if_nan(row.get("route")),
                _none_if_nan(row.get("route_reason")),
            )
        )

    with _connect(sqlite_path) as connection:
        connection.executemany(
            """
            INSERT INTO predictions (
                experiment_id,
                sample_id,
                split,
                true_label,
                predicted_label,
                confidence,
                is_correct,
                blur_score,
                brightness_mean,
                brightness_std,
                route,
                route_reason
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            params,
        )

    return len(params)


def insert_inference_benchmark(
    sqlite_path: str | Path,
    *,
    experiment_id: str,
    device: str,
    batch_size: int,
    num_samples: int,
    latency_ms_mean: float | None = None,
    latency_ms_p50: float | None = None,
    latency_ms_p95: float | None = None,
    throughput_images_per_sec: float | None = None,
    model_size_mb: float | None = None,
) -> int:
    """Insert one inference benchmark row and return the SQLite row id."""
    init_db(sqlite_path)

    with _connect(sqlite_path) as connection:
        cursor = connection.execute(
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
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                experiment_id,
                device,
                batch_size,
                num_samples,
                latency_ms_mean,
                latency_ms_p50,
                latency_ms_p95,
                throughput_images_per_sec,
                model_size_mb,
            ),
        )
        return int(cursor.lastrowid)


def fetch_table(sqlite_path: str | Path, table_name: str) -> pd.DataFrame:
    """Read a table into a DataFrame.

    Intended for reports and tests. Table name is validated against an allowlist
    because SQLite cannot parameterize identifiers.
    """
    allowed_tables = {
        "experiments",
        "metrics",
        "class_metrics",
        "predictions",
        "inference_benchmarks",
    }
    if table_name not in allowed_tables:
        raise ValueError(f"Unsupported table name: {table_name}")

    init_db(sqlite_path)
    with _connect(sqlite_path) as connection:
        return pd.read_sql_query(f"SELECT * FROM {table_name};", connection)
