from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

from src.storage.db import (
    clear_experiment_records,
    fetch_table,
    init_db,
    insert_class_metrics,
    insert_experiment,
    insert_inference_benchmark,
    insert_metrics,
    insert_predictions,
)


def test_init_db_creates_expected_tables(tmp_path: Path) -> None:
    sqlite_path = tmp_path / "experiments.sqlite"

    init_db(sqlite_path)

    with sqlite3.connect(sqlite_path) as connection:
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table';"
            ).fetchall()
        }

    assert "experiments" in tables
    assert "metrics" in tables
    assert "class_metrics" in tables
    assert "predictions" in tables
    assert "inference_benchmarks" in tables


def test_sql_experiment_insert(tmp_path: Path) -> None:
    sqlite_path = tmp_path / "experiments.sqlite"

    insert_experiment(
        sqlite_path,
        experiment_id="hog_svc_test",
        model_name="hog_linear_svc",
        backbone="hog",
        training_strategy="classical_ml",
        image_size=96,
        batch_size=None,
        optimizer="liblinear",
        learning_rate=None,
        weight_decay=None,
        scheduler=None,
        augmentations={"resize_height": 96, "resize_width": 96},
        seed=42,
        device="cpu",
        notes="unit test",
    )

    experiments_df = fetch_table(sqlite_path, "experiments")

    assert len(experiments_df) == 1
    assert experiments_df.loc[0, "experiment_id"] == "hog_svc_test"
    assert experiments_df.loc[0, "model_name"] == "hog_linear_svc"
    assert experiments_df.loc[0, "seed"] == 42


def test_sql_metrics_class_metrics_predictions_and_benchmark_insert(tmp_path: Path) -> None:
    sqlite_path = tmp_path / "experiments.sqlite"

    insert_experiment(
        sqlite_path,
        experiment_id="exp_001",
        model_name="hog_linear_svc",
        seed=42,
        device="cpu",
    )

    metric_id = insert_metrics(
        sqlite_path,
        experiment_id="exp_001",
        split="test",
        accuracy=0.6,
        macro_f1=0.56,
        weighted_f1=0.61,
        top2_accuracy=None,
        loss=None,
    )
    assert metric_id >= 1

    class_count = insert_class_metrics(
        sqlite_path,
        experiment_id="exp_001",
        split="test",
        class_metrics=[
            {"class_name": "Letter", "precision": 0.5, "recall": 0.4, "f1": 0.44, "support": 10},
            {"label": "Email", "precision": 0.7, "recall": 0.8, "f1_score": 0.74, "support": 12},
        ],
    )
    assert class_count == 2

    prediction_count = insert_predictions(
        sqlite_path,
        experiment_id="exp_001",
        predictions=pd.DataFrame(
            [
                {
                    "sample_id": "sample_001",
                    "split": "test",
                    "true_label": "Letter",
                    "predicted_label": "Letter",
                    "confidence": 0.91,
                    "is_correct": True,
                    "blur_score": 123.0,
                    "brightness_mean": 180.0,
                    "brightness_std": 40.0,
                    "route": "auto_process",
                    "route_reason": "accepted",
                },
                {
                    "sample_id": "sample_002",
                    "split": "test",
                    "true_label": "Email",
                    "predicted_label": "Letter",
                    "confidence": 0.52,
                    "is_correct": False,
                },
            ]
        ),
    )
    assert prediction_count == 2

    benchmark_id = insert_inference_benchmark(
        sqlite_path,
        experiment_id="exp_001",
        device="cpu",
        batch_size=1,
        num_samples=100,
        latency_ms_mean=12.3,
        latency_ms_p50=11.8,
        latency_ms_p95=19.6,
        throughput_images_per_sec=81.3,
        model_size_mb=2.1,
    )
    assert benchmark_id >= 1

    assert len(fetch_table(sqlite_path, "metrics")) == 1
    assert len(fetch_table(sqlite_path, "class_metrics")) == 2
    assert len(fetch_table(sqlite_path, "predictions")) == 2
    assert len(fetch_table(sqlite_path, "inference_benchmarks")) == 1

    predictions_df = fetch_table(sqlite_path, "predictions")
    assert predictions_df["is_correct"].tolist() == [1, 0]
    assert predictions_df.loc[0, "route"] == "auto_process"


def test_clear_experiment_records_is_idempotent(tmp_path: Path) -> None:
    sqlite_path = tmp_path / "experiments.sqlite"

    insert_experiment(
        sqlite_path,
        experiment_id="exp_clear",
        model_name="hog_linear_svc",
        seed=42,
        device="cpu",
    )
    insert_metrics(
        sqlite_path,
        experiment_id="exp_clear",
        split="test",
        accuracy=0.6,
        macro_f1=0.56,
        weighted_f1=0.61,
    )
    insert_predictions(
        sqlite_path,
        experiment_id="exp_clear",
        predictions=[
            {
                "sample_id": "sample_001",
                "split": "test",
                "true_label": "Letter",
                "predicted_label": "Letter",
                "confidence": 0.9,
                "is_correct": True,
            }
        ],
    )

    clear_experiment_records(sqlite_path, "exp_clear")
    clear_experiment_records(sqlite_path, "exp_clear")

    assert fetch_table(sqlite_path, "experiments").empty
    assert fetch_table(sqlite_path, "metrics").empty
    assert fetch_table(sqlite_path, "predictions").empty
