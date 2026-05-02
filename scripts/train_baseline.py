from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.quality import compute_quality_features
from src.inference.router import (
    RouterConfig,
    add_routing_columns,
    compute_routing_metrics,
)
from src.models.baselines import (
    build_hog_linear_svc_pipeline,
    decision_scores_to_confidence,
    extract_feature_matrix,
    parse_baseline_training_config,
    parse_hog_config,
)
from src.storage.db import (
    clear_experiment_records,
    init_db,
    insert_class_metrics,
    insert_experiment,
    insert_metrics,
    insert_predictions,
)
from src.utils.config import load_config
from src.utils.seed import set_seed

LOGGER = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path("configs/baseline_hog_svc.yaml")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train HOG + LinearSVC baseline for document image classification."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to YAML config file.",
    )
    return parser.parse_args()


def _ensure_parent_dir(path: str | Path) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    return output_path


def _load_split_dataframe(split_file: str | Path) -> pd.DataFrame:
    split_path = Path(split_file)
    if not split_path.exists():
        raise FileNotFoundError(
            f"Split file not found: {split_path}. "
            "Run scripts\\make_splits.py before training baseline."
        )

    df = pd.read_csv(split_path)

    required_columns = {"sample_id", "image_path", "label", "label_id", "split"}
    missing = required_columns.difference(df.columns)
    if missing:
        raise ValueError(
            f"Split file is missing required columns: {sorted(missing)}. "
            f"Expected columns: {sorted(required_columns)}"
        )

    df = df.copy()
    df["sample_id"] = df["sample_id"].astype(str)
    df["image_path"] = df["image_path"].astype(str)
    df["label"] = df["label"].astype(str)
    df["label_id"] = df["label_id"].astype(int)
    df["split"] = df["split"].astype(str)

    return df


def _get_split(df: pd.DataFrame, split: str) -> pd.DataFrame:
    split_df = df[df["split"] == split].copy().reset_index(drop=True)
    if split_df.empty:
        available_splits = sorted(df["split"].unique().tolist())
        raise ValueError(
            f"No rows found for split={split!r}. Available splits: {available_splits}"
        )
    return split_df


def _build_class_names(df: pd.DataFrame) -> list[str]:
    class_table = (
        df[["label", "label_id"]]
        .drop_duplicates()
        .sort_values("label_id")
        .reset_index(drop=True)
    )

    expected_ids = list(range(len(class_table)))
    observed_ids = class_table["label_id"].astype(int).tolist()
    if observed_ids != expected_ids:
        raise ValueError(
            "label_id values must be contiguous and sorted from 0. "
            f"Observed label_id values: {observed_ids}"
        )

    return class_table["label"].astype(str).tolist()


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


def _build_class_report_df(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
) -> pd.DataFrame:
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    rows: list[dict[str, Any]] = []
    for class_name in class_names:
        class_metrics = report[class_name]
        rows.append(
            {
                "class_name": class_name,
                "precision": float(class_metrics["precision"]),
                "recall": float(class_metrics["recall"]),
                "f1": float(class_metrics["f1-score"]),
                "support": int(class_metrics["support"]),
            }
        )

    return pd.DataFrame(rows)


def _save_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    output_path: str | Path,
) -> Path:
    output = _ensure_parent_dir(output_path)

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
    )

    fig, ax = plt.subplots(figsize=(10, 8))
    image = ax.imshow(matrix)

    ax.set_title("Confusion Matrix: HOG + LinearSVC")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")

    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)

    for row_idx in range(matrix.shape[0]):
        for col_idx in range(matrix.shape[1]):
            ax.text(
                col_idx,
                row_idx,
                str(matrix[row_idx, col_idx]),
                ha="center",
                va="center",
                fontsize=8,
            )

    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)

    return output


def _evaluate_split(
    *,
    model,
    split_df: pd.DataFrame,
    split_name: str,
    class_names: list[str],
    hog_config,
    experiment_name: str,
    router_config: RouterConfig | None = None,
) -> tuple[dict[str, float], pd.DataFrame, pd.DataFrame]:
    """Evaluate model on one split.

    Returns:
        metrics, predictions_df, class_report_df
    """
    x_split = extract_feature_matrix(split_df, hog_config)
    y_true = split_df["label_id"].to_numpy(dtype=int)

    y_pred = model.predict(x_split).astype(int)

    decision_scores = model.decision_function(x_split)
    confidence = decision_scores_to_confidence(decision_scores)

    metrics = _compute_metrics(y_true, y_pred)
    class_report_df = _build_class_report_df(y_true, y_pred, class_names)

    quality_records = [
        compute_quality_features(path)
        for path in split_df["image_path"].tolist()
    ]
    quality_df = pd.DataFrame(quality_records)

    predictions_df = pd.DataFrame(
        {
            "experiment_id": experiment_name,
            "sample_id": split_df["sample_id"].tolist(),
            "split": split_name,
            "true_label": split_df["label"].tolist(),
            "predicted_label": [class_names[int(label_id)] for label_id in y_pred],
            "confidence": confidence,
            "is_correct": (y_true == y_pred).astype(int),
            "blur_score": quality_df["blur_score"].to_numpy(dtype=float),
            "brightness_mean": quality_df["brightness_mean"].to_numpy(dtype=float),
            "brightness_std": quality_df["brightness_std"].to_numpy(dtype=float),
            "route": None,
            "route_reason": None,
        }
    )

    if router_config is not None:
        predictions_df = add_routing_columns(predictions_df, router_config)

    return metrics, predictions_df, class_report_df


def _save_metrics_json(
    output_path: str | Path,
    validation_metrics: dict[str, float],
    test_metrics: dict[str, float],
    routing_metrics: dict[str, float] | None = None,
) -> Path:
    output = _ensure_parent_dir(output_path)

    payload: dict[str, Any] = {
        "validation": validation_metrics,
        "test": test_metrics,
    }

    if routing_metrics is not None:
        payload["test_routing"] = routing_metrics

    output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return output


def _log_baseline_to_sqlite(
    sqlite_path: str | Path,
    *,
    experiment_name: str,
    config: dict[str, Any],
    hog_config,
    baseline_training_config,
    validation_metrics: dict[str, Any],
    test_metrics: dict[str, Any],
    class_report_df: pd.DataFrame,
    test_predictions_df: pd.DataFrame,
) -> None:
    """Persist baseline outputs to SQLite.

    This function is idempotent for the same experiment_id:
    previous rows for this experiment are removed before current rows are inserted.
    """
    init_db(sqlite_path)
    clear_experiment_records(sqlite_path, experiment_name)

    insert_experiment(
        sqlite_path,
        experiment_id=experiment_name,
        model_name=str(config.get("baseline", {}).get("type", "hog_linear_svc")),
        backbone="hog",
        training_strategy="classical_ml",
        image_size=int(hog_config.resize_width),
        batch_size=None,
        optimizer="liblinear",
        learning_rate=None,
        weight_decay=None,
        scheduler=None,
        augmentations={
            "hog": asdict(hog_config),
            "classifier": asdict(baseline_training_config),
        },
        seed=int(config.get("seed", 42)),
        device="cpu",
        notes=(
            "HOG + LinearSVC classical baseline. Confidence values are "
            "pseudo-confidences derived from LinearSVC decision scores."
        ),
    )

    insert_metrics(
        sqlite_path,
        experiment_id=experiment_name,
        split="validation",
        accuracy=validation_metrics.get("accuracy"),
        macro_f1=validation_metrics.get("macro_f1"),
        weighted_f1=validation_metrics.get("weighted_f1"),
        top2_accuracy=validation_metrics.get("top2_accuracy"),
        loss=validation_metrics.get("loss"),
    )

    insert_metrics(
        sqlite_path,
        experiment_id=experiment_name,
        split="test",
        accuracy=test_metrics.get("accuracy"),
        macro_f1=test_metrics.get("macro_f1"),
        weighted_f1=test_metrics.get("weighted_f1"),
        top2_accuracy=test_metrics.get("top2_accuracy"),
        loss=test_metrics.get("loss"),
    )

    insert_class_metrics(
        sqlite_path,
        experiment_id=experiment_name,
        split="test",
        class_metrics=class_report_df,
    )

    insert_predictions(
        sqlite_path,
        experiment_id=experiment_name,
        predictions=test_predictions_df,
    )


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    args = parse_args()
    config = load_config(args.config)

    experiment_name = str(config.get("experiment_name", "hog_svc"))
    seed = int(config.get("seed", 42))
    set_seed(seed)

    LOGGER.info("Training experiment: %s", experiment_name)

    data_config = config.get("data", {})
    logging_config = config.get("logging", {})

    split_file = Path(data_config.get("split_file", "data/processed/splits.csv"))
    split_df = _load_split_dataframe(split_file)

    train_df = _get_split(split_df, "train")
    validation_df = _get_split(split_df, "validation")
    test_df = _get_split(split_df, "test")

    LOGGER.info(
        "Train/validation/test sizes: %d / %d / %d",
        len(train_df),
        len(validation_df),
        len(test_df),
    )

    class_names = _build_class_names(split_df)

    hog_config = parse_hog_config(config)
    baseline_training_config = parse_baseline_training_config(config)

    router_config = RouterConfig.from_dicts(
        routing_config=config.get("routing", {}),
        quality_config=config.get("quality_gate", {}),
    )

    LOGGER.info("Extracting train features")
    x_train = extract_feature_matrix(train_df, hog_config)
    y_train = train_df["label_id"].to_numpy(dtype=int)

    model = build_hog_linear_svc_pipeline(
    baseline_training_config,)

    LOGGER.info("Fitting LinearSVC baseline")
    model.fit(x_train, y_train)

    LOGGER.info("Evaluating validation split")
    validation_metrics, validation_predictions_df, _ = _evaluate_split(
        model=model,
        split_df=validation_df,
        split_name="validation",
        class_names=class_names,
        hog_config=hog_config,
        experiment_name=experiment_name,
        router_config=router_config,
    )
    LOGGER.info("Validation metrics: %s", validation_metrics)

    LOGGER.info("Evaluating test split")
    test_metrics, test_predictions_df, class_report_df = _evaluate_split(
        model=model,
        split_df=test_df,
        split_name="test",
        class_names=class_names,
        hog_config=hog_config,
        experiment_name=experiment_name,
        router_config=router_config,
    )
    LOGGER.info("Test metrics: %s", test_metrics)

    routing_metrics = compute_routing_metrics(test_predictions_df)
    LOGGER.info("Test routing metrics: %s", routing_metrics)

    model_output_path = Path(
        logging_config.get("model_output_path", "artifacts/models/baseline_hog_svc.joblib")
    )
    predictions_output_path = Path(
        logging_config.get(
            "predictions_output_path",
            "artifacts/predictions/test_predictions_hog_svc.csv",
        )
    )
    metrics_output_path = Path(
        logging_config.get("metrics_output_path", "reports/metrics_hog_svc.json")
    )
    class_report_output_path = Path(
        logging_config.get(
            "class_report_output_path",
            "reports/classification_report_hog_svc.csv",
        )
    )
    confusion_matrix_output_path = Path(
        logging_config.get(
            "confusion_matrix_output_path",
            "reports/figures/confusion_matrix_hog_svc.png",
        )
    )
    sqlite_path = Path(logging_config.get("sqlite_path", "artifacts/experiments.sqlite"))

    _ensure_parent_dir(model_output_path)
    joblib.dump(model, model_output_path)

    _ensure_parent_dir(predictions_output_path)
    test_predictions_df.to_csv(predictions_output_path, index=False)

    _save_metrics_json(
        metrics_output_path,
        validation_metrics=validation_metrics,
        test_metrics=test_metrics,
        routing_metrics=routing_metrics,
    )

    _ensure_parent_dir(class_report_output_path)
    class_report_df.to_csv(class_report_output_path, index=False)

    _save_confusion_matrix(
        y_true=test_df["label_id"].to_numpy(dtype=int),
        y_pred=np.array(
            [class_names.index(label) for label in test_predictions_df["predicted_label"]],
            dtype=int,
        ),
        class_names=class_names,
        output_path=confusion_matrix_output_path,
    )

    if bool(logging_config.get("log_to_sqlite", True)):
        _log_baseline_to_sqlite(
            sqlite_path,
            experiment_name=experiment_name,
            config=config,
            hog_config=hog_config,
            baseline_training_config=baseline_training_config,
            validation_metrics=validation_metrics,
            test_metrics=test_metrics,
            class_report_df=class_report_df,
            test_predictions_df=test_predictions_df,
        )
        LOGGER.info("Logged experiment to SQLite: %s", sqlite_path)

    LOGGER.info("Saved confusion matrix: %s", confusion_matrix_output_path)
    LOGGER.info("Saved model: %s", model_output_path)
    LOGGER.info("Saved metrics: %s", metrics_output_path)
    LOGGER.info("Saved class report: %s", class_report_output_path)
    LOGGER.info("Saved test predictions: %s", predictions_output_path)


if __name__ == "__main__":
    main()