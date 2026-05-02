#!/usr/bin/env python
"""Generate final Markdown report from project artifacts.

Reads CSV/JSON/SQLite/report artifacts, writes TBD for missing values, detects
full vs truncated predictions by comparing row count with split count, and avoids
stale partial-run wording when full artifacts exist.
"""
from __future__ import annotations

import argparse
import json
import math
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd

try:
    from sklearn.metrics import accuracy_score, f1_score
except Exception:  # pragma: no cover
    accuracy_score = None
    f1_score = None

DEFAULT_SPLITS = {"train": 2437, "validation": 522, "test": 523}
CLASSES = ["ADVE", "Email", "Form", "Letter", "Memo", "News", "Note", "Report", "Resume", "Scientific"]
BASELINES = ["hog_svc"]
CNNS = ["resnet18_frozen", "resnet18_finetune", "mobilenetv3_finetune"]
MODELS = BASELINES + CNNS


def abspath(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def rel(root: Path, path: Path) -> str:
    try:
        return str(path.relative_to(root)).replace("/", "\\")
    except ValueError:
        return str(path).replace("/", "\\")


def fmt(value: Any, ndigits: int = 6) -> str:
    if value is None:
        return "TBD"
    if isinstance(value, str):
        return value
    try:
        if pd.isna(value):
            return "TBD"
    except Exception:
        pass
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return "TBD"
        return f"{value:.{ndigits}f}"
    return str(value)


def read_csv(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def md_table(rows: list[dict[str, Any]], cols: list[str]) -> str:
    if not rows:
        return "TBD"
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(col, "TBD")) for col in cols) + " |")
    return "\n".join(lines)


def get_split_counts(root: Path) -> dict[str, int]:
    df = read_csv(root / "data" / "processed" / "splits.csv")
    if df is None or "split" not in df.columns:
        return dict(DEFAULT_SPLITS)
    counts = df["split"].value_counts().to_dict()
    if "val" in counts and "validation" not in counts:
        counts["validation"] = counts["val"]
    return {name: int(counts.get(name, DEFAULT_SPLITS[name])) for name in DEFAULT_SPLITS}


def pred_path(root: Path, model: str) -> Path:
    return root / "artifacts" / "predictions" / f"test_predictions_{model}.csv"


def prediction_metrics(df: pd.DataFrame) -> dict[str, Any]:
    if not {"true_label", "predicted_label"}.issubset(df.columns):
        return {"accuracy": None, "macro_f1": None, "weighted_f1": None, "top2_accuracy": None}
    y_true = df["true_label"].tolist()
    y_pred = df["predicted_label"].tolist()
    if accuracy_score is not None and f1_score is not None:
        accuracy = float(accuracy_score(y_true, y_pred))
        macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    else:
        accuracy = sum(a == b for a, b in zip(y_true, y_pred)) / len(y_true) if y_true else None
        labels = sorted(set(y_true) | set(y_pred))
        f1s = []
        supports = []
        for label in labels:
            tp = sum(t == label and p == label for t, p in zip(y_true, y_pred))
            fp = sum(t != label and p == label for t, p in zip(y_true, y_pred))
            fn = sum(t == label and p != label for t, p in zip(y_true, y_pred))
            support = sum(t == label for t in y_true)
            denom = 2 * tp + fp + fn
            f1s.append(0.0 if denom == 0 else 2 * tp / denom)
            supports.append(support)
        macro_f1 = sum(f1s) / len(f1s) if f1s else None
        total = sum(supports)
        weighted_f1 = sum(f * s for f, s in zip(f1s, supports)) / total if total else None
    top2 = None
    for col in ["top2_correct", "is_top2_correct"]:
        if col in df.columns:
            top2 = float(df[col].mean())
    return {"accuracy": accuracy, "macro_f1": macro_f1, "weighted_f1": weighted_f1, "top2_accuracy": top2}


def prediction_summary(root: Path, expected_test_rows: int, sqlite_metrics: dict[tuple[str, str], dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    sqlite_metrics = sqlite_metrics or {}
    for model in MODELS:
        path = pred_path(root, model)
        df = read_csv(path)
        if df is None:
            rows.append({"model": model, "split": "test", "rows": "TBD", "expected_rows": expected_test_rows, "status": "missing", "accuracy": "TBD", "macro_f1": "TBD", "weighted_f1": "TBD", "top2_accuracy": "TBD"})
            continue
        metrics = prediction_metrics(df)
        if metrics.get("top2_accuracy") is None:
            metrics["top2_accuracy"] = sqlite_metrics.get((model, "test"), {}).get("top2_accuracy")
        status = "full_split" if len(df) == expected_test_rows else "truncated_or_partial"
        rows.append({"model": model, "split": "test", "rows": len(df), "expected_rows": expected_test_rows, "status": status, "accuracy": fmt(metrics["accuracy"]), "macro_f1": fmt(metrics["macro_f1"]), "weighted_f1": fmt(metrics["weighted_f1"]), "top2_accuracy": fmt(metrics["top2_accuracy"])})
    return rows


def best_cnn(pred_rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    candidates = []
    for row in pred_rows:
        if row["model"] in CNNS and row["status"] == "full_split":
            try:
                candidates.append((float(row["macro_f1"]), float(row["weighted_f1"]), float(row["accuracy"]), row))
            except Exception:
                pass
    return sorted(candidates, key=lambda item: item[:3], reverse=True)[0][3] if candidates else None


def routing_summary(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for model in MODELS:
        data = read_json(root / "reports" / f"routing_metrics_{model}_test.json")
        if not data:
            continue
        reasons = data.get("route_reason_counts") or {}
        rows.append({
            "model": model,
            "split": data.get("split", "test"),
            "num_samples": fmt(data.get("num_samples"), 0),
            "coverage": fmt(data.get("coverage")),
            "manual_review_rate": fmt(data.get("manual_review_rate")),
            "accepted_accuracy": fmt(data.get("accepted_accuracy")),
            "error_rate_after_routing": fmt(data.get("error_rate_after_routing")),
            "overall_accuracy": fmt(data.get("overall_accuracy")),
            "auto_process_count": fmt(data.get("auto_process_count"), 0),
            "manual_review_count": fmt(data.get("manual_review_count"), 0),
            "accepted": fmt(reasons.get("accepted"), 0),
            "low_model_confidence": fmt(reasons.get("low_model_confidence"), 0),
            "too_bright": fmt(reasons.get("too_bright"), 0),
            "too_dark": fmt(reasons.get("too_dark"), 0),
            "low_image_sharpness": fmt(reasons.get("low_image_sharpness"), 0),
            "low_contrast": fmt(reasons.get("low_contrast"), 0),
        })
    return rows


def sqlite_table(db: Path, table: str) -> pd.DataFrame | None:
    if not db.exists():
        return None
    try:
        with sqlite3.connect(db) as con:
            names = pd.read_sql_query("SELECT name FROM sqlite_master WHERE type='table'", con)["name"].tolist()
            if table not in names:
                return None
            return pd.read_sql_query(f"SELECT rowid AS _rowid_, * FROM {table}", con)
    except Exception:
        return None



def sqlite_eval_metrics(db: Path) -> dict[tuple[str, str], dict[str, Any]]:
    """Best-effort extraction of evaluation metrics from SQLite.

    The project schema may evolve, so this scans tables for common metric
    columns instead of assuming a single table name. Prediction CSV metrics
    remain the source of truth for accuracy/F1; SQLite is mainly used here for
    metrics that are not necessarily stored per row, such as top2_accuracy.
    """
    out: dict[tuple[str, str], dict[str, Any]] = {}
    if not db.exists():
        return out
    try:
        with sqlite3.connect(db) as con:
            table_names = pd.read_sql_query(
                "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name", con
            )["name"].tolist()
            for table_name in table_names:
                df = pd.read_sql_query(f"SELECT rowid AS _rowid_, * FROM {table_name}", con)
                if "experiment_id" not in df.columns:
                    continue
                metric_cols = [c for c in ["accuracy", "macro_f1", "weighted_f1", "top2_accuracy", "loss"] if c in df.columns]
                if not metric_cols:
                    continue
                if "split" not in df.columns:
                    df["split"] = "test"
                sort_cols = [c for c in ["created_at", "timestamp", "run_timestamp", "_rowid_"] if c in df.columns]
                if sort_cols:
                    df = df.sort_values(sort_cols)
                for _, row in df.iterrows():
                    key = (str(row["experiment_id"]), str(row.get("split", "test")))
                    out[key] = {col: row.get(col) for col in metric_cols}
    except Exception:
        return out
    return out

def dedupe_benchmarks(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty or "experiment_id" not in df.columns or "batch_size" not in df.columns:
        return df
    sort_cols = [col for col in ["created_at", "timestamp", "run_timestamp", "source_mtime", "_rowid_"] if col in df.columns]
    if sort_cols:
        df = df.sort_values(sort_cols)
    keys = ["experiment_id"]
    if "device" in df.columns:
        keys.append("device")
    keys.append("batch_size")
    return df.drop_duplicates(keys, keep="last").sort_values(keys).reset_index(drop=True)


def benchmark_summary(root: Path, db: Path) -> list[dict[str, Any]]:
    frames = []
    for path in sorted((root / "reports").glob("latency_report_*.csv")):
        df = read_csv(path)
        if df is not None and not df.empty:
            df = df.copy()
            df["source_mtime"] = path.stat().st_mtime
            frames.append(df)
    source = "latency_csv"
    df = pd.concat(frames, ignore_index=True) if frames else None
    if df is None:
        df = sqlite_table(db, "inference_benchmarks")
        source = "sqlite"
    if df is None or df.empty:
        return []
    df = dedupe_benchmarks(df)
    rows = []
    for _, item in df.iterrows():
        rows.append({"model": item.get("experiment_id", "TBD"), "device": item.get("device", "TBD"), "batch_size": fmt(item.get("batch_size"), 0), "latency_ms_mean": fmt(item.get("latency_ms_mean")), "latency_ms_p50": fmt(item.get("latency_ms_p50")), "latency_ms_p95": fmt(item.get("latency_ms_p95")), "throughput_images_per_sec": fmt(item.get("throughput_images_per_sec")), "model_size_mb": fmt(item.get("model_size_mb")), "source": source})
    return rows


def stat_reports(root: Path) -> list[dict[str, Any]]:
    rows = []
    canonical = root / "reports" / "statistical_validation.md"
    if canonical.exists():
        rows.append({"report": rel(root, canonical), "exists": "True"})
    for path in sorted((root / "reports").glob("statistical_validation*_vs_*.md")):
        rows.append({"report": rel(root, path), "exists": "True"})
    return rows


def quote_file(path: Path, max_lines: int = 120) -> str:
    if not path.exists():
        return "TBD"
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if len(lines) > max_lines:
        lines = lines[:max_lines] + ["..."]
    return "\n".join("> " + line if line.strip() else ">" for line in lines)


def gradcam_summary(root: Path) -> list[dict[str, Any]]:
    base = root / "reports" / "gradcam"
    if not base.exists():
        return []
    rows = []
    for model_dir in sorted(path for path in base.iterdir() if path.is_dir()):
        pngs = list(model_dir.rglob("*.png"))
        groups: dict[str, int] = {}
        for png in pngs:
            group = png.relative_to(model_dir).parts[0]
            groups[group] = groups.get(group, 0) + 1
        rows.append({"model": model_dir.name, "directory": rel(root, model_dir), "png_files": len(pngs), "groups": ", ".join(f"{name}: {count}" for name, count in sorted(groups.items())) or "TBD"})
    return rows


def model_inventory(pred_rows: list[dict[str, Any]]) -> str:
    by_model = {row["model"]: row for row in pred_rows}
    def status(model: str) -> str:
        row = by_model.get(model)
        if not row or row["status"] == "missing":
            return "TBD"
        if row["status"] == "full_split":
            return f"Full test evaluation complete; macro F1 {row['macro_f1']}"
        return "Partial/truncated evaluation only; not final"
    rows = [
        {"approach": "HOG + LinearSVC", "status": status("hog_svc"), "notes": "Classical baseline; confidence is pseudo-confidence from decision_function scores."},
        {"approach": "ResNet18 frozen backbone", "status": status("resnet18_frozen"), "notes": "Only classifier head trainable."},
        {"approach": "ResNet18 partial fine-tuning", "status": status("resnet18_finetune"), "notes": "Backbone partially trainable according to config."},
        {"approach": "MobileNetV3-Small partial fine-tuning", "status": status("mobilenetv3_finetune"), "notes": "Lower-latency CNN candidate."},
    ]
    return md_table(rows, ["approach", "status", "notes"])


def artifact_checklist(root: Path, output: Path, db: Path) -> str:
    items = [
        ("Splits CSV", root / "data" / "processed" / "splits.csv"),
        ("SQLite experiment DB", db),
        ("Canonical statistical validation report", root / "reports" / "statistical_validation.md"),
        ("Grad-CAM directory", root / "reports" / "gradcam"),
        ("Final report output", output),
    ]
    items.extend((f"Predictions: {model}", pred_path(root, model)) for model in MODELS)
    return md_table([{"artifact": name, "path": rel(root, path), "exists": str(path.exists())} for name, path in items], ["artifact", "path", "exists"])


def file_artifact_table(root: Path, kind: str) -> str:
    rows = []
    for model in MODELS:
        if kind == "classification_report":
            path = root / "reports" / f"classification_report_{model}.csv"
        else:
            path = root / "reports" / "figures" / f"confusion_matrix_{model}.png"
        rows.append({"model": model, "path": rel(root, path), "exists": str(path.exists())})
    return md_table(rows, ["model", "path", "exists"])


def recommendations(pred_rows: list[dict[str, Any]], route_rows: list[dict[str, Any]], grad_rows: list[dict[str, Any]], best: dict[str, Any] | None) -> str:
    lines = []
    if best:
        lines.append(f"- Use `{best['model']}` as the accuracy-first CNN candidate based on full-test macro F1 `{best['macro_f1']}`.")
    else:
        lines.append("- Best CNN remains TBD until at least one full CNN prediction file exists.")
    too_bright = []
    for row in route_rows:
        try:
            too_bright.append(int(row.get("too_bright", 0)))
        except Exception:
            pass
    if too_bright and len(set(too_bright)) == 1 and too_bright[0] > 0:
        lines.append(f"- Review quality-gate brightness thresholds: `too_bright` accounts for `{too_bright[0]}` routed samples across available model reports.")
    if best and any(row["model"] == best["model"] for row in grad_rows):
        lines.append(f"- Grad-CAM has been generated for `{best['model']}` and can be used as qualitative error analysis.")
    elif best:
        lines.append(f"- Generate Grad-CAM for `{best['model']}` if qualitative diagnostics are required.")
    truncated = [row["model"] for row in pred_rows if row["status"] == "truncated_or_partial"]
    missing = [row["model"] for row in pred_rows if row["status"] == "missing"]
    if truncated:
        lines.append("- Re-run full evaluation for partial or truncated prediction files: " + ", ".join(f"`{m}`" for m in truncated) + ".")
    if missing:
        lines.append("- Missing prediction files remain for: " + ", ".join(f"`{m}`" for m in missing) + ".")
    lines.append("- Add confidence calibration before treating confidence as probability.")
    lines.append("- Validate on external KYC-like document images before production use.")
    lines.append("- Keep raw data, checkpoints, SQLite DBs, and large generated artifacts out of Git.")
    return "\n".join(lines)


def limitations(pred_rows: list[dict[str, Any]]) -> str:
    lines = [
        "- Tobacco3482 is not a regulated production KYC corpus; domain transfer must be validated separately.",
        "- HOG + LinearSVC confidence is pseudo-confidence, not calibrated probability.",
        "- LinearSVC convergence warnings should be disclosed for the MVP baseline.",
        "- Routing thresholds are heuristic and should be tuned against business risk and review capacity.",
        "- Grad-CAM is qualitative diagnostic evidence, not causal proof of model reasoning.",
        "- Benchmarks are CPU-local and hardware-specific; CUDA is not available in the logged local environment.",
    ]
    if any(row["status"] != "full_split" for row in pred_rows):
        lines.append("- Any partial, truncated, or missing prediction files must not be used for final model-quality claims.")
    return "\n".join(lines)


def render(root: Path, db: Path, output: Path) -> str:
    counts = get_split_counts(root)
    pred_rows = prediction_summary(root, counts["test"], sqlite_eval_metrics(db))
    route_rows = routing_summary(root)
    bench_rows = benchmark_summary(root, db)
    grad_rows = gradcam_summary(root)
    best = best_cnn(pred_rows)

    best_line = "Best full-test CNN: TBD."
    if best:
        best_line = f"Best full-test CNN by macro F1: `{best['model']}` with macro F1 `{best['macro_f1']}`, accuracy `{best['accuracy']}`, and weighted F1 `{best['weighted_f1']}`."
    all_cnn_full = all(row["status"] == "full_split" for row in pred_rows if row["model"] in CNNS)
    completion = "All configured CNN prediction files are full-split artifacts." if all_cnn_full else "Some CNN prediction files are missing or partial; see the metrics table."

    sections: list[str] = []
    sections.append("# KYC Document Image Triage: Final Report")
    sections.append("## 1. Executive summary\n\nThis project implements a reproducible PyTorch computer-vision pipeline for document image classification, image-quality gating, confidence-based routing, manual-review escalation, statistical validation, benchmark reporting, and Grad-CAM error analysis.\n\n" + best_line + "\n\n" + completion)
    sections.append("## 2. Business problem\n\nKYC operations require document images to be triaged before downstream processing. The system classifies document type, estimates confidence, computes image-quality features, and routes each document to either `auto_process` or `manual_review`.")
    method = "## 3. Methodology\n\nPipeline stages:\n\n1. prepare Tobacco3482 data;\n2. create reproducible train/validation/test splits;\n3. train HOG + LinearSVC baseline;\n4. train CNN transfer-learning models;\n5. evaluate on the complete test split;\n6. compute quality features;\n7. apply quality gate and confidence routing;\n8. benchmark CPU inference latency and throughput;\n9. run paired statistical validation;\n10. generate Grad-CAM diagnostics for the selected CNN.\n\nDataset classes: `" + ", ".join(CLASSES) + "`.\n\nExpected split counts:\n\n| split | expected rows |\n| --- | ---: |\n| train | " + str(counts["train"]) + " |\n| validation | " + str(counts["validation"]) + " |\n| test | " + str(counts["test"]) + " |"
    sections.append(method)
    sections.append("## 4. Artifact checklist\n\n" + artifact_checklist(root, output, db))
    sections.append("## 5. Model inventory\n\n" + model_inventory(pred_rows))
    metric_cols = ["model", "split", "rows", "expected_rows", "status", "accuracy", "macro_f1", "weighted_f1", "top2_accuracy"]
    metric_note = "Prediction artifacts are final because all configured CNN prediction files match the expected test split size." if all_cnn_full else "Prediction artifacts are final only when row count equals expected test split size. Partial files must not be used for final model-quality claims."
    sections.append("## 6. Full test metrics\n\n" + metric_note + "\n\n" + md_table(pred_rows, metric_cols) + "\n\n### Classification report artifacts\n\n" + file_artifact_table(root, "classification_report") + "\n\n### Confusion matrix artifacts\n\n" + file_artifact_table(root, "confusion_matrix"))
    route_cols = ["model", "split", "num_samples", "coverage", "manual_review_rate", "accepted_accuracy", "error_rate_after_routing", "overall_accuracy", "auto_process_count", "manual_review_count", "accepted", "low_model_confidence", "too_bright", "too_dark", "low_image_sharpness", "low_contrast"]
    sections.append("## 7. Quality gate and confidence routing\n\nRouting rules are applied in this order: image sharpness, brightness lower bound, brightness upper bound, contrast, model confidence, then accepted auto-processing.\n\n" + md_table(route_rows, route_cols))
    bench_cols = ["model", "device", "batch_size", "latency_ms_mean", "latency_ms_p50", "latency_ms_p95", "throughput_images_per_sec", "model_size_mb", "source"]
    sections.append("## 8. Inference benchmark\n\nBenchmark values are hardware-specific. When duplicate SQLite benchmark rows exist, the latest row per `(experiment_id, device, batch_size)` is used. When `reports/latency_report_*.csv` files are present, those CSV files are used as the benchmark source of truth.\n\n" + md_table(bench_rows, bench_cols))
    sections.append("## 9. Statistical validation\n\nStatistical validation includes bootstrap confidence intervals for macro-F1 differences and McNemar tests on paired predictions. A comparison is report-ready only when both prediction files are aligned on the full test split.\n\n### Statistical validation artifacts\n\n" + md_table(stat_reports(root), ["report", "exists"]) + "\n\n### Canonical statistical validation excerpt\n\n" + quote_file(root / "reports" / "statistical_validation.md"))
    sections.append("## 10. Grad-CAM error analysis\n\nGrad-CAM examples are selected from the predictions CSV and grouped into `correct_high_confidence`, `wrong_high_confidence`, `low_confidence`, and `top_confused_pair`.\n\n" + md_table(grad_rows, ["model", "directory", "png_files", "groups"]) + "\n\nGrad-CAM visualizations are qualitative diagnostics. They depend on the trained checkpoint and should be used for error analysis rather than causal claims about model reasoning.")
    sections.append("## 11. Recommendations\n\n" + recommendations(pred_rows, route_rows, grad_rows, best))
    sections.append("## 12. Limitations\n\n" + limitations(pred_rows))
    return "\n\n".join(sections) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate final Markdown report from project artifacts.")
    parser.add_argument("--db", default="artifacts/experiments.sqlite", help="Path to SQLite experiment database.")
    parser.add_argument("--output", default="reports/final_report.md", help="Output Markdown report path.")
    parser.add_argument("--project-root", default=".", help="Project root. Defaults to current working directory.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.project_root).resolve()
    db = abspath(root, args.db)
    output = abspath(root, args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render(root, db, output), encoding="utf-8")
    print(f"Saved final report: {rel(root, output)}")


if __name__ == "__main__":
    main()
