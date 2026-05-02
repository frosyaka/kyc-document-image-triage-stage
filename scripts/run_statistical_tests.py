from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.statistical_tests import (
    align_prediction_dataframes,
    bootstrap_macro_f1_difference,
    bootstrap_routing_metrics,
    mcnemar_test,
)
from src.inference.router import RouterConfig

LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run statistical validation between two prediction files."
    )

    parser.add_argument(
        "--predictions-a",
        type=Path,
        required=True,
        help="Predictions CSV for model A.",
    )
    parser.add_argument(
        "--predictions-b",
        type=Path,
        required=True,
        help="Predictions CSV for model B.",
    )
    parser.add_argument(
        "--model-a-name",
        type=str,
        default=None,
        help="Display name for model A. Defaults to experiment_id from CSV.",
    )
    parser.add_argument(
        "--model-b-name",
        type=str,
        default=None,
        help="Display name for model B. Defaults to experiment_id from CSV.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/statistical_validation.md"),
        help="Markdown output report path.",
    )
    parser.add_argument(
        "--routing-output-a",
        type=Path,
        default=None,
        help="Optional routing bootstrap CSV for model A.",
    )
    parser.add_argument(
        "--routing-output-b",
        type=Path,
        default=None,
        help="Optional routing bootstrap CSV for model B.",
    )
    parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=1000,
        help="Number of bootstrap resamples.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed.",
    )
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=[0.50, 0.60, 0.70, 0.80, 0.90],
        help="Confidence thresholds for routing bootstrap.",
    )
    parser.add_argument(
        "--mcnemar-exact",
        action="store_true",
        help="Use exact McNemar test.",
    )
    parser.add_argument(
        "--confidence-level",
        type=float,
        default=0.95,
        help="Confidence level for bootstrap CI.",
    )

    return parser.parse_args()


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def _require_file(path: Path, description: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{description} not found: {path}")


def _get_model_name(predictions_df: pd.DataFrame, fallback: str) -> str:
    if "experiment_id" in predictions_df.columns and not predictions_df.empty:
        values = predictions_df["experiment_id"].dropna().astype(str).unique()
        if len(values) > 0:
            return str(values[0])

    return fallback


def _compute_basic_metrics(
    y_true: list[str],
    y_pred: list[str],
) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
    }


def _format_float(value: Any, digits: int = 6) -> str:
    if value is None:
        return "NA"

    try:
        if pd.isna(value):
            return "NA"
    except TypeError:
        pass

    return f"{float(value):.{digits}f}"


def _dataframe_to_markdown(df: pd.DataFrame, digits: int = 6) -> str:
    """
    Render DataFrame as a simple GitHub-flavored markdown table without
    requiring pandas.to_markdown/tabulate.
    """
    if df.empty:
        return "_No rows._"

    formatted = df.copy()

    for column in formatted.columns:
        if pd.api.types.is_float_dtype(formatted[column]):
            formatted[column] = formatted[column].map(
                lambda value: _format_float(value, digits=digits)
            )
        else:
            formatted[column] = formatted[column].map(
                lambda value: "NA" if pd.isna(value) else str(value)
            )

    headers = [str(column) for column in formatted.columns]

    def _escape_cell(value: object) -> str:
        return str(value).replace("|", "\\|").replace("\n", " ")

    header_line = "| " + " | ".join(_escape_cell(column) for column in headers) + " |"
    separator_line = "| " + " | ".join("---" for _ in headers) + " |"

    row_lines = []
    for _, row in formatted.iterrows():
        row_lines.append(
            "| "
            + " | ".join(_escape_cell(row[column]) for column in formatted.columns)
            + " |"
        )

    return "\n".join([header_line, separator_line, *row_lines])


def _can_compute_routing_bootstrap(predictions_df: pd.DataFrame) -> bool:
    required_columns = {
        "confidence",
        "is_correct",
        "blur_score",
        "brightness_mean",
        "brightness_std",
    }
    return required_columns.issubset(set(predictions_df.columns))


def _write_report(
    output_path: Path,
    model_a_name: str,
    model_b_name: str,
    predictions_a_path: Path,
    predictions_b_path: Path,
    aligned_count: int,
    metrics_a: dict[str, float],
    metrics_b: dict[str, float],
    bootstrap_result: dict[str, Any],
    mcnemar_result: dict[str, Any],
    routing_bootstrap_a: pd.DataFrame | None,
    routing_bootstrap_b: pd.DataFrame | None,
    n_bootstrap: int,
    confidence_level: float,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []

    lines.append("# Statistical Validation")
    lines.append("")
    lines.append("This report compares two model prediction files on their overlapping `sample_id` values.")
    lines.append("")
    lines.append("> Important: if one of the prediction files comes from a smoke-test checkpoint or a truncated evaluation run, the results are only useful for validating the pipeline, not for making final model-quality claims.")
    lines.append("")
    lines.append("## Inputs")
    lines.append("")
    lines.append(f"- Model A: `{model_a_name}`")
    lines.append(f"- Model B: `{model_b_name}`")
    lines.append(f"- Predictions A: `{predictions_a_path}`")
    lines.append(f"- Predictions B: `{predictions_b_path}`")
    lines.append(f"- Paired samples used: `{aligned_count}`")
    lines.append(f"- Bootstrap resamples: `{n_bootstrap}`")
    lines.append(f"- Confidence level: `{confidence_level}`")
    lines.append("")
    lines.append("## Basic metrics on aligned samples")
    lines.append("")

    metrics_df = pd.DataFrame(
        [
            {"model": model_a_name, **metrics_a},
            {"model": model_b_name, **metrics_b},
        ]
    )
    lines.append(_dataframe_to_markdown(metrics_df))
    lines.append("")
    lines.append("## Bootstrap CI for Macro F1 difference")
    lines.append("")
    lines.append(f"Delta definition: `{model_a_name} macro_f1 - {model_b_name} macro_f1`.")
    lines.append("")
    lines.append(
    _dataframe_to_markdown(pd.DataFrame([bootstrap_result])))
    lines.append("")
    lines.append("Interpretation:")
    lines.append("")
    lines.append("- If the CI includes `0`, the observed Macro F1 difference is not stable under this bootstrap procedure.")
    lines.append("- If the CI is entirely above `0`, Model A is consistently better by Macro F1 on this paired sample.")
    lines.append("- If the CI is entirely below `0`, Model B is consistently better by Macro F1 on this paired sample.")
    lines.append("")
    lines.append("## McNemar test")
    lines.append("")
    lines.append("Contingency table layout:")
    lines.append("")
    lines.append("```text")
    lines.append("[[both_correct, model_a_correct_model_b_wrong],")
    lines.append(" [model_a_wrong_model_b_correct, both_wrong]]")
    lines.append("```")
    lines.append("")
    lines.append(f"- both_correct: `{mcnemar_result['both_correct']}`")
    lines.append(f"- {model_a_name} correct / {model_b_name} wrong: `{mcnemar_result['a_correct_b_wrong']}`")
    lines.append(f"- {model_a_name} wrong / {model_b_name} correct: `{mcnemar_result['a_wrong_b_correct']}`")
    lines.append(f"- both_wrong: `{mcnemar_result['both_wrong']}`")
    lines.append(f"- statistic: `{_format_float(mcnemar_result['statistic'])}`")
    lines.append(f"- p_value: `{_format_float(mcnemar_result['p_value'])}`")
    lines.append("")
    lines.append("Interpretation:")
    lines.append("")
    lines.append("- McNemar focuses on paired disagreements, not absolute F1.")
    lines.append("- A small p-value suggests the two models make significantly different paired errors.")
    lines.append("")
    lines.append("## Bootstrap CI for routing metrics")
    lines.append("")

    if routing_bootstrap_a is not None:
        lines.append(f"### {model_a_name}")
        lines.append("")
        lines.append(_dataframe_to_markdown(routing_bootstrap_a))
        lines.append("")
    else:
        lines.append(f"Routing bootstrap for `{model_a_name}` was skipped because required routing columns were missing.")
        lines.append("")

    if routing_bootstrap_b is not None:
        lines.append(f"### {model_b_name}")
        lines.append("")
        lines.append(_dataframe_to_markdown(routing_bootstrap_b))
        lines.append("")
    else:
        lines.append(f"Routing bootstrap for `{model_b_name}` was skipped because required routing columns were missing.")
        lines.append("")

    lines.append("## Limitations")
    lines.append("")
    lines.append("- Bootstrap intervals depend on the available paired test samples.")
    lines.append("- McNemar uses correct/incorrect outcomes and does not measure calibration or routing quality.")
    lines.append("- Routing CIs depend on the configured quality thresholds and confidence threshold grid.")
    lines.append("- Do not use smoke-test predictions for final model claims.")

    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    setup_logging()
    args = parse_args()

    _require_file(args.predictions_a, "Predictions A")
    _require_file(args.predictions_b, "Predictions B")

    predictions_a = pd.read_csv(args.predictions_a)
    predictions_b = pd.read_csv(args.predictions_b)

    model_a_name = args.model_a_name or _get_model_name(
        predictions_a,
        fallback=args.predictions_a.stem,
    )
    model_b_name = args.model_b_name or _get_model_name(
        predictions_b,
        fallback=args.predictions_b.stem,
    )

    LOGGER.info("Model A: %s", model_a_name)
    LOGGER.info("Model B: %s", model_b_name)

    aligned = align_prediction_dataframes(
        predictions_a=predictions_a,
        predictions_b=predictions_b,
        suffix_a="_a",
        suffix_b="_b",
    )

    LOGGER.info("Aligned paired samples: %d", len(aligned))

    y_true = aligned["true_label_a"].astype(str).tolist()
    y_pred_a = aligned["predicted_label_a"].astype(str).tolist()
    y_pred_b = aligned["predicted_label_b"].astype(str).tolist()

    metrics_a = _compute_basic_metrics(y_true, y_pred_a)
    metrics_b = _compute_basic_metrics(y_true, y_pred_b)

    bootstrap_result = bootstrap_macro_f1_difference(
        y_true=y_true,
        y_pred_a=y_pred_a,
        y_pred_b=y_pred_b,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
        confidence_level=args.confidence_level,
    )

    mcnemar_result = mcnemar_test(
        y_true=y_true,
        y_pred_a=y_pred_a,
        y_pred_b=y_pred_b,
        exact=args.mcnemar_exact,
        correction=True,
    )

    routing_bootstrap_a = None
    routing_bootstrap_b = None

    base_config = RouterConfig()

    if _can_compute_routing_bootstrap(predictions_a):
        routing_bootstrap_a = bootstrap_routing_metrics(
            predictions_df=predictions_a,
            threshold_values=args.thresholds,
            n_bootstrap=args.n_bootstrap,
            seed=args.seed,
            confidence_level=args.confidence_level,
            base_config=base_config,
        )

        routing_output_a = args.routing_output_a or (
            args.output.parent / f"routing_bootstrap_{model_a_name}.csv"
        )
        routing_output_a.parent.mkdir(parents=True, exist_ok=True)
        routing_bootstrap_a.to_csv(routing_output_a, index=False)
        LOGGER.info("Saved routing bootstrap A: %s", routing_output_a)

    if _can_compute_routing_bootstrap(predictions_b):
        routing_bootstrap_b = bootstrap_routing_metrics(
            predictions_df=predictions_b,
            threshold_values=args.thresholds,
            n_bootstrap=args.n_bootstrap,
            seed=args.seed + 1,
            confidence_level=args.confidence_level,
            base_config=base_config,
        )

        routing_output_b = args.routing_output_b or (
            args.output.parent / f"routing_bootstrap_{model_b_name}.csv"
        )
        routing_output_b.parent.mkdir(parents=True, exist_ok=True)
        routing_bootstrap_b.to_csv(routing_output_b, index=False)
        LOGGER.info("Saved routing bootstrap B: %s", routing_output_b)

    _write_report(
        output_path=args.output,
        model_a_name=model_a_name,
        model_b_name=model_b_name,
        predictions_a_path=args.predictions_a,
        predictions_b_path=args.predictions_b,
        aligned_count=len(aligned),
        metrics_a=metrics_a,
        metrics_b=metrics_b,
        bootstrap_result=bootstrap_result,
        mcnemar_result=mcnemar_result,
        routing_bootstrap_a=routing_bootstrap_a,
        routing_bootstrap_b=routing_bootstrap_b,
        n_bootstrap=args.n_bootstrap,
        confidence_level=args.confidence_level,
    )

    LOGGER.info("Saved statistical validation report: %s", args.output)
    LOGGER.info("Bootstrap Macro F1 delta: %s", bootstrap_result)
    LOGGER.info("McNemar result: %s", mcnemar_result)


if __name__ == "__main__":
    main()
