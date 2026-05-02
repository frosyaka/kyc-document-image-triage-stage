from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix


def compute_confusion_matrix(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    num_classes: int,
) -> np.ndarray:
    """
    Compute confusion matrix with fixed class order.
    """
    if num_classes <= 1:
        raise ValueError(f"num_classes must be > 1, got {num_classes}.")

    labels = list(range(num_classes))

    return confusion_matrix(
        y_true,
        y_pred,
        labels=labels,
    )


def confusion_matrix_to_dataframe(
    matrix: np.ndarray,
    class_names: Sequence[str],
) -> pd.DataFrame:
    """
    Convert confusion matrix to DataFrame.
    """
    matrix_array = np.asarray(matrix)

    if matrix_array.shape != (len(class_names), len(class_names)):
        raise ValueError(
            "Confusion matrix shape does not match number of class names: "
            f"{matrix_array.shape} vs {len(class_names)}"
        )

    return pd.DataFrame(
        matrix_array,
        index=[f"true_{name}" for name in class_names],
        columns=[f"pred_{name}" for name in class_names],
    )


def save_confusion_matrix_plot(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: Sequence[str],
    output_path: str | Path,
    normalize: bool = False,
    title: str = "Confusion Matrix",
) -> Path:
    """
    Save confusion matrix plot to disk.
    """
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    matrix = compute_confusion_matrix(
        y_true=y_true,
        y_pred=y_pred,
        num_classes=len(class_names),
    ).astype(float)

    if normalize:
        row_sums = matrix.sum(axis=1, keepdims=True)
        matrix = np.divide(
            matrix,
            row_sums,
            out=np.zeros_like(matrix, dtype=float),
            where=row_sums != 0,
        )

    figure_size = max(8, len(class_names) * 0.8)
    fig, ax = plt.subplots(figsize=(figure_size, figure_size))

    image = ax.imshow(matrix, interpolation="nearest")
    ax.figure.colorbar(image, ax=ax)

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True label",
        xlabel="Predicted label",
        title=title,
    )

    plt.setp(
        ax.get_xticklabels(),
        rotation=45,
        ha="right",
        rotation_mode="anchor",
    )

    fmt = ".2f" if normalize else ".0f"
    threshold = matrix.max() / 2.0 if matrix.size > 0 and matrix.max() > 0 else 0.0

    for row_index in range(matrix.shape[0]):
        for col_index in range(matrix.shape[1]):
            ax.text(
                col_index,
                row_index,
                format(matrix[row_index, col_index], fmt),
                ha="center",
                va="center",
                color="white" if matrix[row_index, col_index] > threshold else "black",
            )

    fig.tight_layout()
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return output


# Backward-compatible alias.
save_confusion_matrix = save_confusion_matrix_plot
