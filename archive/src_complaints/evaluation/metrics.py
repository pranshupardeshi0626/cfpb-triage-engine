"""Classification metrics, per-class tables, and confusion matrix plotting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt


@dataclass
class EvalMetrics:
    """Summary classification metrics and detailed per-class breakdown."""

    accuracy: float
    macro_f1: float
    weighted_f1: float
    per_class: pd.DataFrame
    confusion_raw: np.ndarray
    confusion_norm: np.ndarray
    labels: list[str]

    def summary_dict(self) -> dict[str, float]:
        return {
            "accuracy": round(self.accuracy, 6),
            "macro_f1": round(self.macro_f1, 6),
            "weighted_f1": round(self.weighted_f1, 6),
        }


def compute_classification_metrics(
    y_true: list[str] | np.ndarray | pd.Series,
    y_pred: list[str] | np.ndarray | pd.Series,
    labels: list[str] | None = None,
) -> EvalMetrics:
    """Compute overall, per-class, and confusion matrix metrics."""
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)

    if labels is None:
        labels = sorted(set(y_true_arr) | set(y_pred_arr))

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    macro_f1 = float(
        f1_score(y_true_arr, y_pred_arr, labels=labels, average="macro", zero_division=0)
    )
    weighted_f1 = float(
        f1_score(y_true_arr, y_pred_arr, labels=labels, average="weighted", zero_division=0)
    )

    report_dict: dict[str, Any] = classification_report(
        y_true_arr,
        y_pred_arr,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )
    rows = []
    for lbl in labels:
        stats = report_dict[lbl]
        rows.append(
            {
                "product": lbl,
                "precision": round(float(stats["precision"]), 4),
                "recall": round(float(stats["recall"]), 4),
                "f1": round(float(stats["f1-score"]), 4),
                "support": int(stats["support"]),
            }
        )
    per_class_df = pd.DataFrame(rows).sort_values("support", ascending=False).reset_index(drop=True)

    cm_raw = confusion_matrix(y_true_arr, y_pred_arr, labels=labels)
    row_sums = cm_raw.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm_raw, np.where(row_sums == 0, 1, row_sums), dtype=float)

    return EvalMetrics(
        accuracy=acc,
        macro_f1=macro_f1,
        weighted_f1=weighted_f1,
        per_class=per_class_df,
        confusion_raw=cm_raw,
        confusion_norm=cm_norm,
        labels=labels,
    )


def _shorten_label(label: str, max_len: int = 26) -> str:
    return label if len(label) <= max_len else label[: max_len - 3] + "..."


def save_confusion_matrix_plot(
    metrics: EvalMetrics,
    output_path: Path,
    title: str = "Normalized Confusion Matrix (Row-Normalized)",
) -> Path:
    """Render and save a clean row-normalized confusion matrix heatmap."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    short_labels = [_shorten_label(lbl) for lbl in metrics.labels]

    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(
        metrics.confusion_norm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=short_labels,
        yticklabels=short_labels,
        vmin=0.0,
        vmax=1.0,
        cbar_kws={"label": "Recall share"},
        ax=ax,
    )
    ax.set_xlabel("Predicted Product", fontsize=11)
    ax.set_ylabel("True Product", fontsize=11)
    ax.set_title(title, fontsize=13, pad=12)
    plt.xticks(rotation=35, ha="right", fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def save_metrics_artifacts(
    metrics: EvalMetrics,
    reports_dir: Path,
    prefix: str,
    title: str,
) -> dict[str, Path]:
    """Save per-class CSV, confusion matrix CSV, and confusion matrix PNG."""
    reports_dir.mkdir(parents=True, exist_ok=True)

    per_class_path = reports_dir / f"{prefix}_per_class.csv"
    metrics.per_class.to_csv(per_class_path, index=False)

    cm_df = pd.DataFrame(metrics.confusion_raw, index=metrics.labels, columns=metrics.labels)
    cm_csv_path = reports_dir / f"{prefix}_confusion_matrix.csv"
    cm_df.to_csv(cm_csv_path)

    cm_png_path = reports_dir / f"{prefix}_confusion_matrix.png"
    save_confusion_matrix_plot(metrics, cm_png_path, title=title)

    return {
        "per_class_csv": per_class_path,
        "confusion_csv": cm_csv_path,
        "confusion_png": cm_png_path,
    }
