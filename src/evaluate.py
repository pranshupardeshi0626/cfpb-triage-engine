"""Classification evaluation, threshold sweep, confusion matrices, and reliability plots."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def compute_metrics(
    y_true: np.ndarray | list, y_pred: np.ndarray | list, labels: list[str]
) -> dict:
    """Compute overall accuracy, macro-F1, weighted-F1, per-class table, and confusion matrix."""
    acc = round(float(accuracy_score(y_true, y_pred)), 6)
    macro_f1 = round(
        float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)), 6
    )
    weighted_f1 = round(
        float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)), 6
    )

    prec, rec, f1_vals, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    per_class_df = (
        pd.DataFrame(
            {
                "product": labels,
                "precision": np.round(prec, 4),
                "recall": np.round(rec, 4),
                "f1": np.round(f1_vals, 4),
                "support": sup.astype(int),
            }
        )
        .sort_values("support", ascending=False)
        .reset_index(drop=True)
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "per_class": per_class_df,
        "confusion_matrix": cm,
    }


def save_confusion_matrix(
    cm: np.ndarray, labels: list[str], out_dir: Path, prefix: str, title: str
) -> None:
    """Save raw confusion matrix CSV and row-normalized heatmap PNG."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(cm, index=labels, columns=labels).to_csv(
        out_dir / f"{prefix}_confusion_matrix.csv"
    )

    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    norm_cm = cm.astype(float) / row_sums
    short_labels = [lbl[:22] + "..." if len(lbl) > 25 else lbl for lbl in labels]

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(norm_cm, cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(short_labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(short_labels, fontsize=8)
    for i in range(len(labels)):
        for j in range(len(labels)):
            color = "white" if norm_cm[i, j] > 0.5 else "black"
            ax.text(j, i, f"{norm_cm[i, j]:.2f}", ha="center", va="center", color=color, fontsize=7)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_dir / f"{prefix}_confusion_matrix.png", dpi=150)
    plt.close(fig)


def evaluate_thresholds(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    confidences: np.ndarray,
    thresholds: list[float] | None = None,
) -> pd.DataFrame:
    """Sweep confidence thresholds to measure auto-routed coverage vs auto-routed accuracy."""
    if thresholds is None:
        thresholds = [round(float(t), 2) for t in np.linspace(0.30, 0.95, 14)]
    rows = []
    for thr in thresholds:
        auto_mask = confidences >= thr
        coverage = float(auto_mask.mean()) if len(y_true) else 0.0
        auto_acc = (
            round(float(accuracy_score(y_true[auto_mask], y_pred[auto_mask])), 4)
            if auto_mask.any()
            else None
        )
        rows.append(
            {
                "threshold": thr,
                "auto_coverage": round(coverage, 4),
                "human_review_share": round(1.0 - coverage, 4),
                "auto_accuracy": auto_acc,
            }
        )
    return pd.DataFrame(rows)


def plot_coverage_and_reliability(
    sweep_df: pd.DataFrame,
    uncal_stats: dict,
    cal_stats: dict,
    temperature: float,
    reports_dir: Path,
) -> None:
    """Save coverage-vs-accuracy curve and before/after calibration reliability plot."""
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(sweep_df["auto_coverage"] * 100, sweep_df["auto_accuracy"] * 100, marker="o")
    ax.set_xlabel("Auto-Handled Coverage (%)")
    ax.set_ylabel("Auto-Handled Accuracy (%)")
    ax.set_title("Coverage vs. Accuracy (Validation)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(reports_dir / "coverage_vs_accuracy.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
    for label, stats in (
        ("Uncalibrated", uncal_stats),
        (f"Temp Scaled (T={temperature:.2f})", cal_stats),
    ):
        mask = np.asarray(stats["bin_counts"]) > 0
        ax.plot(
            np.asarray(stats["bin_confidences"])[mask],
            np.asarray(stats["bin_accuracies"])[mask],
            marker="o",
            label=f"{label} (ECE={stats['ece']:.4f})",
        )
    ax.set_xlabel("Mean Predicted Confidence")
    ax.set_ylabel("Empirical Accuracy")
    ax.set_title("Reliability Diagram (Validation)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(reports_dir / "reliability_curve.png", dpi=150)
    plt.close(fig)
