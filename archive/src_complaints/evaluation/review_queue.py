"""Human-review queue threshold selection and fraud/scam cost-sensitive metrics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_recall_curve

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def evaluate_review_thresholds(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    confidences: np.ndarray,
    thresholds: list[float] | None = None,
) -> pd.DataFrame:
    """Compute coverage, human review share, and auto-handled accuracy across thresholds."""
    if thresholds is None:
        thresholds = [round(t, 2) for t in np.linspace(0.30, 0.95, 14)]

    rows: list[dict[str, Any]] = []
    n_total = len(y_true)
    for thr in thresholds:
        auto_mask = confidences >= thr
        n_auto = int(auto_mask.sum())
        coverage = n_auto / n_total if n_total else 0.0
        review_share = 1.0 - coverage

        if n_auto == 0:
            auto_acc = float("nan")
            auto_f1 = float("nan")
        else:
            auto_acc = float(accuracy_score(y_true[auto_mask], y_pred[auto_mask]))
            auto_f1 = float(
                f1_score(y_true[auto_mask], y_pred[auto_mask], average="macro", zero_division=0)
            )

        rows.append(
            {
                "threshold": thr,
                "auto_handled_count": n_auto,
                "human_review_count": n_total - n_auto,
                "auto_coverage": round(coverage, 4),
                "human_review_share": round(review_share, 4),
                "auto_accuracy": round(auto_acc, 4) if not np.isnan(auto_acc) else None,
                "auto_macro_f1": round(auto_f1, 4) if not np.isnan(auto_f1) else None,
            }
        )
    return pd.DataFrame(rows)


def select_threshold_for_target_accuracy(
    sweep_df: pd.DataFrame,
    target_accuracy: float = 0.90,
) -> dict[str, Any]:
    """Pick lowest threshold achieving >= target_accuracy (maximizing automation coverage)."""
    valid = sweep_df.dropna(subset=["auto_accuracy"])
    eligible = valid[valid["auto_accuracy"] >= target_accuracy]
    if len(eligible) > 0:
        best = eligible.sort_values("auto_coverage", ascending=False).iloc[0]
    else:
        best = valid.sort_values("auto_accuracy", ascending=False).iloc[0]
    return best.to_dict()


def plot_coverage_vs_accuracy(
    sweep_df: pd.DataFrame,
    chosen_threshold: float,
    output_path: Path,
) -> Path:
    """Plot auto-routing coverage vs accuracy across confidence thresholds."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plot_df = sweep_df.dropna(subset=["auto_accuracy"])

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    ax.plot(
        plot_df["auto_coverage"] * 100.0,
        plot_df["auto_accuracy"] * 100.0,
        marker="o",
        linewidth=2,
        color="#1f77b4",
    )

    chosen_row = plot_df[plot_df["threshold"] == chosen_threshold]
    if len(chosen_row) > 0:
        r = chosen_row.iloc[0]
        ax.scatter(
            [r["auto_coverage"] * 100.0],
            [r["auto_accuracy"] * 100.0],
            color="#d62728",
            s=100,
            zorder=5,
            label=(
                f"Chosen thr={chosen_threshold:.2f} "
                f"(cov={r['auto_coverage']*100:.1f}%, acc={r['auto_accuracy']*100:.1f}%)"
            ),
        )

    for _, r in plot_df.iterrows():
        if int(round(r["threshold"] * 100)) % 10 == 0:
            ax.annotate(
                f"{r['threshold']:.2f}",
                (r["auto_coverage"] * 100.0, r["auto_accuracy"] * 100.0),
                textcoords="offset points",
                xytext=(5, -10),
                fontsize=8,
            )

    ax.set_xlabel("Auto-Handled Coverage (%)", fontsize=11)
    ax.set_ylabel("Auto-Handled Accuracy (%)", fontsize=11)
    ax.set_title("Review Queue Trade-off: Coverage vs. Accuracy (Validation)", fontsize=13)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left")
    plt.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def recall_at_fixed_precision(
    y_true_binary: np.ndarray,
    scores: np.ndarray,
    target_precisions: tuple[float, ...] = (0.80, 0.85, 0.90),
) -> list[dict[str, Any]]:
    """Compute highest achievable recall (and score threshold) at each target precision."""
    precisions, recalls, thresholds = precision_recall_curve(y_true_binary, scores)
    # precision_recall_curve returns len(thresholds) == len(precisions) - 1
    results: list[dict[str, Any]] = []
    for target_p in target_precisions:
        valid_idx = np.where(precisions[:-1] >= target_p)[0]
        if len(valid_idx) == 0:
            results.append(
                {
                    "target_precision": target_p,
                    "achieved_precision": None,
                    "recall_at_precision": 0.0,
                    "threshold": None,
                }
            )
            continue
        best_i = valid_idx[np.argmax(recalls[valid_idx])]
        results.append(
            {
                "target_precision": target_p,
                "achieved_precision": round(float(precisions[best_i]), 4),
                "recall_at_precision": round(float(recalls[best_i]), 4),
                "threshold": round(float(thresholds[best_i]), 4),
            }
        )
    return results


def compute_margin_scores(probs: np.ndarray) -> np.ndarray:
    """Compute top-1 minus top-2 predicted probability margin per complaint."""
    part = np.sort(probs, axis=1)
    return part[:, -1] - part[:, -2]


def evaluate_margin_thresholds(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    margins: np.ndarray,
    thresholds: list[float] | None = None,
) -> pd.DataFrame:
    """Evaluate coverage and auto-handled accuracy across top1-top2 margin thresholds."""
    if thresholds is None:
        thresholds = [round(t, 2) for t in np.linspace(0.05, 0.90, 18)]

    rows: list[dict[str, Any]] = []
    n_total = len(y_true)
    for thr in thresholds:
        auto_mask = margins >= thr
        n_auto = int(auto_mask.sum())
        coverage = n_auto / n_total if n_total else 0.0
        auto_acc = (
            float(accuracy_score(y_true[auto_mask], y_pred[auto_mask])) if n_auto else float("nan")
        )
        auto_f1 = (
            float(f1_score(y_true[auto_mask], y_pred[auto_mask], average="macro", zero_division=0))
            if n_auto
            else float("nan")
        )
        rows.append(
            {
                "rule": "margin_top1_minus_top2",
                "threshold": thr,
                "auto_handled_count": n_auto,
                "human_review_count": n_total - n_auto,
                "auto_coverage": round(coverage, 4),
                "human_review_share": round(1.0 - coverage, 4),
                "auto_accuracy": round(auto_acc, 4) if not np.isnan(auto_acc) else None,
                "auto_macro_f1": round(auto_f1, 4) if not np.isnan(auto_f1) else None,
            }
        )
    return pd.DataFrame(rows)


def evaluate_cost_curve(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    confidences: np.ndarray,
    cost_review_usd: float,
    cost_misroute_usd: float,
    thresholds: list[float] | None = None,
) -> pd.DataFrame:
    """Compute expected triage cost per complaint and per 1,000 complaints across thresholds.

    Assumes human review resolves queued complaints accurately at `cost_review_usd` each,
    while auto-routed mistakes incur `cost_misroute_usd` each.
    """
    if thresholds is None:
        thresholds = [round(t, 2) for t in np.linspace(0.30, 0.95, 14)]

    n_total = len(y_true)
    rows: list[dict[str, Any]] = []
    for thr in thresholds:
        auto_mask = confidences >= thr
        n_auto = int(auto_mask.sum())
        n_review = n_total - n_auto
        n_misrouted = int((auto_mask & (y_true != y_pred)).sum())
        total_cost = n_review * cost_review_usd + n_misrouted * cost_misroute_usd
        cost_per_complaint = total_cost / n_total if n_total else 0.0
        rows.append(
            {
                "threshold": thr,
                "auto_coverage": round(n_auto / n_total, 4) if n_total else 0.0,
                "human_review_count": n_review,
                "auto_misrouted_count": n_misrouted,
                "expected_cost_per_complaint_usd": round(cost_per_complaint, 4),
                "expected_cost_per_1k_usd": round(cost_per_complaint * 1000.0, 2),
            }
        )
    return pd.DataFrame(rows)


def plot_cost_vs_threshold(
    cost_df: pd.DataFrame,
    optimal_threshold: float,
    configured_threshold: float,
    cost_review_usd: float,
    cost_misroute_usd: float,
    output_path: Path,
) -> Path:
    """Plot expected triage cost per 1,000 complaints vs confidence threshold."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    ax.plot(
        cost_df["threshold"],
        cost_df["expected_cost_per_1k_usd"],
        marker="o",
        linewidth=2,
        color="#2b6cb0",
        label=f"Assumed costs: review=${cost_review_usd:.2f}, misroute=${cost_misroute_usd:.2f}",
    )
    opt_row = cost_df.loc[cost_df["threshold"] == optimal_threshold].iloc[0]
    ax.scatter(
        [optimal_threshold],
        [opt_row["expected_cost_per_1k_usd"]],
        color="#2f855a",
        s=110,
        zorder=5,
        label=f"Cost-optimal thr={optimal_threshold:.2f} (${opt_row['expected_cost_per_1k_usd']:.0f}/1k)",
    )
    if configured_threshold != optimal_threshold:
        cfg_row = cost_df.loc[cost_df["threshold"] == configured_threshold].iloc[0]
        ax.scatter(
            [configured_threshold],
            [cfg_row["expected_cost_per_1k_usd"]],
            color="#d62728",
            s=90,
            zorder=5,
            label=f"Configured thr={configured_threshold:.2f} (${cfg_row['expected_cost_per_1k_usd']:.0f}/1k)",
        )
    ax.set_xlabel("Auto-Route Confidence Threshold")
    ax.set_ylabel("Expected Cost per 1,000 Complaints ($)")
    ax.set_title("Expected Triage Cost vs. Confidence Threshold (Validation)")
    ax.grid(alpha=0.3)
    ax.legend()
    plt.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path
