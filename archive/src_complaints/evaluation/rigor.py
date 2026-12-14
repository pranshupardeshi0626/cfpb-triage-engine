"""Statistical rigor helpers: bootstrap CIs, slice evaluation, and error-catch metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from complaints.evaluation.metrics import compute_classification_metrics


@dataclass(frozen=True)
class BootstrapCI:
    """Point estimate and percentile bootstrap confidence interval."""

    point: float
    ci_low: float
    ci_high: float
    std: float


def _confusion_from_indices(
    y_true_idx: np.ndarray,
    y_pred_idx: np.ndarray,
    n_classes: int,
) -> np.ndarray:
    flat = y_true_idx * n_classes + y_pred_idx
    return np.bincount(flat, minlength=n_classes * n_classes).reshape(n_classes, n_classes)


def _metrics_from_cm(cm: np.ndarray) -> tuple[float, float, np.ndarray]:
    """Return (accuracy, macro_f1, per_class_f1) from a confusion matrix."""
    total = int(cm.sum())
    if total == 0:
        return 0.0, 0.0, np.zeros(cm.shape[0], dtype=float)
    tp = np.diag(cm).astype(float)
    fp = cm.sum(axis=0).astype(float) - tp
    fn = cm.sum(axis=1).astype(float) - tp
    denom = 2.0 * tp + fp + fn
    per_class_f1 = np.where(denom > 0, (2.0 * tp) / denom, 0.0)
    accuracy = float(tp.sum() / total)
    macro_f1 = float(per_class_f1.mean())
    return accuracy, macro_f1, per_class_f1


def compute_bootstrap_cis(
    y_true: list[str] | np.ndarray,
    y_pred: list[str] | np.ndarray,
    labels: list[str],
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute seeded percentile bootstrap 95% CIs for accuracy, macro-F1, and per-class F1."""
    label_to_idx = {lbl: idx for idx, lbl in enumerate(labels)}
    yt = np.asarray([label_to_idx[str(v)] for v in y_true], dtype=np.int64)
    yp = np.asarray([label_to_idx[str(v)] for v in y_pred], dtype=np.int64)
    n = len(yt)
    n_classes = len(labels)

    point_acc, point_mf1, point_pc = _metrics_from_cm(_confusion_from_indices(yt, yp, n_classes))

    rng = np.random.default_rng(seed)
    accs = np.empty(n_resamples, dtype=float)
    mf1s = np.empty(n_resamples, dtype=float)
    pcs = np.empty((n_resamples, n_classes), dtype=float)

    for b in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        cm = _confusion_from_indices(yt[idx], yp[idx], n_classes)
        acc, mf1, pc = _metrics_from_cm(cm)
        accs[b] = acc
        mf1s[b] = mf1
        pcs[b] = pc

    def _summarize(point: float, samples: np.ndarray) -> BootstrapCI:
        return BootstrapCI(
            point=round(float(point), 4),
            ci_low=round(float(np.percentile(samples, 2.5)), 4),
            ci_high=round(float(np.percentile(samples, 97.5)), 4),
            std=round(float(np.std(samples, ddof=1)), 4),
        )

    per_class = {lbl: _summarize(point_pc[i], pcs[:, i]) for i, lbl in enumerate(labels)}
    return {
        "n_samples": n,
        "n_resamples": n_resamples,
        "seed": seed,
        "accuracy": _summarize(point_acc, accs),
        "macro_f1": _summarize(point_mf1, mf1s),
        "per_class_f1": per_class,
        "_macro_f1_samples": mf1s,
        "_accuracy_samples": accs,
    }


def compute_paired_bootstrap_diff(
    y_true: list[str] | np.ndarray,
    y_pred_a: list[str] | np.ndarray,
    y_pred_b: list[str] | np.ndarray,
    labels: list[str],
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, BootstrapCI]:
    """Paired bootstrap CI for (Model B - Model A) accuracy and macro-F1 differences."""
    label_to_idx = {lbl: idx for idx, lbl in enumerate(labels)}
    yt = np.asarray([label_to_idx[str(v)] for v in y_true], dtype=np.int64)
    ya = np.asarray([label_to_idx[str(v)] for v in y_pred_a], dtype=np.int64)
    yb = np.asarray([label_to_idx[str(v)] for v in y_pred_b], dtype=np.int64)
    n = len(yt)
    n_classes = len(labels)

    acc_a, mf1_a, _ = _metrics_from_cm(_confusion_from_indices(yt, ya, n_classes))
    acc_b, mf1_b, _ = _metrics_from_cm(_confusion_from_indices(yt, yb, n_classes))

    rng = np.random.default_rng(seed)
    acc_diffs = np.empty(n_resamples, dtype=float)
    mf1_diffs = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        aa, ma, _ = _metrics_from_cm(_confusion_from_indices(yt[idx], ya[idx], n_classes))
        ab, mb, _ = _metrics_from_cm(_confusion_from_indices(yt[idx], yb[idx], n_classes))
        acc_diffs[i] = ab - aa
        mf1_diffs[i] = mb - ma

    return {
        "accuracy_diff": BootstrapCI(
            point=round(float(acc_b - acc_a), 4),
            ci_low=round(float(np.percentile(acc_diffs, 2.5)), 4),
            ci_high=round(float(np.percentile(acc_diffs, 97.5)), 4),
            std=round(float(np.std(acc_diffs, ddof=1)), 4),
        ),
        "macro_f1_diff": BootstrapCI(
            point=round(float(mf1_b - mf1_a), 4),
            ci_low=round(float(np.percentile(mf1_diffs, 2.5)), 4),
            ci_high=round(float(np.percentile(mf1_diffs, 97.5)), 4),
            std=round(float(np.std(mf1_diffs, ddof=1)), 4),
        ),
    }


def word_length_bucket(word_count: int) -> str:
    """Assign narrative word count into interpretable length slices."""
    if word_count < 100:
        return "short (<100w)"
    if word_count <= 250:
        return "medium (100-250w)"
    return "long (>250w)"


def redaction_density_bucket(text: str) -> str:
    """Classify cleaned narrative by count of <REDACTED>/<DATE>/<YEAR> placeholders."""
    count = text.count("<REDACTED>") + text.count("<DATE>") + text.count("<YEAR>")
    if count == 0:
        return "none (0 tokens)"
    if count <= 5:
        return "low (1-5 tokens)"
    return "high (>5 tokens)"


def compute_exact_errors_caught(
    y_true: np.ndarray | list[str],
    y_pred: np.ndarray | list[str],
    confidences: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Compute exact share of ALL validation misclassifications caught by < threshold."""
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    err_mask = yt != yp
    total_rows = int(len(yt))
    total_errors = int(err_mask.sum())
    caught_errors = int((err_mask & (confidences < threshold)).sum())
    share = round(caught_errors / total_errors, 4) if total_errors else 0.0
    return {
        "total_rows": total_rows,
        "total_errors": total_errors,
        "errors_caught": caught_errors,
        "errors_auto_routed": total_errors - caught_errors,
        "share_of_errors_caught": share,
        "threshold": float(threshold),
    }


def evaluate_slice_table(
    df: pd.DataFrame,
    y_pred: np.ndarray,
    confidences: np.ndarray,
    labels: list[str],
    threshold: float,
) -> pd.DataFrame:
    """Evaluate accuracy, macro-F1, support, and human-review share across validation slices."""
    work = df.copy().reset_index(drop=True)
    work["pred"] = y_pred
    work["conf"] = confidences
    work["word_count"] = work["text"].astype(str).str.split().str.len()
    work["length_bucket"] = work["word_count"].map(word_length_bucket)
    work["redaction_bucket"] = work["text"].astype(str).map(redaction_density_bucket)
    work["week"] = pd.to_datetime(work["date_received"]).dt.to_period("W").astype(str)
    work["fraud_subset"] = np.where(
        work["issue"]
        .astype(str)
        .str.contains("fraud|scam|unauthor|identity", case=False, na=False),
        "fraud_or_scam_issue",
        "other_issues",
    )

    full_metrics = compute_classification_metrics(
        work["product"].tolist(), work["pred"].tolist(), labels=labels
    )
    global_f1_map = dict(
        zip(full_metrics.per_class["product"], full_metrics.per_class["f1"], strict=True)
    )

    rows: list[dict[str, Any]] = []

    def _add_group(slice_type: str, group_col: str) -> None:
        for val, grp in work.groupby(group_col, sort=True):
            if slice_type == "product":
                acc = float((grp["pred"] == str(val)).mean())
                macro_or_f1 = round(float(global_f1_map.get(str(val), 0.0)), 4)
                wf1 = macro_or_f1
            else:
                eval_labels = (
                    sorted(grp["product"].unique().tolist())
                    if slice_type == "fraud_subset"
                    else labels
                )
                m = compute_classification_metrics(
                    grp["product"].tolist(), grp["pred"].tolist(), labels=eval_labels
                )
                acc = round(m.accuracy, 4)
                macro_or_f1 = round(m.macro_f1, 4)
                wf1 = round(m.weighted_f1, 4)

            rows.append(
                {
                    "slice_type": slice_type,
                    "slice_value": str(val),
                    "count": len(grp),
                    "share_pct": round(len(grp) / len(work) * 100.0, 2),
                    "accuracy": round(acc, 4),
                    "macro_f1_or_class_f1": macro_or_f1,
                    "weighted_f1": wf1,
                    "human_review_share": round(float((grp["conf"] < threshold).mean()), 4),
                }
            )

    _add_group("week", "week")
    _add_group("length_bucket", "length_bucket")
    _add_group("redaction_bucket", "redaction_bucket")
    _add_group("fraud_subset", "fraud_subset")
    _add_group("product", "product")

    return pd.DataFrame(rows)
