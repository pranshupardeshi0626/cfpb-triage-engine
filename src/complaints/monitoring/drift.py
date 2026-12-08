"""Production drift monitoring: PSI on predicted classes/text length and vocabulary OOV rate."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

EPS = 1e-6
_RE_TFIDF_TOKEN = re.compile(r"(?u)\b\w\w+\b")


@dataclass(frozen=True)
class DriftReport:
    """Summary of distribution, text-length, and vocabulary drift between reference and target."""

    reference_name: str
    target_name: str
    predicted_class_psi: float
    true_class_psi: float | None
    text_length_psi: float
    oov_token_rate: float
    ref_review_rate: float
    target_review_rate: float
    retrain_alert: bool
    alert_reasons: list[str]
    per_class_table: pd.DataFrame


def compute_psi(
    ref_probs: np.ndarray,
    target_probs: np.ndarray,
    eps: float = EPS,
) -> float:
    """Compute Population Stability Index sum((target - ref) * ln(target / ref))."""
    ref_safe = np.clip(np.asarray(ref_probs, dtype=float), eps, None)
    tgt_safe = np.clip(np.asarray(target_probs, dtype=float), eps, None)
    ref_safe = ref_safe / ref_safe.sum()
    tgt_safe = tgt_safe / tgt_safe.sum()
    psi = float(np.sum((tgt_safe - ref_safe) * np.log(tgt_safe / ref_safe)))
    return round(psi, 6)


def _distribution_by_categories(values: pd.Series, categories: list[str]) -> np.ndarray:
    counts = values.value_counts()
    arr = np.asarray([counts.get(c, 0) for c in categories], dtype=float)
    total = arr.sum()
    return arr / total if total > 0 else np.zeros_like(arr)


def compute_oov_token_rate(texts: list[str], vocabulary: dict[str, int]) -> float:
    """Fraction of TF-IDF-style word tokens absent from the fitted unigram/bigram vocabulary."""
    total_tokens = 0
    oov_tokens = 0
    for txt in texts:
        tokens = _RE_TFIDF_TOKEN.findall(txt.lower())
        total_tokens += len(tokens)
        for tok in tokens:
            if tok not in vocabulary:
                oov_tokens += 1
    if total_tokens == 0:
        return 0.0
    return round(oov_tokens / total_tokens, 6)


def evaluate_drift(
    ref_texts: list[str],
    ref_pred_labels: list[str],
    ref_confidences: np.ndarray,
    tgt_texts: list[str],
    tgt_pred_labels: list[str],
    tgt_confidences: np.ndarray,
    classes: list[str],
    vocabulary: dict[str, int],
    review_threshold: float = 0.70,
    ref_true_labels: list[str] | None = None,
    tgt_true_labels: list[str] | None = None,
    reference_name: str = "train",
    target_name: str = "target",
    psi_alert_threshold: float = 0.25,
    review_delta_alert: float = 0.05,
) -> DriftReport:
    """Compare reference vs target month across predicted-class PSI, length PSI, and OOV rate."""
    ref_pred_dist = _distribution_by_categories(pd.Series(ref_pred_labels), classes)
    tgt_pred_dist = _distribution_by_categories(pd.Series(tgt_pred_labels), classes)
    pred_psi = compute_psi(ref_pred_dist, tgt_pred_dist)

    true_psi: float | None = None
    if ref_true_labels is not None and tgt_true_labels is not None:
        ref_true_dist = _distribution_by_categories(pd.Series(ref_true_labels), classes)
        tgt_true_dist = _distribution_by_categories(pd.Series(tgt_true_labels), classes)
        true_psi = compute_psi(ref_true_dist, tgt_true_dist)

    # Word-count bucket PSI using quantile bins defined on reference texts
    ref_lens = np.asarray([len(t.split()) for t in ref_texts], dtype=float)
    tgt_lens = np.asarray([len(t.split()) for t in tgt_texts], dtype=float)
    edges = np.quantile(ref_lens, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    edges[0] = 0.0
    edges[-1] = max(float(edges[-1]), float(tgt_lens.max())) + 1.0
    # Ensure strictly increasing bin edges
    edges = np.unique(edges)
    ref_len_hist, _ = np.histogram(ref_lens, bins=edges)
    tgt_len_hist, _ = np.histogram(tgt_lens, bins=edges)
    length_psi = compute_psi(
        ref_len_hist / max(1, ref_len_hist.sum()),
        tgt_len_hist / max(1, tgt_len_hist.sum()),
    )

    oov_rate = compute_oov_token_rate(tgt_texts, vocabulary)
    ref_review_rate = round(float(np.mean(ref_confidences < review_threshold)), 4)
    tgt_review_rate = round(float(np.mean(tgt_confidences < review_threshold)), 4)

    reasons: list[str] = []
    if pred_psi >= psi_alert_threshold:
        reasons.append(f"predicted_class_psi ({pred_psi:.4f}) >= {psi_alert_threshold}")
    if length_psi >= psi_alert_threshold:
        reasons.append(f"text_length_psi ({length_psi:.4f}) >= {psi_alert_threshold}")
    if abs(tgt_review_rate - ref_review_rate) >= review_delta_alert:
        reasons.append(
            f"review_queue_rate shifted by {tgt_review_rate - ref_review_rate:+.2%} "
            f"(>= {review_delta_alert:.0%})"
        )

    per_class_rows: list[dict[str, Any]] = []
    for i, cls in enumerate(classes):
        r_share = float(ref_pred_dist[i])
        t_share = float(tgt_pred_dist[i])
        cls_psi = (max(t_share, EPS) - max(r_share, EPS)) * np.log(
            max(t_share, EPS) / max(r_share, EPS)
        )
        per_class_rows.append(
            {
                "product": cls,
                "ref_pred_share_pct": round(r_share * 100.0, 2),
                "target_pred_share_pct": round(t_share * 100.0, 2),
                "share_delta_pp": round((t_share - r_share) * 100.0, 2),
                "psi_contribution": round(float(cls_psi), 6),
            }
        )
    per_class_df = (
        pd.DataFrame(per_class_rows)
        .sort_values("psi_contribution", ascending=False)
        .reset_index(drop=True)
    )

    return DriftReport(
        reference_name=reference_name,
        target_name=target_name,
        predicted_class_psi=pred_psi,
        true_class_psi=true_psi,
        text_length_psi=length_psi,
        oov_token_rate=oov_rate,
        ref_review_rate=ref_review_rate,
        target_review_rate=tgt_review_rate,
        retrain_alert=len(reasons) > 0,
        alert_reasons=reasons,
        per_class_table=per_class_df,
    )
