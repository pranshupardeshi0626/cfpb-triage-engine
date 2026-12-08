"""Unit tests for Phase 7 drift monitoring (PSI and OOV rate)."""

from __future__ import annotations

import numpy as np

from complaints.monitoring.drift import compute_oov_token_rate, compute_psi, evaluate_drift


def test_compute_psi_identical_vs_shifted() -> None:
    p = np.array([0.5, 0.3, 0.2])
    assert compute_psi(p, p) == 0.0

    q_shifted = np.array([0.1, 0.4, 0.5])
    assert compute_psi(p, q_shifted) > 0.25


def test_compute_oov_token_rate() -> None:
    vocab = {"credit": 0, "card": 1, "debt": 2}
    rate = compute_oov_token_rate(["credit card zelle crypto"], vocab)
    assert rate == 0.5


def test_evaluate_drift_triggers_alert_on_major_shift() -> None:
    classes = ["A", "B"]
    vocab = {"alpha": 0, "beta": 1}
    report = evaluate_drift(
        ref_texts=["alpha beta"] * 10,
        ref_pred_labels=["A"] * 9 + ["B"],
        ref_confidences=np.full(10, 0.9),
        tgt_texts=["alpha gamma"] * 10,
        tgt_pred_labels=["A"] * 2 + ["B"] * 8,
        tgt_confidences=np.full(10, 0.5),
        classes=classes,
        vocabulary=vocab,
        review_threshold=0.70,
    )
    assert report.retrain_alert is True
    assert report.predicted_class_psi >= 0.25
    assert len(report.alert_reasons) >= 2
