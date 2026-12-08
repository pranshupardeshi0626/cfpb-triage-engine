"""Unit tests for Phase 4 probability calibration and review queue logic."""

from __future__ import annotations

import numpy as np

from complaints.evaluation.calibration import TemperatureScaler, compute_calibration_stats, softmax
from complaints.evaluation.review_queue import (
    evaluate_review_thresholds,
    recall_at_fixed_precision,
    select_threshold_for_target_accuracy,
)


def test_temperature_scaler_reduces_nll_on_overconfident_logits() -> None:
    rng = np.random.default_rng(42)
    y = rng.integers(0, 3, size=300)
    logits = np.zeros((300, 3))
    for i, lbl in enumerate(y):
        logits[i, lbl] = 6.0 if i % 4 != 0 else -2.0
    logits += rng.normal(0, 0.5, size=(300, 3))

    uncal_probs = softmax(logits)
    uncal_stats = compute_calibration_stats(y, uncal_probs)

    scaler = TemperatureScaler().fit(logits, y)
    cal_probs = scaler.predict_proba(logits)
    cal_stats = compute_calibration_stats(y, cal_probs)

    assert scaler.temperature > 1.0
    assert cal_stats.nll <= uncal_stats.nll


def test_review_queue_threshold_selection() -> None:
    y_true = np.array(["A", "A", "B", "B", "A", "B"])
    y_pred = np.array(["A", "A", "B", "A", "A", "B"])
    confs = np.array([0.95, 0.90, 0.85, 0.45, 0.80, 0.92])

    sweep = evaluate_review_thresholds(y_true, y_pred, confs, thresholds=[0.40, 0.70, 0.90])
    chosen = select_threshold_for_target_accuracy(sweep, target_accuracy=0.95)
    assert chosen["threshold"] == 0.70
    assert chosen["auto_accuracy"] == 1.0
    assert chosen["human_review_share"] > 0.0


def test_recall_at_fixed_precision() -> None:
    y_bin = np.array([1, 1, 1, 0, 0, 0])
    scores = np.array([0.95, 0.85, 0.40, 0.60, 0.20, 0.10])
    res = recall_at_fixed_precision(y_bin, scores, target_precisions=(0.80,))
    assert len(res) == 1
    assert res[0]["recall_at_precision"] > 0.5
