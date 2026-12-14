"""Unit tests for Phase 4 probability calibration and review queue logic."""

from __future__ import annotations

import numpy as np

from complaints.evaluation.calibration import (
    IsotonicCalibrator,
    TemperatureScaler,
    VectorScaler,
    bootstrap_ece_ci,
    compute_calibration_stats,
    softmax,
)
from complaints.evaluation.review_queue import (
    compute_margin_scores,
    evaluate_cost_curve,
    evaluate_margin_thresholds,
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


def test_vector_isotonic_and_bootstrap_ece() -> None:
    rng = np.random.default_rng(7)
    y = rng.integers(0, 3, size=180)
    logits = np.zeros((180, 3))
    for i, lbl in enumerate(y):
        logits[i, lbl] = 2.5
    logits += rng.normal(0, 0.7, size=(180, 3))
    uncal = softmax(logits)

    vs = VectorScaler().fit(logits, y)
    vs_probs = vs.predict_proba(logits)
    assert vs_probs.shape == uncal.shape
    assert np.allclose(vs_probs.sum(axis=1), 1.0, atol=1e-5)

    iso = IsotonicCalibrator().fit(uncal, y)
    iso_probs = iso.predict_proba(uncal)
    assert iso_probs.shape == uncal.shape
    assert np.allclose(iso_probs.sum(axis=1), 1.0, atol=1e-5)

    ece_pt, ece_lo, ece_hi = bootstrap_ece_ci(y, vs_probs, n_resamples=100, seed=42)
    assert ece_lo <= ece_pt <= ece_hi


def test_margin_and_cost_curve() -> None:
    probs = np.array([[0.85, 0.10, 0.05], [0.45, 0.40, 0.15], [0.90, 0.05, 0.05]])
    margins = compute_margin_scores(probs)
    assert np.allclose(margins, [0.75, 0.05, 0.85])

    y_true = np.array(["A", "B", "C"])
    y_pred = np.array(["A", "A", "C"])
    m_df = evaluate_margin_thresholds(y_true, y_pred, margins, thresholds=[0.10, 0.80])
    assert len(m_df) == 2

    c_df = evaluate_cost_curve(
        y_true,
        y_pred,
        probs.max(axis=1),
        cost_review_usd=3.0,
        cost_misroute_usd=10.0,
        thresholds=[0.40, 0.80],
    )
    assert c_df.loc[c_df["threshold"] == 0.80, "auto_misrouted_count"].iloc[0] == 0
