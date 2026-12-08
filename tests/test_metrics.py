"""Unit tests for evaluation metrics and baseline pipeline."""

from __future__ import annotations

from pathlib import Path

from complaints.evaluation.metrics import compute_classification_metrics, save_metrics_artifacts
from complaints.models.baseline import build_majority_baseline, build_tfidf_logreg_pipeline


def test_compute_classification_metrics() -> None:
    y_true = ["Credit card", "Credit card", "Debt collection", "Mortgage"]
    y_pred = ["Credit card", "Debt collection", "Debt collection", "Mortgage"]
    metrics = compute_classification_metrics(y_true, y_pred)

    assert metrics.accuracy == 0.75
    assert 0.0 < metrics.macro_f1 < 1.0
    assert metrics.confusion_raw.shape == (3, 3)
    assert len(metrics.per_class) == 3


def test_save_metrics_artifacts(tmp_path: Path) -> None:
    y_true = ["A", "A", "B", "B"]
    y_pred = ["A", "B", "B", "B"]
    metrics = compute_classification_metrics(y_true, y_pred)
    out = save_metrics_artifacts(metrics, tmp_path, prefix="unit", title="Unit Test CM")

    assert out["per_class_csv"].exists()
    assert out["confusion_csv"].exists()
    assert out["confusion_png"].exists()


def test_baseline_pipelines_fit_predict() -> None:
    texts = [
        "unauthorized credit card charge on my statement",
        "credit card annual fee dispute billing error",
        "debt collector calling me about old medical bill",
        "collection agency refuses to validate the debt",
    ]
    labels = ["Credit card", "Credit card", "Debt collection", "Debt collection"]
    cfg = {
        "project": {"random_seed": 42},
        "baseline": {
            "tfidf_ngram_range": [1, 2],
            "tfidf_max_features": 500,
            "tfidf_min_df": 1,
            "tfidf_sublinear_tf": True,
            "logreg_c": 1.0,
            "logreg_max_iter": 200,
            "class_weight": "balanced",
        },
    }

    dummy = build_majority_baseline().fit(texts, labels)
    assert len(dummy.predict(texts)) == 4

    pipe = build_tfidf_logreg_pipeline(cfg).fit(texts, labels)
    preds = pipe.predict(texts)
    probs = pipe.predict_proba(texts)
    assert list(preds) == labels
    assert probs.shape == (4, 2)
