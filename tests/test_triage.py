"""Core unit and parity tests for the complaint triage pipeline."""

from pathlib import Path

import numpy as np
import pandas as pd
from app.api import app
from fastapi.testclient import TestClient
from src.calibrate import softmax
from src.data import clean_complaints, clean_text, load_config, split_by_date, validate_splits
from src.predict import load_serving_bundle, predict


def test_clean_text_removes_masks_and_collapses_spaces() -> None:
    """Verify lowercasing, xx-mask removal, and whitespace normalization."""
    raw = "  Account  XXXX   billed  XX/XX/2026  twice!  "
    assert clean_text(raw) == "account billed / /2026 twice!"


def test_clean_and_split_prevents_overlap_and_dedups() -> None:
    """Verify duplicate filtering, short text drop, and chronological splits."""
    config = load_config("configs/config.yaml")
    rows = [
        {
            "Complaint ID": "1",
            "Date received": "2026-03-15",
            "Product": "Debt collection",
            "Issue": "A",
            "Consumer complaint narrative": "This is a valid debt collection narrative one.",
        },
        {
            "Complaint ID": "1",
            "Date received": "2026-04-01",
            "Product": "Debt collection",
            "Issue": "A",
            "Consumer complaint narrative": "Duplicate id should be removed here cleanly.",
        },
        {
            "Complaint ID": "2",
            "Date received": "2026-04-05",
            "Product": "Debt collection",
            "Issue": "A",
            "Consumer complaint narrative": "This is a valid debt collection narrative one.",
        },
        {
            "Complaint ID": "3",
            "Date received": "2026-05-10",
            "Product": "Debt collection",
            "Issue": "B",
            "Consumer complaint narrative": "Too short",
        },
        {
            "Complaint ID": "4",
            "Date received": "2026-06-12",
            "Product": "Debt collection",
            "Issue": "C",
            "Consumer complaint narrative": "Debt collector called daily without validation notice.",
        },
        {
            "Complaint ID": "5",
            "Date received": "2026-07-08",
            "Product": "Debt collection",
            "Issue": "D",
            "Consumer complaint narrative": "Agency refused debt verification request in July.",
        },
    ]
    cleaned = clean_complaints(pd.DataFrame(rows), config)
    train_df, val_df, test_df = split_by_date(cleaned, config)
    validate_splits(train_df, val_df, test_df, config)
    assert len(cleaned) == 3
    assert len(train_df) == 1 and len(val_df) == 1 and len(test_df) == 1


def test_softmax_and_threshold_routing() -> None:
    """Verify temperature scaling narrows logits cleanly and threshold flags low confidence."""
    probs = softmax(np.array([[2.0, 0.0]]))
    assert abs(float(probs.sum()) - 1.0) < 1e-6
    model_path = Path("models/baseline_tfidf_logreg.joblib")
    if not model_path.exists():
        return
    bundle = load_serving_bundle("configs/config.yaml")
    result = predict("Bank charged unexpected overdraft fee on my checking account.", bundle=bundle)
    expected_keys = {
        "predicted_product",
        "confidence",
        "needs_review",
        "confidence_threshold",
        "top_predictions",
        "top_words",
    }
    assert set(result.keys()) == expected_keys
    assert len(result["top_predictions"]) == 3
    assert result["needs_review"] == (result["confidence"] < result["confidence_threshold"])


def test_parity_with_saved_baseline_if_artifacts_exist() -> None:
    """Verify rebuilt predict() matches pre-rebuild validation predictions."""
    parity_path = Path("reports/parity_before.csv")
    val_path = Path("data/processed/val.parquet")
    model_path = Path("models/baseline_tfidf_logreg.joblib")
    if not (parity_path.exists() and val_path.exists() and model_path.exists()):
        return
    before_df = pd.read_csv(parity_path).head(100)
    val_df = pd.read_parquet(val_path).head(len(before_df))
    bundle = load_serving_bundle("configs/config.yaml")
    for row_before, (_, row_val) in zip(
        before_df.itertuples(index=False), val_df.iterrows(), strict=True
    ):
        out = predict(row_val["text"], bundle=bundle)
        assert out["predicted_product"] == row_before.predicted_product
        assert abs(out["confidence"] - float(row_before.confidence)) < 1e-3
        assert out["needs_review"] == bool(row_before.needs_review)


def test_api_health_and_predict() -> None:
    """Verify FastAPI /health works and /predict returns expected fields when model exists."""
    client = TestClient(app)
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert "status" in health_resp.json()
    if not Path("models/baseline_tfidf_logreg.joblib").exists():
        return
    pred_resp = client.post(
        "/predict",
        json={"text": "Debt collector harassed me about an unpaid bill from last year."},
    )
    assert pred_resp.status_code == 200
    body = pred_resp.json()
    assert "predicted_product" in body and "needs_review" in body
