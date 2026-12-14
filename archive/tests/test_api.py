"""Unit tests for FastAPI serving endpoints, validation, and PII-safe logging."""

from __future__ import annotations

import logging

import pytest
from fastapi.testclient import TestClient
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from complaints.evaluation.calibration import TemperatureScaler
from complaints.models.predict import ComplaintPredictor
from complaints.serving.app import app


@pytest.fixture
def api_client() -> TestClient:
    """Mount a lightweight deterministic predictor so API tests run without trained artifacts."""
    texts = [
        "my credit card was charged an unauthorized annual fee on my statement",
        "credit card billing error and interest dispute on rewards card",
        "debt collector keeps calling me daily about an old medical debt",
        "collection agency refuses to verify or validate the debt",
        "mortgage escrow payment and loan modification issue on home loan",
        "mortgage servicer misapplied my monthly house payment",
    ]
    labels = [
        "Credit card",
        "Credit card",
        "Debt collection",
        "Debt collection",
        "Mortgage",
        "Mortgage",
    ]
    pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1)),
            ("clf", LogisticRegression(C=5.0, random_state=42)),
        ]
    ).fit(texts, labels)

    predictor = ComplaintPredictor(
        model=pipe,
        scaler=TemperatureScaler(temperature=1.0),
        confidence_threshold=0.70,
    )
    app.state.predictor = predictor
    return TestClient(app)


def test_health_endpoint(api_client: TestClient) -> None:
    resp = api_client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["confidence_threshold"] == 0.70


def test_predict_valid_and_review_flag(api_client: TestClient) -> None:
    resp = api_client.post(
        "/predict",
        json={"text": "credit card billing error and unauthorized annual fee on statement"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["predicted_product"] == "Credit card"
    assert 0.0 <= body["confidence"] <= 1.0
    assert isinstance(body["needs_review"], bool)
    assert len(body["top_predictions"]) == 3
    assert body["explanation"] is None

    # Optional explanation flag returns top contributing terms
    exp_resp = api_client.post(
        "/predict",
        json={"text": "credit card billing error and unauthorized annual fee", "explain": True},
    )
    assert exp_resp.status_code == 200
    exp_body = exp_resp.json()
    assert exp_body["explanation"] is not None
    assert len(exp_body["explanation"]) > 0
    assert "term" in exp_body["explanation"][0]
    assert "contribution" in exp_body["explanation"][0]

    # Ambiguous text unrelated to training vocabulary should trigger human review
    ambig = api_client.post("/predict", json={"text": "hello please check my file"})
    assert ambig.status_code == 200
    assert ambig.json()["needs_review"] is True


def test_predict_input_validation(api_client: TestClient) -> None:
    assert api_client.post("/predict", json={"text": ""}).status_code == 422
    assert api_client.post("/predict", json={"text": "    "}).status_code == 422
    assert api_client.post("/predict", json={"text": "a" * 10001}).status_code == 422


def test_default_logging_never_logs_raw_text_or_pii(
    api_client: TestClient, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOG_RAW_TEXT", "false")
    caplog.set_level(logging.INFO, logger="complaints.serving.app")

    secret_phrase = "SECRET_COMPLAINT_TEXT_DO_NOT_LOG"
    resp = api_client.post(
        "/predict",
        json={"text": f"{secret_phrase} email alice@example.com phone 415-555-0199"},
    )
    assert resp.status_code == 200
    combined_logs = "\n".join(rec.message for rec in caplog.records)
    assert secret_phrase not in combined_logs
    assert "alice@example.com" not in combined_logs
    assert "415-555-0199" not in combined_logs


def test_enabled_preview_logging_masks_pii(
    api_client: TestClient, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOG_RAW_TEXT", "true")
    caplog.set_level(logging.INFO, logger="complaints.serving.app")

    resp = api_client.post(
        "/predict",
        json={"text": "Contact me at bob@example.com or 415-555-0199 regarding acct 987654321."},
    )
    assert resp.status_code == 200
    combined_logs = "\n".join(rec.message for rec in caplog.records)
    assert "bob@example.com" not in combined_logs
    assert "415-555-0199" not in combined_logs
    assert "987654321" not in combined_logs
    assert "<EMAIL>" in combined_logs
    assert "<PHONE>" in combined_logs
    assert "<NUMBER>" in combined_logs
