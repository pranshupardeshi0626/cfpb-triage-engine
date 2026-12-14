"""Unit and smoke tests for the Streamlit triage dashboard."""

from __future__ import annotations

from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from streamlit.testing.v1 import AppTest

from complaints.config import ProjectPaths
from complaints.evaluation.calibration import TemperatureScaler
from complaints.models.predict import ComplaintPredictor
from complaints.serving import streamlit_app
from complaints.serving.streamlit_app import (
    evaluate_routing_decision,
    load_csv_report,
    load_json_report,
)


def _dummy_predictor() -> ComplaintPredictor:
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
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
            ("clf", LogisticRegression(max_iter=500)),
        ]
    )
    pipe.fit(texts, labels)
    return ComplaintPredictor(
        model=pipe,
        scaler=TemperatureScaler(0.75),
        confidence_threshold=0.70,
    )


def test_evaluate_routing_decision() -> None:
    needs_review, label = evaluate_routing_decision(0.65, 0.70)
    assert needs_review is True
    assert "Human Review" in label

    needs_review_ok, label_ok = evaluate_routing_decision(0.70, 0.70)
    assert needs_review_ok is False
    assert "Auto-Route" in label_ok


def test_report_loaders_handle_missing_files(tmp_path: Path) -> None:
    assert load_json_report(tmp_path / "missing.json") is None
    assert load_csv_report(tmp_path / "missing.csv") is None


def test_streamlit_app_renders_and_classifies(monkeypatch, tmp_path: Path) -> None:
    streamlit_app.load_predictor_cached.clear()
    monkeypatch.setattr(
        ComplaintPredictor, "from_config", classmethod(lambda cls: _dummy_predictor())
    )
    monkeypatch.setattr(
        "complaints.config.resolve_paths",
        lambda cfg: ProjectPaths(
            root=tmp_path,
            raw_data_dir=tmp_path,
            interim_dir=tmp_path,
            processed_dir=tmp_path,
            reports_dir=tmp_path,
            models_dir=tmp_path,
        ),
    )

    app_path = (
        Path(__file__).resolve().parents[1] / "src" / "complaints" / "serving" / "streamlit_app.py"
    )
    at = AppTest.from_file(str(app_path), default_timeout=15)
    at.run()
    assert not at.exception
    assert len(at.title) == 1
    assert "CFPB Consumer Complaint Triage Engine" in at.title[0].value

    # Select a sample complaint and verify classification metrics render cleanly
    at.selectbox[0].select("Credit card — Unauthorized fee").run()
    assert not at.exception
    assert any(m.label == "Predicted Product" for m in at.metric)
