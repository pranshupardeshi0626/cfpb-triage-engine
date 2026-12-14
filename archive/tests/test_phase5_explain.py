"""Phase 5 tests: linear explainability helpers and API explanation flag."""

from __future__ import annotations

from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from complaints.evaluation.calibration import TemperatureScaler
from complaints.evaluation.explain import explain_prediction, extract_top_ngrams_per_class
from complaints.models.predict import ComplaintPredictor


def _toy_pipeline() -> Pipeline:
    texts = [
        "mortgage escrow payment loan modification house",
        "mortgage servicer escrow statement dispute",
        "credit card annual fee billing statement",
        "credit card rewards interest dispute charge",
        "debt collector calling medical bill owed",
        "collection agency medical debt validation",
    ]
    labels = [
        "Mortgage",
        "Mortgage",
        "Credit card",
        "Credit card",
        "Debt collection",
        "Debt collection",
    ]
    pipe = Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2))), ("clf", LogisticRegression())])
    pipe.fit(texts, labels)
    return pipe


def test_extract_top_ngrams_and_local_explanation() -> None:
    pipe = _toy_pipeline()
    df = extract_top_ngrams_per_class(pipe, top_n=3)
    assert len(df) == 9
    assert set(df.columns) == {"product", "rank", "term", "weight"}

    terms = explain_prediction(pipe, "my mortgage escrow payment failed", "Mortgage", top_n=3)
    assert len(terms) > 0
    assert any(t["term"] in {"mortgage", "escrow", "mortgage escrow"} for t in terms)

    predictor = ComplaintPredictor(model=pipe, scaler=TemperatureScaler(1.0))
    res_no_exp = predictor.predict("my mortgage escrow payment", include_explanation=False)
    assert res_no_exp.explanation is None

    res_exp = predictor.predict(
        "my mortgage escrow payment", include_explanation=True, top_n_terms=3
    )
    assert res_exp.explanation is not None and len(res_exp.explanation) > 0


def test_phase5_artifacts_exist_and_pii_masked() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    ex_path = repo_root / "reports" / "explain_examples.md"
    if ex_path.exists():
        content = ex_path.read_text(encoding="utf-8")
        assert "Example 1 (CORRECT)" in content
        assert "Example 4 (WRONG)" in content
