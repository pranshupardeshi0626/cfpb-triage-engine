"""Single-complaint prediction, confidence gating, PII masking, and term attribution."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import numpy as np

from src.calibrate import load_temperature, softmax
from src.data import clean_text, load_config
from src.model import load_artifact

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}(?!\d)")
_DIGITS_RE = re.compile(r"\b\d{6,}\b")


def mask_pii(raw_text: str) -> str:
    """Mask emails, phone numbers, and long digit sequences before writing logs."""
    if not isinstance(raw_text, str):
        return ""
    masked = _EMAIL_RE.sub("<EMAIL>", raw_text)
    masked = _PHONE_RE.sub("<PHONE>", masked)
    masked = _DIGITS_RE.sub("<NUMBER>", masked)
    return " ".join(masked.split())


@lru_cache(maxsize=2)
def load_serving_bundle(config_path: str = "configs/config.yaml") -> dict:
    """Load trained model, fitted temperature scalar, and threshold once per process."""
    config = load_config(config_path)
    models_dir = Path(config["paths"]["models_dir"])
    model = load_artifact(models_dir / "baseline_tfidf_logreg.joblib")
    scaler_path = models_dir / "temperature_scaler.json"
    temperature = load_temperature(scaler_path) if scaler_path.exists() else 1.0
    return {
        "model": model,
        "temperature": temperature,
        "threshold": float(config["review_threshold"]),
    }


def _top_contributing_terms(
    pipeline: object, cleaned_text: str, pred_idx: int, top_n: int = 5
) -> list[dict]:
    """Return top TF-IDF terms contributing positively to the predicted class."""
    vectorizer = pipeline.named_steps["tfidf"]
    classifier = pipeline.named_steps["clf"]
    feature_names = vectorizer.get_feature_names_out()
    weights = np.asarray(classifier.coef_[pred_idx])
    row_vec = vectorizer.transform([cleaned_text])
    _, cols = row_vec.nonzero()
    if len(cols) == 0:
        return []
    contribs = row_vec.data * weights[cols]
    order = np.argsort(contribs)[::-1][:top_n]
    return [
        {"term": str(feature_names[int(cols[i])]), "contribution": round(float(contribs[i]), 4)}
        for i in order
    ]


def predict(text: str, bundle: dict | None = None, top_k: int = 3) -> dict:
    """Clean text, predict product with calibrated confidence, and return top-k + top words."""
    active = bundle or load_serving_bundle()
    model = active["model"]
    cleaned_text = clean_text(text)

    logits = model.decision_function([cleaned_text])
    probs = softmax(logits / active["temperature"])[0]
    classes = list(model.classes_)

    best_idx = int(np.argmax(probs))
    confidence = round(float(probs[best_idx]), 4)
    top_indices = np.argsort(probs)[::-1][:top_k]

    return {
        "predicted_product": classes[best_idx],
        "confidence": confidence,
        "needs_review": confidence < active["threshold"],
        "confidence_threshold": active["threshold"],
        "top_predictions": [
            {"product": classes[int(i)], "probability": round(float(probs[int(i)]), 4)}
            for i in top_indices
        ],
        "top_words": _top_contributing_terms(model, cleaned_text, best_idx),
    }
