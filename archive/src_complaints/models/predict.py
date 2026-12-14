"""Production inference wrapper combining text cleaning, TF-IDF+LogReg, calibration, and explainability."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from complaints.config import load_config, resolve_paths
from complaints.evaluation.calibration import TemperatureScaler
from complaints.evaluation.explain import explain_prediction
from complaints.features.text import clean_narrative
from complaints.models.baseline import load_sklearn_model


@dataclass(frozen=True)
class PredictionResult:
    """Structured prediction output for a single complaint narrative."""

    predicted_product: str
    confidence: float
    needs_review: bool
    top_predictions: list[dict[str, float | str]]
    explanation: list[dict[str, float | str]] | None = None


class ComplaintPredictor:
    """Thread-safe inference wrapper ensuring training-serving preprocessing parity."""

    def __init__(
        self,
        model: Any,
        scaler: TemperatureScaler,
        confidence_threshold: float = 0.70,
        normalize_redactions: bool = True,
        lowercase: bool = True,
    ) -> None:
        self.model = model
        self.scaler = scaler
        self.confidence_threshold = float(confidence_threshold)
        self.normalize_redactions = normalize_redactions
        self.lowercase = lowercase
        self.classes: list[str] = list(model.classes_)

    @classmethod
    def from_config(cls, config_path: str | Path | None = None) -> ComplaintPredictor:
        """Load trained baseline model, temperature scaler, and thresholds from config."""
        cfg = load_config(config_path)
        paths = resolve_paths(cfg)
        model = load_sklearn_model(paths.models_dir / "baseline_tfidf_logreg.joblib")
        scaler_path = paths.models_dir / "temperature_scaler.json"
        scaler = (
            TemperatureScaler.load(scaler_path) if scaler_path.exists() else TemperatureScaler(1.0)
        )
        clean_cfg = cfg.get("text_cleaning", {})
        threshold = float(cfg["review_queue"]["confidence_threshold"])
        return cls(
            model=model,
            scaler=scaler,
            confidence_threshold=threshold,
            normalize_redactions=bool(clean_cfg.get("normalize_redactions", True)),
            lowercase=bool(clean_cfg.get("lowercase", True)),
        )

    def predict(
        self,
        text: str,
        top_k: int = 3,
        include_explanation: bool = False,
        top_n_terms: int = 5,
    ) -> PredictionResult:
        """Clean narrative, compute calibrated probabilities, and optionally explain terms."""
        cleaned = clean_narrative(
            text,
            normalize_redactions=self.normalize_redactions,
            lowercase=self.lowercase,
        )
        logits = self.model.decision_function([cleaned])
        probs = self.scaler.predict_proba(logits)[0]

        best_idx = int(np.argmax(probs))
        confidence = float(probs[best_idx])
        predicted_product = self.classes[best_idx]
        needs_review = confidence < self.confidence_threshold

        top_indices = np.argsort(probs)[::-1][:top_k]
        top_predictions = [
            {"product": self.classes[int(i)], "probability": round(float(probs[int(i)]), 4)}
            for i in top_indices
        ]

        explanation = (
            explain_prediction(self.model, cleaned, predicted_product, top_n=top_n_terms)
            if include_explanation
            else None
        )

        return PredictionResult(
            predicted_product=predicted_product,
            confidence=round(confidence, 4),
            needs_review=needs_review,
            top_predictions=top_predictions,
            explanation=explanation,
        )
