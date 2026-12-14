"""FastAPI inference service exposing /health and /predict endpoints."""

import json
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from src.data import load_config
from src.predict import load_serving_bundle, predict

app = FastAPI(title="CFPB Complaint Triage API", version="1.0.0")


class PredictRequest(BaseModel):
    """Input payload containing a single complaint narrative."""

    text: str = Field(..., min_length=1, max_length=20000)


@lru_cache(maxsize=1)
def get_bundle() -> dict:
    """Load and cache the trained model, temperature scaler, and threshold once."""
    return load_serving_bundle("configs/config.yaml")


@app.get("/health")
def health() -> dict:
    """Return service readiness and model manifest metadata if available."""
    config = load_config("configs/config.yaml")
    models_dir = Path(config["paths"]["models_dir"])
    manifest_path = models_dir / "model_manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    )
    model_ready = (models_dir / "baseline_tfidf_logreg.joblib").exists()
    return {
        "status": "ok" if model_ready else "model_missing",
        "model_ready": model_ready,
        "git_commit": manifest.get("git_commit", "unknown"),
        "confidence_threshold": manifest.get("confidence_threshold", config["review_threshold"]),
    }


@app.post("/predict")
def predict_complaint(payload: PredictRequest) -> dict:
    """Classify one complaint narrative and flag low-confidence items for review."""
    try:
        bundle = get_bundle()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return predict(payload.text, bundle=bundle)
