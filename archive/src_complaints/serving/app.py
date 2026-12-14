"""FastAPI service for real-time consumer complaint routing."""

from __future__ import annotations

import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException

from complaints.features.text import mask_pii
from complaints.models.predict import ComplaintPredictor
from complaints.serving.schemas import HealthResponse, PredictRequest, PredictResponse
from complaints.utils.logging import get_logger

logger = get_logger("complaints.serving.app")


def _load_predictor() -> ComplaintPredictor | None:
    try:
        return ComplaintPredictor.from_config()
    except FileNotFoundError as exc:
        logger.warning("Model artifacts not found during startup: %s", exc)
        return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.predictor = _load_predictor()
    yield


app = FastAPI(
    title="CFPB Triage Engine API",
    version="0.1.0",
    description="Routes financial consumer complaints to product teams with calibrated confidence.",
    lifespan=lifespan,
)


def get_predictor() -> ComplaintPredictor:
    """Return active predictor, loading lazily if needed (e.g., inside unit tests)."""
    predictor: Any = getattr(app.state, "predictor", None)
    if predictor is None:
        predictor = _load_predictor()
        app.state.predictor = predictor
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model artifacts are not loaded.")
    return predictor


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Service liveness & model readiness endpoint."""
    predictor = getattr(app.state, "predictor", None)
    if predictor is None:
        predictor = _load_predictor()
        app.state.predictor = predictor
    return HealthResponse(
        status="ok" if predictor is not None else "degraded",
        model_loaded=predictor is not None,
        confidence_threshold=predictor.confidence_threshold if predictor is not None else 0.70,
    )


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    """Classify a consumer complaint narrative and flag low-confidence predictions."""
    predictor = get_predictor()
    request_id = uuid.uuid4().hex[:8]
    t0 = time.perf_counter()

    result = predictor.predict(request.text, include_explanation=request.explain)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    # Never log raw complaint text by default; mask obvious PII if explicitly enabled
    log_raw = os.getenv("LOG_RAW_TEXT", "false").lower() == "true"
    if log_raw:
        masked_preview = mask_pii(request.text)[:120]
        logger.info(
            "req=%s | pred=%s | conf=%.4f | review=%s | latency=%.2fms | preview=%s",
            request_id,
            result.predicted_product,
            result.confidence,
            result.needs_review,
            latency_ms,
            masked_preview,
        )
    else:
        logger.info(
            "req=%s | chars=%d | pred=%s | conf=%.4f | review=%s | latency=%.2fms",
            request_id,
            len(request.text),
            result.predicted_product,
            result.confidence,
            result.needs_review,
            latency_ms,
        )

    return PredictResponse(
        predicted_product=result.predicted_product,
        confidence=result.confidence,
        needs_review=result.needs_review,
        confidence_threshold=predictor.confidence_threshold,
        top_predictions=result.top_predictions,
        explanation=result.explanation,
    )
