"""FastAPI inference service exposing /health, /predict, and /escalate endpoints."""

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from agent.bedrock_agent import CfpbAgent, get_llm_backend
from agent.tools import ToolError, check_regulatory_triggers, sanitize_text
from botocore.exceptions import BotoCoreError, ClientError
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from src.data import load_config
from src.predict import load_serving_bundle, predict

app = FastAPI(title="CFPB Complaint Triage API", version="1.2.0")


class PredictRequest(BaseModel):
    """Input payload containing a single complaint narrative."""

    text: str = Field(..., min_length=1, max_length=20000)


class EscalationRequest(BaseModel):
    """Input payload for investigating a deferred/high-risk complaint or analytics question."""

    narrative: str = Field(..., min_length=1, max_length=20000)
    predicted_product: str = Field(..., min_length=1)
    confidence: float = Field(..., ge=0.0, le=1.0)
    question: str | None = Field(default=None, max_length=2000)


class EscalationResponse(BaseModel):
    """Structured escalation response backed by DuckDB and optional Bedrock synthesis."""

    backend: str
    escalation_required: bool
    escalation_reason: str
    regulatory_triggers: list[str]
    answer: str
    sql_executed: list[str]


@lru_cache(maxsize=1)
def get_bundle() -> dict[str, Any]:
    """Load and cache the trained model, temperature scaler, and threshold once."""
    return load_serving_bundle("configs/config.yaml")


@app.get("/health")
def health() -> dict[str, Any]:
    """Return service readiness, model manifest metadata, and DuckDB/LLM backend status."""
    config = load_config("configs/config.yaml")
    models_dir = Path(config["paths"]["models_dir"])
    manifest_path = models_dir / "model_manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    )
    model_ready = (models_dir / "baseline_tfidf_logreg.joblib").exists()
    db_path = Path(config.get("cfpb_db_path", "data/cfpb.duckdb"))
    return {
        "status": "ok" if model_ready else "model_missing",
        "model_ready": model_ready,
        "duckdb_ready": db_path.exists(),
        "llm_backend": get_llm_backend(),
        "git_commit": manifest.get("git_commit", "unknown"),
        "confidence_threshold": manifest.get("confidence_threshold", config["review_threshold"]),
    }


@app.post("/predict")
def predict_complaint(payload: PredictRequest) -> dict[str, Any]:
    """Classify one complaint narrative and flag low-confidence or high-risk escalations."""
    try:
        bundle = get_bundle()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    config = load_config("configs/config.yaml")
    keywords = config.get("agent", {}).get("escalation_keywords", [])
    result = predict(payload.text, bundle=bundle)
    triggers = check_regulatory_triggers(payload.text, keywords)
    result["escalation_eligible"] = bool(result["needs_review"] or triggers)
    result["regulatory_triggers"] = triggers
    return result


@app.post("/escalate", response_model=EscalationResponse)
def escalate_complaint(payload: EscalationRequest) -> EscalationResponse:
    """Investigate an escalated complaint using CfpbAgent and DuckDB analytics."""
    config = load_config("configs/config.yaml")
    threshold = float(config["review_threshold"])
    keywords = config.get("agent", {}).get("escalation_keywords", [])
    triggers = check_regulatory_triggers(payload.narrative, keywords)

    reasons: list[str] = []
    if payload.confidence < threshold:
        reasons.append(f"low_confidence ({payload.confidence:.2f} < {threshold:.2f})")
    if triggers:
        reasons.append(f"regulatory_triggers ({', '.join(triggers)})")
    if payload.question and payload.question.strip():
        reasons.append("analyst_question")

    try:
        agent = CfpbAgent()
        scrubbed = sanitize_text(payload.narrative)
        if agent.client is None:
            sql, summary_json = agent.run_prepared("Untimely response rate (%) by product")
            answer = (
                "Live LLM is disabled (LLM_BACKEND=off). "
                f"Prepared DuckDB summary: {summary_json}"
            )
            executed = [sql]
        else:
            prompt = (
                f"Triage prediction: {payload.predicted_product} "
                f"(confidence={payload.confidence:.4f}). "
                f"Question: {payload.question or 'Summarize historical context for this product.'}\n"
                f"Masked narrative excerpt: {scrubbed[:400]}"
            )
            answer = agent.ask(prompt)
            executed = list(agent.sql_log)
    except (
        BotoCoreError,
        ClientError,
        FileNotFoundError,
        RuntimeError,
        ToolError,
        ValueError,
    ) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return EscalationResponse(
        backend=agent.backend,
        escalation_required=bool(payload.confidence < threshold or triggers),
        escalation_reason="; ".join(reasons) or "manual_escalation",
        regulatory_triggers=triggers,
        answer=answer,
        sql_executed=executed,
    )
