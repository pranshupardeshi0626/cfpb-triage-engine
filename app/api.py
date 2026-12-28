"""FastAPI inference service for complaint triage and analytics."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from agent.claude_agent import CfpbAgent, get_llm_backend
from agent.tools import (
    ToolError,
    check_regulatory_triggers,
    resolve_db_path,
    sanitize_text,
)
from fastapi import FastAPI, HTTPException
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import HTMLResponse, RedirectResponse
from pydantic import BaseModel, Field
from src.data import load_config

from app import assistant, services

DESCRIPTION = """
Send a consumer's financial complaint and get back the team that should handle it, how sure the
model is, and whether a person should check it.

**Try it:** open `POST /predict` below, choose **Try it out**, then **Execute**.
"""
TAGS = [
    {"name": "Triage", "description": "Sort a complaint and see why."},
    {"name": "Data", "description": "Figures from 3.8 million public complaints."},
    {"name": "AI assistant", "description": "Optional. Needs a Claude API key on the server."},
    {"name": "Service", "description": "Status and measured accuracy."},
]
# Pinned, because the dark style below inverts this version's light one.
SWAGGER = "https://cdn.jsdelivr.net/npm/swagger-ui-dist@5.17.14"
DARK_DOCS = """<style>
html { background: #0b1120; color-scheme: dark; }
body { margin: 0; background: transparent; }
#swagger-ui { filter: invert(.92) hue-rotate(180deg); }
#swagger-ui .highlight-code { filter: invert(1) hue-rotate(180deg); }
</style></head>"""

app = FastAPI(
    title="CFPB Complaint Triage API",
    version="1.5.0",
    description=DESCRIPTION,
    openapi_tags=TAGS,
    docs_url=None,
)


@app.get("/", include_in_schema=False)
def home() -> RedirectResponse:
    """Send visitors who open the bare address to the documentation."""
    return RedirectResponse("/docs")


@app.get("/docs", include_in_schema=False)
def docs() -> HTMLResponse:
    """Return the interactive documentation in the app's dark style."""
    page = get_swagger_ui_html(
        openapi_url="/openapi.json",
        title=app.title,
        swagger_js_url=f"{SWAGGER}/swagger-ui-bundle.js",
        swagger_css_url=f"{SWAGGER}/swagger-ui.css",
        swagger_ui_parameters={"defaultModelsExpandDepth": -1},
    )
    return HTMLResponse(page.body.decode().replace("</head>", DARK_DOCS, 1))


class PredictRequest(BaseModel):
    """Input payload containing a single complaint narrative."""

    text: str = Field(
        ...,
        min_length=1,
        max_length=20000,
        examples=[
            "Someone opened a credit card in my name using identity theft and the bank ignored "
            "my dispute."
        ],
    )


class AnalyticsRequest(BaseModel):
    """One of the prepared analytics questions."""

    question: str = Field(..., min_length=1, max_length=300)


class AskRequest(BaseModel):
    """A plain-English question for the AI assistant."""

    session_id: str = Field(..., min_length=8, max_length=64)
    question: str = Field(..., min_length=1, max_length=2000)
    follow_up: bool = False
    refresh: bool = False
    suggest: bool = False


class ExplainRequest(BaseModel):
    """Ask for a description of the session's last result."""

    session_id: str = Field(..., min_length=8, max_length=64)


class EscalationRequest(BaseModel):
    """Input payload for investigating a deferred/high-risk complaint or analytics question."""

    narrative: str = Field(..., min_length=1, max_length=20000)
    predicted_product: str = Field(..., min_length=1)
    confidence: float = Field(..., ge=0.0, le=1.0)
    question: str | None = Field(default=None, max_length=2000)


class EscalationResponse(BaseModel):
    """Structured escalation response backed by DuckDB and optional Claude synthesis."""

    backend: str
    escalation_required: bool
    escalation_reason: str
    regulatory_triggers: list[str]
    answer: str
    sql_executed: list[str]


@app.get("/health", tags=["Service"])
def health() -> dict[str, Any]:
    """Return service readiness, model manifest metadata, and DuckDB/LLM backend status."""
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
        "duckdb_ready": resolve_db_path().exists(),
        "llm_backend": get_llm_backend(),
        "git_commit": manifest.get("git_commit", "unknown"),
        "confidence_threshold": manifest.get("confidence_threshold", config["review_threshold"]),
    }


@app.post("/predict", tags=["Triage"])
def predict_complaint(payload: PredictRequest) -> dict[str, Any]:
    """Classify one complaint narrative and flag low-confidence or high-risk escalations."""
    try:
        return services.classify(payload.text)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail="Model artifacts are missing.") from exc


@app.get("/model/metrics", tags=["Service"])
def model_metrics() -> dict[str, Any]:
    """Return the classifier's results on the held-out test month."""
    path = Path(load_config("configs/config.yaml")["paths"]["reports_dir"]) / "test_metrics.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="No measured results are available.")
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/analytics/products", tags=["Data"])
def analytics_products() -> list[str]:
    """List the financial products, largest first."""
    return _analytics(services.list_products)


@app.get("/analytics/questions", tags=["Data"])
def analytics_questions() -> list[str]:
    """List the prepared analytics questions."""
    return services.list_questions()


@app.post("/analytics/query", tags=["Data"])
def analytics_query(payload: AnalyticsRequest) -> dict[str, Any]:
    """Run one prepared question without calling the LLM."""
    if payload.question not in services.list_questions():
        raise HTTPException(status_code=404, detail="Unknown prepared question.")
    return _analytics(services.run_question, payload.question)


@app.get("/analytics/overview", tags=["Data"])
def analytics_overview(product: str | None = None) -> dict[str, Any]:
    """Return dashboard aggregates, optionally for one product."""
    if product is not None and product not in _analytics(services.list_products):
        raise HTTPException(status_code=404, detail="Unknown product.")
    return _analytics(services.overview, product)


def _analytics(operation: Callable, *args: object) -> Any:
    """Run an analytics operation, reporting an unavailable database as 503."""
    try:
        return operation(*args)
    except (FileNotFoundError, ToolError) as exc:
        raise HTTPException(status_code=503, detail="Analytics data is unavailable.") from exc


@app.post("/ask", tags=["AI assistant"])
def ask_question(payload: AskRequest) -> dict[str, Any]:
    """Answer a question about the data with the AI assistant."""
    return _assistant(
        assistant.ask,
        payload.session_id,
        payload.question,
        payload.follow_up,
        payload.refresh,
        payload.suggest,
    )


@app.post("/ask/explain", tags=["AI assistant"])
def explain_answer(payload: ExplainRequest) -> dict[str, Any]:
    """Describe the session's last result in words."""
    result = _assistant(assistant.explain, payload.session_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Ask a question first.")
    return result


def _assistant(operation: Callable, *args: object) -> Any:
    """Run an AI operation; its error messages are written to be shown to users."""
    try:
        return operation(*args)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail="Analytics data is unavailable.") from exc
    except (RuntimeError, ToolError, ValueError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/escalate", tags=["AI assistant"], response_model=EscalationResponse)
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
            answer = agent.ask(prompt, use_cache=False)  # holds complaint text
            executed = list(agent.sql_log)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail="Analytics data is unavailable.") from exc
    except (RuntimeError, ToolError, ValueError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return EscalationResponse(
        backend=agent.backend,
        escalation_required=bool(payload.confidence < threshold or triggers),
        escalation_reason="; ".join(reasons) or "manual_escalation",
        regulatory_triggers=triggers,
        answer=answer,
        sql_executed=executed,
    )
