"""Pydantic schemas for Bedrock triage escalation inputs and verified outputs."""

from typing import Literal

from pydantic import BaseModel, Field


class TriageEscalationInput(BaseModel):
    """Input payload forwarded from the deterministic classifier to the escalation agent."""

    narrative: str = Field(..., min_length=1, max_length=20000)
    predicted_product: str = Field(..., min_length=1)
    confidence: float = Field(..., ge=0.0, le=1.0)
    top_words: list[str] = Field(default_factory=list)
    question: str | None = Field(default=None, max_length=1000)


class TriageEscalationOutput(BaseModel):
    """Structured triage recommendation verified against scrubbed narrative spans."""

    recommended_product: str
    risk_level: Literal["low", "medium", "high"]
    escalation_required: bool
    escalation_reason: str
    summary: str
    verbatim_evidence: list[str]
    historical_context: dict
    grounding_verified: bool
