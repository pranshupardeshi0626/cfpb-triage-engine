"""Pydantic request and response schemas for the complaint routing API."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class PredictRequest(BaseModel):
    """Input payload for POST /predict."""

    text: str = Field(
        ...,
        min_length=1,
        max_length=10000,
        description="Consumer complaint narrative text.",
    )
    explain: bool = Field(
        default=False,
        description="If true, include top contributing TF-IDF terms for the predicted product.",
    )

    @field_validator("text")
    @classmethod
    def must_not_be_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Complaint text must not be empty or whitespace-only.")
        if len(stripped) > 10000:
            raise ValueError("Complaint text exceeds maximum allowed length of 10000 characters.")
        return stripped


class TopProductScore(BaseModel):
    """Candidate product class with calibrated probability."""

    product: str
    probability: float


class TermContribution(BaseModel):
    """Top contributing TF-IDF term for a single prediction."""

    term: str
    contribution: float


class PredictResponse(BaseModel):
    """Output payload for POST /predict."""

    predicted_product: str
    confidence: float
    needs_review: bool
    confidence_threshold: float
    top_predictions: list[TopProductScore]
    explanation: list[TermContribution] | None = None


class HealthResponse(BaseModel):
    """Output payload for GET /health."""

    status: str
    model_loaded: bool
    confidence_threshold: float
