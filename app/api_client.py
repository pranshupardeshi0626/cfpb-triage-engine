"""The frontend's only source of data: a small client for the FastAPI backend."""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

import httpx

DEFAULT_URL = "http://localhost:8000"
TIMEOUT = httpx.Timeout(30.0, connect=3.0)
# Seconds to connect, read, write, and wait for a free connection. A question can take several AI
# calls. A plain tuple also works with the test client, which may use a different HTTP library.
AI_TIMEOUT = (3.0, 300.0, 30.0, 30.0)


_local_url: str | None = None  # set when this app starts the backend itself


class ApiError(Exception):
    """A failed request, with a message that is safe to show."""


def base_url() -> str:
    """Return the backend address, without a trailing slash."""
    return (os.getenv("API_BASE_URL", "").strip() or _local_url or DEFAULT_URL).rstrip("/")


def use_local_url(url: str) -> None:
    """Send requests to a backend started by this app."""
    global _local_url
    _local_url = url


@lru_cache(maxsize=2)
def _connect(url: str) -> httpx.Client:
    return httpx.Client(base_url=url, timeout=TIMEOUT)


def _client() -> httpx.Client:
    return _connect(base_url())


def _call(method: str, path: str, **options: Any) -> Any:
    try:
        response = _client().request(method, path, **options)
    except httpx.TimeoutException as exc:
        raise ApiError("The service took too long to answer. Please try again.") from exc
    except httpx.HTTPError as exc:
        raise ApiError("The service can't be reached right now. Please try again.") from exc
    if response.is_success:
        try:
            return response.json()
        except ValueError as exc:
            raise ApiError("The service sent an unexpected answer.") from exc
    try:
        detail = response.json().get("detail")
    except (ValueError, AttributeError):
        detail = None
    if response.status_code < 500 or response.status_code == 503:
        if isinstance(detail, str):
            raise ApiError(detail)
        if response.status_code == 422:
            raise ApiError("The service did not accept this input. Please check it.")
    raise ApiError("Something went wrong in the service. Please try again.")


def health() -> dict[str, Any]:
    """Return the backend status, making sure that it is this project's backend."""
    status = _call("GET", "/health")
    if not isinstance(status, dict) or "model_ready" not in status:
        raise ApiError("Another program is answering at the backend address.")
    return status


def model_metrics() -> dict[str, Any]:
    return _call("GET", "/model/metrics")


def predict(text: str) -> dict[str, Any]:
    return _call("POST", "/predict", json={"text": text})


def products() -> list[str]:
    return _call("GET", "/analytics/products")


def overview(product: str | None) -> dict[str, Any]:
    return _call("GET", "/analytics/overview", params={"product": product} if product else None)


def questions() -> list[str]:
    return _call("GET", "/analytics/questions")


def run_question(question: str) -> dict[str, Any]:
    return _call("POST", "/analytics/query", json={"question": question})


def escalate(narrative: str, product: str, confidence: float, question: str) -> dict[str, Any]:
    payload = {
        "narrative": narrative,
        "predicted_product": product,
        "confidence": confidence,
        "question": question or None,
    }
    return _call("POST", "/escalate", json=payload, timeout=AI_TIMEOUT)


def ask(session_id: str, question: str, **options: bool) -> dict[str, Any]:
    payload = {"session_id": session_id, "question": question, **options}
    return _call("POST", "/ask", json=payload, timeout=AI_TIMEOUT)


def explain(session_id: str) -> dict[str, Any]:
    return _call("POST", "/ask/explain", json={"session_id": session_id}, timeout=AI_TIMEOUT)
