"""Tool-using analytics agent on the AWS Bedrock Converse API with off mode and rate limits."""

from __future__ import annotations

import os
import threading
import time
from collections import deque

import boto3

from agent.context import build_context
from agent.tools import MAX_INPUT_CHARS, PREPARED_QUESTIONS, TOOL_SPECS, DataTools, ToolError

MAX_TURNS = 8
KEEP_USER_TURNS = 6  # older conversation turns are dropped to keep the context small
MAX_SESSION_QUESTIONS = 10
MAX_HOURLY_QUESTIONS = 20

_RATE_LOCK = threading.Lock()
_HOURLY_REQUESTS: deque[float] = deque()

SYSTEM_TEMPLATE = """You are a data analyst for CFPB consumer complaints, working in DuckDB SQL.

How to work:
- You only see the data dictionary below plus tool results. Never guess numbers: query for them.
- Use complaints_raw for ALL counts, trends, rankings and company/state/product statistics.
- Use complaints_clean / complaints_enriched only for narrative-based questions. They hold just the
  ~2% of complaints with narratives (and are not distributed like the full data), so say so
  whenever you quote their counts, and never present them as total complaint volume.
- Prefer aggregates (COUNT, AVG, MIN, MAX, GROUP BY). Never SELECT the text column in bulk;
  use sample_narratives to illustrate themes.
- Product names are long and exact; copy them from the dictionary.
- If a result says truncated, tell the user. If a query errors, fix it and retry.
- In your answer show the key numbers and the SQL you relied on. Routing-model questions
  (confidence, needs review) go through classify_complaint; you cannot judge validity of a complaint.

{context}"""


def get_llm_backend() -> str:
    """Return the configured LLM backend mode ('bedrock' or 'off', default 'off')."""
    value = os.getenv("LLM_BACKEND", "off").strip().lower()
    if value not in {"bedrock", "off"}:
        raise ValueError(f"Unsupported LLM_BACKEND={value!r}; use 'bedrock' or 'off'.")
    return value


def reset_hourly_rate_limit() -> None:
    """Clear tracked hourly Bedrock request timestamps (primarily for isolated tests)."""
    with _RATE_LOCK:
        _HOURLY_REQUESTS.clear()


def _check_and_record_hourly_limit(max_per_hour: int = MAX_HOURLY_QUESTIONS) -> None:
    """Enforce a sliding 1-hour limit across all Bedrock agent requests."""
    now = time.monotonic()
    with _RATE_LOCK:
        while _HOURLY_REQUESTS and now - _HOURLY_REQUESTS[0] >= 3600.0:
            _HOURLY_REQUESTS.popleft()
        if len(_HOURLY_REQUESTS) >= max_per_hour:
            raise RuntimeError(
                f"Hourly Bedrock rate limit reached ({max_per_hour} questions/hour)."
            )
        _HOURLY_REQUESTS.append(now)


def _load_context(tools: DataTools) -> str:
    path = tools.db_path.with_name("schema_context.md")
    if path.exists():
        return path.read_text(encoding="utf-8")
    return build_context(tools.db_path, path, con=tools.con)


class CfpbAgent:
    """Holds the Bedrock client (when enabled), guarded DuckDB tools, and conversation loop."""

    def __init__(
        self,
        tools: DataTools | None = None,
        client: object | None = None,
        max_session_questions: int = MAX_SESSION_QUESTIONS,
        max_hourly_questions: int = MAX_HOURLY_QUESTIONS,
    ) -> None:
        self.tools = tools or DataTools()
        self.backend = get_llm_backend()
        self.model_id = os.environ.get("BEDROCK_MODEL_ID", "")
        self.max_session_questions = max_session_questions
        self.max_hourly_questions = max_hourly_questions
        self.session_questions = 0
        self.client: object | None = client

        if client is None and self.backend == "bedrock":
            if not self.model_id:
                raise RuntimeError(
                    "Set BEDROCK_MODEL_ID when LLM_BACKEND=bedrock (see .env.example)."
                )
            session = boto3.Session(
                profile_name=os.getenv("AWS_PROFILE") or None,
                region_name=os.getenv("AWS_REGION", "us-east-1"),
            )
            self.client = session.client("bedrock-runtime")

        self.system = SYSTEM_TEMPLATE.format(context=_load_context(self.tools))
        self.messages: list[dict] = []
        self.sql_log: list[str] = []

    def _trim(self) -> None:
        """Drop old turns, always cutting at a plain user message so tool pairs stay intact."""
        starts = [
            i
            for i, m in enumerate(self.messages)
            if m["role"] == "user" and any("text" in b for b in m["content"])
        ]
        if len(starts) > KEEP_USER_TURNS:
            self.messages = self.messages[starts[-KEEP_USER_TURNS] :]

    def run_prepared(self, label: str) -> tuple[str, str]:
        """Execute a prepared analytical query through DataTools.run_sql without calling Bedrock."""
        if label not in PREPARED_QUESTIONS:
            raise ToolError(f"Unknown prepared question: {label}")
        query = PREPARED_QUESTIONS[label]
        self.sql_log.append(query)
        return query, self.tools.run_sql(query)

    def ask(self, question: str) -> str:
        """Answer one question via Bedrock Converse + tools, enforcing mode and rate limits."""
        cleaned_question = (question or "").strip()
        if not cleaned_question:
            raise ToolError("Question must be non-empty.")
        if len(cleaned_question) > MAX_INPUT_CHARS:
            raise ToolError(f"Question exceeds maximum length ({MAX_INPUT_CHARS} chars).")
        if self.client is None:
            return (
                "Live LLM is disabled (LLM_BACKEND=off) to save cost. "
                "Use prepared SQL queries or set LLM_BACKEND=bedrock."
            )
        if self.session_questions >= self.max_session_questions:
            raise RuntimeError(
                f"Session request limit reached ({self.max_session_questions} questions/session)."
            )
        if self.backend == "bedrock":
            _check_and_record_hourly_limit(self.max_hourly_questions)
        self.session_questions += 1

        self.messages.append({"role": "user", "content": [{"text": cleaned_question}]})
        self._trim()
        for _ in range(MAX_TURNS):
            response = self.client.converse(
                modelId=self.model_id,
                system=[{"text": self.system}],
                messages=self.messages,
                toolConfig=TOOL_SPECS,
                inferenceConfig={"maxTokens": 2000, "temperature": 0},
            )
            message = response["output"]["message"]
            self.messages.append(message)
            if response["stopReason"] != "tool_use":
                return "".join(b.get("text", "") for b in message["content"]).strip()

            results = []
            for block in message["content"]:
                if "toolUse" not in block:
                    continue
                use = block["toolUse"]
                if use["name"] == "run_sql":
                    self.sql_log.append(use["input"].get("query", ""))
                try:
                    payload, status = self.tools.call(use["name"], use["input"]), "success"
                except ToolError as exc:
                    payload, status = str(exc), "error"
                results.append(
                    {
                        "toolResult": {
                            "toolUseId": use["toolUseId"],
                            "content": [{"text": payload}],
                            "status": status,
                        }
                    }
                )
            self.messages.append({"role": "user", "content": results})
        return "Stopped after too many tool calls; try a narrower question."
