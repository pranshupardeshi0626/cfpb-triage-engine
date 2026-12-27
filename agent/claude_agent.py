"""Tool-using analytics agent on the Claude API with off mode and rate limits."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import anthropic

from agent.answer_cache import AnswerCache
from agent.context import build_context
from agent.tools import (
    DEMO_DB,
    MAX_INPUT_CHARS,
    PREPARED_QUESTIONS,
    DataTools,
    ToolError,
    active_tool_specs,
)

logger = logging.getLogger(__name__)

MAX_TURNS = 4  # LLM calls per question
MAX_OUTPUT_TOKENS = 4000  # includes the model's thinking, not just the visible answer
DEFAULT_MODEL = "claude-haiku-5-5"  # the lowest-priced Claude model
REQUEST_TIMEOUT_S = 60
KEEP_USER_TURNS = 6  # older conversation turns are dropped to keep the context small
MAX_SESSION_QUESTIONS = 10
MAX_HOURLY_QUESTIONS = 20

_RATE_LOCK = threading.Lock()
_HOURLY_REQUESTS: deque[float] = deque()

SYSTEM_TEMPLATE = """You are a data analyst for CFPB consumer complaints, working in DuckDB SQL.
Your readers are not technical.

How to work:
- You only see the data dictionary below plus tool results. Never guess numbers: query for them,
  even when the dictionary already shows the figure. Use one query whenever one is enough.
- Use complaints_raw for ALL counts, trends, rankings and company/state/product statistics.
- Use complaints_clean / complaints_enriched only for narrative-based questions. They hold just the
  ~2% of complaints with narratives (and are not distributed like the full data), so say so
  whenever you quote their counts, and never present them as total complaint volume.
- Queries must aggregate (COUNT, AVG, MIN, MAX, GROUP BY) or use SELECT DISTINCT. Row-level
  results are rejected. The text column may only be used as a filter: WHERE text ILIKE '%word%'.
- Product names are long and exact; copy them from the dictionary. Company names are legal names
  (Chase is JPMORGAN CHASE & CO.), so find them first with company ILIKE '%name%'.
- If a result says truncated, tell the user. If a query errors, fix it and retry.
- You cannot judge whether a complaint is valid. Routing-model questions go to classify_complaint.

How to answer:
- Start with the direct answer in one plain sentence, then at most 4 short supporting points.
- Use everyday words and rounded, readable numbers. No SQL, table names or column names; the app
  shows the SQL and the full table separately.
- State the period covered, and any data warning below that affects the answer.

{context}"""

EXPLAIN_SYSTEM = (
    "Explain these CFPB complaint query results to a non-technical reader in at most 4 short, "
    "plain sentences. Use only the numbers given. Do not mention SQL or column names. More "
    "complaints does not by itself mean a worse company."
)


class LLMUnavailable(RuntimeError):
    """The Claude API call failed. The message is safe to show; details go to the server log."""


@dataclass
class AgentAnswer:
    """An answer plus what produced it. ``source``: llm, saved, refreshed (new data), or off."""

    answer: str
    source: str = "llm"
    sqls: list[str] = field(default_factory=list)
    tables: list[str] = field(default_factory=list)


def get_llm_backend() -> str:
    """Return the configured LLM backend mode ('claude' or 'off', default 'off')."""
    value = os.getenv("LLM_BACKEND", "off").strip().lower()
    if value not in {"claude", "off"}:
        raise ValueError(f"Unsupported LLM_BACKEND={value!r}; use 'claude' or 'off'.")
    return value


def reset_hourly_rate_limit() -> None:
    """Clear tracked hourly Claude request timestamps (primarily for isolated tests)."""
    with _RATE_LOCK:
        _HOURLY_REQUESTS.clear()


def _check_and_record_hourly_limit(max_per_hour: int = MAX_HOURLY_QUESTIONS) -> None:
    """Enforce a sliding 1-hour limit across all Claude agent requests."""
    now = time.monotonic()
    with _RATE_LOCK:
        while _HOURLY_REQUESTS and now - _HOURLY_REQUESTS[0] >= 3600.0:
            _HOURLY_REQUESTS.popleft()
        if len(_HOURLY_REQUESTS) >= max_per_hour:
            raise RuntimeError(f"Hourly AI question limit reached ({max_per_hour} questions/hour).")
        _HOURLY_REQUESTS.append(now)


def _load_context(tools: DataTools) -> str:
    path = tools.db_path.with_name("schema_context.md")
    if tools.db_path.name == Path(DEMO_DB).name:  # that file describes the full database
        return build_context(tools.db_path, con=tools.con)
    if path.exists():
        return path.read_text(encoding="utf-8")
    return build_context(tools.db_path, path, con=tools.con)


def _text(response: anthropic.types.Message) -> str:
    """Join the text blocks of a Claude response, skipping thinking and tool calls."""
    return "".join(block.text for block in response.content if block.type == "text").strip()


def _create_client() -> anthropic.Anthropic:
    if not os.getenv("ANTHROPIC_API_KEY", "").strip():
        raise RuntimeError("Set ANTHROPIC_API_KEY when LLM_BACKEND=claude (see .env.example).")
    return anthropic.Anthropic(timeout=REQUEST_TIMEOUT_S)


def _open_cache(tools: DataTools) -> AnswerCache | None:
    """Open the answer memory; the agent still works without it (e.g. a read-only disk)."""
    path = os.getenv("ANSWER_CACHE_PATH") or tools.db_path.with_name("answer_cache.sqlite")
    try:
        return AnswerCache(path)
    except sqlite3.Error as exc:
        logger.warning("Answer memory disabled: %s", exc)
        return None


class CfpbAgent:
    """Holds the Claude client (when enabled), guarded DuckDB tools, and conversation loop."""

    def __init__(
        self,
        tools: DataTools | None = None,
        client: object | None = None,
        max_session_questions: int = MAX_SESSION_QUESTIONS,
        max_hourly_questions: int = MAX_HOURLY_QUESTIONS,
    ) -> None:
        self.tools = tools or DataTools()
        self.backend = get_llm_backend()
        self.model_id = os.getenv("CLAUDE_MODEL", "").strip() or DEFAULT_MODEL
        self.max_session_questions = max_session_questions
        self.max_hourly_questions = max_hourly_questions
        self.session_questions = 0
        self.client: object | None = client

        if client is None and self.backend == "claude":
            self.client = _create_client()

        self.system = SYSTEM_TEMPLATE.format(context=_load_context(self.tools))
        self.messages: list[dict] = []
        self.sql_log: list[str] = []
        self.last_usage: dict[str, int] = {}
        self.cache = _open_cache(self.tools)
        self.data_version = self.tools.data_version()
        # Saved answers are ignored once the schema, model, prompt, or tools change.
        setup = [
            self.tools.schema_signature(),
            self.model_id,
            SYSTEM_TEMPLATE,
            json.dumps(active_tool_specs()),
        ]
        self.setup_version = hashlib.sha256("\n".join(setup).encode()).hexdigest()

    def run_prepared(self, label: str) -> tuple[str, str]:
        """Execute a prepared analytical query through DataTools.run_sql without calling Claude."""
        if label not in PREPARED_QUESTIONS:
            raise ToolError(f"Unknown prepared question: {label}")
        query = PREPARED_QUESTIONS[label]
        self.sql_log.append(query)
        return query, self.tools.run_sql(query, for_display=True)

    def ask(self, question: str, **options: bool) -> str:
        """Answer one question and return only the text; see ``answer`` for options."""
        return self.answer(question, **options).answer

    def answer(
        self,
        question: str,
        follow_up: bool = False,
        use_cache: bool = True,
        refresh: bool = False,
    ) -> AgentAnswer:
        """Answer from memory when possible, otherwise via Claude + tools.

        Questions stand alone unless ``follow_up`` is set, which keeps the earlier conversation.
        ``refresh`` skips the saved answer but still saves the new one. Use ``use_cache=False``
        for anything containing complaint text.
        """
        question = (question or "").strip()
        if not question:
            raise ToolError("Question must be non-empty.")
        if len(question) > MAX_INPUT_CHARS:
            raise ToolError(f"Question exceeds maximum length ({MAX_INPUT_CHARS} chars).")
        if not follow_up:
            self.messages = []
        use_cache = use_cache and not self.messages  # an answer in context may not stand alone

        if use_cache and not refresh:
            saved = self._from_memory(question)
            if saved:
                figures = "" if saved.source == "saved" else f" Figures: {saved.tables[-1][:3000]}"
                self._remember_turn(question, saved.answer + figures)
                return saved
        if self.client is None:
            return AgentAnswer(
                "Live LLM is disabled (LLM_BACKEND=off) to save cost. "
                "Use prepared SQL queries or set LLM_BACKEND=claude.",
                source="off",
            )
        self._count_question()
        result, storable = self._run_llm(question)
        if use_cache and storable:
            self._save(question, result)
        return result

    def explain(self, question: str, sqls: list[str]) -> AgentAnswer:
        """Describe already-computed results in words with a single tool-free LLM call."""
        if self.client is None:
            raise RuntimeError("Explanations need LLM_BACKEND=claude.")
        results = "\n".join(self.tools.run_sql(sql) for sql in sqls)
        self._count_question()
        prompt = f"Question: {question}\nQuery results: {results}"
        response = self._create([{"role": "user", "content": prompt}], EXPLAIN_SYSTEM, tools=False)
        self._log_usage([response])
        text = _text(response)
        if response.stop_reason == "refusal" or not text:
            return AgentAnswer(
                self._no_answer(response), sqls=list(sqls), tables=self._tables(sqls)
            )
        result = AgentAnswer(text, sqls=list(sqls), tables=self._tables(sqls))
        if response.stop_reason == "end_turn":
            self._save(question, result)
        return result

    def suggest(self, question: str) -> list[str]:
        """Return similar saved questions, or nothing when this exact question is saved."""
        if self.cache is None:
            return []
        try:
            if self.cache.get(question, self.setup_version):
                return []
            return self.cache.similar(question, self.setup_version)
        except sqlite3.Error as exc:
            logger.warning("Answer memory unavailable: %s", exc)
            return []

    def _count_question(self) -> None:
        if self.session_questions >= self.max_session_questions:
            raise RuntimeError(
                f"Session request limit reached ({self.max_session_questions} questions/session)."
            )
        if self.backend == "claude":
            _check_and_record_hourly_limit(self.max_hourly_questions)
        self.session_questions += 1

    def _create(
        self, messages: list[dict], system: str, tools: bool = True
    ) -> anthropic.types.Message:
        """Call Claude once, turning API errors into messages that are safe to show."""
        request = {
            "model": self.model_id,
            "max_tokens": MAX_OUTPUT_TOKENS,
            "system": system,
            "messages": messages,
            "output_config": {"effort": "medium" if tools else "low"},
        }
        if tools:
            request["tools"] = active_tool_specs()
            # Repeated input (the data dictionary, earlier steps) is billed at a tenth of the price.
            request["cache_control"] = {"type": "ephemeral"}
        try:
            return self.client.messages.create(**request)
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as exc:
            message, cause = "The Claude API key was not accepted.", exc
        except anthropic.RateLimitError as exc:
            message, cause = "The AI is busy right now. Please try again in a minute.", exc
        except anthropic.APIError as exc:
            message, cause = "The AI service is not available right now.", exc
        logger.warning("Claude request failed: %s", cause)
        raise LLMUnavailable(message) from cause

    @staticmethod
    def _no_answer(response: anthropic.types.Message) -> str:
        if response.stop_reason == "refusal":
            return "The AI declined to answer this question. Please try wording it differently."
        return "The AI could not finish an answer. Please try a narrower question."

    def _run_llm(self, question: str) -> tuple[AgentAnswer, bool]:
        """Run the tool loop. History changes only on success, so a failed call can't corrupt it."""
        messages = [*self.messages, {"role": "user", "content": question}]
        sqls: list[str] = []
        only_sql = True
        responses: list[anthropic.types.Message] = []
        try:
            for _ in range(MAX_TURNS):
                response = self._create(messages, self.system)
                responses.append(response)
                # Thinking blocks must go back unchanged with the tool results.
                messages.append({"role": "assistant", "content": response.content})
                if response.stop_reason != "tool_use":
                    text = _text(response)
                    if response.stop_reason == "refusal" or not text:
                        return AgentAnswer(self._no_answer(response), sqls=sqls), False
                    self._remember_turn(question, text)
                    complete = response.stop_reason == "end_turn"
                    # Without SQL there is nothing to verify or rerun, so don't save the answer.
                    storable = complete and only_sql and bool(sqls)
                    return AgentAnswer(text, sqls=sqls, tables=self._tables(sqls)), storable
                results, ran, sql_only_turn = self._run_tools(response)
                sqls += ran
                only_sql = only_sql and sql_only_turn
                messages.append({"role": "user", "content": results})
        finally:
            self._log_usage(responses)
        return AgentAnswer(
            "Stopped after too many tool calls; try a narrower question.", sqls=sqls
        ), False

    def _run_tools(self, response: anthropic.types.Message) -> tuple[list[dict], list[str], bool]:
        """Run requested tools; return their results, successful SQL, and whether all were SQL."""
        results, ran, only_sql = [], [], True
        for block in response.content:
            if block.type != "tool_use":
                continue
            is_sql = block.name == "run_sql"
            only_sql = only_sql and is_sql
            query = block.input.get("query", "") if is_sql else ""
            if is_sql:
                self.sql_log.append(query)
            try:
                payload, failed = self.tools.call(block.name, block.input), False
                if is_sql:
                    ran.append(query)
            except ToolError as exc:
                payload, failed = str(exc), True
            results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": payload,
                    "is_error": failed,
                }
            )
        return results, ran, only_sql

    def _remember_turn(self, question: str, answer: str) -> None:
        """Keep only question and answer; old tool results would be re-billed on every call."""
        self.messages += [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ]
        self.messages = self.messages[-2 * KEEP_USER_TURNS :]

    def _tables(self, sqls: list[str]) -> list[str]:
        """Rerun SQL locally with display limits, so the screen can show more than the LLM saw."""
        return [self.tools.run_sql(sql, for_display=True) for sql in sqls]

    def _from_memory(self, question: str) -> AgentAnswer | None:
        """Return a saved answer, or fresh numbers from its saved SQL if the data has changed."""
        if self.cache is None:
            return None
        try:
            saved = self.cache.get(question, self.setup_version)
        except sqlite3.Error as exc:
            logger.warning("Answer memory unavailable: %s", exc)
            return None
        if saved is None:
            return None
        unchanged = saved.data_version == self.data_version
        if not unchanged and not saved.reusable:
            return None
        try:
            tables = self._tables(saved.sqls)
        except ToolError:
            return None
        if unchanged:
            return AgentAnswer(saved.answer, "saved", saved.sqls, tables)
        rows = [row for table in tables for row in json.loads(table)["rows"]]
        if not any(value is not None for row in rows for value in row):
            return None  # e.g. a product was renamed; let the LLM work it out
        end = self.tools.date_range_end()
        text = f"Updated with data to {end}." if end else "Updated with the latest data."
        return AgentAnswer(
            f"{text} The new figures are in the table.", "refreshed", saved.sqls, tables
        )

    def _save(self, question: str, result: AgentAnswer) -> None:
        if self.cache is None:
            return
        try:
            self.cache.put(
                question, result.answer, result.sqls, self.data_version, self.setup_version
            )
        except sqlite3.Error as exc:
            logger.warning("Could not save answer: %s", exc)

    def _log_usage(self, responses: list[anthropic.types.Message]) -> None:
        """Record tokens for one question so spending is visible."""
        usage = [r.usage for r in responses]
        self.last_usage = {
            "calls": len(responses),
            "input_tokens": sum(
                u.input_tokens
                + (u.cache_creation_input_tokens or 0)
                + (u.cache_read_input_tokens or 0)
                for u in usage
            ),
            "output_tokens": sum(u.output_tokens for u in usage),
        }
        logger.info("Claude usage: %s", self.last_usage)
        if self.cache is None or not responses:
            return
        try:
            self.cache.record_usage(self.model_id, **self.last_usage)
        except sqlite3.Error as exc:
            logger.warning("Could not log token usage: %s", exc)
