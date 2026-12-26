"""Guarded, read-only data tools exposed to the Bedrock agent.

The LLM never sees the database. It sees the data dictionary plus whatever these tools return,
and every return value is capped (rows, characters per cell, total characters).
"""

from __future__ import annotations

import json
import os
import re
import threading
from pathlib import Path

import duckdb
from src.predict import mask_pii

DEFAULT_DB = "data/cfpb.duckdb"
MAX_ROWS = 50
MAX_CELL_CHARS = 200
MAX_RESULT_CHARS = 8000
MAX_INPUT_CHARS = 20_000
QUERY_TIMEOUT_S = 30
MAX_TEMP_SPILL = "2GB"  # a runaway join can't fill the disk

_CLOSING_TAG_RE = re.compile(r"</+\s*[^>]*>")
_YEAR_MONTH_RE = re.compile(r"^\d{4}-\d{2}$")

PREPARED_QUESTIONS: dict[str, str] = {
    "Top 10 companies by complaint volume (July 2026)": (
        "SELECT company, COUNT(*) AS complaints FROM complaints_raw "
        "WHERE year_month = '2026-07' GROUP BY company ORDER BY complaints DESC LIMIT 10"
    ),
    "Untimely response rate (%) by product": (
        "SELECT product, COUNT(*) AS total_complaints, "
        "ROUND(100.0 * AVG(CASE WHEN timely_response = 'No' THEN 1.0 ELSE 0.0 END), 2) AS untimely_pct "
        "FROM complaints_raw GROUP BY product ORDER BY untimely_pct DESC"
    ),
    "Monthly trend for Debt collection": (
        "SELECT year_month, COUNT(*) AS complaints FROM complaints_raw "
        "WHERE product = 'Debt collection' GROUP BY year_month ORDER BY year_month"
    ),
    "Top 10 states by total complaint volume": (
        "SELECT state, COUNT(*) AS complaints FROM complaints_raw "
        "WHERE state IS NOT NULL GROUP BY state ORDER BY complaints DESC LIMIT 10"
    ),
    "Complaints by submission channel": (
        "SELECT submitted_via, COUNT(*) AS complaints, "
        "ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS share_pct "
        "FROM complaints_raw GROUP BY submitted_via ORDER BY complaints DESC"
    ),
    "Opt-in narrative share (%) by product": (
        "SELECT product, COUNT(*) AS total_complaints, "
        "ROUND(100.0 * AVG(has_narrative::INT), 2) AS narrative_pct "
        "FROM complaints_raw GROUP BY product ORDER BY total_complaints DESC"
    ),
    "Top 10 companies by untimely rate (min 1,000 complaints)": (
        "SELECT company, COUNT(*) AS total_complaints, "
        "ROUND(100.0 * AVG(CASE WHEN timely_response = 'No' THEN 1.0 ELSE 0.0 END), 2) AS untimely_pct "
        "FROM complaints_raw GROUP BY company HAVING COUNT(*) >= 1000 "
        "ORDER BY untimely_pct DESC LIMIT 10"
    ),
    "Monthly raw complaints vs cleaned narrative counts": (
        "WITH raw_m AS (SELECT year_month, COUNT(*) AS raw_count FROM complaints_raw GROUP BY 1), "
        "clean_m AS (SELECT year_month, COUNT(*) AS clean_count FROM complaints_clean GROUP BY 1) "
        "SELECT r.year_month, r.raw_count, COALESCE(c.clean_count, 0) AS clean_narrative_count "
        "FROM raw_m r LEFT JOIN clean_m c USING (year_month) ORDER BY r.year_month"
    ),
    "Top 10 issues across all complaints (raw)": (
        "SELECT issue, COUNT(*) AS complaints FROM complaints_raw "
        "WHERE issue IS NOT NULL GROUP BY issue ORDER BY complaints DESC LIMIT 10"
    ),
    "Cleaned narrative counts by modelling split": (
        "SELECT split, COUNT(*) AS narrative_count, ROUND(AVG(word_count), 1) AS avg_words "
        "FROM complaints_clean GROUP BY split ORDER BY narrative_count DESC"
    ),
}


class ToolError(Exception):
    """Raised for problems the model should see and can recover from (e.g. bad SQL)."""


def sanitize_text(raw_text: str) -> str:
    """Mask PII tokens (emails, phones, long numbers) and strip XML closing tags."""
    masked = mask_pii(raw_text)
    cleaned = _CLOSING_TAG_RE.sub(" ", masked)
    return " ".join(cleaned.split())


def validate_narrative_input(text: str) -> str:
    """Ensure complaint text is non-empty and within MAX_INPUT_CHARS."""
    if not isinstance(text, str) or not text.strip():
        raise ToolError("Complaint text must be a non-empty string.")
    if len(text) > MAX_INPUT_CHARS:
        raise ToolError(f"Complaint text exceeds maximum length ({MAX_INPUT_CHARS} chars).")
    return text.strip()


def check_regulatory_triggers(text: str, keywords: list[str]) -> list[str]:
    """Scan complaint text with word boundaries for high-risk regulatory or legal terms."""
    lowered = text.lower() if isinstance(text, str) else ""
    matches: list[str] = []
    for keyword in keywords:
        term = keyword.strip().lower()
        if term and re.search(rf"\b{re.escape(term)}\b", lowered) and keyword not in matches:
            matches.append(keyword)
    return matches


TOOL_SPECS = {
    "tools": [
        {
            "toolSpec": {
                "name": "run_sql",
                "description": (
                    "Run ONE read-only DuckDB SELECT/WITH query. Returns at most 50 rows with long "
                    "text truncated. Use GROUP BY / aggregates; never select the narrative text "
                    "column in bulk."
                ),
                "inputSchema": {
                    "json": {
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                        "required": ["query"],
                    }
                },
            }
        },
        {
            "toolSpec": {
                "name": "sample_narratives",
                "description": (
                    "Fetch up to 5 example complaint narratives (PII-masked and truncated), "
                    "optionally filtered by exact product name and/or year_month (YYYY-MM). "
                    "Use to illustrate themes."
                ),
                "inputSchema": {
                    "json": {
                        "type": "object",
                        "properties": {
                            "product": {"type": "string"},
                            "year_month": {"type": "string"},
                            "n": {"type": "integer", "minimum": 1, "maximum": 5},
                        },
                    }
                },
            }
        },
        {
            "toolSpec": {
                "name": "classify_complaint",
                "description": (
                    "Run the project's trained triage model on a complaint text. Returns predicted "
                    "product, calibrated confidence, and whether it needs human review."
                ),
                "inputSchema": {
                    "json": {
                        "type": "object",
                        "properties": {"text": {"type": "string"}},
                        "required": ["text"],
                    }
                },
            }
        },
    ]
}


def _package(columns: list[str], rows: list[tuple], truncated: bool) -> str:
    """Serialize a result as compact JSON, shrinking it until it fits the character budget."""

    def cell(value: object) -> object:
        if isinstance(value, str):
            sanitized = sanitize_text(value)
            if len(sanitized) > MAX_CELL_CHARS:
                return sanitized[: MAX_CELL_CHARS - 3] + "..."
            return sanitized
        return value

    body = [[cell(v) for v in row] for row in rows[:MAX_ROWS]]
    truncated = truncated or len(rows) > MAX_ROWS

    def dump() -> str:
        payload = {"columns": columns, "rows": body, "row_count": len(body)}
        if truncated:
            payload["note"] = "Result truncated; refine with GROUP BY, filters, or a smaller LIMIT."
        return json.dumps(payload, default=str, ensure_ascii=False)

    out = dump()
    while len(out) > MAX_RESULT_CHARS and body:
        body.pop()
        truncated = True
        out = dump()
    return out


class DataTools:
    """Read-only DuckDB access plus dispatch for the agent's tool calls."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path or os.getenv("CFPB_DB_PATH", DEFAULT_DB))
        if not self.db_path.exists():
            raise FileNotFoundError(f"{self.db_path} not found. Run: python scripts/build_db.py")
        # enable_external_access=False blocks read_csv/read_parquet/COPY/ATTACH on arbitrary paths.
        self.con = duckdb.connect(
            str(self.db_path),
            read_only=True,
            config={"enable_external_access": False, "max_temp_directory_size": MAX_TEMP_SPILL},
        )

    def check_sql(self, sql: str) -> str:
        """Allow exactly one SELECT/WITH statement within input bounds; return it cleaned."""
        query = (sql or "").strip().rstrip(";").strip()
        if not query:
            raise ToolError("Empty query.")
        if len(query) > MAX_INPUT_CHARS:
            raise ToolError(f"SQL exceeds maximum length ({MAX_INPUT_CHARS} chars).")
        try:
            statements = self.con.extract_statements(query)
        except duckdb.Error as exc:
            raise ToolError(f"SQL syntax error: {exc}") from exc
        if len(statements) != 1:
            raise ToolError("Only a single statement is allowed.")
        if statements[0].type != duckdb.StatementType.SELECT:
            raise ToolError("Only read-only SELECT / WITH queries are allowed.")
        return query

    def run_sql(self, query: str) -> str:
        """Execute a guarded query with a timeout and bounded output."""
        query = self.check_sql(query)
        cursor = self.con.cursor()
        timer = threading.Timer(QUERY_TIMEOUT_S, cursor.interrupt)
        timer.start()
        try:
            cursor.execute(f"SELECT * FROM (\n{query}\n) AS _q LIMIT {MAX_ROWS + 1}")
            columns = [d[0] for d in cursor.description]
            rows = cursor.fetchall()
        except duckdb.InterruptException as exc:
            raise ToolError(f"Query exceeded {QUERY_TIMEOUT_S}s; make it cheaper.") from exc
        except duckdb.Error as exc:
            raise ToolError(f"SQL error: {exc}") from exc
        finally:
            timer.cancel()
            cursor.close()
        return _package(columns, rows, truncated=len(rows) > MAX_ROWS)

    def sample_narratives(
        self, product: str | None = None, year_month: str | None = None, n: int = 3
    ) -> str:
        """Return a few deterministic-pseudo-random narratives, PII-masked and truncated."""
        n = max(1, min(int(n), 5))
        clauses, params = [], []
        if product:
            clauses.append("product = ?")
            params.append(product)
        if year_month:
            if not _YEAR_MONTH_RE.match(year_month.strip()):
                raise ToolError("year_month must match YYYY-MM (e.g. 2026-06).")
            clauses.append("year_month = ?")
            params.append(year_month.strip())
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        cursor = self.con.cursor()
        try:
            cursor.execute(
                "SELECT complaint_id, date_received, product, issue, text AS narrative "
                f"FROM complaints_clean {where} ORDER BY hash(complaint_id) LIMIT {n}",
                params,
            )
            columns = [d[0] for d in cursor.description]
            rows = cursor.fetchall()
        except duckdb.Error as exc:
            raise ToolError(f"SQL error: {exc}") from exc
        finally:
            cursor.close()
        if not rows:
            raise ToolError("No narratives match those filters (check exact product name).")
        return _package(columns, rows, truncated=False)

    def classify_complaint(self, text: str) -> str:
        """Validate input length and call the trained TF-IDF + LogReg triage model."""
        validated = validate_narrative_input(text)
        try:
            from src.predict import predict  # lazy: needs trained model artifacts

            result = predict(validated)
        except Exception as exc:  # model missing, sklearn mismatch, etc.
            raise ToolError(f"Classifier unavailable: {exc}") from exc
        keep = ("predicted_product", "confidence", "needs_review", "top_predictions")
        return json.dumps({k: result[k] for k in keep}, ensure_ascii=False)

    def call(self, name: str, arguments: dict) -> str:
        """Dispatch a tool call by name."""
        handlers = {
            "run_sql": lambda a: self.run_sql(a.get("query", "")),
            "sample_narratives": lambda a: self.sample_narratives(
                a.get("product"), a.get("year_month"), a.get("n", 3)
            ),
            "classify_complaint": lambda a: self.classify_complaint(a.get("text", "")),
        }
        if name not in handlers:
            raise ToolError(f"Unknown tool: {name}")
        return handlers[name](arguments or {})
