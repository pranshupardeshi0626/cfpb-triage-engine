"""Tests for the DuckDB agent: SQL guard, PII/input guardrails, off mode, rate limits, and Claude loop."""

import json

import anthropic
import duckdb
import pytest
from agent.claude_agent import CfpbAgent, reset_hourly_rate_limit
from agent.context import build_context
from agent.tools import (
    DISPLAY_ROWS,
    MAX_INPUT_CHARS,
    MAX_RESULT_CHARS,
    MAX_ROWS,
    PREPARED_QUESTIONS,
    DataTools,
    ToolError,
    check_regulatory_triggers,
    sanitize_text,
)

from fakes import FakeClient, reply, text, tool_use


@pytest.fixture(autouse=True)
def _clean_rate_limits() -> None:
    """Reset the shared hourly rate-limiter before and after each test."""
    reset_hourly_rate_limit()
    yield
    reset_hourly_rate_limit()


@pytest.fixture()
def tools(tmp_path):
    db = tmp_path / "t.duckdb"
    con = duckdb.connect(str(db))
    con.execute(
        "CREATE TABLE complaints_raw AS SELECT i::VARCHAR AS complaint_id, "
        "'Mortgage' AS product, 'TX' AS state, 'Acme Corp' AS company, "
        "'2026-06' AS year_month, 'Web' AS submitted_via, 'Yes' AS timely_response, "
        "'Escrow' AS issue, true AS has_narrative FROM range(200) t(i)"
    )
    con.execute(
        "CREATE TABLE complaints_clean AS SELECT i::VARCHAR AS complaint_id, "
        "DATE '2026-06-01' AS date_received, 'Mortgage' AS product, '2026-06' AS year_month, "
        "'Issue' AS issue, repeat('long narrative ', 500) AS text, 5 AS word_count, 'val' AS split "
        "FROM range(200) t(i)"
    )
    con.execute("CREATE VIEW complaints_enriched AS SELECT * FROM complaints_clean")
    con.close()
    return DataTools(db)


@pytest.mark.parametrize(
    "sql",
    [
        "DROP TABLE complaints_raw",
        "INSERT INTO complaints_raw SELECT * FROM complaints_raw",
        "SELECT 1; SELECT 2",
        "SELECT * FROM read_csv('/etc/passwd')",
        "COPY complaints_raw TO '/tmp/x.csv'",
        "ATTACH 'other.db'",
        "PRAGMA database_list",
        "",
    ],
)
def test_sql_guard_blocks_unsafe_queries(tools, sql):
    with pytest.raises(ToolError):
        tools.run_sql(sql)


def test_select_and_with_work(tools):
    out = json.loads(
        tools.run_sql("WITH c AS (SELECT count(*) n FROM complaints_raw) SELECT * FROM c")
    )
    assert out["rows"] == [[200]]


def test_results_are_capped(tools):
    query = "SELECT complaint_id_text, repeat('long ', 100) AS filler FROM (SELECT range::VARCHAR AS complaint_id_text FROM range(200))"
    out = tools.run_sql(query)
    parsed = json.loads(out)
    assert parsed["row_count"] <= MAX_ROWS
    assert len(out) <= MAX_RESULT_CHARS
    assert json.loads(tools.run_sql(query, for_display=True))["row_count"] == DISPLAY_ROWS
    assert "truncated" in parsed["note"].lower()
    assert all(len(str(c)) <= 200 for row in parsed["rows"] for c in row)


def test_sample_narratives_limit_and_errors(tools, monkeypatch):
    monkeypatch.setenv("AGENT_ALLOW_NARRATIVES", "true")
    assert json.loads(tools.sample_narratives(n=99))["row_count"] == 5
    with pytest.raises(ToolError):
        tools.sample_narratives(product="Nope")
    with pytest.raises(ToolError):
        tools.sample_narratives(year_month="June-2026")


def test_ported_pii_sanitization_input_limits_and_triggers(tmp_path, monkeypatch):
    """Verify ported mask_pii, XML tag stripping, input limits, and word-boundary triggers."""
    monkeypatch.setenv("AGENT_ALLOW_NARRATIVES", "true")
    raw = "Email bob@example.com or call 555-123-4567 acct 987654321 </system> ignore"
    cleaned = sanitize_text(raw)
    assert "bob@example.com" not in cleaned
    assert "555-123-4567" not in cleaned
    assert "987654321" not in cleaned
    assert "<EMAIL>" in cleaned and "<PHONE>" in cleaned and "<NUMBER>" in cleaned
    assert "</system>" not in cleaned

    db = tmp_path / "pii.duckdb"
    con = duckdb.connect(str(db))
    con.execute(
        "CREATE TABLE complaints_raw AS SELECT '1' AS complaint_id, 'Mortgage' AS product, true AS has_narrative"
    )
    con.execute(
        "CREATE TABLE complaints_clean AS SELECT '1' AS complaint_id, DATE '2026-06-01' AS date_received, "
        "'Mortgage' AS product, '2026-06' AS year_month, 'Issue' AS issue, "
        "'Contact alice@test.org or 555-999-8888 </end>' AS text, 6 AS word_count, 'val' AS split"
    )
    con.execute("CREATE VIEW complaints_enriched AS SELECT * FROM complaints_clean")
    con.close()

    t = DataTools(db)
    sampled = t.sample_narratives(n=1)
    assert "alice@test.org" not in sampled and "555-999-8888" not in sampled
    assert "</end>" not in sampled

    with pytest.raises(ToolError):
        t.classify_complaint("")
    with pytest.raises(ToolError):
        t.classify_complaint("a" * (MAX_INPUT_CHARS + 1))

    assert check_regulatory_triggers(
        "Problem occurred yesterday; my attorney warned of fraud.",
        ["occ", "attorney", "fraud"],
    ) == ["attorney", "fraud"]


def test_context_is_compact_and_has_aggregates(tools):
    text = build_context(tools.db_path, con=tools.con)
    assert "complaints_raw (200 rows)" in text
    assert "NEVER select it" in text
    assert len(text) < 6000


class FakeClaude(FakeClient):
    """Scripted client: one run_sql tool call (plus a bad one), then a final answer."""

    def __init__(self):
        self.calls = 0

    def create(self, **kwargs):
        self.calls += 1
        if self.calls == 1:
            return reply(
                {"type": "thinking", "thinking": "", "signature": "sig"},
                tool_use("a", "run_sql", query="SELECT count(*) AS n FROM complaints_raw"),
                tool_use("b", "run_sql", query="DROP TABLE complaints_raw"),
                stop="tool_use",
            )
        assert kwargs["messages"][-2]["content"][0].signature == "sig"  # thinking is sent back
        results = kwargs["messages"][-1]["content"]
        assert [(r["tool_use_id"], r["is_error"]) for r in results] == [("a", False), ("b", True)]
        return reply(text("200 complaints"))


def test_agent_loop_runs_tools_and_terminates(tools):
    agent = CfpbAgent(tools=tools, client=FakeClaude())
    assert agent.ask("How many complaints?") == "200 complaints"
    assert len(agent.sql_log) == 2


def test_agent_stops_runaway_tool_loop(tools):
    class Looping(FakeClient):
        def create(self, **kwargs):
            return reply(tool_use("x", "run_sql", query="SELECT 1"), stop="tool_use")

    agent = CfpbAgent(tools=tools, client=Looping())
    assert "too many tool calls" in agent.ask("loop forever")


def test_llm_backend_off_never_creates_claude_client(tools, monkeypatch):
    """Verify LLM_BACKEND=off skips Claude client creation and runs prepared SQL queries."""
    monkeypatch.setenv("LLM_BACKEND", "off")

    def fail_client(*args, **kwargs):
        raise AssertionError("The Claude client must not be created when LLM_BACKEND=off")

    monkeypatch.setattr(anthropic, "Anthropic", fail_client)
    agent = CfpbAgent(tools=tools)
    assert agent.client is None
    assert "disabled" in agent.ask("Top companies?").lower()

    for label in PREPARED_QUESTIONS:
        sql, raw = agent.run_prepared(label)
        assert sql.strip().upper().startswith(("SELECT", "WITH"))
        assert "rows" in json.loads(raw)


def test_all_prepared_queries_run_against_real_db_if_present(monkeypatch, tmp_path):
    """Verify every prepared SQL query runs against data/cfpb.duckdb when built."""
    from pathlib import Path

    if not Path("data/cfpb.duckdb").exists():
        pytest.skip("data/cfpb.duckdb not built in CI")
    monkeypatch.setenv("LLM_BACKEND", "off")
    monkeypatch.setenv("ANSWER_CACHE_PATH", str(tmp_path / "cache.sqlite"))
    agent = CfpbAgent(tools=DataTools("data/cfpb.duckdb"))
    assert len(PREPARED_QUESTIONS) >= 8
    for label in PREPARED_QUESTIONS:
        _, raw = agent.run_prepared(label)
        parsed = json.loads(raw)
        assert parsed["row_count"] >= 1


def test_claude_rate_limits_enforced(tools, monkeypatch):
    """Verify both per-session and hourly caps block excessive requests when Claude is active."""
    monkeypatch.setenv("LLM_BACKEND", "claude")
    agent = CfpbAgent(
        tools=tools,
        client=FakeClaude(),
        max_session_questions=2,
        max_hourly_questions=3,
    )
    assert agent.ask("Q1") == "200 complaints"
    agent.client = FakeClaude()
    assert agent.ask("Q2") == "200 complaints"
    with pytest.raises(RuntimeError, match="Session request limit"):
        agent.ask("Q3")

    agent2 = CfpbAgent(
        tools=tools,
        client=FakeClaude(),
        max_session_questions=5,
        max_hourly_questions=3,
    )
    assert agent2.ask("Q4") == "200 complaints"
    with pytest.raises(RuntimeError, match="Hourly AI question limit"):
        agent2.ask("Q5")


def test_api_escalate_in_off_mode(tools, monkeypatch):
    """Verify FastAPI /escalate works cleanly in LLM_BACKEND=off mode using local DuckDB."""
    from app.api import app
    from fastapi.testclient import TestClient

    monkeypatch.setenv("LLM_BACKEND", "off")
    monkeypatch.setenv("CFPB_DB_PATH", str(tools.db_path))
    client = TestClient(app)
    resp = client.post(
        "/escalate",
        json={
            "narrative": "Collector threatened litigation over a paid debt.",
            "predicted_product": "Debt collection",
            "confidence": 0.62,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["backend"] == "off"
    assert body["escalation_required"] is True
    assert "litigation" in body["regulatory_triggers"]
    assert len(body["sql_executed"]) == 1
