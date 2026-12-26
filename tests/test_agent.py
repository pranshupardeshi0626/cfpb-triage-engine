"""Tests for the DuckDB agent: SQL guard, PII/input guardrails, off mode, rate limits, and Bedrock loop."""

import json

import boto3
import duckdb
import pytest
from agent.bedrock_agent import CfpbAgent, reset_hourly_rate_limit
from agent.context import build_context
from agent.tools import (
    MAX_INPUT_CHARS,
    MAX_RESULT_CHARS,
    MAX_ROWS,
    PREPARED_QUESTIONS,
    DataTools,
    ToolError,
    check_regulatory_triggers,
    sanitize_text,
)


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
    out = tools.run_sql("SELECT * FROM complaints_clean")
    parsed = json.loads(out)
    assert parsed["row_count"] <= MAX_ROWS
    assert len(out) <= MAX_RESULT_CHARS + 500
    assert "truncated" in parsed["note"].lower()
    assert all(len(str(c)) <= 200 for row in parsed["rows"] for c in row)


def test_sample_narratives_limit_and_errors(tools):
    assert json.loads(tools.sample_narratives(n=99))["row_count"] == 5
    with pytest.raises(ToolError):
        tools.sample_narratives(product="Nope")
    with pytest.raises(ToolError):
        tools.sample_narratives(year_month="June-2026")


def test_ported_pii_sanitization_input_limits_and_triggers(tmp_path):
    """Verify ported mask_pii, XML tag stripping, input limits, and word-boundary triggers."""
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
    assert "NEVER select in bulk" in text
    assert len(text) < 6000


class FakeBedrock:
    """Scripted Converse client: one run_sql tool call (plus a bad one), then a final answer."""

    def __init__(self):
        self.calls = 0

    def converse(self, **kwargs):
        self.calls += 1
        if self.calls == 1:
            blocks = [
                {
                    "toolUse": {
                        "toolUseId": "a",
                        "name": "run_sql",
                        "input": {"query": "SELECT count(*) AS n FROM complaints_raw"},
                    }
                },
                {
                    "toolUse": {
                        "toolUseId": "b",
                        "name": "run_sql",
                        "input": {"query": "DROP TABLE complaints_raw"},
                    }
                },
            ]
            return {
                "output": {"message": {"role": "assistant", "content": blocks}},
                "stopReason": "tool_use",
            }
        results = kwargs["messages"][-1]["content"]
        assert results[0]["toolResult"]["status"] == "success"
        assert results[1]["toolResult"]["status"] == "error"
        return {
            "output": {"message": {"role": "assistant", "content": [{"text": "200 complaints"}]}},
            "stopReason": "end_turn",
        }


def test_agent_loop_runs_tools_and_terminates(tools):
    agent = CfpbAgent(tools=tools, client=FakeBedrock())
    assert agent.ask("How many complaints?") == "200 complaints"
    assert len(agent.sql_log) == 2


def test_agent_stops_runaway_tool_loop(tools):
    class Looping:
        def converse(self, **kwargs):
            block = {
                "toolUse": {"toolUseId": "x", "name": "run_sql", "input": {"query": "SELECT 1"}}
            }
            return {
                "output": {"message": {"role": "assistant", "content": [block]}},
                "stopReason": "tool_use",
            }

    agent = CfpbAgent(tools=tools, client=Looping())
    assert "too many tool calls" in agent.ask("loop forever")


def test_llm_backend_off_never_creates_boto3_client(tools, monkeypatch):
    """Verify LLM_BACKEND=off skips boto3 initialization and runs prepared SQL queries."""
    monkeypatch.setenv("LLM_BACKEND", "off")

    def fail_session(*args, **kwargs):
        raise AssertionError("boto3.Session must not be called when LLM_BACKEND=off")

    monkeypatch.setattr(boto3, "Session", fail_session)
    agent = CfpbAgent(tools=tools)
    assert agent.client is None
    assert "disabled" in agent.ask("Top companies?").lower()

    for label in PREPARED_QUESTIONS:
        sql, raw = agent.run_prepared(label)
        assert sql.strip().upper().startswith(("SELECT", "WITH"))
        assert "rows" in json.loads(raw)


def test_all_prepared_queries_run_against_real_db_if_present(monkeypatch):
    """Verify every prepared SQL query runs against data/cfpb.duckdb when built."""
    from pathlib import Path

    if not Path("data/cfpb.duckdb").exists():
        pytest.skip("data/cfpb.duckdb not built in CI")
    monkeypatch.setenv("LLM_BACKEND", "off")
    agent = CfpbAgent(tools=DataTools("data/cfpb.duckdb"))
    assert len(PREPARED_QUESTIONS) >= 8
    for label in PREPARED_QUESTIONS:
        _, raw = agent.run_prepared(label)
        parsed = json.loads(raw)
        assert parsed["row_count"] >= 1


def test_bedrock_rate_limits_enforced(tools, monkeypatch):
    """Verify both per-session and hourly caps block excessive requests when bedrock is active."""
    monkeypatch.setenv("LLM_BACKEND", "bedrock")
    agent = CfpbAgent(
        tools=tools,
        client=FakeBedrock(),
        max_session_questions=2,
        max_hourly_questions=3,
    )
    assert agent.ask("Q1") == "200 complaints"
    agent.client = FakeBedrock()
    assert agent.ask("Q2") == "200 complaints"
    with pytest.raises(RuntimeError, match="Session request limit"):
        agent.ask("Q3")

    agent2 = CfpbAgent(
        tools=tools,
        client=FakeBedrock(),
        max_session_questions=5,
        max_hourly_questions=3,
    )
    assert agent2.ask("Q4") == "200 complaints"
    with pytest.raises(RuntimeError, match="Hourly Bedrock rate limit"):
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
