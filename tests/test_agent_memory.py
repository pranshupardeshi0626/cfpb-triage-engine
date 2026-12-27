"""Tests for the aggregate-only SQL guard, answer memory, and conversation safety."""

import json
import sqlite3

import duckdb
import httpx2
import pytest
from agent.answer_cache import sql_survives_data_change
from agent.claude_agent import DEFAULT_MODEL, CfpbAgent, LLMUnavailable, reset_hourly_rate_limit
from agent.tools import DataTools, ToolError
from anthropic import APIConnectionError, AuthenticationError, RateLimitError

from fakes import FakeClient, reply, text, tool_use

COUNT_SQL = "SELECT product, count(*) AS n FROM complaints_raw GROUP BY product"


def build_db(path, rows=3, version="v1", extra_column=False):
    path.unlink(missing_ok=True)
    con = duckdb.connect(str(path))
    extra = ", 1 AS added" if extra_column else ""
    con.execute(
        "CREATE TABLE complaints_raw AS SELECT i::VARCHAR AS complaint_id, 'Mortgage' AS product, "
        "'Acme Corp' AS company, DATE '2026-06-01' AS date_received, '2026-06' AS year_month, "
        f"'In progress' AS company_response{extra} FROM range({rows}) t(i)"
    )
    con.execute(
        "CREATE TABLE complaints_clean AS SELECT i::VARCHAR AS complaint_id, 'Mortgage' AS product, "
        "'my escrow is wrong' AS text FROM range(3) t(i)"
    )
    con.execute(
        "CREATE VIEW complaints_enriched AS SELECT c.complaint_id, c.product, r.company "
        "FROM complaints_clean c LEFT JOIN complaints_raw r USING (complaint_id)"
    )
    con.execute("CREATE TABLE build_info AS SELECT ? AS data_version", [version])
    con.close()
    return path


class FakeLLM(FakeClient):
    """Runs the given SQL queries one by one, then answers; can fail or loop."""

    def __init__(self, *sqls, answer="the answer", fail=False, tool="run_sql"):
        self.sqls, self.reply, self.fail, self.tool = sqls, answer, fail, tool
        self.requests = []

    def create(self, **kwargs):
        roles = [m["role"] for m in kwargs["messages"]]
        assert all(a != b for a, b in zip(roles, roles[1:], strict=False)), roles
        self.requests.append(json.loads(json.dumps(kwargs, default=lambda b: b.model_dump())))
        if self.fail:
            raise RuntimeError("throttled")
        done = sum(
            m["role"] == "user" and isinstance(m["content"], list) for m in kwargs["messages"]
        )
        usage = {"input_tokens": 60, "cache_read_input_tokens": 40, "output_tokens": 10}
        if "tools" in kwargs and done < len(self.sqls):
            use = tool_use(str(done), self.tool, query=self.sqls[done])
            return reply(use, stop="tool_use", **usage)
        return reply(text(self.reply), **usage)


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch):
    for name in ("ANSWER_CACHE_PATH", "AGENT_ALLOW_NARRATIVES", "LLM_BACKEND", "CLAUDE_MODEL"):
        monkeypatch.delenv(name, raising=False)
    reset_hourly_rate_limit()


@pytest.fixture()
def db(tmp_path):
    return build_db(tmp_path / "t.duckdb")


def start(db, llm):
    return CfpbAgent(tools=DataTools(db), client=llm)


def rebuild(agent, db, **options):
    agent.tools.con.close()
    build_db(db, version="v2", **options)


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT text FROM complaints_clean LIMIT 1",
        "SELECT DISTINCT text FROM complaints_clean",
        "SELECT max(text) FROM complaints_clean",
        "SELECT t.b FROM (SELECT text AS b FROM complaints_clean) t",
        "SELECT DISTINCT c FROM complaints_clean c",
        "SELECT * FROM complaints_raw",
        "SELECT DISTINCT * FROM complaints_raw",
        "SELECT * FROM complaints_raw UNION SELECT * FROM complaints_raw",
        "SELECT DISTINCT r FROM complaints_raw r",
        "SELECT product, company FROM complaints_raw LIMIT 5",
        "SELECT complaint_id, count(*) FROM complaints_raw GROUP BY 1",
        "SELECT DISTINCT a FROM complaints_raw t(a)",
        "SELECT list(company) FROM complaints_raw",
        "SELECT string_agg(company, ',') FROM complaints_raw",
        "SELECT DISTINCT * FROM query_table('complaints_raw')",
        "WITH m AS MATERIALIZED (SELECT product FROM complaints_raw) SELECT * FROM m",
        "SELECT company FROM complaints_enriched",
    ],
)
def test_row_level_queries_are_rejected(db, sql):
    with pytest.raises(ToolError):
        DataTools(db).run_sql(sql)


@pytest.mark.parametrize(
    "sql",
    [
        COUNT_SQL,
        "SELECT DISTINCT company FROM complaints_raw WHERE company ILIKE '%acme%'",
        "SELECT count(DISTINCT complaint_id) FROM complaints_raw",
        "SELECT count(*) FROM complaints_clean WHERE text ILIKE '%escrow%'",
        "SELECT company, count(*) FROM complaints_enriched GROUP BY 1",
        "SELECT r.company, count(*) FROM complaints_clean c JOIN complaints_raw r "
        "ON c.complaint_id = r.complaint_id GROUP BY 1",
        "WITH m AS (SELECT product, company FROM complaints_raw) SELECT a.n, b.n FROM "
        "(SELECT count(*) n FROM m) a, (SELECT count(DISTINCT product) n FROM m) b",
        "SELECT product, n, round(100 * n / sum(n) OVER (), 1) FROM "
        "(SELECT product, count(*) n FROM complaints_raw GROUP BY 1)",
    ],
)
def test_aggregate_queries_still_work(db, sql):
    assert json.loads(DataTools(db).run_sql(sql))["row_count"] >= 1


def test_pii_is_masked_inside_nested_values(db):
    out = DataTools(db).run_sql("SELECT ['a@b.com'] AS l, {'k': ['555-123-4567']} AS s")
    assert "a@b.com" not in out and "555-123-4567" not in out


def test_narratives_are_off_by_default(db):
    llm = FakeLLM()
    start(db, llm).ask("Hello")
    names = [t["name"] for t in llm.requests[0]["tools"]]
    assert "sample_narratives" not in names
    with pytest.raises(ToolError, match="disabled"):
        DataTools(db).sample_narratives()


def test_context_warns_about_incomplete_months(db):
    assert "Incomplete months: 2026-06 (100% still in progress)" in start(db, FakeLLM()).system


def test_repeat_question_is_free_and_survives_restart(db):
    first = start(db, FakeLLM(COUNT_SQL))
    assert first.answer("Complaints by product?").source == "llm"
    llm = FakeLLM()
    second = start(db, llm)
    result = second.answer("  complaints BY product ")
    assert (result.source, result.answer) == ("saved", "the answer")
    assert json.loads(result.tables[0])["rows"] == [["Mortgage", 3]]
    assert llm.requests == [] and second.session_questions == 0


def test_refresh_and_follow_up_skip_memory(db):
    llm = FakeLLM(COUNT_SQL)
    agent = start(db, llm)
    agent.ask("Complaints by product?")
    assert agent.answer("Complaints by product?", refresh=True).source == "llm"
    assert agent.answer("Complaints by product?", follow_up=True).source == "llm"
    assert len(llm.requests[-1]["messages"]) > 3


def test_new_data_reruns_sql_without_llm_then_explains(db):
    agent = start(db, FakeLLM(COUNT_SQL, answer="3 complaints"))
    agent.ask("Complaints by product?")
    rebuild(agent, db, rows=8)
    llm = FakeLLM(answer="8 complaints")
    agent = start(db, llm)
    result = agent.answer("Complaints by product?")
    assert result.source == "refreshed" and "3 complaints" not in result.answer
    assert json.loads(result.tables[0])["rows"] == [["Mortgage", 8]]
    assert llm.requests == []
    agent.explain("Complaints by product?", result.sqls)
    assert len(llm.requests) == 1 and "tools" not in llm.requests[0]
    assert agent.answer("Complaints by product?").answer == "8 complaints"


def test_empty_result_or_schema_change_goes_back_to_llm(db):
    agent = start(db, FakeLLM(COUNT_SQL))
    agent.ask("Complaints by product?")
    rebuild(agent, db, rows=0)
    agent = start(db, FakeLLM(COUNT_SQL))
    assert agent.answer("Complaints by product?").source == "llm"
    rebuild(agent, db, extra_column=True)
    assert start(db, FakeLLM(COUNT_SQL)).answer("Complaints by product?").source == "llm"


@pytest.mark.parametrize(
    ("question", "sqls", "expected"),
    [
        ("Complaints by product?", [COUNT_SQL], True),
        ("Top company in the latest month?", [COUNT_SQL], False),
        ("Complaints by product?", [COUNT_SQL, COUNT_SQL], False),
        ("Complaints in July?", ["SELECT count(*) FROM r WHERE year_month = '2026-07'"], False),
        ("Complaints in July 2026?", ["SELECT count(*) FROM r WHERE year_month = '2026-07'"], True),
        ("Issues at the top company?", ["SELECT 1 FROM r WHERE company = 'EQUIFAX, INC.'"], False),
        ("Issues at Equifax?", ["SELECT 1 FROM r WHERE company = 'EQUIFAX, INC.'"], True),
    ],
)
def test_when_saved_sql_can_be_reused(question, sqls, expected):
    assert sql_survives_data_change(question, sqls) is expected


def test_unsafe_questions_and_failures_are_not_saved(db):
    agent = start(db, FakeLLM(COUNT_SQL))
    agent.ask("Complaints from bob@example.com?")
    agent.ask("long " * 100)
    agent.ask("Escalation text", use_cache=False)
    agent.client = FakeLLM()
    agent.ask("Answered without any SQL")
    agent.client = FakeLLM("text", tool="classify_complaint")
    agent.ask("Classify something")
    agent.client = FakeLLM(*[COUNT_SQL] * 9)
    assert "too many tool calls" in agent.ask("Never finishes")
    with sqlite3.connect(agent.cache.path) as con:
        assert con.execute("SELECT count(*) FROM answers").fetchone() == (0,)
    con.close()


def test_failed_call_does_not_corrupt_conversation(db):
    agent = start(db, FakeLLM(COUNT_SQL))
    agent.ask("First question")
    agent.client = FakeLLM(fail=True)
    with pytest.raises(RuntimeError, match="throttled"):
        agent.ask("Second question", follow_up=True)
    agent.client = FakeLLM(COUNT_SQL)  # asserts that user/assistant roles alternate
    assert agent.ask("Third question", follow_up=True) == "the answer"
    assert all(isinstance(m["content"], str) for m in agent.messages)  # no old tool results


def test_suggestions_and_token_log(db):
    agent = start(db, FakeLLM(COUNT_SQL))
    agent.ask("Top companies by complaints in June 2026")
    assert agent.last_usage == {"calls": 2, "input_tokens": 200, "output_tokens": 20}
    assert agent.suggest("top companies by complaints in July 2026") == [
        "Top companies by complaints in June 2026"
    ]
    assert agent.suggest("Top companies by complaints in June 2026?") == []
    assert agent.suggest("zzz") == []
    with sqlite3.connect(agent.cache.path) as con:
        assert con.execute("SELECT calls, input_tokens FROM usage_log").fetchall() == [(2, 200)]
    con.close()


def test_request_uses_cheapest_model_and_caching(db):
    llm = FakeLLM(COUNT_SQL)
    start(db, llm).ask("Complaints by product?")
    request = llm.requests[0]
    assert request["model"] == DEFAULT_MODEL == "claude-haiku-5-5"
    assert request["cache_control"] == {"type": "ephemeral"}
    assert not {"temperature", "top_p", "top_k"} & set(request)  # rejected by current models


def test_missing_key_is_explained(db, monkeypatch):
    monkeypatch.setenv("LLM_BACKEND", "claude")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    with pytest.raises(RuntimeError, match="Set ANTHROPIC_API_KEY"):
        CfpbAgent(tools=DataTools(db))


@pytest.mark.parametrize(
    ("status", "error", "message"),
    [
        (401, AuthenticationError, "key was not accepted"),
        (429, RateLimitError, "busy"),
        (None, APIConnectionError, "not available"),
    ],
)
def test_api_errors_are_safe_to_show(db, status, error, message):
    request = httpx2.Request("POST", "https://api.example.com")
    if status is None:
        failure = error(request=request)
    else:
        response = httpx2.Response(status, request=request)
        failure = error("secret detail", response=response, body=None)

    class Failing(FakeClient):
        def create(self, **kwargs):
            raise failure

    with pytest.raises(LLMUnavailable, match=message) as caught:
        start(db, Failing()).ask("Complaints by product?")
    assert "secret" not in str(caught.value)


@pytest.mark.parametrize(("stop", "message"), [("refusal", "declined"), ("max_tokens", "narrower")])
def test_refused_or_cut_off_answers_are_not_saved(db, stop, message):
    class Stops(FakeClient):
        def create(self, **kwargs):
            return reply(stop=stop)

    agent = start(db, Stops())
    assert message in agent.ask("Complaints by product?")
    assert message in agent.explain("Complaints by product?", [COUNT_SQL]).answer
    assert agent.cache.get("Complaints by product?", agent.setup_version) is None
    assert agent.messages == []
