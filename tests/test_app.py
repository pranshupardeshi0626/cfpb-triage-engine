"""Tests for the API and for Streamlit pages that reach it only over HTTP."""

import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest
import streamlit as st
from agent.context import build_context
from agent.tools import DEMO_DB, PREPARED_QUESTIONS, DataTools, ToolError, resolve_db_path
from app import api_client, assistant, backend, services, ui
from app.api import app
from app.samples import OUTCOMES, SAMPLES
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from fakes import FakeClient, reply, text, tool_use

pytestmark = pytest.mark.skipif(not Path(DEMO_DB).exists(), reason="demo database not built")
TIMEOUT = 60


@pytest.fixture(autouse=True)
def _hosted_settings(monkeypatch, tmp_path):
    monkeypatch.setenv("CFPB_DB_PATH", DEMO_DB)
    monkeypatch.setenv("LLM_BACKEND", "off")
    monkeypatch.setenv("ANSWER_CACHE_PATH", str(tmp_path / "cache.sqlite"))
    monkeypatch.setenv("API_BASE_URL", "http://testserver")  # never start a real server
    client = TestClient(app)
    monkeypatch.setattr(api_client, "_client", lambda: client)
    st.cache_data.clear()


def page(name: str) -> AppTest:
    source = f"from app.views import {name}\n{name}.render()\n"
    return AppTest.from_string(source, default_timeout=TIMEOUT).run()


def test_demo_database_has_no_complaint_text_or_ids():
    con = DataTools(DEMO_DB).con
    columns = {row[0] for row in con.execute("SELECT column_name FROM duckdb_columns()").fetchall()}
    assert not columns & {"text", "complaint_id", "narrative"}
    assert "complaints_raw" in build_context(DEMO_DB, con=con)


def test_demo_database_is_used_when_full_one_is_missing(monkeypatch, tmp_path):
    monkeypatch.delenv("CFPB_DB_PATH")
    monkeypatch.chdir(tmp_path)
    assert resolve_db_path() == Path(DEMO_DB)


def test_overview_totals_are_consistent():
    everything = services.overview()
    total = everything["totals"]["complaints"]
    assert sum(row["complaints"] for row in everything["monthly"]) == total
    assert sum(row["complaints"] for row in everything["products"]) == total
    mortgage = services.overview("Mortgage")
    expected = next(r for r in everything["products"] if r["name"] == "Mortgage")
    assert mortgage["totals"]["complaints"] == expected["complaints"]
    assert mortgage["totals"]["late_pct"] == pytest.approx(expected["late_pct"])
    with pytest.raises(ToolError):
        services.overview("x' OR 1=1 --")


def test_analytics_api():
    client = TestClient(app)
    questions = client.get("/analytics/questions").json()
    assert questions == list(PREPARED_QUESTIONS)
    assert client.post("/analytics/query", json={"question": questions[0]}).json()["rows"]
    assert client.post("/analytics/query", json={"question": "DROP TABLE x"}).status_code == 404
    assert client.get("/analytics/overview", params={"product": "Mortgage"}).status_code == 200
    assert client.get("/analytics/overview", params={"product": "Nope"}).status_code == 404


def test_analytics_api_without_database(monkeypatch, tmp_path):
    monkeypatch.setenv("CFPB_DB_PATH", str(tmp_path / "missing.duckdb"))
    response = TestClient(app).get("/analytics/overview")
    assert response.status_code == 503 and "missing.duckdb" not in response.text


def test_full_app_starts():
    at = AppTest.from_file(
        str(Path("app/streamlit_app.py").resolve()), default_timeout=TIMEOUT
    ).run()
    assert not at.exception and at.title[0].value == "Get every complaint to the right team"


def test_overview_filter():
    at = page("overview")
    at.selectbox[0].select("Mortgage").run()
    assert not at.exception
    expected = services.overview("Mortgage")["totals"]["complaints"]
    assert at.metric[0].value == f"{expected:,}"


def test_every_prepared_question_renders():
    at = page("explore")
    for question in PREPARED_QUESTIONS:
        at.selectbox[0].select(question).run()
        assert not at.exception and not at.error, question
        assert len(at.dataframe[0].value) >= 1


needs_model = pytest.mark.skipif(
    not Path("models/baseline_tfidf_logreg.joblib").exists(), reason="model not available"
)


def html(at: AppTest) -> str:
    return " ".join(str(block.proto) for block in at.get("html"))


@needs_model
def test_triage_page_routes_and_validates():
    at = page("classify")
    at.text_area[0].set_value("too short").run()
    at.button[0].click().run()
    assert "at least 5 words" in at.warning[0].value
    at.selectbox[0].select("Risky case: identity theft").run()
    at.button[0].click().run()
    assert not at.exception and "High-Risk Escalation" in html(at)
    assert any("mentions identity theft" in m.value for m in at.markdown)
    assert any("Goes to a person" in heading.value for heading in at.subheader)
    assert all("AI" not in e.label for e in at.expander)
    at.selectbox[0].select("Mortgage payment error").run()
    assert not at.metric  # a result is never shown beside text it does not belong to
    at.button[0].click().run()
    assert len(at.dataframe[-1].value) == 2  # both decisions are listed


@pytest.mark.parametrize(
    ("needs_review", "triggers", "expected"),
    [
        (False, [], ["auto"]),
        (True, [], ["review"]),
        (False, ["fraud"], ["risk"]),
        (True, ["fraud"], ["risk", "review"]),
    ],
)
def test_routing_badges(needs_review, triggers, expected):
    result = {"needs_review": needs_review, "regulatory_triggers": triggers}
    assert ui.decision(result) == expected


@needs_model
def test_start_page_shows_every_outcome_and_opens_an_example():
    results = [services.classify(SAMPLES[name]) for name in OUTCOMES]
    assert [ui.decision(result) for result in results] == [["auto"], ["review"], ["risk"]]
    script = str(Path("app/streamlit_app.py").resolve())
    at = AppTest.from_file(script, default_timeout=TIMEOUT).run()
    assert not at.exception and not at.error
    for label in ("Auto-Routed", "Human Review", "High-Risk Escalation"):
        assert label in html(at)
    at.button(key="open_risk").click().run()
    assert not at.exception and at.title[0].value == "Check a complaint"
    assert at.text_area[0].value == SAMPLES[OUTCOMES[2]]
    assert any("identity theft" in m.value for m in at.markdown)


def test_api_address_opens_the_dark_documentation():
    response = TestClient(app).get("/")
    assert response.url.path == "/docs" and response.status_code == 200
    assert "invert" in response.text and "/openapi.json" in response.text


def test_about_page_shows_measured_accuracy():
    at = page("about")
    metrics = json.loads(Path("reports/test_metrics.json").read_text(encoding="utf-8"))
    assert at.metric[0].value == f"{metrics['accuracy']:.0%}"
    assert at.metric[1].value == f"{metrics['app_auto_coverage']:.0%}"
    assert at.metric[2].value == f"{metrics['app_auto_accuracy']:.0%}"


def test_frontend_never_loads_models_or_the_database():
    code = (
        "import sys; from app import backend, charts, ui; "
        "from app.views import about, ask, classify, explore, home, overview; "
        "print(sorted({m.split('.')[0] for m in sys.modules} "
        "& {'duckdb', 'sklearn', 'joblib', 'agent', 'src', 'anthropic'}))"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.stdout.strip() == "[]", result.stderr


@pytest.mark.parametrize("name", ["home", "overview", "explore", "classify"])
def test_pages_explain_when_the_api_is_down(monkeypatch, name):
    def refuse(request):
        raise httpx.ConnectError("secret-host refused")

    client = httpx.Client(transport=httpx.MockTransport(refuse), base_url="http://x")
    monkeypatch.setattr(api_client, "_client", lambda: client)
    at = page(name)
    if name == "classify":
        at.text_area[0].set_value("my bank charged me a fee I never agreed to").run()
        at.button[0].click().run()
    assert not at.exception and "can't be reached" in at.error[0].value
    assert "secret" not in at.error[0].value
    assert at.button[-1].label == "Try again"


@needs_model
def test_backend_starts_even_when_another_program_has_the_port(monkeypatch):
    """The other program answers /health too, so it must not be mistaken for this backend."""

    class Other(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"status": "ok"}')

        def log_message(self, *args):
            pass

    other = ThreadingHTTPServer(("127.0.0.1", 0), Other)
    threading.Thread(target=other.serve_forever, daemon=True).start()
    monkeypatch.delenv("API_BASE_URL")
    monkeypatch.setattr(api_client, "_client", lambda: api_client._connect(api_client.base_url()))
    monkeypatch.setattr(api_client, "_local_url", None)
    monkeypatch.setattr(api_client, "DEFAULT_URL", f"http://127.0.0.1:{other.server_port}")
    monkeypatch.setattr(backend, "_process", None)
    monkeypatch.setattr(backend, "_found_running", False)
    try:
        backend.ensure_running()
        assert backend.is_ready() and api_client.health()["model_ready"]
        assert api_client.base_url() != api_client.DEFAULT_URL
    finally:
        other.shutdown()
        if backend._process:
            backend._process.kill()
            backend._process.wait()


class OneQuery(FakeClient):
    """Answers with one SQL query, or fails when told to."""

    failure: Exception | None = None

    def create(self, **kwargs):
        if self.failure:
            raise self.failure
        if len(kwargs["messages"]) % 2 and isinstance(kwargs["messages"][-1]["content"], str):
            sql = "SELECT count(*) AS complaints FROM complaints_raw"
            return reply(tool_use("t", "run_sql", query=sql), stop="tool_use")
        return reply(text("About 3.8 million complaints."))


@pytest.fixture()
def fake_ai(monkeypatch):
    from agent.claude_agent import reset_hourly_rate_limit

    client = OneQuery()
    reset_hourly_rate_limit()
    assistant._sessions.clear()
    monkeypatch.setenv("LLM_BACKEND", "claude")
    monkeypatch.setattr("agent.claude_agent._create_client", lambda: client)
    yield client
    assistant._sessions.clear()
    reset_hourly_rate_limit()


def test_ask_page_answers_then_reuses_the_saved_answer(fake_ai):
    at = page("ask")
    at.text_input[0].set_value("How many complaints?").run()
    at.button[0].click().run()
    assert not at.exception and not at.error
    assert any("3.8 million" in m.value for m in at.markdown)
    assert at.dataframe[0].value.iloc[0, 0] == 3_813_148
    at.button[0].click().run()
    captions = [c.value for c in at.caption]
    assert "Saved answer, no AI cost." in captions and "1 of 10 questions used." in captions


def test_ask_page_hides_api_details(fake_ai):
    import anthropic
    import httpx2

    response = httpx2.Response(400, request=httpx2.Request("POST", "https://api.example.com"))
    fake_ai.failure = anthropic.BadRequestError("org-secret", response=response, body=None)
    at = page("ask")
    at.text_input[0].set_value("How many complaints?").run()
    at.button[0].click().run()
    assert "not available" in at.error[0].value and "secret" not in at.error[0].value


def test_ask_api_when_switched_off_or_unused(fake_ai, monkeypatch):
    client = TestClient(app)
    assert client.post("/ask/explain", json={"session_id": "12345678"}).status_code == 404
    monkeypatch.setenv("LLM_BACKEND", "off")
    body = {"session_id": "12345678", "question": "How many complaints?"}
    assert client.post("/ask", json=body).status_code == 503
