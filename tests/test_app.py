"""Tests for the shared services, analytics API, and Streamlit pages on the demo database."""

import json
from pathlib import Path

import pytest
from agent.context import build_context
from agent.tools import DEMO_DB, PREPARED_QUESTIONS, DataTools, ToolError, resolve_db_path
from app import services
from app.api import app
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

pytestmark = pytest.mark.skipif(not Path(DEMO_DB).exists(), reason="demo database not built")
TIMEOUT = 60


@pytest.fixture(autouse=True)
def _hosted_settings(monkeypatch, tmp_path):
    monkeypatch.setenv("CFPB_DB_PATH", DEMO_DB)
    monkeypatch.setenv("LLM_BACKEND", "off")
    monkeypatch.setenv("ANSWER_CACHE_PATH", str(tmp_path / "cache.sqlite"))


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
    assert not at.exception and at.title[0].value == "Complaints overview"
    assert at.metric[0].value == f"{services.overview()['totals']['complaints']:,}"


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


@pytest.mark.skipif(
    not Path("models/baseline_tfidf_logreg.joblib").exists(), reason="model not available"
)
def test_classify_page_routes_and_validates():
    at = page("classify")
    at.text_area[0].set_value("too short").run()
    at.button[0].click().run()
    assert "at least 5 words" in at.warning[0].value
    at.selectbox[0].select("High-risk fraud / CFPB escalation").run()
    at.button[0].click().run()
    assert not at.exception
    assert "human review" in at.warning[0].value and "fraud" in at.warning[0].value
    assert not at.expander or all("AI" not in e.label for e in at.expander)
    at.text_area[0].set_value("a different complaint text entirely here").run()
    assert not at.metric  # a result is never shown beside text it does not belong to


def test_about_page_shows_measured_accuracy():
    at = page("about")
    metrics = json.loads(Path("reports/test_metrics.json").read_text(encoding="utf-8"))
    assert at.metric[0].value == f"{metrics['accuracy']:.0%}"


def test_ask_page_hides_api_details(monkeypatch):
    import anthropic
    import httpx2

    def fail(*args, **kwargs):
        request = httpx2.Request("POST", "https://api.example.com")
        response = httpx2.Response(400, request=request)
        raise anthropic.BadRequestError("org-secret detail", response=response, body=None)

    monkeypatch.setenv("LLM_BACKEND", "claude")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake")
    monkeypatch.setattr("anthropic.resources.messages.Messages.create", fail)
    at = page("ask")
    at.text_input[0].set_value("How many complaints?").run()
    at.button[0].click().run()
    assert "not available" in at.error[0].value and "secret" not in at.error[0].value
