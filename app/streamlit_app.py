"""Streamlit entry point: page setup, navigation, and backend status."""

import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import api_client, backend, ui
from app.views import about, ask, classify, explore, home, overview

REPOSITORY = "https://github.com/pranshupardeshi0626/cfpb-triage-engine"
load_dotenv()


@st.cache_data(ttl=30, show_spinner=False)
def _health() -> dict:
    return api_client.health()


def _connect() -> dict:
    """Return the backend's status, starting it first when it runs next to this app."""
    retry = st.session_state.pop("retry_backend", False)
    if retry:
        _health.clear()
    if retry or not backend.is_ready():
        with st.spinner("Starting the service. The first visit can take a minute..."):
            backend.ensure_running(retry)
    try:
        return _health()
    except api_client.ApiError:
        return {}


def _sidebar(health: dict) -> None:
    with st.sidebar:
        if not health:
            text = "Service offline"
        elif health["model_ready"] and health["duckdb_ready"]:
            text = "All systems operational"
        else:
            text = "Some features unavailable"
        st.html(ui.status(text, ok=text.startswith("All")))
        st.caption("Independent project using public CFPB data. Not affiliated with the CFPB.")
        st.link_button("View source", REPOSITORY, icon=":material/code:", width="stretch")


def main() -> None:
    """Configure the page and run the selected view."""
    st.set_page_config(
        page_title="Complaint Triage Engine", page_icon=":material/alt_route:", layout="wide"
    )
    ui.apply_styles()
    health = _connect()
    triage = st.Page(
        classify.render, title="Check a complaint", url_path="triage", icon=":material/alt_route:"
    )
    st.session_state["triage_page"] = triage
    pages = [
        st.Page(home.render, title="Start here", icon=":material/home:", default=True),
        triage,
        st.Page(
            overview.render, title="Dashboard", url_path="overview", icon=":material/monitoring:"
        ),
        st.Page(
            explore.render,
            title="Common questions",
            url_path="explore",
            icon=":material/query_stats:",
        ),
    ]
    st.session_state["ai_enabled"] = health.get("llm_backend") == "claude"
    if st.session_state["ai_enabled"]:
        pages.append(st.Page(ask.render, title="Ask AI", url_path="ask", icon=":material/forum:"))
    pages.append(st.Page(about.render, title="About", url_path="about", icon=":material/info:"))
    page = st.navigation({"Complaint Triage Engine": pages})
    _sidebar(health)
    page.run()


main()
