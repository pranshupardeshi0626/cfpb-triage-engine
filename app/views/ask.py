"""AI question page, shown only when the backend has the AI switched on."""

from __future__ import annotations

import uuid

import pandas as pd
import streamlit as st

from app import api_client


def _text(value: str) -> None:
    st.markdown(value.replace("$", "\\$"))  # "$" would start a LaTeX formula


def _session_id() -> str:
    return st.session_state.setdefault("ai_session", uuid.uuid4().hex)


def render_investigation(narrative: str, result: dict) -> None:
    """Ask the AI for historical context on a classified complaint."""
    st.caption("A masked, shortened excerpt of the complaint is sent to the Claude API.")
    question = st.text_input(
        "Question (optional)",
        placeholder="e.g. What are the most common issues for this product?",
    )
    if st.button("Investigate"):
        st.session_state.pop("last_escalation", None)
        try:
            with st.spinner("Looking through the data..."):
                st.session_state["last_escalation"] = api_client.escalate(
                    narrative, result["predicted_product"], result["confidence"], question.strip()
                )
        except api_client.ApiError as exc:
            st.error(str(exc), icon=":material/cloud_off:")
            return
    saved = st.session_state.get("last_escalation")
    if saved:
        _text(saved["answer"])
        for sql in saved["sql_executed"]:
            st.code(sql, language="sql")


def _ask(question: str, **options: bool) -> None:
    """Send a question and keep the reply across Streamlit reruns."""
    st.session_state.pop("ai_reply", None)
    st.session_state.pop("ai_error", None)
    try:
        with st.spinner("Looking through the data..."):
            reply = api_client.ask(_session_id(), question, **options)
    except api_client.ApiError as exc:
        st.session_state["ai_error"] = str(exc)
        return
    st.session_state["ai_reply"] = (question, reply)


def _render_suggestions(question: str, options: list[str]) -> None:
    """Offer similar saved questions, which are free, before spending tokens."""
    st.write("**Did you mean one of these?** They have been answered before, so they are free.")
    for idx, option in enumerate(options):
        if st.button(option, key=f"suggestion_{idx}"):
            _ask(option)
            st.rerun()
    if st.button("No, ask my question", key="suggestion_none"):
        _ask(question)
        st.rerun()


def _explain() -> None:
    try:
        with st.spinner("Writing an explanation..."):
            reply = api_client.explain(_session_id())
    except api_client.ApiError as exc:
        st.session_state["ai_error"] = str(exc)
    else:
        st.session_state["ai_reply"] = (reply["result"]["question"], reply)
    st.rerun()


def _render_answer(result: dict) -> None:
    """Show the answer, its table, and the SQL behind a details section."""
    with st.container(border=True):
        st.caption(result["question"])
        _text(result["answer"])
        table = result["table"]
        if table and table["rows"]:
            df = pd.DataFrame(table["rows"], columns=table["columns"])
            st.dataframe(df, width="stretch", hide_index=True)
        if result["source"] == "saved":
            st.caption("Saved answer, no AI cost.")
        elif result["source"] == "refreshed":
            st.caption("Recalculated from the newest data, no AI cost.")
            if st.button("Explain this (uses AI)"):
                _explain()
        if result["source"] in {"saved", "refreshed"} and st.button("Get a fresh answer (uses AI)"):
            _ask(result["question"], refresh=True)
            st.rerun()
        if result["sql"]:
            with st.expander("Show details (SQL)"):
                for sql in result["sql"]:
                    st.code(sql, language="sql")


def render() -> None:
    """Render the AI question page."""
    st.title("Ask a question")
    st.caption("Answers are written by AI from totals and averages in the data, and can be wrong.")
    with st.container(border=True):
        question = st.text_input(
            "Your question",
            placeholder="e.g. Which 5 companies had the most complaints in July 2026?",
            max_chars=2000,
        )
        follow_up = st.checkbox(
            "This follows on from my last question",
            help="Sends the earlier conversation too, so it costs a little more.",
        )
        clicked = st.button("Ask", type="primary", icon=":material/send:")
    if clicked:
        if question.strip():
            _ask(question.strip(), follow_up=follow_up, suggest=True)
        else:
            st.warning("Enter a question first.", icon=":material/edit:")
    if error := st.session_state.get("ai_error"):
        st.error(f"{error} The other pages still work.", icon=":material/cloud_off:")
    if stored := st.session_state.get("ai_reply"):
        asked, reply = stored
        if reply["suggestions"]:
            _render_suggestions(asked, reply["suggestions"])
        elif reply["result"]:
            _render_answer(reply["result"])
        st.caption(f"{reply['questions_used']} of {reply['questions_limit']} questions used.")
