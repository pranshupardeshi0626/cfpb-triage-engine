"""AI question page, shown only when the Claude backend is enabled."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st
from agent.claude_agent import AgentAnswer, CfpbAgent, LLMUnavailable, get_llm_backend
from agent.tools import ToolError, sanitize_text


def ai_enabled() -> bool:
    """Return whether live AI questions are switched on."""
    return get_llm_backend() == "claude"


def _show_failure(exc: Exception) -> None:
    """Show a failure in plain words; API details are only in the server log."""
    if isinstance(exc, LLMUnavailable):
        st.error(f"{exc} The other pages still work.", icon=":material/cloud_off:")
    else:
        st.error(str(exc), icon=":material/error:")


def _get_session_agent() -> CfpbAgent:
    """Return a per-session CfpbAgent instance so rate limits and SQL logs persist."""
    if "cfpb_agent" not in st.session_state:
        st.session_state["cfpb_agent"] = CfpbAgent()
    return st.session_state["cfpb_agent"]


def _format_sql_table(json_payload: str) -> pd.DataFrame | None:
    """Parse DataTools.run_sql JSON into a DataFrame for display."""
    parsed = json.loads(json_payload)
    rows = parsed.get("rows", [])
    columns = parsed.get("columns", [])
    return pd.DataFrame(rows, columns=columns) if rows else None


def render_investigation(narrative: str, result: dict) -> None:
    """Ask the AI for historical context on a classified complaint."""
    st.caption("A masked, shortened excerpt of the complaint is sent to the Claude API.")
    question = st.text_input(
        "Analytical / historical question (optional)",
        placeholder="e.g., What are top issues or historical volumes for this product?",
    )
    if st.button("Investigate"):
        try:
            agent = _get_session_agent()
            before = len(agent.sql_log)
            scrubbed = sanitize_text(narrative)[:400]
            prompt = (
                f"Classifier predicted {result['predicted_product']} "
                f"(confidence={result['confidence']:.4f}). "
                f"Question: {question.strip() or 'Compare historical rates for this product.'}\n"
                f"Masked narrative excerpt: {scrubbed}"
            )
            answer = agent.ask(prompt, use_cache=False)  # holds complaint text
            st.session_state["last_escalation"] = {
                "answer": answer,
                "sql": agent.sql_log[before:],
            }
        except (FileNotFoundError, RuntimeError, ToolError, ValueError) as exc:
            _show_failure(exc)
            return

    saved = st.session_state.get("last_escalation")
    if not saved:
        return
    st.markdown(saved["answer"].replace("$", "\\$"))
    for sql in saved["sql"]:
        st.code(sql, language="sql")


def _ask_and_store(agent: CfpbAgent, question: str, **options: bool) -> None:
    """Answer a question and keep the result across Streamlit reruns."""
    st.session_state.pop("ask_suggestions", None)
    st.session_state.pop("ask_result", None)
    with st.spinner("Looking through the data..."):
        try:
            result = agent.answer(question, **options)
        except (RuntimeError, ToolError, ValueError) as exc:
            _show_failure(exc)
            return
    follow_up = options.get("follow_up", False)
    st.session_state["ask_result"] = (question, result, follow_up)


def _render_suggestions(agent: CfpbAgent) -> None:
    """Offer similar saved questions, which are free, before spending tokens."""
    pending = st.session_state.get("ask_suggestions")
    if not pending:
        return
    question, options = pending
    st.write("**Did you mean one of these?** They have been answered before, so they are free.")
    for idx, option in enumerate(options):
        if st.button(option, key=f"suggestion_{idx}"):
            _ask_and_store(agent, option)
            st.rerun()
    if st.button("No, ask my question", key="suggestion_none"):
        _ask_and_store(agent, question)
        st.rerun()


def _render_answer(agent: CfpbAgent) -> None:
    """Show the stored answer, its table, and the SQL behind a details section."""
    stored = st.session_state.get("ask_result")
    if not stored:
        return
    question, result, follow_up = stored
    st.subheader("Answer")
    st.caption(question)
    st.markdown(result.answer.replace("$", "\\$"))  # "$" would start a LaTeX formula
    _render_tables(result)
    if result.source == "saved":
        st.caption("Saved answer, no AI cost.")
    elif result.source == "refreshed":
        st.caption("Recalculated from the newest data, no AI cost.")
        if st.button("Explain this (uses AI)"):
            try:
                explained = agent.explain(question, result.sqls)
            except (RuntimeError, ToolError) as exc:
                _show_failure(exc)
            else:
                st.session_state["ask_result"] = (question, explained, follow_up)
                st.rerun()
    if result.source in {"saved", "refreshed"} and st.button("Get a fresh answer (uses AI)"):
        _ask_and_store(agent, question, refresh=True)
        st.rerun()
    if result.sqls:
        with st.expander("Show details (SQL)"):
            for sql in result.sqls:
                st.code(sql, language="sql")


def _render_tables(result: AgentAnswer) -> None:
    """Show the final query's table; earlier queries are usually just lookups."""
    if result.tables:
        df = _format_sql_table(result.tables[-1])
        if df is not None:
            st.dataframe(df, width="stretch", hide_index=True)


def render() -> None:
    """Render the AI question page."""
    st.title("Ask a question")
    try:
        agent = _get_session_agent()
    except FileNotFoundError:
        st.error("The analytics data is not available right now.", icon=":material/error:")
        return
    except (RuntimeError, ValueError) as exc:
        _show_failure(exc)
        return
    st.caption(
        "Answers are written by AI from totals and averages in the data, and can be wrong. "
        f"{agent.session_questions} of {agent.max_session_questions} questions used."
    )
    question = st.text_input(
        "Your question", placeholder="e.g. Which 5 companies had the most complaints in July 2026?"
    )
    follow_up = st.checkbox(
        "This follows on from my last question",
        help="Sends the earlier conversation too, so it costs a little more.",
    )
    if st.button("Ask", type="primary"):
        if not question.strip():
            st.warning("Enter a question first.", icon=":material/edit:")
            return
        suggestions = [] if follow_up else agent.suggest(question)
        if suggestions:
            st.session_state.pop("ask_result", None)
            st.session_state["ask_suggestions"] = (question, suggestions)
        else:
            _ask_and_store(agent, question, follow_up=follow_up)
    _render_suggestions(agent)
    _render_answer(agent)
