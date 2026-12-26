"""Streamlit UI for CFPB complaint triage and the DuckDB + Bedrock analytics agent."""

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from botocore.exceptions import BotoCoreError, ClientError
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.bedrock_agent import CfpbAgent, get_llm_backend
from agent.tools import PREPARED_QUESTIONS, ToolError, check_regulatory_triggers, sanitize_text
from src.data import load_config
from src.predict import load_serving_bundle, predict

load_dotenv()

SAMPLES = {
    "Custom text": "",
    "Debt collection harassment": (
        "A debt collector called my phone repeatedly about a XXXX medical bill I already paid "
        "in XX/XX/2026 and refused to send written debt validation."
    ),
    "Credit card billing dispute": (
        "My credit card issuer charged {$350.00} in unauthorized annual fees and refused to open "
        "a billing dispute after I submitted my statement."
    ),
    "High-risk fraud / CFPB escalation": (
        "Someone opened an unauthorized credit account using identity theft and fraud. "
        "My attorney advised me to file with the CFPB after the bank ignored our dispute."
    ),
    "Mortgage escrow error": (
        "My mortgage servicer misapplied my monthly escrow payment and reported a late fee to "
        "the credit bureaus despite my on-time bank transfer."
    ),
}


@st.cache_resource
def get_cached_bundle() -> dict:
    """Load the serving model bundle once across Streamlit reruns."""
    return load_serving_bundle("configs/config.yaml")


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


def _render_escalation_panel(narrative: str, result: dict) -> None:
    """Render deterministic triage follow-up backed by DuckDB and optional Bedrock."""
    question = st.text_input(
        "Analytical / historical question (optional)",
        placeholder="e.g., What are top issues or historical volumes for this product?",
    )
    if st.button("Investigate with Bedrock + DuckDB Agent"):
        try:
            agent = _get_session_agent()
            if agent.client is None:
                sql, table_json = agent.run_prepared("Untimely response rate (%) by product")
                st.session_state["last_escalation"] = {
                    "answer": "Live LLM is disabled (LLM_BACKEND=off). Showing prepared product stats.",
                    "sql": [sql],
                    "table_json": table_json,
                }
            else:
                before = len(agent.sql_log)
                scrubbed = sanitize_text(narrative)[:400]
                prompt = (
                    f"Classifier predicted {result['predicted_product']} "
                    f"(confidence={result['confidence']:.4f}). "
                    f"Question: {question.strip() or 'Compare historical rates for this product.'}\n"
                    f"Masked narrative excerpt: {scrubbed}"
                )
                answer = agent.ask(prompt)
                st.session_state["last_escalation"] = {
                    "answer": answer,
                    "sql": agent.sql_log[before:],
                    "table_json": None,
                }
        except (
            BotoCoreError,
            ClientError,
            FileNotFoundError,
            RuntimeError,
            ToolError,
            ValueError,
        ) as exc:
            st.error(f"Investigation unavailable: {exc}")
            return

    saved = st.session_state.get("last_escalation")
    if not saved:
        return
    st.write(saved["answer"])
    for sql in saved["sql"]:
        st.code(sql, language="sql")
    if saved["table_json"]:
        df = _format_sql_table(saved["table_json"])
        if df is not None:
            st.dataframe(df, use_container_width=True, hide_index=True)


def _render_classify_tab(config: dict) -> None:
    """Render Tab 1: deterministic complaint classification and optional escalation."""
    try:
        bundle = get_cached_bundle()
    except FileNotFoundError as exc:
        st.error(f"Model artifacts missing. Run `python scripts/run_pipeline.py` first.\n\n{exc}")
        return

    choice = st.selectbox("Sample complaint (masked public-style text)", list(SAMPLES))
    narrative = st.text_area("Consumer complaint narrative", value=SAMPLES[choice], height=160)
    if st.button("Classify Complaint", type="primary"):
        if len(narrative.strip().split()) < 5:
            st.warning("Enter at least 5 words to classify.")
            return
        st.session_state["last_narrative"] = narrative
        st.session_state["last_result"] = predict(narrative, bundle=bundle)
        st.session_state.pop("last_escalation", None)

    result = st.session_state.get("last_result")
    if not result or st.session_state.get("last_narrative") != narrative:
        st.caption("Enter at least 5 words and click Classify Complaint.")
        return

    col1, col2, col3 = st.columns(3)
    col1.metric("Predicted Product", result["predicted_product"])
    col2.metric("Calibrated Confidence", f"{result['confidence']:.1%}")
    col3.metric("Review Threshold", f"{result['confidence_threshold']:.2f}")

    keywords = config.get("agent", {}).get("escalation_keywords", [])
    triggers = check_regulatory_triggers(narrative, keywords)
    eligible = bool(result["needs_review"] or triggers)
    if eligible:
        reason = ", ".join(triggers) if triggers else "low confidence"
        st.warning(f"Queue: **Human Review** ({reason}).")
    else:
        st.success("Queue: **Auto-Route** (high calibrated confidence, fast deterministic path).")

    st.subheader("Top 3 Class Probabilities")
    top_df = pd.DataFrame(result["top_predictions"])
    top_df["probability"] = top_df["probability"].map(lambda value: f"{value:.1%}")
    st.dataframe(top_df, use_container_width=True, hide_index=True)

    st.subheader("Top Contributing Terms")
    if result["top_words"]:
        st.dataframe(pd.DataFrame(result["top_words"]), use_container_width=True, hide_index=True)
    else:
        st.caption("No vocabulary terms matched with positive weight for the predicted class.")

    with st.expander("Bedrock + DuckDB Investigation", expanded=eligible):
        _render_escalation_panel(narrative, result)


def _render_ask_data_tab() -> None:
    """Render Tab 2: DuckDB analytics with prepared queries (off) or CfpbAgent (bedrock)."""
    try:
        backend = get_llm_backend()
        agent = _get_session_agent()
    except FileNotFoundError as exc:
        st.error(
            "Analytics database not found. Build it first with:\n\n"
            "`python scripts/build_db.py`\n\n"
            f"Details: {exc}"
        )
        return
    except (BotoCoreError, ClientError, RuntimeError, ValueError) as exc:
        st.error(
            "AWS Bedrock client initialization failed. Check `BEDROCK_MODEL_ID`, `AWS_REGION`, "
            f"and AWS credentials (or set `LLM_BACKEND=off`).\n\nDetails: {exc}"
        )
        return

    if backend == "off" or agent.client is None:
        st.info(
            "Live LLM is disabled (`LLM_BACKEND=off`) to save cost. "
            "Prepared questions execute guarded SQL directly through `DataTools.run_sql`."
        )
        selected = st.selectbox("Choose a prepared analytics question", list(PREPARED_QUESTIONS))
        if st.button("Run Prepared Query", type="primary"):
            try:
                sql, raw_json = agent.run_prepared(selected)
                st.subheader("Executed SQL")
                st.code(sql, language="sql")
                df = _format_sql_table(raw_json)
                if df is not None:
                    st.subheader("Result")
                    st.dataframe(df, use_container_width=True, hide_index=True)
                else:
                    st.info("Query returned 0 rows.")
            except ToolError as exc:
                st.error(f"Query failed: {exc}")
        return

    st.caption(
        f"Live Bedrock enabled (`{agent.session_questions}/{agent.max_session_questions}` "
        "session questions used; max 20/hour across sessions)."
    )
    question = st.text_input(
        "Ask a question about the CFPB dataset or classify text",
        placeholder="e.g., What are the top 5 companies in July 2026?",
    )
    if st.button("Ask Agent", type="primary"):
        if not question.strip():
            st.warning("Enter a question first.")
            return
        before = len(agent.sql_log)
        with st.spinner("Querying DuckDB via Bedrock..."):
            try:
                answer = agent.ask(question)
            except (BotoCoreError, ClientError, RuntimeError, ToolError, ValueError) as exc:
                st.error(f"Agent request failed (verify AWS credentials / limits): {exc}")
                return
        st.subheader("Answer")
        st.write(answer)
        if agent.sql_log[before:]:
            st.subheader("SQL Executed")
            for sql in agent.sql_log[before:]:
                st.code(sql, language="sql")


def main() -> None:
    """Render the two-tab CFPB triage and DuckDB analytics application."""
    st.set_page_config(page_title="CFPB Complaint Triage & Analytics", layout="centered")
    st.title("CFPB Consumer Complaint Triage")
    st.info(
        "Routing support and aggregate analytics only — not a legal or complaint validity decision."
    )
    config = load_config("configs/config.yaml")
    tab_classify, tab_ask = st.tabs(["Classify Complaint", "Ask the data"])
    with tab_classify:
        _render_classify_tab(config)
    with tab_ask:
        _render_ask_data_tab()


if __name__ == "__main__":
    main()
