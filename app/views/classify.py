"""Complaint triage page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app import api_client, charts, ui
from app.views.ask import render_investigation

MIN_WORDS = 5
MAX_CHARS = 20_000
HISTORY_ROWS = 10
SAMPLES = {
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


def _use_sample() -> None:
    choice = st.session_state["sample_choice"]
    if choice:
        st.session_state["narrative"] = SAMPLES[choice]


def _render_result(result: dict) -> None:
    triggers = result["regulatory_triggers"]
    with st.container(border=True):
        st.html("".join(ui.badge(kind) for kind in ui.decision(result)))
        left, right = st.columns(2, gap="large")
        with left:
            st.caption("Suggested product")
            st.subheader(result["predicted_product"])
            reasons = []
            if result["needs_review"]:
                reasons.append("the model is not confident enough")
            if triggers:
                reasons.append(f"the text mentions {', '.join(triggers)}")
            if reasons:
                st.markdown(f"**Send to a person** because {' and '.join(reasons)}.")
            else:
                st.markdown("**Route automatically.** Confidence is high and no risk terms appear.")
        with right:
            st.metric("Confidence", f"{result['confidence']:.0%}")
            st.html(ui.confidence_meter(result["confidence"], result["confidence_threshold"]))

    left, right = st.columns(2)
    with left, st.container(border=True, height="stretch"):
        st.subheader("Closest matches")
        df = pd.DataFrame(result["top_predictions"])
        table = df.assign(probability=(df["probability"] * 100).round(1))
        table = table.set_axis(["Product", "Probability (%)"], axis=1)
        chart = charts.ranked_bars(df, "product", "probability", "Probability", fmt=".1%")
        charts.show(chart, table, key="chart_matches")
    with right, st.container(border=True, height="stretch"):
        st.subheader("Words that led to this")
        if result["top_words"]:
            df = pd.DataFrame(result["top_words"])
            table = df.set_axis(["Word or phrase", "Weight"], axis=1)
            chart = charts.ranked_bars(df, "term", "contribution", "Weight", fmt=".2f")
            charts.show(chart, table, key="chart_words")
        else:
            st.caption("No known words pointed to this product.")


def _remember(narrative: str, result: dict) -> None:
    """Keep this visit's latest decisions; they are never written to disk."""
    row = {
        "Complaint": narrative[:90] + ("..." if len(narrative) > 90 else ""),
        "Product": result["predicted_product"],
        "Confidence": result["confidence"],
        "Decision": ui.decision_name(result),
    }
    history = st.session_state.setdefault("history", [])
    st.session_state["history"] = [row, *history][:HISTORY_ROWS]


def _render_history() -> None:
    history = st.session_state.get("history", [])
    if len(history) < 2:
        return
    st.subheader("Recent decisions")
    st.caption("Only for this visit. Nothing is saved.")
    st.dataframe(
        pd.DataFrame(history),
        width="stretch",
        hide_index=True,
        column_config={
            "Complaint": st.column_config.TextColumn(width="large"),
            "Confidence": st.column_config.ProgressColumn(
                format="percent", min_value=0.0, max_value=1.0
            ),
        },
    )


def render() -> None:
    """Render the triage page."""
    st.title("Triage a complaint")
    st.caption("Paste a complaint to see which product team should handle it.")
    with st.container(border=True):
        st.selectbox(
            "Try an example",
            list(SAMPLES),
            index=None,
            placeholder="Choose an example",
            key="sample_choice",
            on_change=_use_sample,
            width=420,
        )
        narrative = st.text_area(
            "Complaint text",
            key="narrative",
            height=150,
            max_chars=MAX_CHARS,
            placeholder="Describe what happened...",
            help="Leave out names, account numbers and contact details. This app does not save "
            "the text.",
        )
        clicked = st.button("Classify", type="primary", icon=":material/bolt:")
    if clicked:
        st.session_state.pop("classified", None)
        st.session_state.pop("last_escalation", None)
        if len(narrative.split()) < MIN_WORDS:
            st.warning(f"Enter at least {MIN_WORDS} words.", icon=":material/edit:")
            return
        try:
            with st.spinner("Classifying..."):
                result = api_client.predict(narrative)
        except api_client.ApiError as exc:
            ui.failure(exc)
            return
        st.session_state["classified"] = (narrative, result)
        _remember(narrative, result)

    classified = st.session_state.get("classified")
    if classified and classified[0] == narrative:
        _render_result(classified[1])
        if st.session_state.get("ai_enabled"):
            with st.expander("Investigate with AI"):
                render_investigation(narrative, classified[1])
    _render_history()
