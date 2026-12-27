"""Complaint classification page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app import charts, services
from app.views.ask import ai_enabled, render_investigation

MIN_WORDS = 5
MAX_CHARS = 20_000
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
        st.caption("Suggested product")
        st.subheader(result["predicted_product"])
        left, right = st.columns(2)
        left.metric("Confidence", f"{result['confidence']:.0%}")
        right.metric("Needed to route automatically", f"{result['confidence_threshold']:.0%}")
        if result["escalation_eligible"]:
            reasons = []
            if result["needs_review"]:
                reasons.append("the model is not confident enough")
            if triggers:
                reasons.append(f"the text mentions {', '.join(triggers)}")
            st.warning(
                f"**Send to human review** because {' and '.join(reasons)}.",
                icon=":material/person_search:",
            )
        else:
            st.success("**Route automatically.**", icon=":material/check_circle:")

    left, right = st.columns(2)
    with left, st.container(border=True):
        st.subheader("Closest matches")
        df = pd.DataFrame(result["top_predictions"])
        table = df.assign(probability=(df["probability"] * 100).round(1))
        table = table.set_axis(["Product", "Probability (%)"], axis=1)
        chart = charts.ranked_bars(df, "product", "probability", "Probability", fmt=".0%")
        charts.show(chart, table, "Bar chart of the three most likely products")
    with right, st.container(border=True):
        st.subheader("Words that led to this")
        if result["top_words"]:
            df = pd.DataFrame(result["top_words"])
            table = df.set_axis(["Word or phrase", "Weight"], axis=1)
            chart = charts.ranked_bars(df, "term", "contribution", "Weight", fmt=".2f")
            charts.show(chart, table, "Bar chart of the words that influenced the result most")
        else:
            st.caption("No known words pointed to this product.")


def render() -> None:
    """Render the classification page."""
    st.title("Classify a complaint")
    st.caption("Paste a complaint to see which product team should handle it.")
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
        height=180,
        max_chars=MAX_CHARS,
        placeholder="Describe what happened...",
        help="Leave out names, account numbers and contact details. This app does not save the text.",
    )
    if st.button("Classify", type="primary"):
        st.session_state.pop("classified", None)
        st.session_state.pop("last_escalation", None)
        if len(narrative.split()) < MIN_WORDS:
            st.warning(f"Enter at least {MIN_WORDS} words.", icon=":material/edit:")
            return
        try:
            with st.spinner("Classifying..."):
                st.session_state["classified"] = (narrative, services.classify(narrative))
        except FileNotFoundError:
            st.error("The classifier is not available right now.", icon=":material/error:")
            return

    classified = st.session_state.get("classified")
    if not classified or classified[0] != narrative:
        return
    _render_result(classified[1])
    if ai_enabled():
        with st.expander("Investigate with AI"):
            render_investigation(narrative, classified[1])
