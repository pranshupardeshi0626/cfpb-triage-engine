"""About page: method, measured quality, and limits."""

from __future__ import annotations

import streamlit as st

from app import api_client


@st.cache_data(ttl=3600, show_spinner=False)
def _metrics() -> dict:
    return api_client.model_metrics()


def render() -> None:
    """Render the about page."""
    st.title("About this project")
    st.markdown(
        "This app helps route consumer complaints to the right team and shows patterns in "
        "public data from the U.S. Consumer Financial Protection Bureau (CFPB). It is an "
        "independent project and is not affiliated with the CFPB."
    )
    try:
        _render_quality(_metrics())
    except api_client.ApiError as exc:
        st.caption(f"Measured accuracy can't be shown: {exc}")
    st.subheader("How it works")
    st.markdown(
        "- **Classifier:** a TF-IDF and logistic regression model trained on March to May 2026 "
        "complaints, tuned on June and tested on July.\n"
        "- **Routing:** complaints below 70% confidence, or mentioning terms such as fraud or an "
        "attorney, go to a person.\n"
        "- **Dashboard:** DuckDB calculates every figure from 3.8 million complaint records.\n"
        "- **Design:** this app only displays results. A FastAPI service does all the work."
    )
    st.subheader("Limits")
    st.markdown(
        "- Only about 2% of complaints include a written description, so the classifier learned "
        "from a small, self-selected group.\n"
        "- It is weaker on rare products such as prepaid cards and debt management.\n"
        "- July and August 2026 responses are incomplete because many cases are still open.\n"
        "- Results support routing only. They do not judge whether a complaint is valid."
    )


def _render_quality(metrics: dict) -> None:
    st.subheader("Measured on unseen July 2026 complaints")
    cards = st.columns(3)
    cards[0].metric("Correct overall", f"{metrics['accuracy']:.0%}", border=True)
    cards[1].metric("Routed automatically", f"{metrics['app_auto_coverage']:.0%}", border=True)
    cards[2].metric("Correct when automatic", f"{metrics['app_auto_accuracy']:.0%}", border=True)
    st.caption(
        f"The model is confident enough on {metrics['auto_coverage']:.0%} of complaints. Those "
        "that mention a risk term still go to a person, so fewer are fully automatic."
    )
