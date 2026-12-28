"""Start page: what the tool does, shown with live examples of every outcome."""

from __future__ import annotations

import streamlit as st

from app import api_client, ui
from app.samples import OUTCOMES, SAMPLES

STEPS = (
    ("Read", "A customer's complaint comes in as plain text."),
    ("Match", "The model picks one of 11 product teams and says how sure it is."),
    ("Route", "Clear cases go straight to that team. Unsure or risky ones go to a person."),
)


@st.cache_data(ttl=3600, show_spinner="Sorting the examples...")
def _predict(text: str) -> dict:
    return api_client.predict(text)


@st.cache_data(ttl=3600, show_spinner=False)
def _metrics() -> dict:
    return api_client.model_metrics()


def _open(text: str, result: dict) -> None:
    """Show this example, already classified, on the triage page."""
    st.session_state["narrative"] = text
    st.session_state["classified"] = (text, result)
    st.session_state.pop("last_escalation", None)
    st.switch_page(st.session_state["triage_page"])


def _example(name: str) -> None:
    text = SAMPLES[name]
    result = _predict(text)
    kind = ui.decision(result)[0]
    with st.container(border=True, height="stretch"):
        st.html(ui.quote(text))
        st.html(ui.badge(kind))
        st.markdown(f"**{ui.destination(result)}**")
        st.caption(ui.reason(result))
        if st.button("See why", key=f"open_{kind}", icon=":material/search:"):
            _open(text, result)


def _results(metrics: dict) -> None:
    st.subheader("What happens to 100 complaints")
    automatic, accuracy = metrics["app_auto_coverage"], metrics["app_auto_accuracy"]
    right = round(100 * automatic * accuracy)
    wrong = round(100 * automatic * (1 - accuracy))
    parts = [
        (right, "auto", "go to the right team"),
        (100 - right - wrong, "review", "go to a person"),
        (wrong, "risk", "go to the wrong team"),
    ]
    st.html(ui.share_bar(parts))
    st.caption(f"Measured on {metrics['rows']:,} complaints the model had never seen.")


def render() -> None:
    """Render the start page."""
    st.title("Get every complaint to the right team")
    st.markdown(
        "Banks and lenders receive complaints about many different products. This tool reads each "
        "one, picks the team that should handle it, and asks a person when it isn't sure."
    )
    st.html(ui.steps(STEPS))
    st.subheader("See it work on three complaints")
    try:
        for column, name in zip(st.columns(3), OUTCOMES, strict=True):
            with column:
                _example(name)
        if st.button("Try your own complaint", type="primary", icon=":material/edit:"):
            st.switch_page(st.session_state["triage_page"])
        _results(_metrics())
    except api_client.ApiError as exc:
        ui.failure(exc)
