"""Prepared analytics questions."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from agent.tools import ToolError

from app import charts, services

COLUMN_NAMES = {
    "company": "Company",
    "product": "Product",
    "state": "State",
    "issue": "Issue",
    "split": "Dataset split",
    "submitted_via": "Channel",
    "year_month": "Month",
    "complaints": "Complaints",
    "total_complaints": "Complaints",
    "raw_count": "All complaints",
    "clean_narrative_count": "Usable narratives",
    "narrative_count": "Narratives",
    "avg_words": "Average words",
    "untimely_pct": "Late (%)",
    "narrative_pct": "With narrative (%)",
    "share_pct": "Share (%)",
}


@st.cache_data(ttl=3600, show_spinner="Loading figures...")
def _run(question: str) -> dict:
    return services.run_question(question)


def _value_column(columns: list[str]) -> str:
    """Chart a requested rate; otherwise chart the first count."""
    rates = [c for c in columns if c in {"untimely_pct", "narrative_pct"}]
    return rates[0] if rates else columns[1]


def render() -> None:
    """Render the prepared-question page."""
    st.title("Explore the data")
    st.caption("Pick a question to see the answer as a chart and a table.")
    question = st.selectbox("Question", services.list_questions(), width=560)
    try:
        result = _run(question)
    except (FileNotFoundError, ToolError):
        st.error("The analytics data is not available right now.", icon=":material/error:")
        return
    df = pd.DataFrame(result["rows"], columns=result["columns"])
    if df.empty:
        st.info("No data for this question.")
        return

    label, value = df.columns[0], _value_column(list(df.columns))
    table = df.rename(columns=COLUMN_NAMES)
    with st.container(border=True):
        st.subheader(question)
        value_name = COLUMN_NAMES.get(value, value)
        st.caption(f"Bars show: {value_name}")
        if label == "year_month":
            chart = charts.month_columns(df, label, value, value_name)
        else:
            fmt, suffix = (".2f", "%") if value.endswith("_pct") else (",", "")
            chart = charts.ranked_bars(df, label, value, value_name, fmt, suffix)
        charts.show(chart, table, f"Bar chart answering: {question}")
    st.download_button(
        "Download CSV",
        table.to_csv(index=False).encode("utf-8"),
        file_name="cfpb_result.csv",
        mime="text/csv",
        icon=":material/download:",
    )
    with st.expander("How this was calculated (SQL)"):
        st.code(result["sql"], language="sql")
