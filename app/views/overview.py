"""Overview dashboard."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from agent.tools import ToolError

from app import charts, services

ALL = "All products"


@st.cache_data(ttl=3600, show_spinner="Loading figures...")
def _overview(product: str | None) -> dict:
    return services.overview(product)


@st.cache_data(ttl=3600, show_spinner=False)
def _products() -> list[str]:
    return services.list_products()


def _month(value: str) -> str:
    return pd.to_datetime(value).strftime("%b %Y")


def _ranked(title: str, rows: list[dict], what: str) -> None:
    with st.container(border=True):
        st.subheader(title)
        df = pd.DataFrame(rows)
        if df.empty:
            st.caption("No data for this selection.")
            return
        table = df.rename(columns={"name": what, "complaints": "Complaints"})
        chart = charts.ranked_bars(df, "name", "complaints", "Complaints")
        charts.show(chart, table, f"{title}: bar chart of complaints by {what.lower()}")


def _by_product(rows: list[dict], period: str) -> None:
    df = pd.DataFrame(rows)
    left, right = st.columns(2)
    with left, st.container(border=True):
        st.subheader("Complaints by product")
        hide_largest = st.toggle(
            "Hide credit reporting",
            value=True,
            help="It makes up most complaints, so the other products are hard to compare beside it.",
        )
        shown = df[~df["name"].str.startswith("Credit reporting")] if hide_largest else df
        table = shown[["name", "complaints"]].set_axis(["Product", "Complaints"], axis=1)
        chart = charts.ranked_bars(shown, "name", "complaints", "Complaints")
        charts.show(chart, table, "Bar chart of complaints by product")
    with right, st.container(border=True):
        st.subheader("Late responses by product")
        st.caption(f"Share of complaints the company did not answer on time, {period}")
        late = df.dropna(subset=["late_pct"]).sort_values("late_pct", ascending=False)
        table = late[["name", "late_pct"]].round(2).set_axis(["Product", "Late (%)"], axis=1)
        chart = charts.ranked_bars(late, "name", "late_pct", "Late", fmt=".2f", suffix="%")
        charts.show(chart, table, "Bar chart of late response percentage by product")


def render() -> None:
    """Render the dashboard."""
    st.title("Complaints overview")
    try:
        choice = st.selectbox("Product", [ALL, *_products()], width=420)
        data = _overview(None if choice == ALL else choice)
    except (FileNotFoundError, ToolError):
        st.error("The analytics data is not available right now.", icon=":material/error:")
        return

    totals, final = data["totals"], data["final_months"]
    start, end = pd.to_datetime([totals["first_date"], totals["last_date"]])
    st.caption(f"CFPB consumer complaints received {start:%d %b %Y} to {end:%d %b %Y}")
    period = f"{_month(final[0])} to {_month(final[-1])}" if final else "no final months yet"

    monthly = pd.DataFrame(data["monthly"])
    busiest = monthly.loc[monthly["complaints"].idxmax()]
    late = totals["late_pct"]
    cards = st.columns(4)
    cards[0].metric("Complaints", f"{totals['complaints']:,}", border=True)
    cards[1].metric("Companies named", f"{totals['companies']:,}", border=True)
    cards[2].metric("Busiest month", _month(busiest["name"]), border=True)
    cards[3].metric(
        "Late responses",
        "n/a" if late is None else f"{late:.2f}%",
        help=f"{period} only. Later months still have many complaints in progress.",
        border=True,
    )

    left, right = st.columns(2)
    with left, st.container(border=True):
        st.subheader("Complaints per month")
        table = monthly.set_axis(["Month", "Complaints"], axis=1)
        chart = charts.month_columns(monthly, "name", "complaints", "Complaints")
        charts.show(chart, table, "Column chart of complaints per month")
    with right:
        _ranked("Most common issues", data["issues"], "Issue")
    left, right = st.columns(2)
    with left:
        _ranked("Most named companies", data["companies"], "Company")
    with right:
        _ranked("States with most complaints", data["states"], "State")
    if choice == ALL:
        _by_product(data["products"], period)
    st.caption(
        "Counts are not adjusted for company size or state population, so a higher number does "
        "not by itself mean worse service."
    )
