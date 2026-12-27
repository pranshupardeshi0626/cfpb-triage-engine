"""Chart builders: one hue, thin bars, direct value labels, tooltips, and a table view."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

_BLUE = {"light": "#257de0", "dark": "#338ced"}
_INK = {"light": "#191919", "dark": "#efefef"}
_MUTED = {"light": "#666666", "dark": "#9c9c9c"}
_GRID = {"light": "#e7e7e7", "dark": "#303030"}
BAR_HEIGHT = 14
ROW_HEIGHT = 44


def _mode() -> str:
    return "dark" if st.context.theme.type == "dark" else "light"


def _finish(chart: alt.LayerChart, mode: str) -> alt.LayerChart:
    return chart.configure(
        background="transparent",
        view=alt.ViewConfig(stroke=None),
        axis=alt.AxisConfig(
            labelColor=_MUTED[mode], domainColor=_GRID[mode], labelFontSize=12, ticks=False
        ),
    )


def _with_label(chart: alt.Chart, value: str, fmt: str, suffix: str) -> alt.Chart:
    return chart.transform_calculate(_label=f"format(datum['{value}'], '{fmt}') + '{suffix}'")


def ranked_bars(
    df: pd.DataFrame, label: str, value: str, value_title: str, fmt: str = ",", suffix: str = ""
) -> alt.LayerChart:
    """Horizontal bars in the given order: name above each bar, value at its end.

    Names sit above the bars so long ones stay readable on phones.
    """
    mode = _mode()
    base = _with_label(alt.Chart(df), value, fmt, suffix).encode(
        y=alt.Y(label, sort=None, title=None, axis=None),
        tooltip=[alt.Tooltip(label, title="Name"), alt.Tooltip("_label:N", title=value_title)],
    )
    length = alt.X(value, axis=None, scale=alt.Scale(domain=[0, float(df[value].max() or 1)]))
    bars = base.mark_bar(color=_BLUE[mode], size=BAR_HEIGHT, cornerRadiusEnd=4, yOffset=9).encode(
        x=length
    )
    values = base.mark_text(
        color=_INK[mode], fontSize=12, align="left", dx=6, dy=9, clip=False
    ).encode(x=length, text="_label:N")
    names = base.mark_text(color=_MUTED[mode], fontSize=12, align="left", dy=-8, clip=False).encode(
        x=alt.value(0), text=alt.Text(label)
    )
    chart = (bars + names + values).properties(
        height=ROW_HEIGHT * len(df), padding={"left": 0, "right": 70, "top": 4, "bottom": 4}
    )
    return _finish(chart, mode)


def month_columns(df: pd.DataFrame, month: str, value: str, value_title: str) -> alt.LayerChart:
    """Columns for monthly totals, labeled on the cap."""
    mode = _mode()
    data = df.assign(_month=pd.to_datetime(df[month]).dt.strftime("%b %Y"))
    base = _with_label(alt.Chart(data), value, ",", "").encode(
        x=alt.X("_month", sort=None, title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y(value, title=None, axis=None),
        tooltip=[alt.Tooltip("_month", title="Month"), alt.Tooltip("_label:N", title=value_title)],
    )
    bars = base.mark_bar(color=_BLUE[mode], size=24, cornerRadiusEnd=4)
    labels = base.mark_text(color=_INK[mode], fontSize=12, dy=-8).encode(text="_label:N")
    chart = (bars + labels).properties(
        height=8 * ROW_HEIGHT - 30, padding={"left": 0, "right": 0, "top": 18, "bottom": 4}
    )
    return _finish(chart, mode)


def show(chart: alt.LayerChart, table: pd.DataFrame, description: str) -> None:
    """Render a chart with alt text and an equivalent table."""
    st.altair_chart(chart, width="stretch", theme=None, alt=description)
    with st.expander("View as table"):
        st.dataframe(table, width="stretch", hide_index=True)
