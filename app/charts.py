"""Plotly charts: one color, direct value labels, clean tooltips, and a table view."""

from __future__ import annotations

from html import escape

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.ui import BLUE, INK, LINE, MUTED, mode

ROW_HEIGHT = 46
MONTH_HEIGHT = 8 * ROW_HEIGHT


def _figure(bar: go.Bar, height: int, bottom: int = 0) -> go.Figure:
    m = mode()
    figure = go.Figure(bar)
    figure.update_traces(
        marker={"color": BLUE[m], "cornerradius": 4},
        textposition="outside",
        textfont={"color": INK[m], "size": 12},
        cliponaxis=False,
        constraintext="none",  # otherwise Plotly shrinks labels to fit thin bars
        hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]}<extra></extra>",
    )
    figure.update_layout(
        height=height,
        margin={"l": 0, "r": 0, "t": 8, "b": bottom},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter, system-ui, 'Segoe UI', sans-serif", "color": MUTED[m], "size": 12},
        hoverlabel={
            "bgcolor": "#0F172A",
            "bordercolor": "#0F172A",
            "font": {"color": "#F8FAFC", "size": 13},
            "align": "left",
        },
        showlegend=False,
        dragmode=False,
    )
    return figure


def _tooltips(names: pd.Series, title: str, labels: list[str]) -> list[list[str]]:
    return [
        [escape(str(name)), f"{title}: {label}"] for name, label in zip(names, labels, strict=True)
    ]


def ranked_bars(
    df: pd.DataFrame, label: str, value: str, value_title: str, fmt: str = ",", suffix: str = ""
) -> go.Figure:
    """Horizontal bars in the given order: name above each bar, value at its end.

    Names sit above the bars, so long ones never collide with the values or squeeze the plot.
    """
    labels = [f"{number:{fmt}}{suffix}" for number in df[value]]
    rows = list(range(len(df)))
    figure = _figure(
        go.Bar(
            x=df[value],
            y=rows,
            orientation="h",
            width=0.3,
            text=labels,
            customdata=_tooltips(df[label], value_title, labels),
        ),
        ROW_HEIGHT * len(df) + 12,
    )
    for row, name in zip(rows, df[label], strict=True):
        figure.add_annotation(
            x=0,
            y=row,
            text=escape(str(name)),
            showarrow=False,
            xanchor="left",
            yshift=17,
            xshift=-2,
            font={"color": MUTED[mode()], "size": 12},
        )
    largest = float(df[value].max() or 1)
    figure.update_xaxes(visible=False, range=[0, largest * 1.2], fixedrange=True)
    figure.update_yaxes(visible=False, range=[len(df) - 0.6, -0.75], fixedrange=True)
    return figure


def month_columns(df: pd.DataFrame, month: str, value: str, value_title: str) -> go.Figure:
    """Columns for monthly totals, with short labels on top and exact figures in the tooltip."""
    months = pd.to_datetime(df[month]).dt.strftime("%b %Y")
    short = [f"{n / 1000:,.0f}K" if n >= 10_000 else f"{n:,.0f}" for n in df[value]]
    exact = [f"{number:,}" for number in df[value]]
    figure = _figure(
        go.Bar(
            x=months,
            y=df[value],
            width=0.45,
            text=short,
            customdata=_tooltips(months, value_title, exact),
        ),
        MONTH_HEIGHT,
        bottom=28,
    )
    figure.update_xaxes(type="category", showgrid=False, linecolor=LINE[mode()], fixedrange=True)
    figure.update_yaxes(
        visible=False, range=[0, float(df[value].max() or 1) * 1.12], fixedrange=True
    )
    return figure


def show(figure: go.Figure, table: pd.DataFrame, key: str) -> None:
    """Render a chart and an equivalent table."""
    st.plotly_chart(figure, width="stretch", theme=None, key=key, config={"displayModeBar": False})
    with st.expander("View as table"):
        st.dataframe(table, width="stretch", hide_index=True)
