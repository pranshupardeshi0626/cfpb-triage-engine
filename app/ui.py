"""Shared look: colors, page styles, and status badges."""

from __future__ import annotations

from html import escape

import streamlit as st

BLUE = {"light": "#2563EB", "dark": "#3B82F6"}
INK = {"light": "#0F172A", "dark": "#E2E8F0"}
MUTED = {"light": "#64748B", "dark": "#94A3B8"}
LINE = {"light": "#E2E8F0", "dark": "#24304A"}

# Badge text is darker (or lighter, in dark mode) than the brand color so it stays readable.
_BADGES = {
    "auto": ("Auto-Routed", "16,185,129", {"light": "#047857", "dark": "#6EE7B7"}),
    "review": ("Human Review", "245,158,11", {"light": "#B45309", "dark": "#FCD34D"}),
    "risk": ("High-Risk Escalation", "239,68,68", {"light": "#B91C1C", "dark": "#FCA5A5"}),
}


def mode() -> str:
    """Return the visitor's active theme."""
    return "dark" if st.context.theme.type == "dark" else "light"


def apply_styles() -> None:
    """Add the small amount of CSS that Streamlit's theme settings can't express."""
    m = mode()
    st.html(
        f"""<style>
        .block-container {{ max-width: 1280px; padding-top: 3rem; padding-bottom: 3rem; }}
        h1 {{ letter-spacing: -0.02em; font-weight: 650; }}
        [data-testid="stMetricValue"] {{
            font-size: 1.75rem; font-weight: 650; letter-spacing: -0.02em;
            font-variant-numeric: tabular-nums; }}
        [data-testid="stMetricLabel"] {{ color: {MUTED[m]}; }}
        .badge {{ display: inline-flex; align-items: center; gap: .4rem; padding: .2rem .7rem;
            border-radius: 999px; font-size: .8rem; font-weight: 600; margin-right: .4rem;
            white-space: nowrap; }}
        .badge::before {{ content: ""; width: .45rem; height: .45rem; border-radius: 50%;
            background: currentColor; }}
        .meter {{ position: relative; height: 10px; border-radius: 999px; background: {LINE[m]};
            margin: .5rem 0 1.9rem; }}
        .meter > div {{ height: 100%; border-radius: 999px; background: {BLUE[m]}; }}
        .meter > span {{ position: absolute; top: -4px; width: 2px; height: 18px;
            background: {INK[m]}; }}
        .meter > small {{ position: absolute; top: 18px; transform: translateX(-50%);
            color: {MUTED[m]}; white-space: nowrap; }}
        .status {{ display: flex; align-items: center; gap: .5rem; font-size: .85rem; }}
        .status::before {{ content: ""; width: .55rem; height: .55rem; border-radius: 50%;
            background: var(--dot); }}
        </style>"""
    )


def badge(kind: str) -> str:
    """Return the HTML for one routing badge."""
    label, rgb, ink = _BADGES[kind]
    style = f"color:{ink[mode()]};background:rgba({rgb},.14)"
    return f'<span class="badge" style="{style}">{escape(label)}</span>'


def decision(result: dict) -> list[str]:
    """Return the badge kinds for a prediction, most serious first."""
    kinds = ["risk"] if result["regulatory_triggers"] else []
    if result["needs_review"]:
        kinds.append("review")
    return kinds or ["auto"]


def decision_name(result: dict) -> str:
    """Return the most serious routing decision as text."""
    return _BADGES[decision(result)[0]][0]


def confidence_meter(confidence: float, threshold: float) -> str:
    """Return a confidence bar with a marker at the automatic-routing threshold."""
    return (
        f'<div class="meter" role="img" aria-label="Confidence {confidence:.0%}, '
        f'automatic routing starts at {threshold:.0%}">'
        f'<div style="width:{confidence:.1%}"></div><span style="left:{threshold:.1%}"></span>'
        f'<small style="left:{threshold:.1%}">{threshold:.0%} needed</small></div>'
    )


def status(text: str, ok: bool) -> str:
    """Return a status line with a colored dot."""
    color = "#10B981" if ok else "#EF4444"
    return f'<div class="status" style="--dot:{color}">{escape(text)}</div>'


def _request_retry() -> None:
    st.session_state["retry_backend"] = True


def failure(exc: Exception) -> None:
    """Show a failed request with a way to try again."""
    st.error(str(exc), icon=":material/cloud_off:")
    st.button("Try again", icon=":material/refresh:", on_click=_request_retry)
