"""Shared look: colors, page styles, and status badges."""

from __future__ import annotations

from html import escape

import streamlit as st

# The dark palette, matching .streamlit/config.toml.
BLUE = "#3B82F6"
INK = "#E2E8F0"
MUTED = "#94A3B8"
LINE = "#24304A"
SURFACE = "#131C31"

# Badge label, brand color, and a lighter text color that stays readable on dark.
_BADGES = {
    "auto": ("Auto-Routed", "#10B981", "#6EE7B7"),
    "review": ("Human Review", "#F59E0B", "#FCD34D"),
    "risk": ("High-Risk Escalation", "#EF4444", "#FCA5A5"),
}


def apply_styles() -> None:
    """Add the small amount of CSS that Streamlit's theme settings can't express."""
    st.html(
        f"""<style>
        .block-container {{ max-width: 1280px; padding-top: 3rem; padding-bottom: 3rem; }}
        h1 {{ letter-spacing: -0.02em; font-weight: 650; }}
        [data-testid="stMetricValue"] {{
            font-size: 1.75rem; font-weight: 650; letter-spacing: -0.02em;
            font-variant-numeric: tabular-nums; }}
        [data-testid="stMetricLabel"] {{ color: {MUTED}; }}
        .badge {{ display: inline-flex; align-items: center; gap: .4rem; padding: .2rem .7rem;
            border-radius: 999px; font-size: .8rem; font-weight: 600; margin-right: .4rem;
            white-space: nowrap; }}
        .badge::before {{ content: ""; width: .45rem; height: .45rem; border-radius: 50%;
            background: currentColor; }}
        .meter {{ position: relative; height: 10px; border-radius: 999px; background: {LINE};
            margin: .5rem 0 1.9rem; }}
        .meter > div {{ height: 100%; border-radius: 999px; background: {BLUE}; }}
        .meter > span {{ position: absolute; top: -4px; width: 2px; height: 18px;
            background: {INK}; }}
        .meter > small {{ position: absolute; top: 18px; transform: translateX(-50%);
            color: {MUTED}; white-space: nowrap; }}
        .status {{ display: flex; align-items: center; gap: .5rem; font-size: .85rem; }}
        .status::before {{ content: ""; width: .55rem; height: .55rem; border-radius: 50%;
            background: var(--dot); }}
        .steps {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
            gap: 1rem; margin: .5rem 0 1rem !important; padding: 0 !important; list-style: none;
            counter-reset: step; }}
        .steps li {{ counter-increment: step; margin: 0 !important; padding: 1rem 1.1rem !important;
            border-radius: 10px; background: {SURFACE}; color: {MUTED}; line-height: 1.5; }}
        .steps b {{ display: block; margin-bottom: .25rem; color: {INK}; font-size: 1.05rem; }}
        .steps b::before {{ content: counter(step) ". "; color: {BLUE}; }}
        .quote {{ margin: 0; padding-left: .9rem; border-left: 3px solid {LINE}; color: {INK};
            line-height: 1.55; }}
        @media (min-width: 900px) {{ .quote {{ min-height: 6.2em; }} }}
        .share {{ display: flex; gap: 2px; height: 22px; }}
        .share i {{ border-radius: 4px; }}
        .share-key {{ display: flex; flex-wrap: wrap; gap: .5rem 2.5rem; margin-top: .9rem;
            color: {MUTED}; }}
        .share-key b {{ color: {INK}; font-size: 1.5rem; margin-right: .3rem; }}
        .share-key span::before {{ content: ""; display: inline-block; width: .7rem;
            height: .7rem; border-radius: 3px; background: var(--dot); margin-right: .5rem; }}
        </style>"""
    )


def badge(kind: str) -> str:
    """Return the HTML for one routing badge."""
    label, color, ink = _BADGES[kind]
    style = f"color:{ink};background:{color}24"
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


def destination(result: dict) -> str:
    """Return where the complaint goes next, in plain words."""
    if decision(result) == ["auto"]:
        return f"Goes straight to: {result['predicted_product']}"
    return f"Goes to a person. Best guess: {result['predicted_product']}"


def reason(result: dict) -> str:
    """Return why the complaint goes there, as one or two short sentences."""
    sure, needed = f"{result['confidence']:.0%}", f"{result['confidence_threshold']:.0%}"
    if result["needs_review"]:
        text = f"The model is only {sure} sure, and {needed} is needed to route automatically."
    else:
        text = f"The model is {sure} sure, above the {needed} needed to route automatically."
    if result["regulatory_triggers"]:
        text += (
            f" The text mentions {', '.join(result['regulatory_triggers'])}, so a person checks."
        )
    return text


def quote(text: str) -> str:
    """Return a complaint styled as a quotation."""
    return f'<blockquote class="quote">{escape(text)}</blockquote>'


def steps(items: tuple[tuple[str, str], ...]) -> str:
    """Return numbered step cards."""
    cells = "".join(f"<li><b>{escape(name)}</b>{escape(text)}</li>" for name, text in items)
    return f'<ol class="steps">{cells}</ol>'


def share_bar(parts: list[tuple[int, str, str]]) -> str:
    """Return a bar split into (count, badge kind, label) parts, with a labeled key."""
    bar = "".join(f'<i style="flex:{n};background:{_BADGES[k][1]}"></i>' for n, k, _ in parts)
    key = "".join(
        f'<span style="--dot:{_BADGES[k][1]}"><b>{n}</b>{escape(label)}</span>'
        for n, k, label in parts
    )
    return f'<div class="share" aria-hidden="true">{bar}</div><div class="share-key">{key}</div>'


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
