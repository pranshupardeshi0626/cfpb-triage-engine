"""Text cleaning, privacy-mask removal, and PII masking.

Keeping this module pure and shared between data preparation, FastAPI serving,
and the Streamlit app prevents train-serving skew.
"""

from __future__ import annotations

import re

# Matches runs of two or more 'x' characters used by CFPB for privacy masking
_RE_MASKED_X = re.compile(r"x{2,}", re.IGNORECASE)

# Basic PII patterns masked before logging
_RE_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_RE_PHONE = re.compile(r"(?<!\d)(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}(?!\d)")
_RE_LONG_DIGITS = re.compile(r"\b\d{6,}\b")
_RE_WHITESPACE = re.compile(r"\s+")


def clean_narrative(
    text: str,
    normalize_redactions: bool = True,
    lowercase: bool = True,
) -> str:
    """Lowercase narrative text, remove XXXX privacy-mask tokens, and collapse whitespace."""
    if not isinstance(text, str):
        return ""

    cleaned = text.strip()
    if lowercase:
        cleaned = cleaned.lower()
    if normalize_redactions:
        cleaned = re.sub(r"x{2,}", " ", cleaned) if lowercase else _RE_MASKED_X.sub(" ", cleaned)

    return _RE_WHITESPACE.sub(" ", cleaned).strip()


def normalize_for_dedup(text: str) -> str:
    """Canonical lowercase, single-space representation used solely for deduplication."""
    if not isinstance(text, str):
        return ""
    return _RE_WHITESPACE.sub(" ", text.strip()).lower()


def mask_pii(text: str) -> str:
    """Mask obvious emails, phone numbers, and long digit strings before logging."""
    if not isinstance(text, str):
        return ""
    masked = _RE_EMAIL.sub("<EMAIL>", text)
    masked = _RE_PHONE.sub("<PHONE>", masked)
    masked = _RE_LONG_DIGITS.sub("<NUMBER>", masked)
    return _RE_WHITESPACE.sub(" ", masked).strip()
