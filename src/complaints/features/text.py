"""Text cleaning, CFPB redaction normalization, and PII masking.

Keeping this module pure and shared between data preparation and FastAPI serving
prevents train-serving skew.
"""

from __future__ import annotations

import re

# CFPB redacts dates as XX/XX/2025, XX/XX/XXXX, or XX/XX/year> (with a stray '>')
_RE_CFPB_DATE = re.compile(r"\bXX/XX/(?:\d{2,4}|X{2,4}|year>?)", re.IGNORECASE)
_RE_STRAY_YEAR_GT = re.compile(r"\byear>", re.IGNORECASE)

# CFPB wraps dollar amounts in curly braces, e.g., {$10000.00}
_RE_CFPB_DOLLAR = re.compile(r"\{\$([\d,\.]+)\}")

# CFPB replaces redacted names/accounts/IDs with XX, XXX, XXXX, often repeated
_RE_REDACTION_RUN = re.compile(r"(?:\bX{2,}\b(?:\s+|$))+")

# Basic PII patterns masked before logging
_RE_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_RE_PHONE = re.compile(r"(?<!\d)(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}(?!\d)")
_RE_LONG_DIGITS = re.compile(r"\b\d{6,}\b")
_RE_WHITESPACE = re.compile(r"\s+")


def clean_narrative(
    text: str,
    normalize_redactions: bool = True,
    lowercase: bool = False,
) -> str:
    """Normalize CFPB redaction artifacts and whitespace in a complaint narrative."""
    if not isinstance(text, str):
        return ""

    cleaned = text.strip()
    if normalize_redactions:
        cleaned = _RE_CFPB_DATE.sub("<DATE>", cleaned)
        cleaned = _RE_STRAY_YEAR_GT.sub("<YEAR>", cleaned)
        cleaned = _RE_CFPB_DOLLAR.sub(r"$\1", cleaned)
        cleaned = _RE_REDACTION_RUN.sub("<REDACTED> ", cleaned)

    cleaned = _RE_WHITESPACE.sub(" ", cleaned).strip()
    if lowercase:
        cleaned = cleaned.lower()
    return cleaned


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
