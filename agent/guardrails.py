"""PII scrubbing, XML prompt-injection isolation, regulatory triggers, and quote checks."""

import re

from src.predict import mask_pii

_CLOSING_TAG_RE = re.compile(r"</+\s*[^>]*>")
_NARRATIVE_TAG_RE = re.compile(r"<\s*/?\s*untrusted_complaint_narrative\b[^>]*>", re.IGNORECASE)


def scrub_untrusted_narrative(text: str) -> str:
    """Mask PII and strip XML closing/delimiter tags from an untrusted narrative."""
    masked = mask_pii(text)
    cleaned = _NARRATIVE_TAG_RE.sub(" ", masked)
    cleaned = _CLOSING_TAG_RE.sub(" ", cleaned)
    return " ".join(cleaned.split())


def prepare_untrusted_narrative(text: str) -> str:
    """Apply PII masking, block XML delimiter breakout, and wrap narrative as untrusted data."""
    scrubbed = scrub_untrusted_narrative(text)
    return f"<untrusted_complaint_narrative>{scrubbed}</untrusted_complaint_narrative>"


def check_regulatory_triggers(text: str, keywords: list[str]) -> list[str]:
    """Scan complaint text with word boundaries for high-risk regulatory or legal terms."""
    lowered = text.lower() if isinstance(text, str) else ""
    matches: list[str] = []
    for keyword in keywords:
        term = keyword.strip().lower()
        if term and re.search(rf"\b{re.escape(term)}\b", lowered) and keyword not in matches:
            matches.append(keyword)
    return matches


def verify_verbatim_quotes(scrubbed_narrative: str, quotes: list[str]) -> bool:
    """Verify every cited evidence quote appears verbatim (normalized) in scrubbed_narrative."""
    if not quotes or not isinstance(scrubbed_narrative, str):
        return False
    normalized_text = " ".join(scrubbed_narrative.lower().split())
    for quote in quotes:
        if not isinstance(quote, str):
            return False
        normalized_quote = " ".join(quote.lower().split())
        if not normalized_quote or normalized_quote not in normalized_text:
            return False
    return True
