"""Clean narratives, drop leakage columns, and deduplicate complaints."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from complaints.features.text import clean_narrative, normalize_for_dedup
from complaints.utils.logging import get_logger

logger = get_logger(__name__)

# Fields not known at complaint intake time or that leak company identity/outcomes.
FORBIDDEN_LEAKAGE_COLUMNS: tuple[str, ...] = (
    "Company",
    "Company public response",
    "Company response to consumer",
    "Timely response?",
    "Date sent to company",
)


@dataclass
class CleaningStats:
    """Row counts tracked at every cleaning step for auditability."""

    raw_rows: int
    with_narrative: int
    valid_dates: int
    after_id_dedup: int
    after_text_dedup: int
    after_label_filter: int
    after_min_words: int


def clean_complaints(
    df: pd.DataFrame,
    cfg: dict[str, Any],
) -> tuple[pd.DataFrame, CleaningStats]:
    """Filter, normalize, deduplicate, and strip leakage fields from raw complaints.

    Deduplication sorts chronologically first so when identical narratives appear
    across months, only the earliest complaint is retained (preventing future-to-past
    and cross-split duplicate leakage).
    """
    cols = cfg["columns"]
    date_col = cols["date"]
    id_col = cols["id"]
    text_col = cols["text"]
    target_col = cols["target"]
    secondary_col = cols.get("secondary_target", "Issue")

    clean_cfg = cfg.get("text_cleaning", {})
    min_words = int(clean_cfg.get("min_words", 5))
    normalize_redactions = bool(clean_cfg.get("normalize_redactions", True))
    lowercase = bool(clean_cfg.get("lowercase", False))

    labels_cfg = cfg.get("labels", {})
    label_mapping: dict[str, str] = labels_cfg.get("label_mapping") or {}
    drop_labels: set[str] = set(labels_cfg.get("drop_labels") or [])

    raw_rows = len(df)

    # 1. Keep only rows with a non-empty narrative and non-null label
    has_text = df[text_col].notna() & (df[text_col].astype(str).str.strip() != "")
    has_target = df[target_col].notna() & (df[target_col].astype(str).str.strip() != "")
    work = df.loc[has_text & has_target].copy()
    with_narrative = len(work)

    # 2. Parse dates and drop invalid dates
    work["date_received"] = pd.to_datetime(work[date_col], errors="coerce")
    work = work.loc[work["date_received"].notna()].copy()
    valid_dates = len(work)

    # 3. Sort chronologically before deduplication so earliest complaint wins
    work["complaint_id"] = work[id_col].astype(str).str.strip()
    work = work.sort_values(["date_received", "complaint_id"], kind="mergesort").reset_index(
        drop=True
    )

    # 4. Deduplicate by Complaint ID, clean narrative text, then deduplicate on normalized cleaned text
    work = work.drop_duplicates(subset=["complaint_id"], keep="first").reset_index(drop=True)
    after_id_dedup = len(work)

    work["text"] = (
        work[text_col]
        .astype(str)
        .map(
            lambda s: clean_narrative(
                s,
                normalize_redactions=normalize_redactions,
                lowercase=lowercase,
            )
        )
    )
    work["_dedup_key"] = work["text"].map(normalize_for_dedup)
    work = work.drop_duplicates(subset=["_dedup_key"], keep="first").reset_index(drop=True)
    after_text_dedup = len(work)

    # 5. Apply optional label mapping / dropping
    work["product"] = work[target_col].astype(str).str.strip()
    if label_mapping:
        work["product"] = work["product"].replace(label_mapping)
    if drop_labels:
        work = work.loc[~work["product"].isin(drop_labels)].copy()
    work = work.loc[work["product"] != "DROP"].copy()
    after_label_filter = len(work)

    # 6. Filter narratives shorter than min_words
    word_counts = work["text"].str.split().str.len()
    work = work.loc[word_counts >= min_words].copy()
    after_min_words = len(work)

    work["year_month"] = work["date_received"].dt.to_period("M").astype(str)
    work["issue"] = (
        work[secondary_col].astype(str).str.strip() if secondary_col in work.columns else ""
    )

    # Keep strictly safe intake-time fields; leakage columns are never carried forward
    keep_cols = ["complaint_id", "date_received", "year_month", "product", "issue", "text"]
    cleaned = work[keep_cols].reset_index(drop=True)

    stats = CleaningStats(
        raw_rows=raw_rows,
        with_narrative=with_narrative,
        valid_dates=valid_dates,
        after_id_dedup=after_id_dedup,
        after_text_dedup=after_text_dedup,
        after_label_filter=after_label_filter,
        after_min_words=after_min_words,
    )
    logger.info(
        "Cleaning funnel: raw=%d -> with_narrative=%d -> id_dedup=%d -> text_dedup=%d -> final=%d",
        stats.raw_rows,
        stats.with_narrative,
        stats.after_id_dedup,
        stats.after_text_dedup,
        stats.after_min_words,
    )
    return cleaned, stats
