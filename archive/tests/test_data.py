"""Unit tests for data loading, text cleaning, splitting, anti-leakage, and validation."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd

from complaints.data.clean import FORBIDDEN_LEAKAGE_COLUMNS, clean_complaints
from complaints.data.load import load_raw_exports
from complaints.data.split import split_by_date
from complaints.data.validate import validate_splits
from complaints.features.text import clean_narrative, mask_pii


def _sample_cfg() -> dict:
    return {
        "project": {"random_seed": 42},
        "columns": {
            "date": "Date received",
            "id": "Complaint ID",
            "text": "Consumer complaint narrative",
            "target": "Product",
            "secondary_target": "Issue",
        },
        "splits": {
            "train_start": "2026-03-01",
            "train_end": "2026-05-31",
            "val_start": "2026-06-01",
            "val_end": "2026-06-30",
            "test_start": "2026-07-01",
            "test_end": "2026-07-31",
        },
        "sampling": {
            "train_max_rows": None,
            "train_stratify": True,
            "val_max_rows": None,
            "test_max_rows": None,
        },
        "text_cleaning": {
            "min_words": 5,
            "normalize_redactions": True,
            "lowercase": True,
        },
        "labels": {"label_mapping": {}, "drop_labels": []},
    }


def _make_raw_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Date received": "2026-03-10",
                "Product": "Credit card",
                "Issue": "Billing dispute",
                "Consumer complaint narrative": "My XXXX credit card was charged {$500.00} on XX/XX/year> unfairly.",
                "Complaint ID": 101,
                "Company": "Big Bank A",
                "Company response to consumer": "Closed with explanation",
                "Timely response?": "Yes",
            },
            {
                "Date received": "2026-04-05",
                "Product": "Debt collection",
                "Issue": "Attempts to collect debt not owed",
                "Consumer complaint narrative": "Debt collector XXXX XXXX keeps calling me about an old medical bill.",
                "Complaint ID": 102,
                "Company": "Collector B",
                "Company response to consumer": "Closed with explanation",
                "Timely response?": "Yes",
            },
            # Cross-month duplicate narrative (differs only by case, whitespace, and XXXX length)
            {
                "Date received": "2026-06-15",
                "Product": "Credit card",
                "Issue": "Billing dispute",
                "Consumer complaint narrative": "  my XXXXXX credit card was charged {$500.00} on XX/XX/year> unfairly. ",
                "Complaint ID": 103,
                "Company": "Big Bank A",
                "Company response to consumer": "Closed",
                "Timely response?": "Yes",
            },
            {
                "Date received": "2026-06-20",
                "Product": "Credit card",
                "Issue": "Fees",
                "Consumer complaint narrative": "I was charged an unexpected annual fee on my rewards credit card account.",
                "Complaint ID": 104,
                "Company": "Big Bank C",
                "Company response to consumer": "Closed",
                "Timely response?": "Yes",
            },
            {
                "Date received": "2026-06-21",
                "Product": "Debt collection",
                "Issue": "Communication tactics",
                "Consumer complaint narrative": "They called my workplace repeatedly after I asked them in writing to stop.",
                "Complaint ID": 105,
                "Company": "Collector D",
                "Company response to consumer": "Closed",
                "Timely response?": "Yes",
            },
            {
                "Date received": "2026-07-08",
                "Product": "Credit card",
                "Issue": "Closing an account",
                "Consumer complaint narrative": "The issuer closed my credit card account without any prior written notice.",
                "Complaint ID": 106,
                "Company": "Big Bank E",
                "Company response to consumer": "Closed",
                "Timely response?": "Yes",
            },
            {
                "Date received": "2026-07-12",
                "Product": "Debt collection",
                "Issue": "Written notification",
                "Consumer complaint narrative": "Never received a debt validation letter within five days of initial contact.",
                "Complaint ID": 107,
                "Company": "Collector F",
                "Company response to consumer": "Closed",
                "Timely response?": "No",
            },
            # Missing narrative (must be filtered out)
            {
                "Date received": "2026-07-14",
                "Product": "Mortgage",
                "Issue": "Loan servicing",
                "Consumer complaint narrative": None,
                "Complaint ID": 108,
                "Company": "Mortgage Co",
                "Company response to consumer": "Closed",
                "Timely response?": "Yes",
            },
        ]
    )


def test_clean_narrative_and_pii_masking() -> None:
    raw = "On XX/XX/year> XXXX   XXXX charged {$120.50} to user@example.com phone 415-555-1234 acct 987654321."
    cleaned = clean_narrative(raw)
    assert cleaned == cleaned.lower()
    assert "xxxx" not in cleaned
    assert "xx" not in cleaned
    assert "  " not in cleaned
    assert "$120.50" in cleaned
    assert "charged" in cleaned

    masked = mask_pii(cleaned)
    assert "user@example.com" not in masked
    assert "415-555-1234" not in masked
    assert "987654321" not in masked
    assert "<EMAIL>" in masked
    assert "<PHONE>" in masked
    assert "<NUMBER>" in masked


def test_cleaning_removes_leakage_and_cross_split_duplicates() -> None:
    cfg = _sample_cfg()
    raw = _make_raw_df()
    cleaned, stats = clean_complaints(raw, cfg)

    assert stats.with_narrative == 7
    assert stats.after_text_dedup == 6  # Complaint ID 103 was duplicate of 101
    assert "103" not in set(cleaned["complaint_id"])
    for col in FORBIDDEN_LEAKAGE_COLUMNS:
        assert col not in cleaned.columns


def test_time_split_and_validation_pass() -> None:
    cfg = _sample_cfg()
    cleaned, _ = clean_complaints(_make_raw_df(), cfg)
    splits = split_by_date(cleaned, cfg)
    report = validate_splits(splits, min_words=5, require_all_labels_in_test=True)

    assert report.passed, f"Unexpected validation errors: {report.errors}"
    assert len(splits.train) == 2
    assert len(splits.val) == 2
    assert len(splits.test) == 2


def test_load_raw_exports_supports_zip(tmp_path: Path) -> None:
    df = _make_raw_df()
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    zip_path = tmp_path / "export_march.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("export_march.csv", csv_bytes)

    loaded, summaries = load_raw_exports(tmp_path)
    assert len(loaded) == len(df)
    assert len(summaries) == 1
    assert summaries[0].narrative_count == 7
