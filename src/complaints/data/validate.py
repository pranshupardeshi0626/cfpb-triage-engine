"""Data validation checks: schema, leakage prevention, duplicates, and label drift."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from complaints.data.clean import FORBIDDEN_LEAKAGE_COLUMNS
from complaints.data.split import SplitResult
from complaints.features.text import normalize_for_dedup

REQUIRED_COLUMNS: tuple[str, ...] = (
    "complaint_id",
    "date_received",
    "year_month",
    "product",
    "issue",
    "text",
)


@dataclass
class ValidationReport:
    """Result of running all dataset integrity and anti-leakage checks."""

    passed: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)


def validate_splits(
    splits: SplitResult,
    min_words: int = 5,
    require_all_labels_in_test: bool = True,
) -> ValidationReport:
    """Run integrity, no-leakage, temporal, and label-coverage checks on splits."""
    errors: list[str] = []
    warnings: list[str] = []

    named_splits = {"train": splits.train, "val": splits.val, "test": splits.test}

    # 1. Schema, non-empty split, non-empty text, forbidden leakage column checks
    for name, df in named_splits.items():
        if len(df) == 0:
            errors.append(f"Split '{name}' is empty (0 rows).")
            continue

        missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing_cols:
            errors.append(f"Split '{name}' missing required columns: {missing_cols}")
            continue

        leakage_found = [c for c in FORBIDDEN_LEAKAGE_COLUMNS if c in df.columns]
        if leakage_found:
            errors.append(f"Split '{name}' contains forbidden leakage columns: {leakage_found}")

        null_text = int(df["text"].isna().sum())
        empty_text = int((df["text"].astype(str).str.strip() == "").sum())
        short_text = int((df["text"].astype(str).str.split().str.len() < min_words).sum())
        if null_text or empty_text:
            errors.append(
                f"Split '{name}' has invalid text rows: null={null_text}, empty={empty_text}"
            )
        if short_text:
            warnings.append(
                f"Split '{name}' has {short_text} rows with fewer than {min_words} words."
            )

        if df["complaint_id"].duplicated().any():
            dup_cnt = int(df["complaint_id"].duplicated().sum())
            errors.append(f"Split '{name}' contains {dup_cnt} duplicate complaint_id values.")

    # 2. Cross-split duplicate ID and narrative checks
    if all(len(df) > 0 for df in named_splits.values()):
        id_sets = {name: set(df["complaint_id"].astype(str)) for name, df in named_splits.items()}
        text_sets = {
            name: set(df["text"].astype(str).map(normalize_for_dedup))
            for name, df in named_splits.items()
        }
        pairs = [("train", "val"), ("train", "test"), ("val", "test")]
        for a, b in pairs:
            id_overlap = len(id_sets[a] & id_sets[b])
            if id_overlap > 0:
                errors.append(f"Cross-split complaint_id leakage between {a} and {b}: {id_overlap}")
            text_overlap = len(text_sets[a] & text_sets[b])
            if text_overlap > 0:
                errors.append(
                    f"Cross-split normalized text leakage between {a} and {b}: {text_overlap}"
                )

    # 3. Temporal ordering checks
    if len(splits.train) and len(splits.val):
        tr_max = pd.to_datetime(splits.train["date_received"]).max()
        va_min = pd.to_datetime(splits.val["date_received"]).min()
        if tr_max >= va_min:
            errors.append(
                f"Temporal overlap: train max ({tr_max.date()}) >= val min ({va_min.date()})"
            )
    if len(splits.val) and len(splits.test):
        va_max = pd.to_datetime(splits.val["date_received"]).max()
        te_min = pd.to_datetime(splits.test["date_received"]).min()
        if va_max >= te_min:
            errors.append(
                f"Temporal overlap: val max ({va_max.date()}) >= test min ({te_min.date()})"
            )

    # 4. Label coverage checks
    train_labels = set(splits.train["product"].unique()) if len(splits.train) else set()
    val_labels = set(splits.val["product"].unique()) if len(splits.val) else set()
    test_labels = set(splits.test["product"].unique()) if len(splits.test) else set()

    missing_in_val = sorted(train_labels - val_labels)
    unseen_in_val = sorted(val_labels - train_labels)
    missing_in_test = sorted(train_labels - test_labels)
    unseen_in_test = sorted(test_labels - train_labels)

    if missing_in_val:
        warnings.append(f"Labels in train missing from val: {missing_in_val}")
    if unseen_in_val:
        errors.append(f"New/unseen labels in val not present in train: {unseen_in_val}")
    if missing_in_test:
        msg = f"Labels in train missing from test: {missing_in_test}"
        if require_all_labels_in_test:
            errors.append(msg)
        else:
            warnings.append(msg)
    if unseen_in_test:
        errors.append(f"New/unseen labels in test not present in train: {unseen_in_test}")

    summary = {
        "counts": {name: len(df) for name, df in named_splits.items()},
        "n_train_labels": len(train_labels),
        "n_val_labels": len(val_labels),
        "n_test_labels": len(test_labels),
        "missing_in_val": missing_in_val,
        "unseen_in_val": unseen_in_val,
        "missing_in_test": missing_in_test,
        "unseen_in_test": unseen_in_test,
    }
    return ValidationReport(
        passed=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        summary=summary,
    )
