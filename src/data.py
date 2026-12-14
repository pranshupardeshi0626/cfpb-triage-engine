"""Data loading, leakage-safe text cleaning, deduplication, and chronological splitting."""

from __future__ import annotations

import os
import re
from pathlib import Path

import pandas as pd
import yaml

_MASK_RE = re.compile(r"x{2,}")
_SPACE_RE = re.compile(r"\s+")


def load_config(config_path: str | Path = "configs/config.yaml") -> dict:
    """Load YAML configuration and apply optional RAW_DATA_DIR override."""
    with Path(config_path).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    env_raw_dir = os.getenv("RAW_DATA_DIR", "").strip()
    if env_raw_dir:
        config["paths"]["raw_dir"] = env_raw_dir
    return config


def clean_text(raw_text: str) -> str:
    """Lowercase text, strip xxxx privacy masks, and collapse extra spaces for train/serve parity."""
    if not isinstance(raw_text, str):
        return ""
    cleaned_text = raw_text.strip().lower()
    cleaned_text = _MASK_RE.sub(" ", cleaned_text)
    return _SPACE_RE.sub(" ", cleaned_text).strip()


def load_raw_csvs(raw_dir: str | Path) -> pd.DataFrame:
    """Load and combine all monthly CFPB CSV files from raw_dir."""
    csv_files = sorted(Path(raw_dir).glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {raw_dir}")
    frames = []
    for csv_path in csv_files:
        df = pd.read_csv(csv_path, low_memory=False)
        print(f"Loaded {csv_path.name}: {len(df):,} rows")
        frames.append(df)
    combined = pd.concat(frames, ignore_index=True)
    print(f"Total raw rows: {len(combined):,}")
    return combined


def clean_complaints(raw_df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Drop leakage columns, clean text, deduplicate chronologically, and enforce min word count."""
    cols = config["columns"]
    keep_raw = [cols["id"], cols["date"], cols["target"], cols["text"], "Issue"]
    work = raw_df[[c for c in keep_raw if c in raw_df.columns]].copy()

    has_text = work[cols["text"]].notna() & (work[cols["text"]].astype(str).str.strip() != "")
    has_target = work[cols["target"]].notna() & (work[cols["target"]].astype(str).str.strip() != "")
    work = work.loc[has_text & has_target].copy()
    print(f"With non-empty narrative & product: {len(work):,}")

    work["date_received"] = pd.to_datetime(work[cols["date"]], errors="coerce")
    work = work.loc[work["date_received"].notna()].copy()
    work["complaint_id"] = work[cols["id"]].astype(str).str.strip()
    work = work.sort_values(["date_received", "complaint_id"], kind="mergesort")
    work = work.drop_duplicates(subset=["complaint_id"], keep="first").reset_index(drop=True)
    print(f"After ID dedup: {len(work):,}")

    work["text"] = work[cols["text"]].astype(str).map(clean_text)
    work["dedup_key"] = work["text"].str.strip().str.lower()
    work = work.drop_duplicates(subset=["dedup_key"], keep="first").reset_index(drop=True)
    print(f"After narrative dedup: {len(work):,}")

    min_words = config["cleaning"]["min_words"]
    word_counts = work["text"].str.split().str.len()
    work = work.loc[word_counts >= min_words].copy()
    work["product"] = work[cols["target"]].astype(str).str.strip()
    work["issue"] = work["Issue"].astype(str).str.strip() if "Issue" in work.columns else ""
    work["year_month"] = work["date_received"].dt.to_period("M").astype(str)
    print(f"After min_words >= {min_words}: {len(work):,}")

    safe_cols = ["complaint_id", "date_received", "year_month", "product", "issue", "text"]
    return work[safe_cols].reset_index(drop=True)


def split_by_date(
    cleaned_df: pd.DataFrame, config: dict
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split cleaned complaints into chronological train, validation, and test DataFrames."""
    dates = pd.to_datetime(cleaned_df["date_received"])
    sp = config["splits"]
    train_df = cleaned_df.loc[
        (dates >= sp["train_start"]) & (dates <= sp["train_end"])
    ].reset_index(drop=True)
    val_df = cleaned_df.loc[(dates >= sp["val_start"]) & (dates <= sp["val_end"])].reset_index(
        drop=True
    )
    test_df = cleaned_df.loc[(dates >= sp["test_start"]) & (dates <= sp["test_end"])].reset_index(
        drop=True
    )
    print(f"Split counts -> train={len(train_df):,}, val={len(val_df):,}, test={len(test_df):,}")
    return train_df, val_df, test_df


def validate_splits(
    train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, config: dict
) -> None:
    """Verify zero cross-split duplicate IDs/narratives, shared labels, and no leakage columns."""
    leakage = set(config["columns"]["leakage"])
    for name, df in (("train", train_df), ("val", val_df), ("test", test_df)):
        assert not (leakage & set(df.columns)), f"Leakage column found in {name}"

    for a_name, a_df, b_name, b_df in (
        ("train", train_df, "val", val_df),
        ("train", train_df, "test", test_df),
        ("val", val_df, "test", test_df),
    ):
        assert not (
            set(a_df["complaint_id"]) & set(b_df["complaint_id"])
        ), f"ID overlap: {a_name}/{b_name}"
        assert not (set(a_df["text"]) & set(b_df["text"])), f"Text overlap: {a_name}/{b_name}"

    assert set(train_df["product"]) == set(val_df["product"]) == set(test_df["product"])
