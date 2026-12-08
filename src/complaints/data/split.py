"""Time-based train/val/test splitting and deterministic sampling."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from complaints.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class SplitResult:
    """Container for train, validation, and test DataFrames."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def _sample_split(
    df: pd.DataFrame,
    max_rows: int | None,
    stratify: bool,
    label_col: str,
    seed: int,
) -> pd.DataFrame:
    """Downsample a split deterministically when max_rows is configured and exceeded."""
    if max_rows is None or len(df) <= max_rows:
        return df.reset_index(drop=True)

    if not stratify:
        return (
            df.sample(n=max_rows, random_state=seed)
            .sort_values("date_received")
            .reset_index(drop=True)
        )

    # Stratified proportional sampling preserving rare classes (at least 1 row if present)
    counts = df[label_col].value_counts()
    frac = max_rows / len(df)
    parts: list[pd.DataFrame] = []
    for label, cnt in counts.items():
        n_take = max(1, round(cnt * frac))
        n_take = min(n_take, cnt)
        parts.append(df[df[label_col] == label].sample(n=n_take, random_state=seed))

    sampled = pd.concat(parts, ignore_index=True)
    if len(sampled) > max_rows:
        sampled = sampled.sample(n=max_rows, random_state=seed)
    return sampled.sort_values("date_received").reset_index(drop=True)


def split_by_date(df: pd.DataFrame, cfg: dict[str, Any]) -> SplitResult:
    """Split cleaned complaints into train, val, and test strictly by date_received."""
    s_cfg = cfg["splits"]
    samp_cfg = cfg.get("sampling", {})
    seed = int(cfg["project"].get("random_seed", 42))

    dates = pd.to_datetime(df["date_received"])

    train_mask = (dates >= pd.Timestamp(s_cfg["train_start"])) & (
        dates <= pd.Timestamp(s_cfg["train_end"])
    )
    val_mask = (dates >= pd.Timestamp(s_cfg["val_start"])) & (
        dates <= pd.Timestamp(s_cfg["val_end"])
    )
    test_mask = (dates >= pd.Timestamp(s_cfg["test_start"])) & (
        dates <= pd.Timestamp(s_cfg["test_end"])
    )

    train_df = df.loc[train_mask].copy()
    val_df = df.loc[val_mask].copy()
    test_df = df.loc[test_mask].copy()

    train_df = _sample_split(
        train_df,
        max_rows=samp_cfg.get("train_max_rows"),
        stratify=bool(samp_cfg.get("train_stratify", True)),
        label_col="product",
        seed=seed,
    )
    # Validation and test splits are NEVER stratified so class priors reflect reality
    val_df = _sample_split(
        val_df,
        max_rows=samp_cfg.get("val_max_rows"),
        stratify=False,
        label_col="product",
        seed=seed,
    )
    test_df = _sample_split(
        test_df,
        max_rows=samp_cfg.get("test_max_rows"),
        stratify=False,
        label_col="product",
        seed=seed,
    )

    logger.info(
        "Time-based split counts -> train=%d (%s..%s), val=%d (%s..%s), test=%d (%s..%s)",
        len(train_df),
        s_cfg["train_start"],
        s_cfg["train_end"],
        len(val_df),
        s_cfg["val_start"],
        s_cfg["val_end"],
        len(test_df),
        s_cfg["test_start"],
        s_cfg["test_end"],
    )
    return SplitResult(train=train_df, val=val_df, test=test_df)


def save_splits(splits: SplitResult, processed_dir: Path) -> dict[str, Path]:
    """Persist train/val/test splits to Parquet so samples never shift across runs."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "train": processed_dir / "train.parquet",
        "val": processed_dir / "val.parquet",
        "test": processed_dir / "test.parquet",
    }
    splits.train.to_parquet(paths["train"], index=False)
    splits.val.to_parquet(paths["val"], index=False)
    splits.test.to_parquet(paths["test"], index=False)
    return paths


def load_splits(processed_dir: Path) -> SplitResult:
    """Load persisted train/val/test Parquet splits."""
    return SplitResult(
        train=pd.read_parquet(processed_dir / "train.parquet"),
        val=pd.read_parquet(processed_dir / "val.parquet"),
        test=pd.read_parquet(processed_dir / "test.parquet"),
    )


def compute_splits_hash(processed_dir: Path) -> str:
    """Compute a deterministic SHA-256 fingerprint of the processed split files."""
    h = hashlib.sha256()
    for name in ("train.parquet", "val.parquet", "test.parquet"):
        p = processed_dir / name
        if p.exists():
            h.update(p.read_bytes())
    return h.hexdigest()[:12]
