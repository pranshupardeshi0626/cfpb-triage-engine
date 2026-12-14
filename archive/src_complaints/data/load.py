"""Load raw CFPB Consumer Complaint Database exports (.zip or .csv)."""

from __future__ import annotations

import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from complaints.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class FileSummary:
    """Summary metadata collected while inspecting each raw export file."""

    filename: str
    rows: int
    columns: list[str]
    dtypes: dict[str, str]
    missing_counts: dict[str, int]
    date_min: str
    date_max: str
    narrative_count: int
    narrative_pct: float


def _discover_export_files(raw_dir: Path) -> list[tuple[str, Path, str | None]]:
    """Return sorted list of (display_name, file_path, zip_member_or_none).

    Supports both .zip exports (containing a .csv) and already-extracted .csv files.
    If both foo.zip and foo.csv exist, prefers foo.csv to avoid loading duplicates.
    """
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw data directory does not exist: {raw_dir}")

    csv_files = {p.stem: p for p in sorted(raw_dir.glob("*.csv"))}
    zip_files = {p.stem: p for p in sorted(raw_dir.glob("*.zip"))}

    discovered: list[tuple[str, Path, str | None]] = []
    for _stem, csv_path in sorted(csv_files.items()):
        discovered.append((csv_path.name, csv_path, None))

    for stem, zip_path in sorted(zip_files.items()):
        if stem in csv_files:
            logger.info(
                "Skipping %s because %s already exists", zip_path.name, csv_files[stem].name
            )
            continue
        with zipfile.ZipFile(zip_path, "r") as zf:
            csv_members = [m for m in zf.namelist() if m.lower().endswith(".csv")]
            if not csv_members:
                logger.warning("No CSV file found inside %s; skipping", zip_path.name)
                continue
            for member in sorted(csv_members):
                discovered.append((f"{zip_path.name}:{member}", zip_path, member))

    if not discovered:
        raise FileNotFoundError(f"No .csv or .zip export files found in {raw_dir}")

    return discovered


def _read_single_export(path: Path, zip_member: str | None) -> pd.DataFrame:
    """Read one CSV directly from disk or from inside a ZIP archive."""
    if zip_member is None:
        return pd.read_csv(path, low_memory=False)
    with zipfile.ZipFile(path, "r") as zf, zf.open(zip_member) as handle:
        return pd.read_csv(handle, low_memory=False)


def load_raw_exports(
    raw_dir: Path,
    date_col: str = "Date received",
    text_col: str = "Consumer complaint narrative",
) -> tuple[pd.DataFrame, list[FileSummary]]:
    """Load all CFPB export files from raw_dir and collect per-file diagnostics."""
    sources = _discover_export_files(raw_dir)
    logger.info("Discovered %d export file(s) in %s", len(sources), raw_dir)

    frames: list[pd.DataFrame] = []
    summaries: list[FileSummary] = []

    for display_name, file_path, zip_member in sources:
        logger.info("Loading %s ...", display_name)
        df = _read_single_export(file_path, zip_member)

        dates = (
            pd.to_datetime(df[date_col], errors="coerce")
            if date_col in df.columns
            else pd.Series(dtype="datetime64[ns]")
        )
        if text_col in df.columns:
            has_text = df[text_col].notna() & (df[text_col].astype(str).str.strip() != "")
            narr_count = int(has_text.sum())
        else:
            narr_count = 0

        summary = FileSummary(
            filename=display_name,
            rows=len(df),
            columns=list(df.columns),
            dtypes={col: str(dtype) for col, dtype in df.dtypes.items()},
            missing_counts={col: int(cnt) for col, cnt in df.isna().sum().items()},
            date_min=str(dates.min().date()) if len(dates) and dates.notna().any() else "N/A",
            date_max=str(dates.max().date()) if len(dates) and dates.notna().any() else "N/A",
            narrative_count=narr_count,
            narrative_pct=round((narr_count / len(df) * 100.0) if len(df) else 0.0, 4),
        )
        summaries.append(summary)
        logger.info(
            "  rows=%d | dates=%s..%s | narratives=%d (%.2f%%)",
            summary.rows,
            summary.date_min,
            summary.date_max,
            summary.narrative_count,
            summary.narrative_pct,
        )

        df["_source_file"] = display_name
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)
    logger.info("Combined raw rows: %d", len(combined))
    return combined, summaries


def summaries_to_dict(summaries: list[FileSummary]) -> list[dict[str, Any]]:
    """Serialize FileSummary objects for JSON/reporting."""
    return [
        {
            "filename": s.filename,
            "rows": s.rows,
            "columns": s.columns,
            "dtypes": s.dtypes,
            "missing_counts": s.missing_counts,
            "date_min": s.date_min,
            "date_max": s.date_max,
            "narrative_count": s.narrative_count,
            "narrative_pct": s.narrative_pct,
        }
        for s in summaries
    ]
