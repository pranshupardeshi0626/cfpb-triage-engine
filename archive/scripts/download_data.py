"""Download and verify raw CFPB Consumer Complaint Database exports.

Data Notice:
    CFPB complaint exports are U.S. government public-domain data published at
    https://www.consumerfinance.gov/data-research/consumer-complaints/.
    This repository does not redistribute CFPB datasets.
"""

from __future__ import annotations

import argparse
import hashlib
import zipfile
from dataclasses import dataclass
from pathlib import Path

import httpx
import pandas as pd

from complaints.config import load_config, resolve_paths
from complaints.utils.logging import get_logger

logger = get_logger("download_data")

CFPB_TERMS_URL = "https://www.consumerfinance.gov/data-research/consumer-complaints/"
CFPB_BULK_ZIP_URL = "https://files.consumerfinance.gov/ccdb/complaints.csv.zip"
CFPB_SEARCH_API_URL = (
    "https://www.consumerfinance.gov/data-research/consumer-complaints/search/api/v1/"
)
REQUIRED_COLUMNS: tuple[str, ...] = (
    "Date received",
    "Product",
    "Consumer complaint narrative",
    "Complaint ID",
)


@dataclass(frozen=True)
class MonthlyExportSpec:
    """Expected monthly CFPB export slice matching docs/DATA_CARD.md."""

    filename: str
    date_min: str
    date_max: str
    min_bytes: int
    reference_sha256: str


MONTHLY_EXPORTS: tuple[MonthlyExportSpec, ...] = (
    MonthlyExportSpec(
        "CCDB_Export_16_March_2026.csv",
        "2026-03-01",
        "2026-03-31",
        100_000_000,
        "6ad3814bd03c4c47842a90e32d0f1bb7827a419846a8b04e4647b3e69df63e25",
    ),
    MonthlyExportSpec(
        "CCDB_Export_17_April_2026.csv",
        "2026-04-01",
        "2026-04-30",
        100_000_000,
        "195883c95b95343fb4dd124d433ce10d36cabf429a5671c6f0c5e2162f8f74de",
    ),
    MonthlyExportSpec(
        "CCDB_Export_18_May_2026.csv",
        "2026-05-01",
        "2026-05-31",
        100_000_000,
        "261c61151b20577fc8319904b8eba21c8e7d3a2d9390449a83b8724682b6aa76",
    ),
    MonthlyExportSpec(
        "CCDB_Export_19_June_2026.csv",
        "2026-06-01",
        "2026-06-30",
        100_000_000,
        "4adca715ede2ac1780bf72d3735b34fb7d88616f2aa9468ea41357f414180850",
    ),
    MonthlyExportSpec(
        "CCDB_Export_20_July_2026.csv",
        "2026-07-01",
        "2026-07-31",
        100_000_000,
        "beb05a0a61e1ccfe186ad1f7c6ab062bc7a089f7bda28adfe7e6c4c9ccefa57c",
    ),
    MonthlyExportSpec(
        "CCDB_Export_21_August_2026.csv",
        "2026-08-01",
        "2026-08-31",
        100_000_000,
        "24b9fe7913c3405aebdc29f4ce23962e20071b5094b14c7a047434e2552f12d6",
    ),
)


def compute_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file without loading it all into RAM."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def verify_export_file(path: Path, min_bytes: int = 1) -> tuple[bool, str]:
    """Verify file existence, minimum byte size, and required CFPB CSV columns."""
    if not path.exists():
        return False, f"Missing file: {path}"
    size = path.stat().st_size
    if size < min_bytes:
        return False, f"File too small ({size} < {min_bytes} bytes): {path.name}"

    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path, "r") as zf:
            csv_members = [m for m in zf.namelist() if m.lower().endswith(".csv")]
            if not csv_members:
                return False, f"ZIP contains no CSV file: {path.name}"
            with zf.open(csv_members[0]) as handle:
                cols = list(pd.read_csv(handle, nrows=0).columns)
    else:
        cols = list(pd.read_csv(path, nrows=0).columns)

    missing_cols = [c for c in REQUIRED_COLUMNS if c not in cols]
    if missing_cols:
        return False, f"{path.name} missing required columns: {missing_cols}"

    return True, f"OK ({size:,} bytes)"


def build_monthly_api_url(spec: MonthlyExportSpec) -> str:
    """Build official CFPB Search API CSV export URL for a monthly date range."""
    return (
        f"{CFPB_SEARCH_API_URL}?format=csv"
        f"&date_received_min={spec.date_min}"
        f"&date_received_max={spec.date_max}"
        "&no_aggs=true"
    )


def _stream_download(url: str, dest: Path, timeout_sec: float = 300.0) -> int:
    """Stream a large HTTP response directly to disk, returning bytes written."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    total_bytes = 0
    with (
        httpx.Client(follow_redirects=True, timeout=timeout_sec) as client,
        client.stream("GET", url) as resp,
    ):
        resp.raise_for_status()
        with tmp_path.open("wb") as out:
            for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                out.write(chunk)
                total_bytes += len(chunk)
    tmp_path.replace(dest)
    return total_bytes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download or verify official CFPB complaint exports."
    )
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument(
        "--mode",
        choices=["monthly", "bulk"],
        default="monthly",
        help="Download 6 monthly Mar-Aug 2026 CSVs via CFPB API ('monthly') or full ZIP ('bulk').",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify existing files in RAW_DATA_DIR without downloading.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if a valid export file already exists locally.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    paths = resolve_paths(cfg)
    raw_dir = paths.raw_data_dir
    raw_dir.mkdir(parents=True, exist_ok=True)

    logger.info("CFPB Public Data Terms: %s", CFPB_TERMS_URL)
    logger.info("Target raw directory: %s", raw_dir)

    if args.mode == "bulk":
        dest = raw_dir / "complaints.csv.zip"
        if not args.verify_only and (args.force or not dest.exists()):
            logger.info("Downloading bulk archive from %s ...", CFPB_BULK_ZIP_URL)
            _stream_download(CFPB_BULK_ZIP_URL, dest)
        ok, msg = verify_export_file(dest, min_bytes=100_000_000)
        if not ok:
            logger.error("Verification failed: %s", msg)
            return 1
        logger.info("%s -> %s | sha256=%s", dest.name, msg, compute_sha256(dest))
        return 0

    failures = 0
    for spec in MONTHLY_EXPORTS:
        dest = raw_dir / spec.filename
        if args.verify_only:
            ok, msg = verify_export_file(dest, min_bytes=spec.min_bytes)
            if ok:
                sha = compute_sha256(dest)
                hash_note = (
                    "exact snapshot match"
                    if sha == spec.reference_sha256
                    else "live CFPB update (hash differs from reference snapshot)"
                )
                logger.info("%s -> %s | sha256=%s (%s)", spec.filename, msg, sha, hash_note)
            else:
                logger.error("%s -> %s", spec.filename, msg)
                failures += 1
            continue

        if dest.exists() and not args.force:
            ok, msg = verify_export_file(dest, min_bytes=spec.min_bytes)
            if ok:
                logger.info("Skipping existing %s (%s)", spec.filename, msg)
                continue

        url = build_monthly_api_url(spec)
        logger.info("Downloading %s (%s..%s) ...", spec.filename, spec.date_min, spec.date_max)
        _stream_download(url, dest)
        ok, msg = verify_export_file(dest, min_bytes=spec.min_bytes)
        if not ok:
            logger.error("Downloaded file failed verification: %s", msg)
            failures += 1
        else:
            logger.info("Verified %s (%s) | sha256=%s", spec.filename, msg, compute_sha256(dest))

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
