"""Build data/cfpb.duckdb for the analytics agent.

Two tables, two jobs:
  complaints_raw    all monthly CCDB exports, metadata only (no narrative text) -> counts/trends
  complaints_clean  your cleaned + deduped narratives with a train/val/test split  -> text questions
plus a view, complaints_enriched, joining them so narratives can be sliced by company/state.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import uuid
from pathlib import Path

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.context import build_context  # noqa: E402
from src.data import load_config  # noqa: E402

DEFAULT_DB = "data/cfpb.duckdb"
CLEAN_PARQUET = "data/interim/cleaned_complaints.parquet"


def build_raw(con: duckdb.DuckDBPyConnection, raw_dir: Path) -> None:
    """Load every monthly CSV, keep metadata columns only, dedup IDs (latest export wins)."""
    glob = (raw_dir / "*.csv").as_posix()
    con.execute(
        f"""
        CREATE OR REPLACE TABLE complaints_raw AS
        SELECT
            "Complaint ID"                                   AS complaint_id,
            TRY_CAST("Date received" AS DATE)                AS date_received,
            strftime(TRY_CAST("Date received" AS DATE), '%Y-%m') AS year_month,
            "Product"                                        AS product,
            "Sub-product"                                    AS sub_product,
            "Issue"                                          AS issue,
            "Sub-issue"                                      AS sub_issue,
            "Company"                                        AS company,
            "State"                                          AS state,
            "Tags"                                           AS tags,
            "Submitted via"                                  AS submitted_via,
            "Company response to consumer"                   AS company_response,
            "Timely response?"                               AS timely_response,
            ("Consumer complaint narrative" IS NOT NULL
             AND trim("Consumer complaint narrative") <> '') AS has_narrative
        FROM read_csv('{glob}', header=true, all_varchar=true, union_by_name=true, filename=true)
        QUALIFY row_number() OVER (PARTITION BY "Complaint ID" ORDER BY filename DESC) = 1
        """
    )


def build_clean(con: duckdb.DuckDBPyConnection, parquet: Path, splits: dict) -> None:
    """Load the cleaned narratives and tag each row with its chronological split."""
    con.execute(
        f"""
        CREATE OR REPLACE TABLE complaints_clean AS
        SELECT
            CAST(complaint_id AS VARCHAR)                    AS complaint_id,
            CAST(date_received AS DATE)                      AS date_received,
            year_month, product, issue, text,
            len(string_split(text, ' '))                     AS word_count,
            CASE
              WHEN CAST(date_received AS DATE) BETWEEN DATE '{splits["train_start"]}' AND DATE '{splits["train_end"]}' THEN 'train'
              WHEN CAST(date_received AS DATE) BETWEEN DATE '{splits["val_start"]}'   AND DATE '{splits["val_end"]}'   THEN 'val'
              WHEN CAST(date_received AS DATE) BETWEEN DATE '{splits["test_start"]}'  AND DATE '{splits["test_end"]}'  THEN 'test'
              ELSE 'outside_window'
            END                                              AS split
        FROM read_parquet('{parquet.as_posix()}')
        """
    )
    con.execute(
        """
        CREATE OR REPLACE VIEW complaints_enriched AS
        SELECT c.complaint_id, c.date_received, c.year_month, c.product, c.issue,
               c.split, c.word_count, r.company, r.state, r.sub_product, r.submitted_via,
               r.company_response, r.timely_response, r.tags
        FROM complaints_clean c
        LEFT JOIN complaints_raw r USING (complaint_id)
        """
    )


def stamp_version(con: duckdb.DuckDBPyConnection) -> None:
    """Record a new data version so saved answers from older data are not shown as current."""
    con.execute("CREATE TABLE build_info (data_version VARCHAR, built_at TIMESTAMP)")
    con.execute("INSERT INTO build_info VALUES (?, now()::TIMESTAMP)", [uuid.uuid4().hex])


def report_product_changes(con: duckdb.DuckDBPyConnection, old_db: Path) -> None:
    """Print product names that appeared or vanished; saved SQL may miss renamed ones."""
    query = "SELECT DISTINCT product FROM complaints_raw WHERE product IS NOT NULL"
    old = duckdb.connect(str(old_db), read_only=True)
    try:
        before = {row[0] for row in old.execute(query).fetchall()}
    finally:
        old.close()
    after = {row[0] for row in con.execute(query).fetchall()}
    print(f"new product names: {sorted(after - before) or 'none'}")
    print(f"missing product names: {sorted(before - after) or 'none'}")


def main() -> None:
    """Build the database, print sanity checks, and write the agent's data dictionary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default=DEFAULT_DB)
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    raw_dir = Path(config["paths"]["raw_dir"])
    if not list(raw_dir.glob("*.csv")):
        sys.exit(f"No CSV files in {raw_dir}")
    if not Path(CLEAN_PARQUET).exists():
        sys.exit(f"Missing {CLEAN_PARQUET}; run scripts/run_pipeline.py first")

    db_path = Path(args.db)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    # Build beside the live file and swap at the end, so a failed build leaves the old one intact.
    building = db_path.with_name(db_path.name + ".building")
    building.unlink(missing_ok=True)
    con = duckdb.connect(str(building))
    start = time.time()
    build_raw(con, raw_dir)
    print(f"complaints_raw built in {time.time() - start:.0f}s")
    build_clean(con, Path(CLEAN_PARQUET), config["splits"])

    for name in ("complaints_raw", "complaints_clean", "complaints_enriched"):
        print(f"{name:22s} {con.execute(f'SELECT count(*) FROM {name}').fetchone()[0]:>10,} rows")
    orphans = con.execute(
        "SELECT count(*) FROM complaints_enriched WHERE company IS NULL"
    ).fetchone()[0]
    print(f"clean rows with no raw match: {orphans:,}")
    stamp_version(con)
    if db_path.exists():
        report_product_changes(con, db_path)
    con.close()
    try:
        os.replace(building, db_path)
    except PermissionError:
        building.unlink(missing_ok=True)
        sys.exit(f"{db_path} is in use. Stop Streamlit/the API, then run this again.")

    out = Path(args.db).with_name("schema_context.md")
    text = build_context(args.db, out)
    print(f"wrote {out} ({len(text):,} chars, ~{len(text) // 4:,} tokens)")


if __name__ == "__main__":
    main()
