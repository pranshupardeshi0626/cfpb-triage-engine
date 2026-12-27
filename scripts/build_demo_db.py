"""Build the small database used for free hosting: no complaint text and no complaint IDs."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.tools import DEFAULT_DB, DEMO_DB

GITHUB_LIMIT_MB = 100


def build(source: Path, target: Path) -> None:
    """Copy the aggregatable columns into a sorted (so well-compressed) database."""
    building = target.with_name(target.name + ".building")
    building.unlink(missing_ok=True)
    con = duckdb.connect(str(building))
    con.execute(f"ATTACH '{source.as_posix()}' AS source (READ_ONLY)")
    con.execute(
        "CREATE TABLE complaints_raw AS SELECT * EXCLUDE (complaint_id) FROM source.complaints_raw "
        "ORDER BY year_month, product, company, issue, sub_issue, state"
    )
    con.execute(
        "CREATE TABLE complaints_clean AS "
        "SELECT * EXCLUDE (complaint_id, text) FROM source.complaints_clean"
    )
    con.execute("CREATE TABLE build_info AS SELECT * FROM source.build_info")
    con.close()
    os.replace(building, target)


def main() -> None:
    """Build the demo database and check that GitHub will accept it."""
    if not Path(DEFAULT_DB).exists():
        sys.exit(f"{DEFAULT_DB} not found. Run: python scripts/build_db.py")
    build(Path(DEFAULT_DB), Path(DEMO_DB))
    size = Path(DEMO_DB).stat().st_size / 1e6
    print(f"wrote {DEMO_DB} ({size:.1f} MB)")
    if size > GITHUB_LIMIT_MB:
        sys.exit("Too large for a normal GitHub commit.")


if __name__ == "__main__":
    main()
