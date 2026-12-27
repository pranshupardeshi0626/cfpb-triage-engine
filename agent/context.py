"""Build a compact data dictionary (schema + aggregates) so the LLM never sees raw rows."""

from __future__ import annotations

from pathlib import Path

import duckdb

MAX_LISTED_VALUES = 25  # list every value (with counts) for columns up to this many distinct
TOP_N = 8  # otherwise show only the top N values
NO_VALUE_PROFILE = {"text", "complaint_id"}

TABLE_NOTES = {
    "complaints_raw": (
        "ALL complaints from the monthly CFPB exports (metadata only, no narrative text). "
        "Source of truth for every count, trend, ranking, company/state/product statistic."
    ),
    "complaints_clean": (
        "Only complaints with an opt-in narrative, after cleaning + dedup (the NLP project's "
        "dataset), tagged with train/val/test split. Use for text/narrative questions. "
        "Its counts are NOT total complaint counts."
    ),
    "complaints_enriched": (
        "VIEW: complaints_clean joined to complaints_raw (adds company, state, sub_product, "
        "submitted_via, company_response, timely_response, tags). Use to slice narrative "
        "complaints by company/state."
    ),
}
COLUMN_NOTES = {
    "has_narrative": "true when the consumer opted in to a narrative",
    "split": "chronological split used for modelling (train Mar-May, val Jun, test Jul)",
    "text": "cleaned narrative; NEVER select it; only filter, e.g. WHERE text ILIKE '%escrow%'",
    "word_count": "words in cleaned narrative",
    "complaint_id": "join key between tables",
    "year_month": "YYYY-MM of date_received",
}
_NUMERIC = ("INT", "DOUBLE", "FLOAT", "DECIMAL", "REAL")


def _fmt(value: object) -> str:
    text = str(value)
    return text if len(text) <= 60 else text[:57] + "..."


def _profile_column(
    con: duckdb.DuckDBPyConnection, table: str, name: str, dtype: str, total: int
) -> str:
    col = f'"{name}"'
    nulls = con.execute(f"SELECT count(*) - count({col}) FROM {table}").fetchone()[0]
    head = f"- {name} ({dtype}), {nulls / max(total, 1):.1%} null"
    note = f" — {COLUMN_NOTES[name]}" if name in COLUMN_NOTES else ""
    upper = dtype.upper()

    if name in NO_VALUE_PROFILE:
        return head + note
    if upper == "BOOLEAN":
        share = con.execute(f"SELECT avg({col}::INT) FROM {table}").fetchone()[0]
        return f"{head}: {share:.2%} true{note}"
    if any(key in upper for key in _NUMERIC):
        lo, hi, avg, med = con.execute(
            f"SELECT min({col}), max({col}), avg({col}), median({col}) FROM {table}"
        ).fetchone()
        return f"{head}: min {lo}, max {hi}, avg {avg:.1f}, median {med}{note}"
    if upper.startswith(("DATE", "TIMESTAMP")):
        lo, hi = con.execute(f"SELECT min({col}), max({col}) FROM {table}").fetchone()
        return f"{head}: {lo} to {hi}{note}"

    distinct = con.execute(f"SELECT count(DISTINCT {col}) FROM {table}").fetchone()[0]
    limit = MAX_LISTED_VALUES if distinct <= MAX_LISTED_VALUES else TOP_N
    rows = con.execute(
        f"SELECT {col}, count(*) c FROM {table} WHERE {col} IS NOT NULL "
        f"GROUP BY 1 ORDER BY 2 DESC, 1 LIMIT {limit}"
    ).fetchall()
    values = "; ".join(f"{_fmt(v)} ({c:,})" for v, c in rows)
    label = "values" if distinct <= MAX_LISTED_VALUES else f"top {TOP_N} of {distinct:,} distinct"
    return f"{head}, {label}: {values}{note}"


def profile_table(con: duckdb.DuckDBPyConnection, table: str, detailed: bool = True) -> str:
    """Return a markdown block: row count, columns, types, and per-column aggregates."""
    total = con.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
    lines = [f"### {table} ({total:,} rows)", TABLE_NOTES.get(table, "")]
    for name, dtype, *_ in con.execute(f"DESCRIBE {table}").fetchall():
        if detailed:
            lines.append(_profile_column(con, table, name, dtype, total))
        else:
            lines.append(f"- {name} ({dtype})")
    return "\n".join(lines)


def data_warnings(con: duckdb.DuckDBPyConnection) -> str:
    """Describe traps in the data that would lead a reader to a wrong conclusion."""
    lines = [
        "## Data warnings (mention them when relevant)",
        "- Complaint counts are not adjusted for company size: more complaints does not by itself "
        "mean worse service.",
    ]
    columns = {row[0] for row in con.execute("DESCRIBE complaints_raw").fetchall()}
    if {"company_response", "year_month"} <= columns:
        rows = con.execute(
            "SELECT year_month, avg((company_response = 'In progress')::INT) AS share "
            "FROM complaints_raw GROUP BY 1 HAVING share > 0.05 ORDER BY 1"
        ).fetchall()
        if rows:
            months = ", ".join(f"{month} ({share:.0%} still in progress)" for month, share in rows)
            lines.append(
                f"- Incomplete months: {months}. Their response, timeliness and narrative figures "
                "are not final, so do not report a change there as a real trend."
            )
    return "\n".join(lines)


def build_context(
    db_path: str | Path,
    out_path: str | Path | None = None,
    con: duckdb.DuckDBPyConnection | None = None,
) -> str:
    """Profile every table and optionally save the result for the agent to load.

    Pass an already-open connection (``con``) when the database is open elsewhere in the process.
    """
    owns_connection = con is None
    if con is None:
        con = duckdb.connect(str(db_path), read_only=True)
    tables = {row[0] for row in con.execute("SHOW TABLES").fetchall()}
    blocks = [profile_table(con, "complaints_raw"), profile_table(con, "complaints_clean")]
    if "complaints_enriched" in tables:  # absent from the demo database
        blocks.append(profile_table(con, "complaints_enriched", detailed=False))
    blocks.append(data_warnings(con))
    if owns_connection:
        con.close()
    text = "## Data dictionary (auto-generated)\n\n" + "\n\n".join(blocks) + "\n"
    if out_path:
        Path(out_path).write_text(text, encoding="utf-8")
    return text
