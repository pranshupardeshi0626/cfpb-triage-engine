"""Read-only DuckDB analytics tools over train/val splits and Bedrock tool schemas."""

from pathlib import Path
from typing import Any

import duckdb
from src.data import load_config

_NARRATIVE_COLUMNS = {"text", "consumer complaint narrative", "narrative"}

TOOL_CONFIG: dict[str, Any] = {
    "tools": [
        {
            "toolSpec": {
                "name": "get_product_stats",
                "description": (
                    "Get aggregate historical volume, category share, and available dispute or "
                    "timely-response rates for a CFPB Product from train/validation splits."
                ),
                "inputSchema": {
                    "json": {
                        "type": "object",
                        "properties": {
                            "product": {"type": "string", "description": "CFPB product name."},
                            "state": {
                                "type": "string",
                                "description": "Optional two-letter US state code filter.",
                            },
                        },
                        "required": ["product"],
                    }
                },
            }
        },
        {
            "toolSpec": {
                "name": "get_top_issues_for_product",
                "description": (
                    "Get top recurring CFPB Issues and counts for a Product (capped at limit <= 10)."
                ),
                "inputSchema": {
                    "json": {
                        "type": "object",
                        "properties": {
                            "product": {"type": "string", "description": "CFPB product name."},
                            "limit": {
                                "type": "integer",
                                "description": "Max issues to return (1 to 10).",
                            },
                        },
                        "required": ["product"],
                    }
                },
            }
        },
        {
            "toolSpec": {
                "name": "get_company_complaint_trend",
                "description": (
                    "Get aggregate historical complaint counts and dispute rate for a company name."
                ),
                "inputSchema": {
                    "json": {
                        "type": "object",
                        "properties": {
                            "company_query": {
                                "type": "string",
                                "description": "Partial or full company name to match.",
                            },
                            "product": {
                                "type": "string",
                                "description": "Optional CFPB product filter.",
                            },
                        },
                        "required": ["company_query"],
                    }
                },
            }
        },
    ]
}


def validate_parquet_sources(parquet_sources: list[str]) -> list[str]:
    """Ensure DuckDB only reads approved train/val parquets and never touches test.parquet."""
    validated: list[str] = []
    for raw_path in parquet_sources:
        path = Path(raw_path)
        if path.name.lower() == "test.parquet" or "test.parquet" in raw_path.lower():
            raise ValueError(f"Held-out test split access is forbidden in agent tools: {raw_path}")
        if not path.exists():
            raise FileNotFoundError(f"Configured parquet source not found: {raw_path}")
        validated.append(str(path.resolve()))
    if not validated:
        raise ValueError("At least one parquet source is required for cfpb_historical.")
    return validated


def init_historical_db(parquet_sources: list[str] | None = None) -> duckdb.DuckDBPyConnection:
    """Create an in-memory DuckDB view cfpb_historical excluding raw narrative text."""
    sources = parquet_sources or load_config("configs/config.yaml")["agent"]["parquet_sources"]
    resolved = validate_parquet_sources(sources)

    conn = duckdb.connect(database=":memory:")
    quoted = ", ".join("'" + item.replace("'", "''") + "'" for item in resolved)
    schema_rows = conn.execute(
        f"DESCRIBE SELECT * FROM read_parquet([{quoted}], union_by_name=true)"
    ).fetchall()
    safe_cols = [row[0] for row in schema_rows if row[0].strip().lower() not in _NARRATIVE_COLUMNS]
    if not safe_cols:
        raise ValueError("No non-narrative columns found in configured parquet sources.")
    col_sql = ", ".join('"' + col.replace('"', '""') + '"' for col in safe_cols)
    conn.execute(
        f"CREATE OR REPLACE VIEW cfpb_historical AS "
        f"SELECT {col_sql} FROM read_parquet([{quoted}], union_by_name=true)"
    )
    return conn


def _view_columns(conn: duckdb.DuckDBPyConnection) -> set[str]:
    """Return available lowercase column names exposed by cfpb_historical."""
    rows = conn.execute("DESCRIBE cfpb_historical").fetchall()
    return {str(row[0]).strip().lower() for row in rows}


def get_product_stats(
    product: str,
    state: str | None = None,
    conn: duckdb.DuckDBPyConnection | None = None,
) -> dict[str, Any]:
    """Return aggregate complaint volume and optional untimely/dispute rates for a product."""
    db = conn or init_historical_db()
    try:
        cols = _view_columns(db)
        total_all = int(db.execute("SELECT COUNT(*) FROM cfpb_historical").fetchone()[0])

        where_clauses = ["LOWER(product) = LOWER(?)"]
        params: list[Any] = [product]
        state_applied = False
        if state and "state" in cols:
            where_clauses.append("UPPER(state) = UPPER(?)")
            params.append(state.strip())
            state_applied = True
        where_sql = " AND ".join(where_clauses)

        untimely_expr = (
            "ROUND(100.0 * AVG(CASE WHEN LOWER(COALESCE(CAST(timely_response AS VARCHAR), '')) = 'no' "
            "THEN 1.0 ELSE 0.0 END), 2)"
            if "timely_response" in cols
            else "NULL"
        )
        disputed_expr = (
            "ROUND(100.0 * AVG(CASE WHEN LOWER(COALESCE(CAST(consumer_disputed AS VARCHAR), '')) "
            "IN ('yes', 'true', '1') THEN 1.0 ELSE 0.0 END), 2)"
            if "consumer_disputed" in cols
            else "NULL"
        )
        row = db.execute(
            f"SELECT COUNT(*), COUNT(DISTINCT issue), {untimely_expr}, {disputed_expr} "
            f"FROM cfpb_historical WHERE {where_sql}",
            params,
        ).fetchone()
        count = int(row[0])
        result: dict[str, Any] = {
            "product": product,
            "state": state.upper() if (state and state_applied) else None,
            "total_complaints": count,
            "share_pct": round((100.0 * count / total_all), 2) if total_all else 0.0,
            "distinct_issues": int(row[1]),
            "untimely_response_pct": float(row[2]) if row[2] is not None else None,
            "consumer_disputed_pct": float(row[3]) if row[3] is not None else None,
        }
        if result["untimely_response_pct"] is None and result["consumer_disputed_pct"] is None:
            result["note"] = "Leakage columns are omitted from train/val parquets."
        return result
    finally:
        if conn is None:
            db.close()


def get_top_issues_for_product(
    product: str,
    limit: int = 5,
    conn: duckdb.DuckDBPyConnection | None = None,
) -> list[dict[str, Any]]:
    """Return top historical CFPB issues for a product using a parameterized limit <= 10."""
    db = conn or init_historical_db()
    try:
        safe_limit = max(1, min(int(limit), 10))
        rows = db.execute(
            "SELECT COALESCE(issue, 'Unspecified') AS issue, COUNT(*) AS complaint_count "
            "FROM cfpb_historical WHERE LOWER(product) = LOWER(?) "
            "GROUP BY issue ORDER BY complaint_count DESC LIMIT ?",
            [product, safe_limit],
        ).fetchall()
        return [{"issue": str(issue), "complaint_count": int(cnt)} for issue, cnt in rows]
    finally:
        if conn is None:
            db.close()


def get_company_complaint_trend(
    company_query: str,
    product: str | None = None,
    conn: duckdb.DuckDBPyConnection | None = None,
) -> dict[str, Any]:
    """Return aggregate company complaint volume and dispute rate when company metadata exists."""
    db = conn or init_historical_db()
    try:
        cols = _view_columns(db)
        if "company" not in cols:
            return {
                "company_query": company_query,
                "product": product,
                "available": False,
                "total_complaints": 0,
                "consumer_disputed_pct": None,
                "reason": "Company column is dropped from train/val parquets to prevent leakage.",
            }

        where_clauses = ["LOWER(company) LIKE ?"]
        params: list[Any] = [f"%{company_query.strip().lower()}%"]
        if product:
            where_clauses.append("LOWER(product) = LOWER(?)")
            params.append(product)
        where_sql = " AND ".join(where_clauses)

        disputed_expr = (
            "ROUND(100.0 * AVG(CASE WHEN LOWER(COALESCE(CAST(consumer_disputed AS VARCHAR), '')) "
            "IN ('yes', 'true', '1') THEN 1.0 ELSE 0.0 END), 2)"
            if "consumer_disputed" in cols
            else "NULL"
        )
        row = db.execute(
            f"SELECT COUNT(*), {disputed_expr} FROM cfpb_historical WHERE {where_sql}",
            params,
        ).fetchone()
        monthly = (
            db.execute(
                f"SELECT year_month, COUNT(*) FROM cfpb_historical WHERE {where_sql} "
                "GROUP BY year_month ORDER BY year_month DESC LIMIT 6",
                params,
            ).fetchall()
            if "year_month" in cols
            else []
        )
        return {
            "company_query": company_query,
            "product": product,
            "available": True,
            "total_complaints": int(row[0]),
            "consumer_disputed_pct": float(row[1]) if row[1] is not None else None,
            "monthly_counts": [{"year_month": str(m), "count": int(c)} for m, c in monthly],
        }
    finally:
        if conn is None:
            db.close()


def execute_tool(
    name: str, arguments: dict[str, Any], conn: duckdb.DuckDBPyConnection | None = None
) -> dict[str, Any] | list[dict[str, Any]]:
    """Dispatch an allowlisted Bedrock tool call to its parameterized DuckDB function."""
    if name == "get_product_stats":
        return get_product_stats(
            product=str(arguments.get("product", "")),
            state=arguments.get("state"),
            conn=conn,
        )
    if name == "get_top_issues_for_product":
        return get_top_issues_for_product(
            product=str(arguments.get("product", "")),
            limit=int(arguments.get("limit", 5)),
            conn=conn,
        )
    if name == "get_company_complaint_trend":
        return get_company_complaint_trend(
            company_query=str(arguments.get("company_query", "")),
            product=arguments.get("product"),
            conn=conn,
        )
    return {"error": f"Unknown tool requested: {name}"}
