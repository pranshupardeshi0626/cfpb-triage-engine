"""Triage and analytics operations shared by the FastAPI service and the Streamlit app."""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any

import duckdb
from agent.tools import (
    PREPARED_QUESTIONS,
    DataTools,
    ToolError,
    check_regulatory_triggers,
    resolve_db_path,
)
from src.data import load_config
from src.predict import load_serving_bundle, predict

CONFIG_PATH = "configs/config.yaml"
TOP_N = 8
INCOMPLETE_SHARE = 0.05  # months with more complaints still in progress are not final


@lru_cache(maxsize=1)
def get_bundle() -> dict[str, Any]:
    """Load the trained model, temperature scaler, and threshold once per process."""
    return load_serving_bundle(CONFIG_PATH)


@lru_cache(maxsize=4)
def _tools_for(path: str) -> DataTools:
    return DataTools(path)


def get_tools() -> DataTools:
    """Return the shared read-only database connection."""
    return _tools_for(str(resolve_db_path()))


def classify(text: str) -> dict[str, Any]:
    """Predict the product and decide between automatic routing and human review."""
    result = predict(text, bundle=get_bundle())
    keywords = load_config(CONFIG_PATH).get("agent", {}).get("escalation_keywords", [])
    triggers = check_regulatory_triggers(text, keywords)
    result["regulatory_triggers"] = triggers
    result["escalation_eligible"] = bool(result["needs_review"] or triggers)
    return result


def list_questions() -> list[str]:
    """Return the prepared analytics questions."""
    return list(PREPARED_QUESTIONS)


def run_question(question: str) -> dict[str, Any]:
    """Run one prepared question and return its SQL and result table."""
    if question not in PREPARED_QUESTIONS:
        raise ToolError("Unknown prepared question.")
    sql = PREPARED_QUESTIONS[question]
    result = json.loads(get_tools().run_sql(sql, for_display=True))
    return {
        "question": question,
        "sql": sql,
        "columns": result["columns"],
        "rows": result["rows"],
    }


def _records(sql: str, params: list[Any]) -> list[dict[str, Any]]:
    """Run fixed, parameterized SQL from this module (never user-written SQL)."""
    cursor = get_tools().con.cursor()
    try:
        cursor.execute(sql, params)
        names = [column[0] for column in cursor.description]
        return [dict(zip(names, row, strict=True)) for row in cursor.fetchall()]
    except duckdb.Error as exc:
        raise ToolError("The analytics query failed.") from exc
    finally:
        cursor.close()


def list_products() -> list[str]:
    """Return product names, largest first."""
    rows = _records(
        "SELECT product FROM complaints_raw WHERE product IS NOT NULL "
        "GROUP BY 1 ORDER BY count(*) DESC, 1",
        [],
    )
    return [row["product"] for row in rows]


def overview(product: str | None = None) -> dict[str, Any]:
    """Return dashboard aggregates, optionally for one product.

    Late-response rates cover only months whose responses are final.
    """
    if product is not None and product not in list_products():
        raise ToolError("Unknown product.")
    where, params = ("WHERE product = ?", [product]) if product else ("WHERE true", [])

    def top(column: str) -> list[dict[str, Any]]:
        return _records(
            f"SELECT {column} AS name, count(*) AS complaints FROM complaints_raw {where} "
            f"AND {column} IS NOT NULL GROUP BY 1 ORDER BY 2 DESC, 1 LIMIT {TOP_N}",
            params,
        )

    final = [
        row["year_month"]
        for row in _records(
            "SELECT year_month FROM complaints_raw GROUP BY 1 "
            "HAVING avg((company_response = 'In progress')::INT) <= ? ORDER BY 1",
            [INCOMPLETE_SHARE],
        )
    ]
    late = "100.0 * avg((timely_response = 'No')::INT)"
    totals = _records(
        "SELECT count(*) AS complaints, count(DISTINCT company) AS companies, "
        "min(date_received)::VARCHAR AS first_date, max(date_received)::VARCHAR AS last_date, "
        f"{late} FILTER (WHERE list_contains(?, year_month)) AS late_pct "
        f"FROM complaints_raw {where}",
        [final, *params],
    )[0]
    return {
        "product": product,
        "totals": totals,
        "final_months": final,
        "monthly": _records(
            f"SELECT year_month AS name, count(*) AS complaints FROM complaints_raw {where} "
            "GROUP BY 1 ORDER BY 1",
            params,
        ),
        "issues": top("issue"),
        "companies": top("company"),
        "states": top("state"),
        "products": _records(
            f"SELECT product AS name, count(*) AS complaints, "
            f"{late} FILTER (WHERE list_contains(?, year_month)) AS late_pct "
            "FROM complaints_raw GROUP BY 1 ORDER BY 2 DESC, 1",
            [final],
        ),
    }
