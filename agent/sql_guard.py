"""Reject SQL that would hand row-level data to the LLM, using DuckDB's own parser and planner.

The query plan shows which columns are really read and whether rows are aggregated, so renaming a
column or hiding it in a subquery does not get around these checks.
"""

from __future__ import annotations

import json
from collections.abc import Iterator

import duckdb

COMPLAINT_TABLES = {"complaints_raw", "complaints_clean", "complaints_enriched"}
_ROW_COLLECTORS = {"list", "array_agg", "string_agg", "group_concat", "listagg", "histogram"}
_INDIRECT_TABLES = {"query", "query_table"}

RAW_ROWS = (
    "Row-level results are not allowed. Aggregate with COUNT/AVG/MIN/MAX and GROUP BY, "
    "or list values with SELECT DISTINCT <column>."
)
TEXT_COLUMN = (
    "The narrative text column cannot be returned or transformed. You may only filter on it, "
    "e.g. SELECT COUNT(*) FROM complaints_clean WHERE text ILIKE '%escrow%'."
)


def _nodes(tree: object) -> Iterator[dict]:
    """Yield every dict in a nested JSON tree."""
    if isinstance(tree, dict):
        yield tree
        for value in tree.values():
            yield from _nodes(value)
    elif isinstance(tree, list):
        for value in tree:
            yield from _nodes(value)


def _direct_tables(source: object) -> Iterator[dict]:
    """Yield complaint tables in a FROM clause without descending into subqueries."""
    if not isinstance(source, dict):
        return
    if source.get("type") == "BASE_TABLE":
        if str(source.get("table_name", "")).lower() in COMPLAINT_TABLES:
            yield source
    elif source.get("type") == "JOIN":
        yield from _direct_tables(source.get("left"))
        yield from _direct_tables(source.get("right"))


def _id_refs(tree: object) -> int:
    return sum(
        n.get("class") == "COLUMN_REF" and n["column_names"][-1].lower() == "complaint_id"
        for n in _nodes(tree)
    )


def parse_sql(con: duckdb.DuckDBPyConnection, query: str) -> dict:
    """Return DuckDB's syntax tree for one SELECT statement."""
    raw = con.execute("SELECT json_serialize_sql(?::VARCHAR)", [query]).fetchone()[0]
    return json.loads(raw)


def _syntax_problem(tree: dict) -> str | None:
    if tree.get("error"):
        return "This query form is not supported; use a plain SELECT."
    allowed_ids = 0
    for node in _nodes(tree):
        name = str(node.get("function_name", "")).lower()
        if name in _ROW_COLLECTORS or name in _INDIRECT_TABLES:
            return f"{name}() is not allowed. {RAW_ROWS}"
        if name == "count":
            allowed_ids += _id_refs(node.get("arguments"))
        if node.get("type") == "JOIN":
            allowed_ids += _id_refs(node.get("condition"))
        if node.get("type") != "SELECT_NODE":
            continue
        tables = list(_direct_tables(node.get("from_table")))
        if not tables:
            continue
        if any(table.get("column_name_alias") for table in tables):
            return "Do not rename table columns in FROM."
        if any(item.get("class") == "STAR" for item in node["select_list"]):
            return f"SELECT * is not allowed on complaint tables. {RAW_ROWS}"
        aliases = {(t.get("alias") or t["table_name"]).lower() for t in tables}
        for ref in _nodes(node["select_list"]):
            names = ref.get("column_names") if ref.get("class") == "COLUMN_REF" else None
            if names and len(names) == 1 and names[0].lower() in aliases:
                return RAW_ROWS
    if _id_refs(tree) > allowed_ids:
        return "complaint_id may only be used inside COUNT() or a join condition."
    return None


def _returns_rows(node: dict, ctes: dict[str, bool]) -> bool:
    """True when complaint rows reach this plan node without passing through an aggregate."""
    info = node.get("extra_info") or {}
    children = []
    for position, child in enumerate(node.get("children", [])):
        children.append(_returns_rows(child, ctes))
        if position == 0 and "CTE Name" in info:
            ctes[str(info.get("Table Index"))] = children[0]
    if "Table" in info:
        return str(info["Table"]).split(".")[-1].lower() in COMPLAINT_TABLES
    if "CTE Index" in info:
        return ctes.get(str(info["CTE Index"]), True)
    if "GROUP_BY" in node["name"] or "AGGREGATE" in node["name"]:
        return False
    if "CTE Name" in info:
        return any(children[1:])
    join = info.get("Join Type")
    if join in {"SEMI", "ANTI", "MARK"}:  # the second input only filters the first
        return children[0]
    if join in {"RIGHT_SEMI", "RIGHT_ANTI"}:
        return children[1]
    return any(children)


def find_problem(con: duckdb.DuckDBPyConnection, query: str) -> str | None:
    """Return why a SELECT would expose row-level data, or None when it is safe to run."""
    problem = _syntax_problem(parse_sql(con, query))
    if problem:
        return problem
    plan = json.loads(con.execute(f"EXPLAIN (FORMAT json) {query}").fetchone()[1])
    roots = plan if isinstance(plan, list) else [plan]
    for node in (n for root in roots for n in _nodes(root)):
        info = node.get("extra_info")
        if isinstance(info, dict) and str(info.get("Table", "")).endswith("complaints_clean"):
            columns = info.get("Projections") or []
            if "text" in ([columns] if isinstance(columns, str) else columns):
                return TEXT_COLUMN
    ctes: dict[str, bool] = {}
    return RAW_ROWS if any(_returns_rows(root, ctes) for root in roots) else None
