"""Tool library for the Planner Co-Pilot.

Each tool has a typed JSON schema (see ``schemas.py``) and a deterministic
implementation that reads from the DuckDB planning database. All numeric results
are rounded so output is stable across runs -- a hard requirement for the
numeric-faithfulness eval (spec section 5).
"""

from __future__ import annotations

import math
import re
from decimal import Decimal
from typing import Any

import duckdb

from . import schemas

DEFAULT_DB = "data/planner.duckdb"

_SAFE_NAMES = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sum": sum,
    "sqrt": math.sqrt,
    "pow": pow,
    "ceil": math.ceil,
    "floor": math.floor,
}
_SAFE_EXPR_RE = re.compile(r"^[0-9\s\+\-\*\/\%\(\)\.\w]+$")


def connect(path: str = DEFAULT_DB, read_only: bool = True) -> duckdb.DuckDBPyConnection:
    """Open a (read-only by default) connection to the planning database."""
    return duckdb.connect(path, read_only=read_only)


def _rows(conn, query: str, params=None) -> list[dict[str, Any]]:
    cur = conn.execute(query, params or [])
    columns = [desc[0] for desc in cur.description]
    return [dict(zip(columns, row)) for row in cur.fetchall()]


def _round(obj: Any) -> Any:
    if isinstance(obj, float):
        return round(obj, 4)
    if isinstance(obj, Decimal):
        return round(float(obj), 4)
    if isinstance(obj, dict):
        return {k: _round(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_round(v) for v in obj]
    return obj


def get_forecast(
    conn, sku_group: str, cutoff_date: str, horizon: int = 4
) -> dict[str, Any]:
    """Forecast quantities for a SKU group at a cutoff date, over a horizon."""
    query = """
        SELECT model_name, horizon_week, forecast_qty
        FROM forecast_versions
        WHERE sku_group_id = ? AND cutoff_date = ? AND horizon_week <= ?
        ORDER BY model_name, horizon_week
    """
    rows = _rows(conn, query, [sku_group, cutoff_date, horizon])
    return _round(
        {
            "tool": "get_forecast",
            "sku_group": sku_group,
            "cutoff_date": cutoff_date,
            "horizon": horizon,
            "rows": rows,
            "n": len(rows),
        }
    )


def compare_versions(
    conn, sku_group: str, cutoff_a: str, cutoff_b: str, horizon: int = 4
) -> dict[str, Any]:
    """Compare two forecast versions for a SKU group and report the difference."""
    query = """
        SELECT a.model_name,
               a.horizon_week,
               a.forecast_qty AS qty_a,
               b.forecast_qty AS qty_b,
               round(b.forecast_qty - a.forecast_qty, 4) AS diff,
               round(
                   CASE WHEN a.forecast_qty <> 0
                        THEN (b.forecast_qty - a.forecast_qty) / a.forecast_qty * 100
                   END, 2
               ) AS pct_change
        FROM forecast_versions a
        JOIN forecast_versions b
          ON a.sku_group_id = b.sku_group_id
         AND a.model_name = b.model_name
         AND a.horizon_week = b.horizon_week
        WHERE a.sku_group_id = ?
          AND a.cutoff_date = ?
          AND b.cutoff_date = ?
          AND a.horizon_week <= ?
        ORDER BY a.model_name, a.horizon_week
    """
    rows = _rows(
        conn, query, [sku_group, cutoff_a, cutoff_b, horizon]
    )
    return _round(
        {
            "tool": "compare_versions",
            "sku_group": sku_group,
            "cutoff_a": cutoff_a,
            "cutoff_b": cutoff_b,
            "horizon": horizon,
            "rows": rows,
            "n": len(rows),
        }
    )


def get_overrides(
    conn, sku_group: str, month: str
) -> dict[str, Any]:
    """Simulated planner overrides (rule-based edits with reasons)."""
    query = """
        SELECT sku_group_id, month, override_qty, reason, planner_id
        FROM overrides
        WHERE sku_group_id = ? AND month = ?
        ORDER BY planner_id, reason
    """
    rows = _rows(conn, query, [sku_group, month])
    return _round(
        {
            "tool": "get_overrides",
            "sku_group": sku_group,
            "month": month,
            "rows": rows,
            "n": len(rows),
        }
    )


def get_promos(
    conn, month: str, sku_group: str | None = None
) -> dict[str, Any]:
    """Promo events for a month, optionally filtered to a SKU group."""
    if sku_group:
        query = """
            SELECT sku_group_id, month, promo_type, discount_pct, start_date, end_date
            FROM promo_events
            WHERE month = ? AND sku_group_id = ?
            ORDER BY sku_group_id, start_date
        """
        params = [month, sku_group]
    else:
        query = """
            SELECT sku_group_id, month, promo_type, discount_pct, start_date, end_date
            FROM promo_events
            WHERE month = ?
            ORDER BY sku_group_id, start_date
        """
        params = [month]
    rows = _rows(conn, query, params)
    return _round(
        {
            "tool": "get_promos",
            "month": month,
            "sku_group": sku_group,
            "rows": rows,
            "n": len(rows),
        }
    )


def get_inventory(
    conn, sku_group: str, date: str
) -> dict[str, Any]:
    """Inventory position and service level for a SKU group on a date."""
    query = """
        SELECT sku_group_id, date, on_hand, on_order, service_level, base_stock
        FROM inventory_positions
        WHERE sku_group_id = ? AND date = ?
    """
    rows = _rows(conn, query, [sku_group, date])
    row = rows[0] if rows else None
    return _round(
        {
            "tool": "get_inventory",
            "sku_group": sku_group,
            "date": date,
            "row": row,
            "found": row is not None,
        }
    )


def calc(conn, expression: str) -> dict[str, Any]:
    """Evaluate a safe arithmetic expression and return the numeric result."""
    if not _SAFE_EXPR_RE.fullmatch(expression or ""):
        return {
            "tool": "calc",
            "expression": expression,
            "error": "expression contains disallowed characters",
            "result": None,
        }
    try:
        result = eval(expression, {"__builtins__": {}}, _SAFE_NAMES)  # noqa: S307
    except Exception as exc:  # noqa: BLE001
        return {"tool": "calc", "expression": expression, "error": str(exc), "result": None}
    return {"tool": "calc", "expression": expression, "result": _round(result)}


# Name -> callable, used by the eval harness to dispatch model-produced calls.
TOOL_FUNCS: dict[str, Any] = {
    "get_forecast": get_forecast,
    "compare_versions": compare_versions,
    "get_overrides": get_overrides,
    "get_promos": get_promos,
    "get_inventory": get_inventory,
    "calc": calc,
}

__all__ = [
    "connect",
    "get_forecast",
    "compare_versions",
    "get_overrides",
    "get_promos",
    "get_inventory",
    "calc",
    "TOOL_FUNCS",
    "DEFAULT_DB",
]
