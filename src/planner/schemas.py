"""Typed JSON schemas for the Planner Co-Pilot tool library.

Each schema describes one validated tool: its name, description, and the typed
JSON parameters it accepts. These schemas are what the fine-tuned model is
expected to emit (and what the eval harness checks for schema validity).
"""

from __future__ import annotations

TOOL_SCHEMAS: dict[str, dict] = {
    "get_forecast": {
        "name": "get_forecast",
        "description": "Get forecast quantities for a SKU group at a given cutoff date, over a horizon.",
        "parameters": {
            "type": "object",
            "properties": {
                "sku_group": {
                    "type": "string",
                    "description": "SKU group id, e.g. SKU-G-01",
                },
                "cutoff_date": {
                    "type": "string",
                    "description": "Forecast cutoff date, YYYY-MM-DD",
                },
                "horizon": {
                    "type": "integer",
                    "description": "Forecast horizon in weeks (default 4)",
                    "default": 4,
                    "minimum": 1,
                },
            },
            "required": ["sku_group", "cutoff_date"],
            "additionalProperties": False,
        },
    },
    "compare_versions": {
        "name": "compare_versions",
        "description": "Compare two forecast versions for a SKU group and report the difference.",
        "parameters": {
            "type": "object",
            "properties": {
                "sku_group": {
                    "type": "string",
                    "description": "SKU group id, e.g. SKU-G-01",
                },
                "cutoff_a": {
                    "type": "string",
                    "description": "First forecast cutoff date, YYYY-MM-DD",
                },
                "cutoff_b": {
                    "type": "string",
                    "description": "Second forecast cutoff date, YYYY-MM-DD",
                },
                "horizon": {
                    "type": "integer",
                    "description": "Horizon in weeks to compare (default 4)",
                    "default": 4,
                    "minimum": 1,
                },
            },
            "required": ["sku_group", "cutoff_a", "cutoff_b"],
            "additionalProperties": False,
        },
    },
    "get_overrides": {
        "name": "get_overrides",
        "description": "Get simulated planner overrides (rule-based edits with reasons) for a SKU group and month.",
        "parameters": {
            "type": "object",
            "properties": {
                "sku_group": {
                    "type": "string",
                    "description": "SKU group id, e.g. SKU-G-01",
                },
                "month": {
                    "type": "string",
                    "description": "Month, YYYY-MM",
                },
            },
            "required": ["sku_group", "month"],
            "additionalProperties": False,
        },
    },
    "get_promos": {
        "name": "get_promos",
        "description": "Get promo events for a month, optionally filtered to a SKU group.",
        "parameters": {
            "type": "object",
            "properties": {
                "month": {
                    "type": "string",
                    "description": "Month, YYYY-MM",
                },
                "sku_group": {
                    "type": "string",
                    "description": "Optional SKU group id filter, e.g. SKU-G-01",
                },
            },
            "required": ["month"],
            "additionalProperties": False,
        },
    },
    "get_inventory": {
        "name": "get_inventory",
        "description": "Get inventory position and service level for a SKU group on a date.",
        "parameters": {
            "type": "object",
            "properties": {
                "sku_group": {
                    "type": "string",
                    "description": "SKU group id, e.g. SKU-G-01",
                },
                "date": {
                    "type": "string",
                    "description": "Inventory date, YYYY-MM-DD",
                },
            },
            "required": ["sku_group", "date"],
            "additionalProperties": False,
        },
    },
    "calc": {
        "name": "calc",
        "description": "Evaluate a safe arithmetic expression and return the numeric result.",
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "Arithmetic expression, e.g. (120 - 95) / 120 * 100",
                },
            },
            "required": ["expression"],
            "additionalProperties": False,
        },
    },
}

TOOL_NAMES = list(TOOL_SCHEMAS.keys())

__all__ = ["TOOL_SCHEMAS", "TOOL_NAMES"]
