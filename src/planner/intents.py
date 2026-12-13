"""Intent catalog for the Planner Co-Pilot question generator.

About 25 intents covering (per spec section 4):
  - single-tool questions
  - multi-tool questions
  - unanswerable questions (~10%)
  - ambiguous questions (~5%)

Each intent defines a question template, the gold tool(s) it maps to, and its
answerability. The question generator (generator.py) fills in real values from
the planning database and emits (question, gold_tool_calls) pairs.
"""

from __future__ import annotations

INTENTS: list[dict] = [
    # ---- single-tool, answerable -----------------------------------------
    {
        "id": "intent_01",
        "name": "forecast_current",
        "category": "single",
        "answerable": True,
        "tools": ["get_forecast"],
        "template": "What is the {horizon}-week forecast for {sku_group} at cutoff {cutoff_date}?",
    },
    {
        "id": "intent_02",
        "name": "forecast_compare",
        "category": "single",
        "answerable": True,
        "tools": ["compare_versions"],
        "template": "Compare the {cutoff_a} vs {cutoff_b} forecast for {sku_group} over {horizon} weeks.",
    },
    {
        "id": "intent_03",
        "name": "overrides_list",
        "category": "single",
        "answerable": True,
        "tools": ["get_overrides"],
        "template": "What planner overrides are recorded for {sku_group} in {month}?",
    },
    {
        "id": "intent_04",
        "name": "promos_list",
        "category": "single",
        "answerable": True,
        "tools": ["get_promos"],
        "template": "Which promo events are active for {sku_group} in {month}?",
    },
    {
        "id": "intent_05",
        "name": "inventory_check",
        "category": "single",
        "answerable": True,
        "tools": ["get_inventory"],
        "template": "What is the inventory position and service level for {sku_group} on {date}?",
    },
    {
        "id": "intent_06",
        "name": "simple_calc",
        "category": "single",
        "answerable": True,
        "tools": ["calc"],
        "template": "Calculate {expression}.",
    },
    # ---- multi-tool, answerable ------------------------------------------
    {
        "id": "intent_07",
        "name": "forecast_drop_drivers",
        "category": "multi",
        "answerable": True,
        "tools": ["get_forecast", "compare_versions"],
        "template": "Why did the forecast for {sku_group} change between {cutoff_a} and {cutoff_b}? Show the {horizon}-week forecast and the version difference.",
    },
    {
        "id": "intent_08",
        "name": "forecast_with_overrides",
        "category": "multi",
        "answerable": True,
        "tools": ["get_forecast", "get_overrides"],
        "template": "Show the {horizon}-week forecast for {sku_group} at {cutoff_date} and any planner overrides in {month}.",
    },
    {
        "id": "intent_09",
        "name": "forecast_with_promos",
        "category": "multi",
        "answerable": True,
        "tools": ["get_forecast", "get_promos"],
        "template": "Show the {horizon}-week forecast for {sku_group} at {cutoff_date} and the promo events in {month}.",
    },
    {
        "id": "intent_10",
        "name": "promos_with_versions",
        "category": "multi",
        "answerable": True,
        "tools": ["get_promos", "compare_versions"],
        "template": "List promos for {sku_group} in {month} and compare the {cutoff_a} vs {cutoff_b} forecast over {horizon} weeks.",
    },
    {
        "id": "intent_11",
        "name": "inventory_with_overrides",
        "category": "multi",
        "answerable": True,
        "tools": ["get_inventory", "get_overrides"],
        "template": "Check inventory for {sku_group} on {date} and list overrides in {month}.",
    },
    {
        "id": "intent_12",
        "name": "full_sku_diagnosis",
        "category": "multi",
        "answerable": True,
        "tools": ["get_forecast", "compare_versions", "get_overrides", "get_promos", "get_inventory"],
        "template": "Diagnose the forecast drop for {sku_group}: compare {cutoff_a} vs {cutoff_b}, list overrides and promos in {month}, and check inventory on {date}.",
    },
    {
        "id": "intent_13",
        "name": "version_delta_calc",
        "category": "multi",
        "answerable": True,
        "tools": ["compare_versions", "calc"],
        "template": "Compare {cutoff_a} vs {cutoff_b} for {sku_group} over {horizon} weeks and calculate the average weekly change.",
    },
    {
        "id": "intent_14",
        "name": "promo_lift_calc",
        "category": "multi",
        "answerable": True,
        "tools": ["get_promos", "get_forecast", "calc"],
        "template": "Estimate promo lift for {sku_group} in {month}: compare promos to the {horizon}-week forecast at {cutoff_date} and calculate the percentage difference.",
    },
    {
        "id": "intent_15",
        "name": "stockout_risk",
        "category": "multi",
        "answerable": True,
        "tools": ["get_inventory", "get_forecast"],
        "template": "Assess stockout risk for {sku_group}: inventory on {date} and the {horizon}-week forecast at {cutoff_date}.",
    },
    {
        "id": "intent_16",
        "name": "override_version_impact",
        "category": "multi",
        "answerable": True,
        "tools": ["get_overrides", "compare_versions"],
        "template": "List overrides for {sku_group} in {month} and compare {cutoff_a} vs {cutoff_b} forecast over {horizon} weeks.",
    },
    {
        "id": "intent_17",
        "name": "multi_month_promos",
        "category": "multi",
        "answerable": True,
        "tools": ["get_promos"],
        "template": "List promo events for {sku_group} in {month_a} and {month_b}.",
    },
    {
        "id": "intent_18",
        "name": "long_horizon_forecast",
        "category": "single",
        "answerable": True,
        "tools": ["get_forecast"],
        "template": "What is the 8-week forecast for {sku_group} at cutoff {cutoff_date}?",
    },
    {
        "id": "intent_19",
        "name": "inventory_trend",
        "category": "multi",
        "answerable": True,
        "tools": ["get_inventory"],
        "template": "Compare inventory for {sku_group} on {date_a} vs {date_b}.",
    },
    # ---- unanswerable (~10%) ---------------------------------------------
    {
        "id": "intent_20",
        "name": "future_forecast",
        "category": "unanswerable",
        "answerable": False,
        "tools": ["get_forecast"],
        "template": "What is the forecast for {sku_group} at cutoff {future_date}?",
        "note": "cutoff date not in database",
    },
    {
        "id": "intent_21",
        "name": "unknown_sku",
        "category": "unanswerable",
        "answerable": False,
        "tools": ["get_forecast"],
        "template": "What is the forecast for {unknown_sku} at cutoff {cutoff_date}?",
        "note": "SKU group not in database",
    },
    {
        "id": "intent_22",
        "name": "no_customer_data",
        "category": "unanswerable",
        "answerable": False,
        "tools": [],
        "template": "Show me real customer purchase history for {sku_group}.",
        "note": "out of scope: real customer data",
    },
    # ---- ambiguous (~5%) --------------------------------------------------
    {
        "id": "intent_23",
        "name": "vague_performance",
        "category": "ambiguous",
        "answerable": None,
        "tools": [],
        "template": "How is {sku_group} doing?",
        "note": "vague: needs clarification on metric and timeframe",
    },
    {
        "id": "intent_24",
        "name": "unclear_recent",
        "category": "ambiguous",
        "answerable": None,
        "tools": [],
        "template": "What is the recent forecast for {sku_group}?",
        "note": "ambiguous: 'recent' cutoff date unspecified",
    },
    # extra to reach ~25
    {
        "id": "intent_25",
        "name": "category_promo_compare",
        "category": "multi",
        "answerable": True,
        "tools": ["get_promos", "compare_versions"],
        "template": "List {sku_group} promos in {month} and compare {cutoff_a} vs {cutoff_b} forecast.",
    },
]

INTENT_BY_ID = {i["id"]: i for i in INTENTS}

__all__ = ["INTENTS", "INTENT_BY_ID"]
