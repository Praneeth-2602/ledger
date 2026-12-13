"""Question generator for the Planner Co-Pilot.

Samples intents from the catalog, fills in real values from the planning
database, and emits (question, gold_tool_calls) examples.

Mix (spec section 4): ~85% answerable, ~10% unanswerable, ~5% ambiguous.
Gold tool calls come from code (deterministic); teacher-LLM paraphrases and
explanation drafts are added later in the data pipeline.
"""

from __future__ import annotations

import random
from typing import Any

from .intents import INTENTS, INTENT_BY_ID
from .tools import connect

CUTOFFS = ["2025-10-01", "2025-11-01", "2025-12-01", "2026-01-01"]
FUTURE_CUTOFF = "2026-06-01"
MONTHS = ["2025-11", "2025-12", "2026-01", "2026-02"]
DATES = ["2025-01-15", "2025-06-01", "2025-12-01", "2026-03-01", "2026-06-01"]
SKU_GROUPS = [f"SKU-G-{i:02d}" for i in range(1, 21)]
UNKNOWN_SKU = "SKU-G-99"

CATEGORY_WEIGHTS = {"answerable": 85, "unanswerable": 10, "ambiguous": 5}

CALC_EXPRESSIONS = [
    "({a} - {b}) / {a} * 100",
    "{a} + {b}",
    "{a} - {b}",
    "{a} * {b}",
    "{a} / {b}",
]


class QuestionGenerator:
    def __init__(self, db_path: str = "data/planner.duckdb", seed: int = 42):
        self.db_path = db_path
        self.rng = random.Random(seed)
        self.conn = connect(db_path)

    # ------------------------------------------------------------------ draw
    def _pick(self, seq):
        return self.rng.choice(seq)

    def _distinct(self, seq, k=2):
        return self.rng.sample(seq, k)

    def _fill_params(self) -> dict[str, Any]:
        sku = self._pick(SKU_GROUPS)
        c_a, c_b = self._distinct(CUTOFFS)
        m_a, m_b = self._distinct(MONTHS)
        d_a, d_b = self._distinct(DATES)
        return {
            "sku_group": sku,
            "unknown_sku": UNKNOWN_SKU,
            "cutoff_date": self._pick(CUTOFFS),
            "cutoff_a": c_a,
            "cutoff_b": c_b,
            "month": self._pick(MONTHS),
            "month_a": m_a,
            "month_b": m_b,
            "date": self._pick(DATES),
            "date_a": d_a,
            "date_b": d_b,
            "horizon": self._pick([4, 8]),
            "expression": self._pick(CALC_EXPRESSIONS).format(
                a=self.rng.randint(50, 200), b=self.rng.randint(10, 90)
            ),
            "future_date": FUTURE_CUTOFF,
        }

    # ------------------------------------------------------ tool call builder
    def _tool_args(self, tool: str, p: dict[str, Any]) -> dict[str, Any]:
        if tool == "get_forecast":
            return {
                "sku_group": p["sku_group"],
                "cutoff_date": p["cutoff_date"],
                "horizon": p["horizon"],
            }
        if tool == "compare_versions":
            return {
                "sku_group": p["sku_group"],
                "cutoff_a": p["cutoff_a"],
                "cutoff_b": p["cutoff_b"],
                "horizon": p["horizon"],
            }
        if tool == "get_overrides":
            return {"sku_group": p["sku_group"], "month": p["month"]}
        if tool == "get_promos":
            args = {"month": p["month"]}
            if self.rng.random() < 0.5:
                args["sku_group"] = p["sku_group"]
            return args
        if tool == "get_inventory":
            return {"sku_group": p["sku_group"], "date": p["date"]}
        if tool == "calc":
            return {"expression": p["expression"]}
        return {}

    def _build_gold_calls(self, intent, p: dict[str, Any]) -> list[dict[str, Any]]:
        if not intent["answerable"]:
            return []
        name = intent["name"]
        # same-tool, multiple-parameter intents emit one call per parameter set
        if name == "multi_month_promos":
            return [
                {"name": "get_promos", "args": {"month": p["month_a"], "sku_group": p["sku_group"]}},
                {"name": "get_promos", "args": {"month": p["month_b"], "sku_group": p["sku_group"]}},
            ]
        if name == "inventory_trend":
            return [
                {"name": "get_inventory", "args": {"sku_group": p["sku_group"], "date": p["date_a"]}},
                {"name": "get_inventory", "args": {"sku_group": p["sku_group"], "date": p["date_b"]}},
            ]
        return [
            {"name": tool, "args": self._tool_args(tool, p)}
            for tool in intent["tools"]
        ]

    # ------------------------------------------------------------------ one
    def generate(self) -> dict[str, Any]:
        category = self.rng.choices(
            list(CATEGORY_WEIGHTS.keys()),
            weights=list(CATEGORY_WEIGHTS.values()),
        )[0]
        if category == "answerable":
            candidates = [i for i in INTENTS if i["category"] in ("single", "multi")]
        else:
            candidates = [i for i in INTENTS if i["category"] == category]
        intent = self._pick(candidates)
        p = self._fill_params()
        question = intent["template"].format(**p)
        return {
            "question": question,
            "intent_id": intent["id"],
            "intent_name": intent["name"],
            "category": intent["category"],
            "answerable": intent["answerable"],
            "gold_tool_calls": self._build_gold_calls(intent, p),
            "params": p,
        }

    def generate_batch(self, n: int) -> list[dict[str, Any]]:
        return [self.generate() for _ in range(n)]


__all__ = ["QuestionGenerator"]
