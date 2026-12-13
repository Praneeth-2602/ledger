"""Unit tests for the Planner Co-Pilot tool library.

Builds a throwaway synthetic database (via scripts/build_db) and asserts each
tool returns well-typed, deterministic results against it.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from planner.schemas import TOOL_SCHEMAS, TOOL_NAMES  # noqa: E402
from planner.tools import connect, TOOL_FUNCS  # noqa: E402

# load scripts/build_db.py as a module
_BUILD_DB_PATH = os.path.join(ROOT, "scripts", "build_db.py")
_spec = importlib.util.spec_from_file_location("build_db", _BUILD_DB_PATH)
build_db = importlib.util.module_from_spec(_spec)  # type: ignore[arg-type]
_spec.loader.exec_module(build_db)  # type: ignore[union-attr]


class ToolTests(unittest.TestCase):
    DB_PATH = os.path.join(tempfile.mkdtemp(), "planner.duckdb")

    @classmethod
    def setUpClass(cls):
        build_db.build(cls.DB_PATH, seed=42)
        cls.conn = connect(cls.DB_PATH)

    def test_schemas_cover_all_six_tools(self):
        expected = {
            "get_forecast", "compare_versions", "get_overrides",
            "get_promos", "get_inventory", "calc",
        }
        self.assertEqual(set(TOOL_NAMES), expected)
        for name in expected:
            self.assertIn(name, TOOL_SCHEMAS)
            schema = TOOL_SCHEMAS[name]
            self.assertEqual(schema["name"], name)
            self.assertIsInstance(schema["description"], str)
            self.assertIn("parameters", schema)

    def test_get_forecast_returns_typed_rows(self):
        result = TOOL_FUNCS["get_forecast"](
            self.conn, sku_group="SKU-G-01", cutoff_date="2025-10-01", horizon=4
        )
        self.assertEqual(result["tool"], "get_forecast")
        self.assertEqual(result["sku_group"], "SKU-G-01")
        self.assertEqual(result["horizon"], 4)
        self.assertGreater(result["n"], 0)
        for row in result["rows"]:
            self.assertIn("model_name", row)
            self.assertIn("horizon_week", row)
            self.assertIn("forecast_qty", row)
            self.assertIsInstance(row["forecast_qty"], (int, float))

    def test_get_forecast_deterministic(self):
        a = TOOL_FUNCS["get_forecast"](
            self.conn, sku_group="SKU-G-05", cutoff_date="2025-11-01", horizon=4
        )
        b = TOOL_FUNCS["get_forecast"](
            self.conn, sku_group="SKU-G-05", cutoff_date="2025-11-01", horizon=4
        )
        self.assertEqual(a, b)

    def test_compare_versions_has_diff_and_pct(self):
        result = TOOL_FUNCS["compare_versions"](
            self.conn, sku_group="SKU-G-01", cutoff_a="2025-10-01",
            cutoff_b="2025-11-01", horizon=4,
        )
        self.assertEqual(result["tool"], "compare_versions")
        self.assertGreater(result["n"], 0)
        for row in result["rows"]:
            self.assertIn("diff", row)
            self.assertIn("pct_change", row)
            self.assertIsInstance(row["diff"], (int, float))

    def test_get_overrides(self):
        result = TOOL_FUNCS["get_overrides"](
            self.conn, sku_group="SKU-G-01", month="2025-11"
        )
        self.assertEqual(result["tool"], "get_overrides")
        self.assertEqual(result["month"], "2025-11")
        for row in result["rows"]:
            self.assertIn("override_qty", row)
            self.assertIn("reason", row)
            self.assertIn("planner_id", row)

    def test_get_promos_with_and_without_sku(self):
        all_promos = TOOL_FUNCS["get_promos"](self.conn, month="2025-11")
        self.assertEqual(all_promos["month"], "2025-11")
        self.assertIsInstance(all_promos["rows"], list)

        filtered = TOOL_FUNCS["get_promos"](
            self.conn, month="2025-11", sku_group="SKU-G-01"
        )
        self.assertEqual(filtered["sku_group"], "SKU-G-01")
        # filtered result must be a subset of the unfiltered one
        filtered_ids = {r["sku_group_id"] for r in filtered["rows"]}
        self.assertTrue(filtered_ids <= {"SKU-G-01"} or not filtered["rows"])

    def test_get_inventory_found_and_not_found(self):
        found = TOOL_FUNCS["get_inventory"](
            self.conn, sku_group="SKU-G-01", date="2025-01-01"
        )
        self.assertTrue(found["found"])
        self.assertIn("service_level", found["row"])
        self.assertIn("on_hand", found["row"])

        missing = TOOL_FUNCS["get_inventory"](
            self.conn, sku_group="SKU-G-99", date="2025-01-01"
        )
        self.assertFalse(missing["found"])
        self.assertIsNone(missing["row"])

    def test_calc_safe_expressions(self):
        result = TOOL_FUNCS["calc"](self.conn, expression="(120 - 95) / 120 * 100")
        self.assertIsNone(result.get("error"))
        self.assertIsNotNone(result.get("result"))
        self.assertAlmostEqual(result["result"], 20.8333, places=3)

    def test_calc_rejects_unsafe(self):
        result = TOOL_FUNCS["calc"](self.conn, expression="__import__('os')")
        self.assertIsNotNone(result.get("error"))
        self.assertIsNone(result.get("result"))


if __name__ == "__main__":
    unittest.main()
