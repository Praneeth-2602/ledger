"""Unit tests for the Planner Co-Pilot dashboard metrics and alert rules (spec section 7).

Computes per-1,000-answer rates from interaction events and checks alert
conditions: grounding failures >2%, validity <97%, fallback rate doubling,
drift score above threshold.
"""

from __future__ import annotations

import os
import sys
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from planner.dashboard import check_alerts, compute_metrics  # noqa: E402


class DashboardTests(unittest.TestCase):
    def test_compute_metrics_grounding_rate_per_1000(self):
        events = [
            {"grounding_check_result": True, "schema_valid": True, "execution_ok": True, "fallback_used": False, "latency_ms": 100, "tokens": 50, "category": "single"},
        ] * 999 + [
            {"grounding_check_result": False, "schema_valid": True, "execution_ok": True, "fallback_used": False, "latency_ms": 200, "tokens": 60, "category": "single"},
        ]  # 1000 events, 1 grounding failure -> 1 per 1000
        m = compute_metrics(events)
        self.assertEqual(m["numeric_grounding_failures_per_1000"], 1.0)
        self.assertEqual(m["schema_validity_rate"], 1.0)
        self.assertEqual(m["fallback_rate"], 0.0)

    def test_check_alerts_fires_on_high_grounding_failures(self):
        metrics = {"numeric_grounding_failures_per_1000": 30.0}  # > 2% -> 20 per 1000
        alerts = check_alerts(metrics, {})
        self.assertTrue(any("grounding" in a.lower() for a in alerts))


if __name__ == "__main__":
    unittest.main()
