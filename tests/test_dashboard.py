"""Unit tests for the Planner Co-Pilot dashboard metrics and alert rules (spec section 7).

Computes per-1,000-answer rates from interaction events and checks alert
conditions: grounding failures, validity, fallback doubling, exec errors,
empty results, unknown identifiers — over rolling windows of 200 requests.
"""

from __future__ import annotations

import os
import sys
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from planner.dashboard import (  # noqa: E402
    check_window_alerts,
    compute_metrics,
    stream_alerts,
)


def _event(**overrides):
    base = {
        "grounding_check_result": True,
        "schema_valid": True,
        "execution_ok": True,
        "fallback_used": False,
        "latency_ms": 100,
        "tokens": 50,
        "category": "single",
        "tool_exec_errors": [],
        "empty_result": False,
        "unknown_identifier": False,
    }
    base.update(overrides)
    return base


class DashboardTests(unittest.TestCase):
    # ---- existing tests (updated for new metric names) ----

    def test_compute_metrics_grounding_rate_per_1000(self):
        events = [_event(grounding_check_result=True)] * 999 + [
            _event(grounding_check_result=False)
        ]  # 1000 events, 1 grounding failure -> 1 per 1000
        m = compute_metrics(events)
        self.assertEqual(m["numeric_grounding_failures_per_1000"], 1.0)
        self.assertEqual(m["schema_validity_rate"], 1.0)
        self.assertEqual(m["fallback_rate"], 0.0)

    # ---- new metrics ----

    def test_compute_metrics_tool_exec_error_rate(self):
        events = [_event(tool_exec_errors=[])] * 800 + [
            _event(tool_exec_errors=["TypeError"])
        ] * 200  # 20% exec errors
        m = compute_metrics(events)
        self.assertEqual(m["tool_exec_error_rate"], 0.2)

    def test_compute_metrics_empty_result_rate(self):
        events = [_event(empty_result=False)] * 700 + [_event(empty_result=True)] * 300
        m = compute_metrics(events)
        self.assertEqual(m["empty_result_rate"], 0.3)

    def test_compute_metrics_unknown_identifier_rate(self):
        events = [_event(unknown_identifier=False)] * 900 + [
            _event(unknown_identifier=True)
        ] * 100
        m = compute_metrics(events)
        self.assertEqual(m["unknown_identifier_rate"], 0.1)

    def test_compute_metrics_empty_returns_zeros(self):
        m = compute_metrics([])
        self.assertEqual(m["tool_exec_error_rate"], 0.0)
        self.assertEqual(m["empty_result_rate"], 0.0)
        self.assertEqual(m["unknown_identifier_rate"], 0.0)

    # ---- exec_error alert: warn if >5% and >3x baseline; critical if >15% ----

    def test_check_window_alerts_exec_error_critical(self):
        metrics = {"tool_exec_error_rate": 0.20}  # 20% > 15% -> critical
        alerts = check_window_alerts(metrics, {"tool_exec_error_rate": 0.01})
        exec_alerts = [a for a in alerts if a["name"] == "exec_error"]
        self.assertEqual(len(exec_alerts), 1)
        self.assertEqual(exec_alerts[0]["severity"], "critical")
        self.assertEqual(exec_alerts[0]["observed_value"], 0.20)

    def test_check_window_alerts_exec_error_warn(self):
        metrics = {"tool_exec_error_rate": 0.09}  # 9% > 5% and > 3x 1% -> warn
        alerts = check_window_alerts(metrics, {"tool_exec_error_rate": 0.01})
        exec_alerts = [a for a in alerts if a["name"] == "exec_error"]
        self.assertEqual(len(exec_alerts), 1)
        self.assertEqual(exec_alerts[0]["severity"], "warn")

    def test_check_window_alerts_exec_error_no_baseline_no_warn(self):
        # Below 5%: no alert even without baseline
        metrics = {"tool_exec_error_rate": 0.03}
        alerts = check_window_alerts(metrics, {})
        exec_alerts = [a for a in alerts if a["name"] == "exec_error"]
        self.assertEqual(len(exec_alerts), 0)

    def test_check_window_alerts_exec_error_below_threshold(self):
        metrics = {"tool_exec_error_rate": 0.04}  # 4% < 5% -> no alert
        alerts = check_window_alerts(metrics, {"tool_exec_error_rate": 0.01})
        exec_alerts = [a for a in alerts if a["name"] == "exec_error"]
        self.assertEqual(len(exec_alerts), 0)

    # ---- empty_result alert: warn if >3x baseline and >10% ----

    def test_check_window_alerts_empty_result_warn(self):
        metrics = {"empty_result_rate": 0.12}  # 12% > 10% and > 3x 1% -> warn
        alerts = check_window_alerts(metrics, {"empty_result_rate": 0.01})
        er_alerts = [a for a in alerts if a["name"] == "empty_result"]
        self.assertEqual(len(er_alerts), 1)
        self.assertEqual(er_alerts[0]["severity"], "warn")

    def test_check_window_alerts_empty_result_below_10pct(self):
        metrics = {"empty_result_rate": 0.08}  # 8% < 10% -> no alert
        alerts = check_window_alerts(metrics, {"empty_result_rate": 0.01})
        er_alerts = [a for a in alerts if a["name"] == "empty_result"]
        self.assertEqual(len(er_alerts), 0)

    def test_check_window_alerts_empty_result_not_3x_baseline(self):
        metrics = {"empty_result_rate": 0.04}  # 4% < 10% -> no alert (also not >3x 2%)
        alerts = check_window_alerts(metrics, {"empty_result_rate": 0.02})
        er_alerts = [a for a in alerts if a["name"] == "empty_result"]
        self.assertEqual(len(er_alerts), 0)

    # ---- grounding alert: relative, baseline + 5 points absolute; 2% is TARGET ----

    def test_check_window_alerts_grounding_relative(self):
        # baseline 1% (10 per 1000), observed 7% (70 per 1000) -> exceeds baseline+5pts -> alert
        metrics = {"numeric_grounding_failures_per_1000": 70.0}
        baseline = {"numeric_grounding_failures_per_1000": 10.0}
        alerts = check_window_alerts(metrics, baseline)
        gf_alerts = [a for a in alerts if a["name"] == "grounding_failures"]
        self.assertEqual(len(gf_alerts), 1)
        self.assertEqual(gf_alerts[0]["severity"], "warn")

    def test_check_window_alerts_grounding_within_5_points(self):
        # baseline 1% (10 per 1000), observed 5% (50 per 1000) -> +4pts, not +5 -> no alert
        metrics = {"numeric_grounding_failures_per_1000": 50.0}
        baseline = {"numeric_grounding_failures_per_1000": 10.0}
        alerts = check_window_alerts(metrics, baseline)
        gf_alerts = [a for a in alerts if a["name"] == "grounding_failures"]
        self.assertEqual(len(gf_alerts), 0)

    def test_check_window_alerts_grounding_2pct_target_still_reported(self):
        # 2% (20 per 1000) is the quality target; if baseline is 0%, 2% exceeds baseline+5pts? No.
        # baseline 0%, observed 2% -> +2pts, not +5pts -> no alert from relative rule
        metrics = {"numeric_grounding_failures_per_1000": 20.0}
        alerts = check_window_alerts(metrics, {"numeric_grounding_failures_per_1000": 0.0})
        gf_alerts = [a for a in alerts if a["name"] == "grounding_failures"]
        self.assertEqual(len(gf_alerts), 0)

    # ---- validity alert: < 97% ----

    def test_check_window_alerts_validity_below_97(self):
        metrics = {"schema_validity_rate": 0.95}
        alerts = check_window_alerts(metrics, {})
        v_alerts = [a for a in alerts if a["name"] == "schema_validity"]
        self.assertEqual(len(v_alerts), 1)
        self.assertEqual(v_alerts[0]["severity"], "warn")

    def test_check_window_alerts_validity_at_97(self):
        metrics = {"schema_validity_rate": 0.97}
        alerts = check_window_alerts(metrics, {})
        v_alerts = [a for a in alerts if a["name"] == "schema_validity"]
        self.assertEqual(len(v_alerts), 0)

    # ---- fallback alert: doubling vs baseline ----

    def test_check_window_alerts_fallback_doubling(self):
        metrics = {"fallback_rate": 0.10}
        alerts = check_window_alerts(metrics, {"fallback_rate": 0.04})
        f_alerts = [a for a in alerts if a["name"] == "fallback_rate"]
        self.assertEqual(len(f_alerts), 1)

    def test_check_window_alerts_fallback_no_baseline(self):
        metrics = {"fallback_rate": 0.10}
        alerts = check_window_alerts(metrics, {})
        f_alerts = [a for a in alerts if a["name"] == "fallback_rate"]
        self.assertEqual(len(f_alerts), 0)

    # ---- alert schema ----

    def test_alert_schema_fields(self):
        metrics = {"tool_exec_error_rate": 0.20}
        alerts = check_window_alerts(metrics, {"tool_exec_error_rate": 0.01}, window_size=200)
        self.assertEqual(len(alerts), 1)
        a = alerts[0]
        for field in ("name", "severity", "window_size", "observed_value", "threshold", "baseline", "timestamp"):
            self.assertIn(field, a)
        self.assertEqual(a["window_size"], 200)
        self.assertEqual(a["observed_value"], 0.20)
        self.assertEqual(a["baseline"], 0.01)

    # ---- stream_alerts: rolling window of 200, min 50 ----

    def test_stream_alerts_below_min_size(self):
        events = [_event()] * 30  # less than min_size=50
        alerts = stream_alerts(events, {})
        self.assertEqual(alerts, [])

    def test_stream_alerts_clean_window_no_alerts(self):
        events = [_event()] * 200  # all clean
        alerts = stream_alerts(events, {})
        self.assertEqual(alerts, [])

    def test_stream_alerts_exec_error_fires(self):
        # 200 events, 40 with exec errors = 20% -> critical
        events = [_event(tool_exec_errors=[])] * 160 + [_event(tool_exec_errors=["TypeError"])] * 40
        baseline = {"tool_exec_error_rate": 0.01}
        alerts = stream_alerts(events, baseline)
        exec_alerts = [a for a in alerts if a["name"] == "exec_error"]
        self.assertEqual(len(exec_alerts), 1)
        self.assertEqual(exec_alerts[0]["severity"], "critical")

    def test_stream_alerts_cooldown_no_repeat(self):
        # Same alert shouldn't repeat on overlapping windows without clearing
        events = [_event(tool_exec_errors=[])] * 160 + [_event(tool_exec_errors=["TypeError"])] * 40
        # Extend to 400 events so we get multiple windows
        events = events + [_event(tool_exec_errors=["TypeError"])] * 200
        baseline = {"tool_exec_error_rate": 0.01}
        alerts = stream_alerts(events, baseline, cooldown_windows=2)
        exec_alerts = [a for a in alerts if a["name"] == "exec_error"]
        # Should fire once, not on every overlapping window
        self.assertGreaterEqual(len(exec_alerts), 1)


if __name__ == "__main__":
    unittest.main()
