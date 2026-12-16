"""Tests for the drift replay script (spec section 6, Phase 4).

Verifies that results/drift_replay.json exists with per-slice metrics
comparing the schema-shifted set against the frozen test split, and that
results/drift_alert_timeline.json exists with per-window metrics and alert
first-fire indices.
"""

from __future__ import annotations

import json
import os
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


class DriftReplayTests(unittest.TestCase):
    def test_drift_replay_has_schema_shift_metrics(self):
        path = os.path.join(ROOT, "results", "drift_replay.json")
        self.assertTrue(os.path.exists(path), "results/drift_replay.json not produced")
        with open(path) as f:
            r = json.load(f)
        self.assertIn("schema_shifted", r)
        self.assertIn("execution_accuracy", r["schema_shifted"])
        self.assertIn("frozen_test", r)

    def test_drift_alert_timeline_has_per_window_metrics(self):
        path = os.path.join(ROOT, "results", "drift_alert_timeline.json")
        self.assertTrue(
            os.path.exists(path), "results/drift_alert_timeline.json not produced"
        )
        with open(path) as f:
            tl = json.load(f)
        self.assertIn("windows", tl)
        self.assertIn("alert_first_fire", tl)
        self.assertIsInstance(tl["windows"], list)
        if tl["windows"]:
            w = tl["windows"][0]
            for field in ("window_start", "window_end", "metrics"):
                self.assertIn(field, w)
        self.assertIsInstance(tl["alert_first_fire"], dict)


if __name__ == "__main__":
    unittest.main()
