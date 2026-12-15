"""Unit tests for the Planner Co-Pilot interaction event logger (spec section 7).

Appends one JSONL line per interaction and reads all events back.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
import sys
sys.path.insert(0, os.path.join(ROOT, "src"))

from planner.monitor import log_event, load_events  # noqa: E402


class MonitorTests(unittest.TestCase):
    def test_log_event_writes_section7_fields(self):
        path = os.path.join(tempfile.mkdtemp(), "events.jsonl")
        log_event({
            "request_id": "req-1",
            "timestamp": "2026-12-15T00:00:00Z",
            "model_version": "qwen2.5-3b-4bit+sft_v2",
            "question": "What is on_hand for SKU-G-01 on 2025-11-01?",
            "tool_calls": [{"name": "get_inventory", "args": {"sku_group": "SKU-G-01", "date": "2025-11-01"}}],
            "tool_errors": [],
            "final_answer": "on_hand 102",
            "grounding_check_result": True,
            "latency_ms": 450,
            "fallback_used": False,
            "user_feedback": None,
        }, path=path)
        events = load_events(path=path)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["request_id"], "req-1")
        self.assertTrue(events[0]["grounding_check_result"])
        self.assertFalse(events[0]["fallback_used"])


if __name__ == "__main__":
    unittest.main()
