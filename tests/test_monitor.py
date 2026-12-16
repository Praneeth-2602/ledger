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

from planner.monitor import log_event, load_events, schema_fingerprint  # noqa: E402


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

    def test_event_carries_new_drift_fields(self):
        path = os.path.join(tempfile.mkdtemp(), "events.jsonl")
        log_event({
            "request_id": "req-2",
            "timestamp": "2026-12-15T00:01:00Z",
            "model_version": "qwen2.5-3b-4bit+sft_v2",
            "question": "What is on_hand for SKU-G-01 on 2025-11-01?",
            "tool_calls": [{"name": "get_inventory", "args": {"sku_group": "SKU-G-01", "date": "2025-11-01"}}],
            "tool_errors": [],
            "tool_exec_errors": ["TypeError"],
            "empty_result": True,
            "schema_fingerprint": "abc123",
            "final_answer": "on_hand 102",
            "grounding_check_result": True,
            "latency_ms": 450,
            "fallback_used": False,
            "user_feedback": None,
        }, path=path)
        events = load_events(path=path)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["tool_exec_errors"], ["TypeError"])
        self.assertTrue(events[0]["empty_result"])
        self.assertEqual(events[0]["schema_fingerprint"], "abc123")

    def test_schema_fingerprint_returns_consistent_hash(self):
        from planner.tools import connect  # noqa: E402
        conn = connect()
        fp1 = schema_fingerprint(conn)
        fp2 = schema_fingerprint(conn)
        self.assertIsInstance(fp1, str)
        self.assertGreater(len(fp1), 0)
        self.assertEqual(fp1, fp2)


if __name__ == "__main__":
    unittest.main()
