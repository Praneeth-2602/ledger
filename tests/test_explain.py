"""Unit tests for planner.explain (provenance tracing, rubric, calibration)."""

from __future__ import annotations

import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from planner.explain import (  # noqa: E402
    calibrate_judge,
    score_record_rubric,
    trace_numbers,
)


def test_trace_numbers_maps_exact_source_paths():
    calls = [{"name": "compare_versions", "args": {}}]
    outputs = [{"rows": [{"model_name": "naive", "qty_a": 155.63, "qty_b": 165.44, "pct_change": 6.3}]}]
    answer = "naive moved from 155.63 to 165.44 (6.3%)."
    traced = trace_numbers(answer, calls, outputs)
    assert len(traced) == 3
    assert all(t["grounded"] for t in traced)
    assert any("qty_a" in s for s in traced[0]["sources"])
    assert any("pct_change" in s for s in traced[2]["sources"])


def test_trace_numbers_flags_ungrounded_value():
    traced = trace_numbers("Total is 999.99.", [{"name": "calc", "args": {}}], [{"result": 42}])
    assert len(traced) == 1
    assert traced[0]["grounded"] is False
    assert traced[0]["sources"] == []


def test_score_record_rubric_perfect_grounded_answer():
    rec = {
        "answerable": True,
        "predicted_tool_calls": [{"name": "calc", "args": {"expression": "58 * 45"}}],
        "gold_tool_calls": [{"name": "calc", "args": {"expression": "58 * 45"}}],
        "tool_outputs": [{"tool": "calc", "result": 2610}],
        "predicted_answer": "Calculation result: 2610.",
    }
    res = score_record_rubric(rec)
    assert res["score"] == 5.0
    assert res["ungrounded_numbers"] == []


def test_calibrate_judge_perfect_correlation():
    cal = calibrate_judge([1, 2, 3, 4, 5], [1, 2, 3, 4, 5])
    assert cal["mae"] == 0.0
    assert cal["pearson_r"] == 1.0
    assert cal["exact_match"] == 1.0
    assert cal["within_1"] == 1.0
