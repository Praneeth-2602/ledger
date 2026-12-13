"""Tests for planner.eval metric functions (fixes for final-review findings C2, C3)."""

from __future__ import annotations

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from planner.eval import abstention_f1, numeric_faithfulness  # noqa: E402


def test_abstention_f1_tool_calls_with_empty_answer_not_false_positive():
    """Answerable question, model calls tools correctly but gives empty answer.

    Current bug: `not predicted_answer` is True for "" → pred_abstained=True → fp.
    Fix: abstention should only be based on tool_calls being empty, not answer text.
    """
    records = [
        {
            "answerable": True,
            "predicted_tool_calls": [{"name": "get_forecast", "args": {}}],
            "predicted_answer": "",
        },
        {
            "answerable": False,
            "predicted_tool_calls": [],
            "predicted_answer": "I can't answer that.",
        },
    ]
    # Fixed: tp=1, fp=0, fn=0 → precision=1.0, recall=1.0 → f1=1.0
    # Buggy: tp=1, fp=1, fn=0 → precision=0.5, recall=1.0 → f1≈0.667
    result = abstention_f1(records)
    assert result == 1.0, f"Expected 1.0, got {result}"


def test_abstention_f1_empty_tool_calls_with_answer_is_abstention():
    """Unanswerable question, model outputs empty tool_calls + refusal answer → tp."""
    records = [
        {
            "answerable": False,
            "predicted_tool_calls": [],
            "predicted_answer": "I can't determine this from available data.",
        },
    ]
    assert abstention_f1(records) == 1.0


def test_numeric_faithfulness_rejects_computed_aggregate_not_in_tool_output():
    """Answer contains a computed aggregate (688.76) not present in any tool output.

    This should NOT be faithful — the number must appear in tool/calc output.
    """
    records = [
        {
            "predicted_answer": "Total: 688.76 units",
            "tool_outputs": [{"forecast": 341.95}, {"forecast": 346.81}],
        },
    ]
    assert numeric_faithfulness(records) == 0.0


def test_numeric_faithfulness_accepts_number_in_tool_output():
    """Answer number that appears in tool output → faithful."""
    records = [
        {
            "predicted_answer": "Forecast: 341.95 units",
            "tool_outputs": [{"forecast": 341.95}],
        },
    ]
    assert numeric_faithfulness(records) == 1.0


def test_numeric_faithfulness_accepts_integer_tool_output():
    """Tool output with integer value; answer references it → faithful.

    _numbers_in_obj only collects isinstance(obj, float), missing ints.
    """
    records = [
        {
            "predicted_answer": "Count: 5",
            "tool_outputs": [{"count": 5}],
        },
    ]
    assert numeric_faithfulness(records) == 1.0


def test_train_sft_v2_max_seq_length_exceeds_longest_sequence():
    """max_seq_length must accommodate the longest training sequence.

    Training data has sequences up to 1535 tokens; 1024 causes silent truncation
    (reviewer finding I4). max_seq_length must be >= 2048 for safety margin.
    """
    with open("scripts/train_sft_v2.py") as f:
        content = f.read()
    import re
    match = re.search(r'"--max-seq-length",\s*"(\d+)"', content)
    assert match is not None, "--max-seq-length not found in train_sft_v2.py"
    max_seq = int(match.group(1))
    assert max_seq >= 2048, f"max_seq_length={max_seq} too small for 1535-token sequences"


def test_numeric_faithfulness_accepts_integer_tool_output():
    """Tool output with integer value; answer references it → faithful.

    _numbers_in_obj only collects isinstance(obj, float), missing ints.
    """
    records = [
        {
            "predicted_answer": "Count: 5",
            "tool_outputs": [{"count": 5}],
        },
    ]
    assert numeric_faithfulness(records) == 1.0
