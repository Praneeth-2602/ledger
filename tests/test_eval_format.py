"""Tests for eval generation parsing (Task 1 diagnostic)."""

from __future__ import annotations

import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from run_baseline import _parse_generation  # noqa: E402


def test_parse_generation_returns_tool_calls_on_json_output():
    result = _parse_generation(
        '{"tool_calls": [{"name": "get_forecast", "args": {"sku_group": "X", "cutoff_date": "2025-10-01", "horizon": 4}}], "answer": "forecast"}'
    )
    assert result["tool_calls"][0]["name"] == "get_forecast"


def test_parse_generation_handles_markdown_fences_and_nested_json():
    raw = (
        "Sure, here is the call:\n```json\n"
        '{"tool_calls": [{"name": "compare_versions", "args": {"sku_group": "SKU-G-01", "cutoff_a": "2025-10-01", "cutoff_b": "2025-11-01"}}]}\n'
        "```\n"
    )
    result = _parse_generation(raw)
    assert result["tool_calls"][0]["name"] == "compare_versions"
    assert result["tool_calls"][0]["args"]["sku_group"] == "SKU-G-01"
