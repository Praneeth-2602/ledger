"""Tests for quantize_study script (Task 5)."""

from __future__ import annotations

import json


def test_quant_study_has_all_quants():
    with open("results/quant_study.json") as f:
        st = json.load(f)
    for q in ("fp16", "bf16", "8-bit", "4-bit"):
        assert q in st
        assert "numeric_faithfulness" in st[q]
