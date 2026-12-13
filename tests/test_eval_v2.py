"""Tests for eval v2 checkpoint verification (Task 6)."""

from __future__ import annotations

import json


def test_eval_v2_meets_schema_validity_target():
    with open("results/eval_v2.json") as f:
        r = json.load(f)
    assert r["overall"]["schema_validity"] >= 0.95


def test_eval_v2_exec_accuracy_above_base():
    with open("results/eval_v2.json") as f:
        r = json.load(f)
    assert r["overall"]["execution_accuracy"] > 0.0
