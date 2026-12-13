"""Tests for prepare_sft_v2 script (Task 3)."""

from __future__ import annotations

import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)


def test_train_v2_has_expected_count():
    import json

    n = sum(1 for _ in open("data/sft/train_v2.jsonl"))
    assert n >= 1000
