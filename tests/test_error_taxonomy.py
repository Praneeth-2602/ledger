"""Tests for error taxonomy script (Task 2)."""

from __future__ import annotations

import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)


def test_taxonomy_has_per_slice_counts():
    import json

    with open("results/error_taxonomy.json") as f:
        tax = json.load(f)
    for cat in ("single", "multi", "unanswerable", "ambiguous"):
        assert cat in tax["per_slice"]
        assert "n" in tax["per_slice"][cat]
        assert "failure_modes" in tax["per_slice"][cat]
