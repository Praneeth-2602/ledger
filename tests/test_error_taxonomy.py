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


def test_taxonomy_built_from_eval_v2_not_v1():
    """Taxonomy must reflect SFT v2 results (schema_validity 1.0), not stale eval_v1.json (0.0)."""
    import json

    with open("results/error_taxonomy.json") as f:
        tax = json.load(f)
    # SFT v2 has schema_validity 1.0 for all slices
    for cat in ("single", "multi", "unanswerable", "ambiguous"):
        assert tax["per_slice"][cat]["schema_validity"] == 1.0
    # root_cause_hint must not claim schema_validity 0.0
    assert "schema_validity 0.0" not in tax["root_cause_hint"]
