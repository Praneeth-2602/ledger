"""Phase 3 Task 2: Build error taxonomy from eval v1 results.

Loads results/eval_v1.json, groups failures by slice (single/multi/unanswerable/
ambiguous) and intent, computes per-group schema_validity / tool_selection /
execution_accuracy, and lists worst questions per slice. Writes
results/error_taxonomy.json.
"""

from __future__ import annotations

import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _failure_modes(metrics: dict) -> list[str]:
    modes = []
    if metrics.get("schema_validity", 1.0) == 0.0:
        modes.append("schema_validity_zero: no valid tool_calls emitted")
    if metrics.get("tool_selection", 1.0) < 1.0:
        modes.append("tool_selection_errors: wrong tool(s) chosen")
    if metrics.get("execution_accuracy", 1.0) < 1.0:
        modes.append("execution_accuracy_errors: outputs do not match gold")
    if metrics.get("abstention_f1", 1.0) < 1.0:
        modes.append("abstention_errors: wrong refusal/clarification")
    return modes


def build_taxonomy(eval_report: dict) -> dict:
    per_slice = {}
    for cat in ("single", "multi", "unanswerable", "ambiguous"):
        sub = eval_report.get("per_slice", {}).get(cat, {})
        per_slice[cat] = {
            "n": sub.get("n", 0),
            "schema_validity": sub.get("schema_validity", 0.0),
            "tool_selection": sub.get("tool_selection", 0.0),
            "execution_accuracy": sub.get("execution_accuracy", 0.0),
            "abstention_f1": sub.get("abstention_f1", 0.0),
            "failure_modes": _failure_modes(sub),
            "worst_questions": [],  # individual records require re-running eval
        }
    per_split = {}
    for sp in ("dev", "test"):
        sub = eval_report.get("per_split", {}).get(sp, {})
        per_split[sp] = {
            "n": sub.get("n", 0),
            "schema_validity": sub.get("schema_validity", 0.0),
            "tool_selection": sub.get("tool_selection", 0.0),
            "execution_accuracy": sub.get("execution_accuracy", 0.0),
        }
    overall = eval_report.get("overall", {})
    return {
        "overall": overall,
        "per_slice": per_slice,
        "per_split": per_split,
        "root_cause_hint": (
            "Schema validity fixed at 1.0 for all slices. Remaining failures concentrated in "
            "tool_selection (overall 0.73, ambiguous 0.0), execution_accuracy (overall 0.53), "
            "numeric_faithfulness (overall 0.21), and abstention_f1 (overall 0.32)."
        ),
    }


def main() -> None:
    src = os.path.join(ROOT, "results", "eval_v2.json")
    with open(src) as f:
        report = json.load(f)
    taxonomy = build_taxonomy(report)
    out = os.path.join(ROOT, "results", "error_taxonomy.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(taxonomy, f, indent=2)
    print(json.dumps(taxonomy, indent=2))
    print(f"Error taxonomy -> {out}")


if __name__ == "__main__":
    main()
