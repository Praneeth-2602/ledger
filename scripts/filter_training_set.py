#!/usr/bin/env python3
"""Phase 2: filter the frozen train split by executing gold tool calls.

Reads data/splits/train.jsonl, executes every gold tool call against the
planning database, and keeps only examples whose gold calls all succeed.
Writes the kept examples to data/splits/train_filtered.jsonl and a filter
report to results/filter_report.json.

Usage:
    python3 scripts/filter_training_set.py
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from planner.tools import TOOL_FUNCS, connect  # noqa: E402


def _execute_gold_calls(conn, gold_calls):
    """Execute every gold call. Return (ok, outputs, reason)."""
    outputs = []
    for call in gold_calls:
        name = call["name"]
        args = call.get("args", {})
        try:
            out = TOOL_FUNCS[name](conn, **args)
        except Exception as exc:  # noqa: BLE001
            return False, outputs, f"exception:{name}:{exc}"
        if isinstance(out, dict) and out.get("error"):
            return False, outputs, f"tool_error:{name}:{out['error']}"
        outputs.append(out)
    return True, outputs, None


def main() -> None:
    train_path = os.path.join(ROOT, "data", "splits", "train.jsonl")
    out_path = os.path.join(ROOT, "data", "splits", "train_filtered.jsonl")
    report_path = os.path.join(ROOT, "results", "filter_report.json")

    conn = connect()
    kept, rejected = [], []
    reasons = Counter()

    with open(train_path) as f:
        examples = [json.loads(l) for l in f]

    total = len(examples)
    for ex in examples:
        gold = ex.get("gold_tool_calls") or []
        ok, _outputs, reason = _execute_gold_calls(conn, gold)
        if ok:
            kept.append(ex)
        else:
            rejected.append({**ex, "filter_reason": reason})
            reasons[reason] += 1

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(out_path, "w") as f:
        for ex in kept:
            f.write(json.dumps(ex) + "\n")

    report = {
        "total": total,
        "kept": len(kept),
        "rejected": len(rejected),
        "keep_rate": round(len(kept) / total, 4),
        "reasons": dict(reasons),
    }
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))
    print(f"Kept {len(kept)}/{total} -> {out_path}")
    print(f"Report -> {report_path}")


if __name__ == "__main__":
    main()
