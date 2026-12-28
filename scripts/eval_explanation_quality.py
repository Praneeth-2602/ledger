#!/usr/bin/env python3
"""Score explanation quality & export a 50-example hand-calibration sample.

Runs the deterministic explainability rubric (src/planner/explain.py) over the
locked SFT v3 test and schema-shifted records, compares against any available
baseline records, writes results/explanation_quality_v3.json, and creates
data/judge_calibration_sample.jsonl (50 stratified examples ready for hand
rating per spec section 5: "calibrated against 50-100 hand ratings").

If --hand-ratings PATH is provided (JSONL with {"index", "hand_score"}), it
also computes judge-vs-human calibration stats (Pearson r, MAE, +/-1 agreement).

Usage:
    python3 scripts/eval_explanation_quality.py
    python3 scripts/eval_explanation_quality.py --hand-ratings data/judge_calibration_sample.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from planner.explain import (  # noqa: E402
    calibrate_judge,
    score_record_rubric,
    summarize_explanation_quality,
)


def _by_slice(records: list[dict]) -> dict:
    out = {}
    for cat in ("single", "multi", "unanswerable", "ambiguous"):
        sub = [r for r in records if r.get("category") == cat]
        if sub:
            out[cat] = summarize_explanation_quality(sub)
    return out


def _export_calibration_sample(records: list[dict], out_path: str, n: int = 50) -> None:
    rng = random.Random(42)
    by_cat: dict[str, list[tuple[int, dict]]] = {}
    for idx, r in enumerate(records):
        by_cat.setdefault(r.get("category", "other"), []).append((idx, r))
    # Stratified draw proportional to slice size, minimum 5 per slice
    sample: list[tuple[int, dict]] = []
    for cat, items in sorted(by_cat.items()):
        quota = max(5, round(n * len(items) / max(len(records), 1)))
        sample.extend(rng.sample(items, min(quota, len(items))))
    sample = sample[:n]

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        for idx, r in sample:
            rubric = score_record_rubric(r)
            f.write(
                json.dumps(
                    {
                        "index": idx,
                        "category": r.get("category"),
                        "question": r.get("question"),
                        "predicted_tool_calls": r.get("predicted_tool_calls"),
                        "predicted_answer": r.get("predicted_answer"),
                        "judge_score": rubric["score"],
                        "breakdown": rubric["breakdown"],
                        "ungrounded_numbers": rubric["ungrounded_numbers"],
                        "hand_score": None,  # fill 1-5 to calibrate judge
                    }
                )
                + "\n"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Score explanation quality & export calibration sample.")
    parser.add_argument(
        "--test-records",
        default=os.path.join(ROOT, "results", "eval_v3_test_full_test_records.json"),
    )
    parser.add_argument(
        "--shifted-records",
        default=os.path.join(ROOT, "results", "eval_v3_shifted_full_schema_shifted_test_records.json"),
    )
    parser.add_argument(
        "--out",
        default=os.path.join(ROOT, "results", "explanation_quality_v3.json"),
    )
    parser.add_argument(
        "--calibration-out",
        default=os.path.join(ROOT, "data", "judge_calibration_sample.jsonl"),
    )
    parser.add_argument(
        "--hand-ratings",
        default=None,
        help="Optional JSONL with judge_score and hand_score fields to compute calibration.",
    )
    args = parser.parse_args()

    with open(args.test_records) as f:
        test_recs = json.load(f)
    with open(args.shifted_records) as f:
        shifted_recs = json.load(f)

    report = {
        "scorer": "rubric_v1 (grounding 0-2, tool_fit 0-1.5, clarity 0-1, abstention_fit 0-0.5)",
        "scale": "1.0 - 5.0",
        "test": {
            "overall": summarize_explanation_quality(test_recs),
            "per_slice": _by_slice(test_recs),
        },
        "schema_shifted_test": {
            "overall": summarize_explanation_quality(shifted_recs),
            "per_slice": _by_slice(shifted_recs),
        },
    }

    if args.hand_ratings and os.path.exists(args.hand_ratings):
        j_scores, h_scores = [], []
        with open(args.hand_ratings) as f:
            for line in f:
                row = json.loads(line)
                if row.get("hand_score") is not None and row.get("judge_score") is not None:
                    j_scores.append(float(row["judge_score"]))
                    h_scores.append(float(row["hand_score"]))
        report["calibration"] = calibrate_judge(j_scores, h_scores)
    else:
        _export_calibration_sample(test_recs, args.calibration_out, n=50)
        report["calibration_sample"] = args.calibration_out
        report["calibration"] = None

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
