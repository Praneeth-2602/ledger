#!/usr/bin/env python3
"""Generate frozen train / dev / test (+ schema-shifted test) splits.

Produces the spec section 4 splits (~8000 train, ~500 dev, ~500 test, ~300
schema-shifted test) as JSONL under data/splits/. Each line is a generated
question with its gold tool calls (from code, deterministic).

Usage:
    python3 scripts/generate_splits.py [--out data/splits] [--seed 42]
"""

from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from planner.generator import QuestionGenerator  # noqa: E402

SIZES = {"train": 8000, "dev": 500, "test": 500, "schema_shifted_test": 300}

# Renamed argument keys simulating a renamed schema (schema-shift robustness).
SHIFT_MAP = {
    "sku_group": "sku_id",
    "cutoff_date": "forecast_as_of",
    "cutoff_a": "as_of_a",
    "cutoff_b": "as_of_b",
    "month": "period",
    "date": "as_of_date",
    "horizon": "weeks",
    "expression": "expr",
}


def shift_args(args: dict) -> dict:
    return {SHIFT_MAP.get(k, k): v for k, v in args.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate frozen eval splits.")
    parser.add_argument("--out", default="data/splits")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    gen = QuestionGenerator(seed=args.seed)
    all_examples = gen.generate_batch(sum(SIZES.values()))

    idx = 0
    for split, size in SIZES.items():
        chunk = all_examples[idx : idx + size]
        idx += size
        path = os.path.join(args.out, f"{split}.jsonl")
        with open(path, "w") as f:
            for ex in chunk:
                record = {
                    "question": ex["question"],
                    "intent_id": ex["intent_id"],
                    "intent_name": ex["intent_name"],
                    "category": ex["category"],
                    "answerable": ex["answerable"],
                    "gold_tool_calls": ex["gold_tool_calls"],
                }
                if split == "schema_shifted_test":
                    # simulate renamed schema in the gold calls
                    for call in record["gold_tool_calls"]:
                        call["args"] = shift_args(call["args"])
                f.write(json.dumps(record) + "\n")
        print(f"wrote {split}: {len(chunk)} examples -> {path}")


if __name__ == "__main__":
    main()
