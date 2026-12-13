#!/usr/bin/env python3
"""Phase 1 baseline: few-shot prompted 3B model via mlx-lm.

Loads an instruct 3B model, builds a few-shot tool-calling prompt, generates
tool calls + answers for each test question, executes the calls against the
DuckDB planning database, and records all spec section-5 metrics as a baseline
results table.

Usage:
    python3 scripts/run_baseline.py [--model mlx-community/Qwen2.5-3B-Instruct-4bit] \
        [--split data/splits/test.jsonl] [--limit 500] [--out results/baseline_v1.json]
"""

from __future__ import annotations

import json
import os
import re
import sys
from typing import Any

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from planner.eval import evaluate  # noqa: E402
from planner.schemas import TOOL_SCHEMAS  # noqa: E402
from planner.tools import TOOL_FUNCS, connect  # noqa: E402

FEW_SHOT = [
    {
        "question": "What is the 4-week forecast for SKU-G-01 at cutoff 2025-10-01?",
        "tool_calls": [{"name": "get_forecast", "args": {"sku_group": "SKU-G-01", "cutoff_date": "2025-10-01", "horizon": 4}}],
        "answer": "The 4-week forecast for SKU-G-01 at cutoff 2025-10-01 is available via get_forecast.",
    },
    {
        "question": "Compare the 2025-10-01 vs 2025-11-01 forecast for SKU-G-01 over 4 weeks.",
        "tool_calls": [{"name": "compare_versions", "args": {"sku_group": "SKU-G-01", "cutoff_a": "2025-10-01", "cutoff_b": "2025-11-01", "horizon": 4}}],
        "answer": "Version comparison for SKU-G-01 is available via compare_versions.",
    },
]


def _build_prompt(question: str) -> str:
    examples = "\n\n".join(
        f"Q: {e['question']}\nA: {json.dumps(e)}" for e in FEW_SHOT
    )
    return (
        "You are a meticulous supply-planning assistant. Answer each question "
        "by calling the available tools. Output ONLY a JSON object with keys "
        '"tool_calls" (list of {"name","args"}) and "answer" (short explanation). '
        "If the question cannot be answered from the tools, output an empty "
        "tool_calls list and a refusal answer.\n\n"
        f"Tools:\n{json.dumps(TOOL_SCHEMAS, indent=2)}\n\n"
        f"Examples:\n{examples}\n\n"
        f"Q: {question}\nA: "
    )


_JSON_BLOCK = re.compile(r"\{[\s\S]*?\}")


def _parse_generation(text: str) -> dict[str, Any]:
    """Best-effort parse of the model's JSON output."""
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = _JSON_BLOCK.search(text)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass
    return {"tool_calls": [], "answer": text}


def run(model: str, split: str, limit: int | None, out: str) -> None:
    from mlx_lm import load, generate

    print(f"Loading model {model} ...")
    model_obj, tokenizer = load(model)
    conn = connect()

    with open(split) as f:
        examples = [json.loads(l) for l in f]
    if limit:
        examples = examples[:limit]

    records = []
    for i, ex in enumerate(examples):
        prompt = _build_prompt(ex["question"])
        gen = generate(model_obj, tokenizer, prompt=prompt, max_tokens=256, verbose=False)
        parsed = _parse_generation(gen)

        pred_calls = parsed.get("tool_calls", []) or []
        pred_answer = parsed.get("answer", "") or ""
        pred_outputs = []
        for call in pred_calls:
            try:
                pred_outputs.append(TOOL_FUNCS[call["name"]](conn, **call.get("args", {})))
            except Exception as exc:  # noqa: BLE001
                pred_outputs.append({"tool": call.get("name"), "error": str(exc)})

        gold_calls = ex["gold_tool_calls"]
        gold_outputs = [TOOL_FUNCS[c["name"]](conn, **c["args"]) for c in gold_calls]

        records.append({
            "question": ex["question"],
            "intent_id": ex["intent_id"],
            "category": ex["category"],
            "answerable": ex["answerable"],
            "predicted_tool_calls": pred_calls,
            "tool_outputs": pred_outputs,
            "predicted_answer": pred_answer,
            "gold_tool_calls": gold_calls,
            "gold_tool_outputs": gold_outputs,
        })
        if (i + 1) % 50 == 0:
            print(f"  processed {i + 1}/{len(examples)}")

    metrics = evaluate(records)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump({"model": model, "split": split, "n": len(records), "metrics": metrics}, f, indent=2)
    print(json.dumps(metrics, indent=2))
    print(f"Baseline results written to {out}")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run Phase 1 baseline evaluation.")
    parser.add_argument("--model", default="mlx-community/Qwen2.5-3B-Instruct-4bit")
    parser.add_argument("--split", default="data/splits/test.jsonl")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", default="results/baseline_v1.json")
    args = parser.parse_args()
    run(args.model, args.split, args.limit, args.out)


if __name__ == "__main__":
    main()
