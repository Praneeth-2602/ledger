#!/usr/bin/env python3
"""Phase 2: eval v1 -- run the SFT v1 adapter through the section-5 eval harness.

Loads mlx-community/Qwen2.5-3B-Instruct-4bit with the adapters/sft_v1 adapter,
generates tool calls + answers for dev and test, executes them against the
planning database, and reports overall and per-slice metrics to
results/eval_v1.json.

Usage:
    python3 scripts/eval_v1.py
"""
from __future__ import annotations

import importlib.util
import argparse
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from mlx_lm import generate, load  # noqa: E402
from planner.eval import (  # noqa: E402
    abstention_f1,
    execution_accuracy,
    numeric_faithfulness,
    schema_validity,
    tool_selection,
)
from planner.schemas import TOOL_SCHEMAS  # noqa: E402
from planner.tools import TOOL_FUNCS, connect  # noqa: E402

MODEL = "mlx-community/Qwen2.5-3B-Instruct-4bit"
ADAPTER_DIR = os.path.join(ROOT, "adapters", "sft_v1")

SYSTEM_PROMPT = (
    "You are a meticulous supply-planning assistant. Answer each question "
    "by calling the available tools. Output ONLY a JSON object with keys "
    '"tool_calls" (list of {{"name","args"}}) and "answer" (short explanation). '
    "If the question cannot be answered from the tools, output an empty "
    '"tool_calls" list and a refusal or clarification answer.\n\n'
    "Tools:\n{tools}"
)


def _load_rb_helpers():
    spec = importlib.util.spec_from_file_location(
        "run_baseline", os.path.join(ROOT, "scripts", "run_baseline.py")
    )
    rb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rb)
    return rb


def _execute(conn, calls):
    outs = []
    for c in calls:
        try:
            outs.append(TOOL_FUNCS[c["name"]](conn, **c.get("args", {})))
        except Exception as exc:  # noqa: BLE001
            outs.append({"tool": c.get("name"), "error": str(exc)})
    return outs


def _metrics(rs):
    return {
        "schema_validity": schema_validity(rs),
        "tool_selection": tool_selection(rs),
        "execution_accuracy": execution_accuracy(rs),
        "numeric_faithfulness": numeric_faithfulness(rs),
        "abstention_f1": abstention_f1(rs),
        "n": len(rs),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run section-5 eval for the SFT adapter.")
    parser.add_argument("--adapter", default=ADAPTER_DIR, help="Path to the LoRA adapter directory.")
    parser.add_argument("--out", default=os.path.join(ROOT, "results", "eval_v1.json"), help="Output JSON path.")
    args = parser.parse_args()
    rb = _load_rb_helpers()
    conn = connect()
    model, tokenizer = load(MODEL, adapter_path=args.adapter)

    records = []
    for split in ("dev", "test"):
        src = os.path.join(ROOT, "data", "splits", f"{split}.jsonl")
        with open(src) as f:
            examples = [json.loads(l) for l in f]
        for i, ex in enumerate(examples):
            system = SYSTEM_PROMPT.format(tools=json.dumps(TOOL_SCHEMAS, indent=2))
            messages = [
                {"role": "system", "content": system},
                {"role": "user", "content": f"Q: {ex['question']}\nA:"},
            ]
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            gen = generate(model, tokenizer, prompt=prompt, max_tokens=256, verbose=False)
            parsed = rb._parse_generation(gen)
            pred_calls = parsed.get("tool_calls", []) or []
            pred_answer = parsed.get("answer", "") or ""
            pred_outputs = _execute(conn, pred_calls)
            gold_calls = ex.get("gold_tool_calls") or []
            gold_outputs = _execute(conn, gold_calls)
            records.append({
                "question": ex["question"],
                "intent_id": ex["intent_id"],
                "category": ex["category"],
                "answerable": ex["answerable"],
                "split": split,
                "predicted_tool_calls": pred_calls,
                "tool_outputs": pred_outputs,
                "predicted_answer": pred_answer,
                "gold_tool_calls": gold_calls,
                "gold_tool_outputs": gold_outputs,
            })
            if (i + 1) % 50 == 0:
                print(f"  processed {i + 1} examples")

    overall = _metrics(records)
    per_slice = {}
    for cat in ("single", "multi", "unanswerable", "ambiguous"):
        sub = [r for r in records if r["category"] == cat]
        if sub:
            per_slice[cat] = _metrics(sub)
    per_split = {}
    for sp in ("dev", "test"):
        sub = [r for r in records if r["split"] == sp]
        if sub:
            per_split[sp] = _metrics(sub)

    report = {
        "model": MODEL,
        "adapter": args.adapter,
        "overall": overall,
        "per_slice": per_slice,
        "per_split": per_split,
    }
    out = args.out
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    print(f"Eval report -> {out}")


if __name__ == "__main__":
    main()
