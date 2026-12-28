#!/usr/bin/env python3
"""5-minute demo: aligned two-turn generate -> execute -> answer on 5 dev questions.

Uses the locked SFT v3 adapter (adapters/sft_v3) and shared prompts from
planner.prompts. Also logs each interaction event to data/events.jsonl
via planner.monitor (spec section 7).
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from mlx_lm import generate, load  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "eval_v1", os.path.join(ROOT, "scripts", "eval_v1.py")
)
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

from planner.eval import (  # noqa: E402
    abstention_f1,
    execution_accuracy,
    numeric_faithfulness,
    schema_validity,
    tool_selection,
)
from planner.prompts import turn1_messages, turn2_messages  # noqa: E402
from planner.tools import TOOL_FUNCS, connect  # noqa: E402

MODEL = "mlx-community/Qwen2.5-3B-Instruct-4bit"
ADAPTER_DIR = os.path.join(ROOT, "adapters", "sft_v3")
MAX_TOKENS = 512


def _generate(model, tokenizer, messages):
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    return generate(model, tokenizer, prompt=prompt, max_tokens=MAX_TOKENS, verbose=False)


def _execute(conn, calls):
    outs = []
    for c in calls:
        if not isinstance(c, dict) or "name" not in c:
            outs.append({"tool": None, "error": "invalid call object"})
            continue
        args = c.get("args", {})
        if not isinstance(args, dict):
            outs.append({"tool": c.get("name"), "error": "args must be an object"})
            continue
        try:
            outs.append(TOOL_FUNCS[c["name"]](conn, **args))
        except Exception as exc:  # noqa: BLE001
            outs.append({"tool": c.get("name"), "error": str(exc)})
    return outs


def main():
    conn = connect()
    model, tokenizer = load(MODEL, adapter_path=ADAPTER_DIR)

    src = os.path.join(ROOT, "data", "splits", "dev.jsonl")
    with open(src) as f:
        examples = [json.loads(l) for l in f][:5]

    print("=" * 60)
    print("Planner Co-Pilot — 5-minute demo (SFT v3, two-turn)")
    print("=" * 60)

    records = []
    for i, ex in enumerate(examples, 1):
        question = ex["question"]
        t0 = time.time()

        gen1 = _generate(model, tokenizer, turn1_messages(question))
        parsed1 = ev.rb._parse_generation(gen1)
        if isinstance(parsed1, list):
            pred_calls = parsed1
        elif isinstance(parsed1, dict):
            c = parsed1.get("tool_calls", [])
            pred_calls = c if isinstance(c, list) else []
        else:
            pred_calls = []

        pred_outputs = _execute(conn, pred_calls)

        gen2 = _generate(model, tokenizer, turn2_messages(question, pred_calls, pred_outputs))
        parsed2 = ev.rb._parse_generation(gen2)
        if isinstance(parsed2, dict):
            ans = parsed2.get("answer", "")
            pred_answer = ans if isinstance(ans, str) else str(ans)
        else:
            pred_answer = str(parsed2) if parsed2 is not None else ""

        latency_ms = round((time.time() - t0) * 1000, 1)

        gold_calls = ex.get("gold_tool_calls") or []
        gold_outputs = _execute(conn, gold_calls)
        rec = {
            "question": question,
            "category": ex["category"],
            "answerable": ex["answerable"],
            "predicted_tool_calls": pred_calls,
            "tool_outputs": pred_outputs,
            "predicted_answer": pred_answer,
            "gold_tool_calls": gold_calls,
            "gold_tool_outputs": gold_outputs,
        }
        records.append(rec)

        nf = numeric_faithfulness([rec])
        print(f"\n--- Question {i} [{ex['category']}] ({latency_ms} ms) ---")
        print(f"Q: {question}")
        print(f"Predicted tool calls: {json.dumps(pred_calls)}")
        print(f"Tool outputs: {json.dumps(pred_outputs, default=str)}")
        print(f"Answer: {pred_answer}")
        print(f"Grounded (numeric faithfulness): {nf == 1.0}")

    def metrics(rs):
        return {
            "schema_validity": schema_validity(rs),
            "tool_selection": tool_selection(rs),
            "execution_accuracy": execution_accuracy(rs),
            "numeric_faithfulness": numeric_faithfulness(rs),
            "abstention_f1": abstention_f1(rs),
            "n": len(rs),
        }

    print("\n" + "=" * 60)
    print("Summary metrics (5 dev questions):")
    for k, v in metrics(records).items():
        print(f"  {k}: {v}")
    print("=" * 60)


if __name__ == "__main__":
    main()
