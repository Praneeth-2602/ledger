#!/usr/bin/env python3
"""5-minute demo: single-turn generate → execute → answer on 5 dev questions."""
from __future__ import annotations

import importlib.util
import json
import os
import sys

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
from planner.schemas import TOOL_SCHEMAS  # noqa: E402
from planner.tools import TOOL_FUNCS, connect  # noqa: E402

MODEL = "mlx-community/Qwen2.5-3B-Instruct-4bit"
ADAPTER_DIR = os.path.join(ROOT, "adapters", "sft_v2")

SYSTEM_PROMPT = (
    "You are a meticulous supply-planning assistant. Answer each question "
    "by calling the available tools. Output ONLY a JSON object with keys "
    '"tool_calls" (list of {{"name","args"}}) and "answer" (short explanation). '
    "If the question cannot be answered from the tools, output an empty "
    '"tool_calls" list and a refusal or clarification answer.\n\n'
    "Tools:\n{tools}"
)


def _generate(model, tokenizer, messages):
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    return generate(model, tokenizer, prompt=prompt, max_tokens=256, verbose=False)


def _execute(conn, calls):
    outs = []
    for c in calls:
        try:
            outs.append(TOOL_FUNCS[c["name"]](conn, **c.get("args", {})))
        except Exception:  # noqa: BLE001
            outs.append({"tool": c.get("name"), "error": "exception"})
    return outs


def main():
    conn = connect()
    model, tokenizer = load(MODEL, adapter_path=ADAPTER_DIR)

    system = SYSTEM_PROMPT.format(tools=json.dumps(TOOL_SCHEMAS, indent=2))

    src = os.path.join(ROOT, "data", "splits", "dev.jsonl")
    with open(src) as f:
        examples = [json.loads(l) for l in f][:5]

    print("=" * 60)
    print("Planner Co-Pilot — 5-minute demo (SFT v2, single-turn)")
    print("=" * 60)

    records = []
    for i, ex in enumerate(examples, 1):
        question = ex["question"]
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": f"Q: {question}\nA:"},
        ]
        gen = _generate(model, tokenizer, messages)
        parsed = ev.rb._parse_generation(gen)
        pred_calls = parsed.get("tool_calls", []) or []
        pred_answer = parsed.get("answer", "") or ""
        pred_outputs = _execute(conn, pred_calls)

        gold_calls = ex.get("gold_tool_calls") or []
        gold_outputs = _execute(conn, gold_calls)
        records.append({
            "question": question,
            "category": ex["category"],
            "answerable": ex["answerable"],
            "predicted_tool_calls": pred_calls,
            "tool_outputs": pred_outputs,
            "predicted_answer": pred_answer,
            "gold_tool_calls": gold_calls,
            "gold_tool_outputs": gold_outputs,
        })

        print(f"\n--- Question {i} [{ex['category']}] ---")
        print(f"Q: {question}")
        print(f"Predicted tool calls: {json.dumps(pred_calls)}")
        print(f"Tool outputs: {json.dumps(pred_outputs, default=str)}")
        print(f"Answer: {pred_answer}")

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
