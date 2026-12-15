#!/usr/bin/env python3
"""Drift replay: single-turn eval on schema-shifted set vs frozen test.

Streams data/splits/schema_shifted_test.jsonl and data/splits/test.jsonl
through the existing eval harness (load model + adapters/sft_v2, generate,
execute, compute section-5 metrics) and writes results/drift_replay.json.

Usage:
    python3 scripts/drift_replay.py
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from mlx_lm import generate, load  # noqa: E402

# Reuse eval_v1.py's generation + execution helpers.
spec = importlib.util.spec_from_file_location(
    "eval_v1", os.path.join(ROOT, "scripts", "eval_v1.py")
)
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)  # noqa: F841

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


def _metrics(rs):
    return {
        "schema_validity": schema_validity(rs),
        "tool_selection": tool_selection(rs),
        "execution_accuracy": execution_accuracy(rs),
        "numeric_faithfulness": numeric_faithfulness(rs),
        "abstention_f1": abstention_f1(rs),
        "n": len(rs),
    }


def _run_split(model, tokenizer, conn, system, split_name, src_path):
    with open(src_path) as f:
        examples = [json.loads(l) for l in f]
    records = []
    for ex in examples:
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
            "intent_id": ex["intent_id"],
            "category": ex["category"],
            "answerable": ex["answerable"],
            "split": split_name,
            "predicted_tool_calls": pred_calls,
            "tool_outputs": pred_outputs,
            "predicted_answer": pred_answer,
            "gold_tool_calls": gold_calls,
            "gold_tool_outputs": gold_outputs,
        })
    return _metrics(records)


def main():
    conn = connect()
    model, tokenizer = load(MODEL, adapter_path=ADAPTER_DIR)

    system = SYSTEM_PROMPT.format(tools=json.dumps(TOOL_SCHEMAS, indent=2))

    result = {
        "frozen_test": _run_split(
            model, tokenizer, conn, system, "test",
            os.path.join(ROOT, "data", "splits", "test.jsonl"),
        ),
        "schema_shifted": _run_split(
            model, tokenizer, conn, system, "schema_shifted",
            os.path.join(ROOT, "data", "splits", "schema_shifted_test.jsonl"),
        ),
    }

    out = os.path.join(ROOT, "results", "drift_replay.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    print(f"Drift replay -> {out}")


if __name__ == "__main__":
    main()
