#!/usr/bin/env python3
"""Phase 2: convert filtered splits to mlx-lm chat-format SFT JSONL.

Each line: {"messages": [
  {"role": "system", "content": system prompt + tool schemas},
  {"role": "user", "content": "Q: <question>\nA:"},
  {"role": "assistant", "content": <json {"tool_calls", "answer"}>}
]}
Answers are built from the gold tool outputs so every number in them is
grounded in tool/calc output (numeric-faithfulness rule, spec section 5).

Writes data/sft/{train,valid,test}.jsonl.

Usage:
    python3 scripts/prepare_sft.py
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from planner.schemas import TOOL_SCHEMAS  # noqa: E402
from planner.tools import TOOL_FUNCS, connect  # noqa: E402

SYSTEM_PROMPT = (
    "You are a meticulous supply-planning assistant. Answer each question "
    "by calling the available tools. Output ONLY a JSON object with keys "
    '"tool_calls" (list of {{"name","args"}}) and "answer" (short explanation). '
    "If the question cannot be answered from the tools, output an empty "
    '"tool_calls" list and a refusal or clarification answer.\n\n'
    "Tools:\n{tools}"
)

REFUSAL = "I can't answer that from the available planning tools."
CLARIFY = "Could you clarify which metric and timeframe you'd like for {sku_group}?"


def _summarize(call, out):
    name = call["name"]
    args = call.get("args", {})
    if name == "get_forecast":
        rows = out.get("rows", [])
        if not rows:
            return "get_forecast -> no rows."
        weekly = ", ".join(
            f"week {r.get('horizon_week')}: {r.get('forecast_qty')}" for r in rows
        )
        return f"{weekly}; {out.get('n')} rows."
    if name == "compare_versions":
        return f"{out.get('n')} model-week rows compared."
    if name == "get_overrides":
        return f"{out.get('n')} overrides."
    if name == "get_promos":
        return f"{out.get('n')} promo events."
    if name == "get_inventory":
        row = out.get("row")
        if row:
            return f"on_hand {row.get('on_hand')}, service_level {row.get('service_level')}."
        return "get_inventory -> not found."
    if name == "calc":
        res = out.get("result")
        return f"calc result {res}." if res is not None else "calc -> error."
    return f"{name} -> {out}."


def _build_answer(tool_calls, tool_outputs, intent_name):
    if not tool_calls:
        if intent_name in ("vague_performance", "unclear_recent"):
            return CLARIFY.format(sku_group="that SKU group")
        return REFUSAL
    return " ".join(_summarize(c, o) for c, o in zip(tool_calls, tool_outputs))


def _convert(ex, conn):
    gold = ex.get("gold_tool_calls") or []
    outputs = [TOOL_FUNCS[c["name"]](conn, **c.get("args", {})) for c in gold]
    answer = _build_answer(gold, outputs, ex.get("intent_name", ""))
    system = SYSTEM_PROMPT.format(tools=json.dumps(TOOL_SCHEMAS, indent=2))
    return {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": f"Q: {ex['question']}\nA:"},
            {"role": "assistant", "content": json.dumps({"tool_calls": gold, "answer": answer})},
        ]
    }


def main() -> None:
    conn = connect()
    splits = {
        "train": os.path.join(ROOT, "data", "splits", "train_filtered.jsonl"),
        "valid": os.path.join(ROOT, "data", "splits", "dev.jsonl"),
        "test": os.path.join(ROOT, "data", "splits", "test.jsonl"),
    }
    out_dir = os.path.join(ROOT, "data", "sft")
    os.makedirs(out_dir, exist_ok=True)
    for name, src in splits.items():
        if not os.path.exists(src):
            print(f"skip {name}: {src} not found")
            continue
        with open(src) as f:
            examples = [json.loads(l) for l in f]
        converted = [_convert(ex, conn) for ex in examples]
        out_path = os.path.join(out_dir, f"{name}.jsonl")
        with open(out_path, "w") as f:
            for rec in converted:
                f.write(json.dumps(rec) + "\n")
        print(f"wrote {name}: {len(converted)} -> {out_path}")


if __name__ == "__main__":
    main()
