#!/usr/bin/env python3
"""Prepare aligned two-turn SFT v3 training and validation data.

Produces TWO matched JSONL files using the exact same prompt templates as
scripts/eval_v1.py (from planner.prompts):

  - data/sft/train_v3.jsonl (from data/splits/train_filtered.jsonl)
  - data/sft/valid_v3.jsonl (from data/splits/dev.jsonl)

Each planning example emits two clean, compact, independently masked examples:

  Turn 1 (tool selection / abstention):
    [system] TOOL_CALLS_ONLY_SYSTEM (compact TOOL_SCHEMAS)
    [user]   Q: {question}\nA:
    [assistant] {"tool_calls": [...]}   (empty list for unanswerable/ambiguous)

  Turn 2 (grounded answer synthesis):
    [system] ANSWER_FROM_OUTPUTS_SYSTEM
    [user]   Q: {question}\nTool outputs:\n[...]\n\nNow write ONLY the final answer as JSON.
    [assistant] {"answer": "..."}

Key fixes vs. the earlier prepare_sft_v3.py:
  - Uses shared planner.prompts (exact 1:1 match with eval_v1.py --two-turn).
  - Compact JSON schemas & tool outputs (no truncation at max_seq_length=2048).
  - Canonical TOOL_SCHEMAS arg names only (removes alias injection that broke
    schema_validity in eval_v3.json: 0.086 -> ~1.0).
  - Writes a format-matched valid_v3.jsonl instead of symlinking single-turn valid.jsonl.
  - Shuffles Turn-1 and Turn-2 examples with balanced abstention oversampling.
  - Filters Turn-2 answers for 100% numeric faithfulness to real tool outputs.

Usage:
    python3 scripts/prepare_sft_v3.py
"""
from __future__ import annotations

import json
import os
import random
import re
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from planner.eval import _numbers_in_obj  # noqa: E402
from planner.prompts import turn1_messages, turn2_messages  # noqa: E402
from planner.tools import TOOL_FUNCS, connect  # noqa: E402

NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?(?:\s*%)?")

REFUSAL = "I can't answer that from the available planning tools."
CLARIFY = "Could you clarify which metric and timeframe you'd like for {sku_group}?"

ABSTAIN_OVERSAMPLE = 1  # natural distribution avoids false abstentions on intent_18/intent_01
SEED = 42


def _numbers_in_text(text: str) -> set[float]:
    """Extract numeric tokens from an answer string."""
    found: set[float] = set()
    for m in NUM_RE.finditer(text or ""):
        token = m.group(0).replace(",", "").replace("%", "")
        try:
            found.add(round(float(token), 4))
        except ValueError:
            continue
    return found


def _is_faithful(answer: str, tool_outputs: list[dict]) -> bool:
    """True if every number in the answer appears in tool/calc output."""
    answer_nums = _numbers_in_text(answer)
    if not answer_nums:
        return True
    allowed: set[float] = set()
    for out in tool_outputs:
        allowed |= _numbers_in_obj(out)
    return all(any(abs(a - b) < 1e-3 for b in allowed) for a in answer_nums)


def _summarize(call: dict, out: dict) -> str:
    name = call["name"]
    if name == "get_forecast":
        rows = out.get("rows", [])
        if not rows:
            return "get_forecast returned no rows."
        weekly = ", ".join(
            f"{r.get('model_name')} week {r.get('horizon_week')}: {r.get('forecast_qty')}"
            for r in rows
        )
        return f"Forecast ({out.get('n')} rows): {weekly}."
    if name == "compare_versions":
        rows = out.get("rows", [])
        if not rows:
            return "compare_versions returned no rows."
        summary = ", ".join(
            f"{r.get('model_name')} w{r.get('horizon_week')}: {r.get('qty_a')} to {r.get('qty_b')} (diff {r.get('diff')}, {r.get('pct_change')}%)"
            for r in rows[:6]
        )
        return f"Version comparison ({out.get('n')} rows): {summary}."
    if name == "get_overrides":
        rows = out.get("rows", [])
        if not rows:
            return "No overrides found (0 overrides)."
        return f"{out.get('n')} overrides found."
    if name == "get_promos":
        rows = out.get("rows", [])
        if not rows:
            return "No promo events found (0 promos)."
        return f"{out.get('n')} promo events found."
    if name == "get_inventory":
        row = out.get("row")
        if row:
            return (
                f"Inventory: on_hand {row.get('on_hand')}, "
                f"on_order {row.get('on_order')}, "
                f"service_level {row.get('service_level')}, "
                f"base_stock {row.get('base_stock')}."
            )
        return "Inventory record not found."
    if name == "calc":
        res = out.get("result")
        return f"Calculation result: {res}." if res is not None else "Calculation error."
    return f"{name} completed."


def _build_answer(tool_calls: list[dict], tool_outputs: list[dict], intent_name: str) -> str:
    if not tool_calls:
        if intent_name in ("vague_performance", "unclear_recent"):
            return CLARIFY.format(sku_group="that SKU group")
        return REFUSAL
    return " ".join(_summarize(c, o) for c, o in zip(tool_calls, tool_outputs))


def _execute_strict(conn, calls: list[dict]) -> tuple[list[dict], bool]:
    """Execute gold calls strictly against TOOL_FUNCS (canonical arg names)."""
    outputs: list[dict] = []
    for call in calls:
        name = call.get("name")
        func = TOOL_FUNCS.get(name)
        if func is None:
            return [], False
        try:
            out = func(conn, **call.get("args", {}))
        except Exception:  # noqa: BLE001
            return [], False
        if isinstance(out, dict) and out.get("error"):
            return [], False
        outputs.append(out)
    return outputs, True


def _build_pairs(
    examples: list[dict], conn, oversample_abstain: int = 1
) -> tuple[list[dict], dict]:
    """Build Turn-1 and Turn-2 SFT message records from split examples."""
    records: list[dict] = []
    stats = {
        "input": len(examples),
        "exec_failed": 0,
        "unfaithful_dropped": 0,
        "turn1_written": 0,
        "turn2_written": 0,
        "max_chars": 0,
    }

    for ex in examples:
        question = ex["question"]
        gold = ex.get("gold_tool_calls") or []
        is_abstain = ex.get("answerable") is not True
        intent_name = ex.get("intent_name", "")
        reps = oversample_abstain if is_abstain else 1

        if is_abstain:
            gold_calls: list[dict] = []
            gold_outputs: list[dict] = []
        else:
            gold_calls = gold
            gold_outputs, ok = _execute_strict(conn, gold_calls)
            if not ok:
                stats["exec_failed"] += 1
                continue

        answer = _build_answer(gold_calls, gold_outputs, intent_name)
        if not _is_faithful(answer, gold_outputs):
            stats["unfaithful_dropped"] += 1
            continue

        # Turn 1 record
        t1_msgs = turn1_messages(question) + [
            {
                "role": "assistant",
                "content": json.dumps({"tool_calls": gold_calls}, separators=(",", ":")),
            }
        ]
        # Turn 2 record
        t2_msgs = turn2_messages(question, gold_calls, gold_outputs) + [
            {
                "role": "assistant",
                "content": json.dumps({"answer": answer}, separators=(",", ":")),
            }
        ]

        t1_rec = {"messages": t1_msgs}
        t2_rec = {"messages": t2_msgs}
        stats["max_chars"] = max(
            stats["max_chars"],
            sum(len(m["content"]) for m in t1_msgs),
            sum(len(m["content"]) for m in t2_msgs),
        )

        for _ in range(reps):
            records.append(t1_rec)
            stats["turn1_written"] += 1
            records.append(t2_rec)
            stats["turn2_written"] += 1

    return records, stats


def _write_jsonl(path: str, records: list[dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")


def main() -> None:
    rng = random.Random(SEED)
    conn = connect()

    train_src = os.path.join(ROOT, "data", "splits", "train_filtered.jsonl")
    dev_src = os.path.join(ROOT, "data", "splits", "dev.jsonl")
    with open(train_src) as f:
        train_examples = [json.loads(l) for l in f]
    with open(dev_src) as f:
        dev_examples = [json.loads(l) for l in f]

    train_records, train_stats = _build_pairs(
        train_examples, conn, oversample_abstain=ABSTAIN_OVERSAMPLE
    )
    rng.shuffle(train_records)
    train_out = os.path.join(ROOT, "data", "sft", "train_v3.jsonl")
    _write_jsonl(train_out, train_records)

    valid_records, valid_stats = _build_pairs(
        dev_examples, conn, oversample_abstain=1
    )
    rng.shuffle(valid_records)
    valid_out = os.path.join(ROOT, "data", "sft", "valid_v3.jsonl")
    _write_jsonl(valid_out, valid_records)

    print(f"wrote train_v3: {len(train_records)} -> {train_out}")
    print(f"  train stats: {train_stats}")
    print(f"wrote valid_v3: {len(valid_records)} -> {valid_out}")
    print(f"  valid stats: {valid_stats}")


if __name__ == "__main__":
    main()
