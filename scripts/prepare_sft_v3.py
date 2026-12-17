#!/usr/bin/env python3
"""Phase 4 Step 4: data round 3 — regenerate/filter training data targeting worst slices.

Consumes results/error_taxonomy.json and data/splits/train_filtered.jsonl. Produces
data/sft/train_v3.jsonl chat-format SFT JSONL (same format as prepare_sft.py)
enriched for worst-performing slices (multi, unanswerable, ambiguous).

Over-samples examples from worst slices, adds rejection-sampled variants generated
by QuestionGenerator where gold calls execute cleanly, and applies the gold-call
execution filter (keep only examples where all calls succeed). Writes
data/sft/train_v3.jsonl.

Every written answer is additionally validated for numeric faithfulness: each
number in the answer must appear as a numeric leaf in the corresponding tool
output (per spec section 5). Examples that fail are dropped so we never train
on unfaithful answers.

Usage:
    python3 scripts/prepare_sft_v3.py
"""
from __future__ import annotations

import json
import os
import re
import sys
from typing import Any

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from planner.schemas import TOOL_SCHEMAS  # noqa: E402
from planner.tools import TOOL_FUNCS, connect  # noqa: E402
from planner.generator import QuestionGenerator  # noqa: E402

NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?(?:\s*%)?")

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

WORST_SLICES = ("multi", "unanswerable", "ambiguous")
OVERSAMPLE_FACTOR = 5
REJECTION_VARIANTS_TARGET = 1000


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


def _numbers_in_obj(obj: Any) -> set[float]:
    """Collect every numeric leaf in a nested tool result (ints and floats)."""
    found: set[float] = set()
    if isinstance(obj, (int, float)) and not isinstance(obj, bool):
        found.add(round(float(obj), 4))
    elif isinstance(obj, dict):
        for v in obj.values():
            found |= _numbers_in_obj(v)
    elif isinstance(obj, list):
        for v in obj:
            found |= _numbers_in_obj(v)
    return found


def _is_faithful(answer: str, tool_outputs: list[dict]) -> bool:
    """True if every number in the answer appears in tool/calc output.

    No numbers in the answer is vacuously faithful.
    """
    answer_nums = _numbers_in_text(answer)
    if not answer_nums:
        return True
    allowed: set[float] = set()
    for out in tool_outputs:
        allowed |= _numbers_in_obj(out)
    return all(any(abs(a - b) < 1e-3 for b in allowed) for a in answer_nums)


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


def _gold_calls_execute(conn, ex):
    """True if every gold tool call executes cleanly (no exception, no error field)."""
    gold = ex.get("gold_tool_calls") or []
    for call in gold:
        try:
            out = TOOL_FUNCS[call["name"]](conn, **call.get("args", {}))
        except Exception:
            return False
        if isinstance(out, dict) and out.get("error"):
            return False
    return True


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
    # 1. Identify worst slices from error taxonomy
    tax_path = os.path.join(ROOT, "results", "error_taxonomy.json")
    worst = set(WORST_SLICES)
    if os.path.exists(tax_path):
        with open(tax_path) as f:
            tax = json.load(f)
        for cat, sub in tax.get("per_slice", {}).items():
            if sub.get("schema_validity", 1.0) < 1.0:
                worst.add(cat)

    # 2. Load training examples
    src = os.path.join(ROOT, "data", "splits", "train_filtered.jsonl")
    with open(src) as f:
        examples = [json.loads(l) for l in f]

    # 3. Partition by slice
    worst_examples = [ex for ex in examples if ex.get("category") in worst]
    other_examples = [ex for ex in examples if ex.get("category") not in worst]

    # 4. Over-sample worst slices
    enriched = list(other_examples)
    for _ in range(OVERSAMPLE_FACTOR):
        enriched.extend(worst_examples)

    # 5. Rejection-sampled variants: generate new worst-slice examples, keep clean ones
    conn = connect()
    gen = QuestionGenerator()
    variants = []
    attempts = 0
    while len(variants) < REJECTION_VARIANTS_TARGET and attempts < REJECTION_VARIANTS_TARGET * 5:
        attempts += 1
        cand = gen.generate()
        if cand.get("category") not in worst:
            continue
        if _gold_calls_execute(conn, cand):
            variants.append(cand)
    enriched.extend(variants)

    # 6. Gold-call execution filter on everything
    kept = [ex for ex in enriched if _gold_calls_execute(conn, ex)]

    # 7. Numeric-faithfulness filter: drop examples whose answer contains
    #    numbers not present in tool-output leaves (spec section 5 rule).
    faithful = []
    dropped = 0
    for ex in kept:
        gold = ex.get("gold_tool_calls") or []
        outputs = [TOOL_FUNCS[c["name"]](conn, **c.get("args", {})) for c in gold]
        answer = _build_answer(gold, outputs, ex.get("intent_name", ""))
        if _is_faithful(answer, outputs):
            faithful.append(ex)
        else:
            dropped += 1
    kept = faithful
    print(f"dropped {dropped} unfaithful examples")

    # 8. Convert and write
    out_dir = os.path.join(ROOT, "data", "sft")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "train_v3.jsonl")
    with open(out_path, "w") as f:
        n = 0
        for ex in kept:
            rec = _convert(ex, conn)
            f.write(json.dumps(rec) + "\n")
            n += 1
    print(f"wrote train_v3: {n} -> {out_path}")


if __name__ == "__main__":
    main()