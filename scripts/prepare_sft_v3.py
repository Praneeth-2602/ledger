#!/usr/bin/env python3
"""Phase 4 Step 4: prepare SFT v3 training data.

Produces data/sft/train_v3.jsonl in chat format with tool messages:

    [user] question → [assistant] tool_call → [tool] executed result → [assistant] answer

Key spec requirements:
  - Chat format with tool messages (not single-turn tool_calls + answer)
  - Alias augmentation with hold-out vocabulary (renamed arg names for schema-shift robustness)
  - Teacher faithfulness filtering (drop examples whose answer is not numerically faithful to tool outputs)
  - Gold-call execution filter (keep only examples where gold calls execute cleanly, using alias resolution)
  - Over-sample worst slices (multi, unanswerable, ambiguous)

Consumes data/splits/train_filtered.jsonl. Produces data/sft/train_v3.jsonl.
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
from planner.tools import (  # noqa: E402
    TOOL_FUNCS,
    ARG_ALIASES,
    connect,
    resolve_args,
    call_with_alias_resolution,
)
from planner.eval import _numbers_in_obj  # noqa: E402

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
ALIAS_AUGMENT_FACTOR = 3  # how many alias variants per answerable example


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


def _gold_calls_execute(conn, ex) -> bool:
    """True if every gold tool call executes cleanly (no exception, no error field),
    using alias resolution for shifted arg names."""
    gold = ex.get("gold_tool_calls") or []
    for call in gold:
        out = call_with_alias_resolution(call["name"], conn, **call.get("args", {}))
        if isinstance(out, dict) and out.get("error"):
            return False
    return True


def _alias_variants(ex, conn) -> list[dict]:
    """Generate alias-augmented variants of an answerable example.

    For each gold tool call, rename some real args to their alias equivalents
    (e.g. sku_group → sku_id, month → period). The model learns to emit these
    alias names, and the alias-resolution layer in tools.py resolves them at
    inference time.
    """
    gold = ex.get("gold_tool_calls") or []
    if not gold:
        return []

    variants = []
    for _ in range(ALIAS_AUGMENT_FACTOR):
        variant = dict(ex)
        new_calls = []
        for call in gold:
            new_args = dict(call.get("args", {}))
            # Pick 1-2 real args to replace with aliases
            aliases = ARG_ALIASES.get(call["name"], {})
            # Build reverse mapping: real -> alias
            reverse: dict[str, list[str]] = {}
            for alias, real in aliases.items():
                reverse.setdefault(real, []).append(alias)
            real_args = {k: v for k, v in new_args.items() if k in reverse}
            if real_args:
                # Replace 1-2 real args with aliases
                items = list(real_args.items())
                n_replace = min(2, len(items))
                for k, v in items[:n_replace]:
                    alias_opts = reverse[k]
                    new_args.pop(k, None)
                    new_args[alias_opts[0]] = v
            new_calls.append({"name": call["name"], "args": new_args})
        variant["gold_tool_calls"] = new_calls
        variant["_alias_variant"] = True
        variants.append(variant)
    return variants


def _convert_with_tool_messages(ex, conn):
    """Convert an example to chat format with tool messages.

    Format:
      [system] system prompt
      [user] Q: question
      [assistant] {"tool_calls": [...]}   (or empty for unanswerable/ambiguous)
      [tool] {"tool": name, "output": result}   (one per tool call, only for answerable)
      [assistant] final answer
    """
    gold = ex.get("gold_tool_calls") or []
    is_abstain = ex.get("answerable") is not True

    if is_abstain:
        answer = _build_answer([], [], ex.get("intent_name", ""))
        system = SYSTEM_PROMPT.format(tools=json.dumps(TOOL_SCHEMAS, indent=2))
        return {
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": f"Q: {ex['question']}\nA:"},
                {"role": "assistant", "content": json.dumps({"tool_calls": [], "answer": answer})},
            ]
        }

    outputs = [
        call_with_alias_resolution(c["name"], conn, **c.get("args", {}))
        for c in gold
    ]
    answer = _build_answer(gold, outputs, ex.get("intent_name", ""))
    system = SYSTEM_PROMPT.format(tools=json.dumps(TOOL_SCHEMAS, indent=2))

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": f"Q: {ex['question']}\nA:"},
    ]
    for call, out in zip(gold, outputs):
        messages.append(
            {"role": "assistant", "content": json.dumps({"tool_calls": [call]})}
        )
        messages.append(
            {
                "role": "tool",
                "content": json.dumps(
                    {"tool": call["name"], "output": out}, default=str
                ),
            }
        )
    messages.append(
        {"role": "assistant", "content": json.dumps({"tool_calls": gold, "answer": answer})}
    )
    return {"messages": messages}


def main() -> None:
    # 1. Load training examples
    src = os.path.join(ROOT, "data", "splits", "train_filtered.jsonl")
    with open(src) as f:
        examples = [json.loads(l) for l in f]

    # 2. Partition by slice
    worst_examples = [ex for ex in examples if ex.get("category") in WORST_SLICES]
    other_examples = [ex for ex in examples if ex.get("category") not in WORST_SLICES]

    # 3. Over-sample worst slices
    enriched = list(other_examples)
    for _ in range(OVERSAMPLE_FACTOR):
        enriched.extend(worst_examples)

    # 4. Alias augmentation: create variants with renamed arg names
    conn = connect()
    alias_variants = []
    for ex in enriched:
        if ex.get("answerable") is True and ex.get("gold_tool_calls"):
            alias_variants.extend(_alias_variants(ex, conn))
    enriched.extend(alias_variants)
    print(f"added {len(alias_variants)} alias-augmented variants")

    # 5. Gold-call execution filter (using alias resolution)
    kept = [ex for ex in enriched if _gold_calls_execute(conn, ex)]
    print(f"after gold-call execution filter: {len(kept)} (from {len(enriched)})")

    # 6. Teacher faithfulness filtering: drop examples whose answer
    #    contains numbers not present in tool-output leaves.
    faithful = []
    dropped = 0
    for ex in kept:
        gold = ex.get("gold_tool_calls") or []
        outputs = [
            call_with_alias_resolution(c["name"], conn, **c.get("args", {}))
            for c in gold
        ]
        answer = _build_answer(gold, outputs, ex.get("intent_name", ""))
        if _is_faithful(answer, outputs):
            faithful.append(ex)
        else:
            dropped += 1
    kept = faithful
    print(f"dropped {dropped} unfaithful examples")
    print(f"after teacher faithfulness filter: {len(kept)}")

    # 7. Convert and write in chat format with tool messages
    out_dir = os.path.join(ROOT, "data", "sft")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "train_v3.jsonl")
    with open(out_path, "w") as f:
        n = 0
        for ex in kept:
            rec = _convert_with_tool_messages(ex, conn)
            f.write(json.dumps(rec) + "\n")
            n += 1
    print(f"wrote train_v3: {n} -> {out_path}")


if __name__ == "__main__":
    main()
