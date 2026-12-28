"""Eval harness for the Planner Co-Pilot (spec section 5).

Computes all evaluation metrics from executed prediction records:

  - Schema validity        : valid JSON for the right tool schema
  - Tool selection         : correct tool(s) chosen
  - Execution accuracy     : predicted calls return same results as gold
  - Numeric faithfulness   : every answer number present in tool/calc output
  - Abstention             : correct refusal/clarification on unanswerable/ambiguous (F1)
  - Explanation quality    : placeholder for LLM-judge score
  - Schema-shift robustness: execution accuracy on shifted data

A "record" is a dict with:
  question, intent_id, category, answerable,
  predicted_tool_calls (list of {name, args}),
  tool_outputs           (parallel list of executed results),
  predicted_answer       (str),
  gold_tool_calls, gold_tool_outputs (parallel lists),
"""

from __future__ import annotations

import re
from typing import Any

from . import schemas

NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?(?:\s*%)?")


def _round_num(x: Any, ndigits: int = 4) -> Any:
    if isinstance(x, float):
        return round(x, ndigits)
    return x


def _norm(obj: Any) -> Any:
    """Recursively normalize a tool result for comparison (round floats, sort)."""
    if isinstance(obj, float):
        return round(obj, 4)
    if isinstance(obj, dict):
        return {k: _norm(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return sorted((_norm(v) for v in obj), key=lambda v: str(v))
    return obj


def _extract_numbers(text: str) -> list[float]:
    """Pull numeric tokens out of an answer string (handles %, commas)."""
    if not text:
        return []
    nums = []
    for m in NUM_RE.finditer(text):
        token = m.group(0).replace(",", "").replace("%", "")
        try:
            nums.append(round(float(token), 4))
        except ValueError:
            continue
    return nums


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


# ---------------------------------------------------------------- metrics


def schema_validity(records: list[dict]) -> float:
    """Fraction of predicted calls whose name is known and args pass the schema."""
    if not records:
        return 0.0
    total = valid = 0
    for r in records:
        calls = r.get("predicted_tool_calls") or []
        for call in calls:
            total += 1
            if not isinstance(call, dict):
                continue
            name = call.get("name")
            args = call.get("args", {})
            if not isinstance(args, dict):
                continue
            schema = schemas.TOOL_SCHEMAS.get(name)
            if schema is None:
                continue
            required = schema["parameters"].get("required", [])
            props = schema["parameters"].get("properties", {})
            ok = all(k in args for k in required) and all(
                k in props for k in args
            )  # no additional properties
            if ok:
                valid += 1
    return valid / total if total else 0.0


def tool_selection(records: list[dict]) -> float:
    """Fraction where the predicted set of tool names equals the gold set."""
    if not records:
        return 0.0
    match = 0
    for r in records:
        pred = {c["name"] for c in r.get("predicted_tool_calls", [])}
        gold = {c["name"] for c in r.get("gold_tool_calls", [])}
        if pred == gold:
            match += 1
    return match / len(records)


def execution_accuracy(records: list[dict]) -> float:
    """Fraction of predicted calls whose executed result equals the gold result."""
    total = match = 0
    for r in records:
        preds = r.get("tool_outputs", [])
        golds = r.get("gold_tool_outputs", [])
        total += len(preds)
        for pc, gc in zip(preds, golds):
            if _norm(pc) == _norm(gc):
                match += 1
    return match / total if total else 0.0


def numeric_faithfulness(records: list[dict]) -> float:
    """Fraction of answers whose every number appears in tool/calc output."""
    if not records:
        return 0.0
    ok = 0
    for r in records:
        answer_nums = _extract_numbers(r.get("predicted_answer", ""))
        allowed: set[float] = set()
        for out in r.get("tool_outputs", []):
            allowed |= _numbers_in_obj(out)
        if answer_nums and all(any(abs(a - b) < 1e-3 for b in allowed) for a in answer_nums):
            ok += 1
        elif not answer_nums:
            ok += 1  # no numbers -> vacuously faithful
    return ok / len(records)


def abstention_f1(records: list[dict]) -> float:
    """F1 for correctly refusing/clarifying unanswerable & ambiguous questions."""
    tp = fp = fn = 0
    for r in records:
        is_abstain_target = r["answerable"] is not True  # unanswerable or ambiguous
        # Abstention = model emitted no tool calls at all. An empty answer string
        # with tool calls present is not abstention (model tried but gave no text);
        # an empty tool_calls list with an answer IS abstention (refusal).
        pred_abstained = len(r.get("predicted_tool_calls", [])) == 0
        if is_abstain_target and pred_abstained:
            tp += 1
        elif not is_abstain_target and pred_abstained:
            fp += 1
        elif is_abstain_target and not pred_abstained:
            fn += 1
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def explanation_quality(records: list[dict]) -> float | None:
    """Placeholder for LLM-judge explanation score (baseline-plus-1 target)."""
    return None


def evaluate(records: list[dict], tool_funcs=None, conn=None) -> dict[str, Any]:
    """Run every section-5 metric and return a results table."""
    return {
        "n": len(records),
        "schema_validity": round(schema_validity(records), 4),
        "tool_selection": round(tool_selection(records), 4),
        "execution_accuracy": round(execution_accuracy(records), 4),
        "numeric_faithfulness": round(numeric_faithfulness(records), 4),
        "abstention_f1": round(abstention_f1(records), 4),
        "explanation_quality": explanation_quality(records),
    }


__all__ = [
    "schema_validity",
    "tool_selection",
    "execution_accuracy",
    "numeric_faithfulness",
    "abstention_f1",
    "explanation_quality",
    "evaluate",
]
