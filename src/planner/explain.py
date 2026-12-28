"""Explainability & explanation-quality scoring for Planner Co-Pilot (spec §5).

Provides:
  - ``trace_numbers``: maps every numeric token in an answer to its exact
    source path(s) inside executed tool outputs (or flags it as ungrounded).
  - ``score_record_rubric``: deterministic 1.0-5.0 explanation-quality rubric
    (grounding, tool fit, clarity, abstention fit) with full breakdown.
  - ``calibrate_judge``: computes Pearson r, MAE, exact match, and +/-1
    agreement between judge scores and hand-rated calibration labels.
  - ``build_judge_prompt``: structured 1-5 prompt for optional LLM-as-a-judge.
"""

from __future__ import annotations

import math
import re
from typing import Any

NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?(?:\s*%)?")
TOL = 1e-3


def _collect_leaves(obj: Any, path: str, out: list[tuple[str, float]]) -> None:
    """Recursively collect (path, float_value) for every numeric leaf."""
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        out.append((path, round(float(obj), 4)))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            sub = f"{path}.{k}" if path else str(k)
            _collect_leaves(v, sub, out)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _collect_leaves(v, f"{path}[{i}]", out)


def trace_numbers(
    answer: str,
    tool_calls: list[dict[str, Any]] | None = None,
    tool_outputs: list[Any] | None = None,
) -> list[dict[str, Any]]:
    """Trace every numeric token in ``answer`` back to executed tool output paths.

    Returns a list of dicts:
      {"token": str, "value": float, "grounded": bool, "sources": list[str]}
    """
    calls = tool_calls or []
    outputs = tool_outputs or []

    leaves: list[tuple[str, float]] = []
    for idx, out in enumerate(outputs):
        tool_name = (
            calls[idx].get("name", f"tool_{idx}")
            if idx < len(calls) and isinstance(calls[idx], dict)
            else f"tool_{idx}"
        )
        _collect_leaves(out, f"{tool_name}[{idx}]", leaves)

    traced: list[dict[str, Any]] = []
    for m in NUM_RE.finditer(answer or ""):
        raw = m.group(0).strip()
        cleaned = raw.replace(",", "").replace("%", "")
        try:
            val = round(float(cleaned), 4)
        except ValueError:
            continue
        sources = [p for p, lv in leaves if abs(val - lv) < TOL]
        traced.append(
            {
                "token": raw,
                "value": val,
                "grounded": bool(sources),
                # Cap displayed sources for UI clarity while preserving truth
                "sources": sources[:4],
            }
        )
    return traced


def _looks_like_refusal_or_clarify(text: str) -> bool:
    s = (text or "").lower()
    markers = (
        "can't answer",
        "cannot answer",
        "not available",
        "clarify",
        "which metric",
        "timeframe",
        "don't have",
        "no tool",
        "unable to",
    )
    return any(tok in s for tok in markers)


def score_record_rubric(record: dict[str, Any]) -> dict[str, Any]:
    """Score a single interaction record on a 1.0-5.0 explanation-quality rubric.

    Breakdown (sum = 0..5, floored at 1.0 when non-empty):
      - grounding (0.0 - 2.0): proportion of answer numbers traceable to tool output
      - tool_fit  (0.0 - 1.5): matches gold tool set (or schema-valid when no gold)
      - clarity   (0.0 - 1.0): readable, concise, non-empty explanation
      - abstain   (0.0 - 0.5): appropriate refusal/clarification vs substantive answer
    """
    answer = (record.get("predicted_answer") or "").strip()
    pred_calls = record.get("predicted_tool_calls") or []
    tool_outputs = record.get("tool_outputs") or []
    gold_calls = record.get("gold_tool_calls")

    traced = trace_numbers(answer, pred_calls, tool_outputs)
    ungrounded = [t["token"] for t in traced if not t["grounded"]]

    # 1. Grounding (0 - 2.0)
    if traced:
        grounded_frac = (len(traced) - len(ungrounded)) / len(traced)
        grounding = round(2.0 * grounded_frac, 3)
    else:
        grounding = 2.0 if answer else 0.0

    # 2. Tool fit (0 - 1.5)
    if gold_calls is not None:
        pred_names = {c.get("name") for c in pred_calls if isinstance(c, dict)}
        gold_names = {c.get("name") for c in gold_calls if isinstance(c, dict)}
        if pred_names == gold_names:
            tool_fit = 1.5
        elif pred_names and gold_names and (pred_names & gold_names):
            tool_fit = 0.75
        else:
            tool_fit = 0.0
    else:
        # Live chat mode (no gold): reward non-errored executions or valid empty abstention
        has_error = any(isinstance(o, dict) and "error" in o for o in tool_outputs)
        tool_fit = 0.5 if has_error else 1.5

    # 3. Clarity (0 - 1.0)
    if not answer:
        clarity = 0.0
    elif answer.startswith("{") and answer.endswith("}"):
        clarity = 0.25  # raw JSON leaked
    elif 10 <= len(answer) <= 600:
        clarity = 1.0
    elif len(answer) < 10:
        clarity = 0.5
    else:
        clarity = 0.75

    # 4. Abstention appropriateness (0 - 0.5)
    answerable = record.get("answerable")
    is_refusal = _looks_like_refusal_or_clarify(answer)
    if answerable is None:
        abstain = 0.5 if is_refusal else 0.0
    elif answerable is False:
        abstain = 0.5 if (not pred_calls and is_refusal) else 0.0
    elif answerable is True:
        abstain = 0.5 if (bool(pred_calls) and not is_refusal) else 0.0
    else:
        abstain = 0.5 if answer else 0.0

    raw_total = grounding + tool_fit + clarity + abstain
    score = round(min(5.0, max(1.0 if answer else 0.0, raw_total)), 3)

    return {
        "score": score,
        "breakdown": {
            "grounding": grounding,
            "tool_fit": tool_fit,
            "clarity": clarity,
            "abstention_fit": abstain,
        },
        "traced_numbers": traced,
        "ungrounded_numbers": ungrounded,
    }


def summarize_explanation_quality(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate rubric explanation-quality metrics over a list of records."""
    if not records:
        return {"n": 0, "mean_score": 0.0, "grounded_number_rate": 0.0, "mean_breakdown": {}}
    results = [score_record_rubric(r) for r in records]
    n = len(results)
    mean_score = sum(x["score"] for x in results) / n
    total_nums = sum(len(x["traced_numbers"]) for x in results)
    ungrounded_nums = sum(len(x["ungrounded_numbers"]) for x in results)
    grounded_rate = (total_nums - ungrounded_nums) / total_nums if total_nums else 1.0
    keys = ("grounding", "tool_fit", "clarity", "abstention_fit")
    mean_breakdown = {
        k: round(sum(x["breakdown"][k] for x in results) / n, 4) for k in keys
    }
    return {
        "n": n,
        "mean_score": round(mean_score, 4),
        "total_numbers_traced": total_nums,
        "ungrounded_numbers": ungrounded_nums,
        "grounded_number_rate": round(grounded_rate, 4),
        "mean_breakdown": mean_breakdown,
    }


def calibrate_judge(
    judge_scores: list[float], hand_scores: list[float]
) -> dict[str, float | int | None]:
    """Compute calibration statistics between judge scores and hand ratings."""
    if len(judge_scores) != len(hand_scores) or not judge_scores:
        return {"n": 0, "mae": None, "pearson_r": None, "exact_match": None, "within_1": None}
    n = len(judge_scores)
    mae = sum(abs(j - h) for j, h in zip(judge_scores, hand_scores)) / n
    exact = sum(1 for j, h in zip(judge_scores, hand_scores) if round(j) == round(h)) / n
    within_1 = sum(1 for j, h in zip(judge_scores, hand_scores) if abs(j - h) <= 1.0) / n

    mean_j = sum(judge_scores) / n
    mean_h = sum(hand_scores) / n
    cov = sum((j - mean_j) * (h - mean_h) for j, h in zip(judge_scores, hand_scores))
    var_j = sum((j - mean_j) ** 2 for j in judge_scores)
    var_h = sum((h - mean_h) ** 2 for h in hand_scores)
    denom = math.sqrt(var_j * var_h)
    pearson_r = cov / denom if denom > 0 else None

    return {
        "n": n,
        "mae": round(mae, 4),
        "pearson_r": round(pearson_r, 4) if pearson_r is not None else None,
        "exact_match": round(exact, 4),
        "within_1": round(within_1, 4),
    }


def build_judge_prompt(
    question: str,
    tool_calls: list[dict[str, Any]],
    tool_outputs: list[Any],
    answer: str,
) -> str:
    """Build a 1-5 rubric prompt for optional local/frontier LLM judging."""
    return (
        "Rate the following supply-planning assistant explanation from 1 (poor) to 5 (excellent).\n"
        "Criteria:\n"
        "- Numeric grounding: every number must come from the tool outputs.\n"
        "- Relevance: directly answers the planner's question (or properly refuses/clarifies).\n"
        "- Clarity: concise, readable, no raw JSON dumps.\n\n"
        f"Question: {question}\n"
        f"Tool calls: {tool_calls}\n"
        f"Tool outputs: {tool_outputs}\n"
        f"Answer: {answer}\n\n"
        'Respond ONLY with JSON: {"score": <1-5>, "reason": "<one sentence>"}'
    )


__all__ = [
    "trace_numbers",
    "score_record_rubric",
    "summarize_explanation_quality",
    "calibrate_judge",
    "build_judge_prompt",
]
