#!/usr/bin/env python3
"""Phase 2: eval v1 -- run the SFT adapter through the section-5 eval harness.

Loads mlx-community/Qwen2.5-3B-Instruct-4bit with an adapter, generates tool
calls + answers for dev and test, executes them against the planning database,
and reports overall and per-slice metrics to a JSON report.

By default this runs in single-turn mode (tool_calls + answer in one
generation), matching eval_v2/eval_v3/eval_v4. With --two-turn it runs a
generate -> execute -> answer loop:

  1. model emits tool_calls only,
  2. we execute them against the planning DB,
  3. we feed the tool outputs back and the model writes the final answer.

Two-turn mode is required for numeric_faithfulness to be meaningful: the metric
demands every answer number appear in tool/calc output, and the model cannot
predict unobservable decimals (e.g. per-week forecast_qty) blind, so it must
see the tool outputs before writing the answer.

Usage:
    python3 scripts/eval_v1.py [--adapter adapters/sft_v2] [--out results/eval_v1.json]
    python3 scripts/eval_v1.py --two-turn --adapter adapters/sft_v2 --out results/eval_v5.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys

from mlx_lm import generate, load  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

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

# Turn 1 of two-turn mode: the model only picks tool calls, no answer yet.
TOOL_CALLS_ONLY_SYSTEM = (
    "You are a meticulous supply-planning assistant. Output ONLY a JSON object "
    "with key \"tool_calls\" (a list of {{\"name\",\"args\"}}). If the question "
    "cannot be answered from the tools, output an empty \"tool_calls\" list.\n\n"
    "Tools:\n{tools}"
)

# Turn 2 of two-turn mode: the model writes the answer from real tool outputs.
ANSWER_FROM_OUTPUTS_SYSTEM = (
    "You are a meticulous supply-planning assistant. You have already chosen "
    "the tool calls and their outputs are shown below. Output ONLY a JSON "
    "object with key \"answer\" (a short explanation). Use ONLY numbers that "
    "appear in the tool outputs above. Do not compute, sum, or invent numbers "
    "not present in the tool outputs. If the question cannot be answered, "
    "output a refusal or clarification answer."
)


def _load_rb_helpers():
    spec = importlib.util.spec_from_file_location(
        "run_baseline", os.path.join(ROOT, "scripts", "run_baseline.py")
    )
    rb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rb)
    return rb


rb = _load_rb_helpers()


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
        except Exception as exc:  # noqa: BLE001
            outs.append({"tool": c.get("name"), "error": str(exc)})
    return outs


def _turn1_tool_calls(model, tokenizer, system, question):
    """Two-turn step 1: model emits tool_calls only."""
    sys_prompt = TOOL_CALLS_ONLY_SYSTEM.format(
        tools=json.dumps(TOOL_SCHEMAS, indent=2)
    )
    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": f"Q: {question}\nA:"},
    ]
    gen = _generate(model, tokenizer, messages)
    parsed = rb._parse_generation(gen)
    if isinstance(parsed, list):
        return parsed
    if isinstance(parsed, dict):
        return parsed.get("tool_calls", []) or []
    return []


def _turn2_answer(model, tokenizer, system, question, tool_calls, tool_outputs):
    """Two-turn step 2: model writes final answer from real tool outputs."""
    tool_results = json.dumps(
        [{"tool": c["name"], "output": o} for c, o in zip(tool_calls, tool_outputs)],
        indent=2,
        default=str,
    )
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": f"Q: {question}\nA:"},
        {"role": "assistant", "content": json.dumps({"tool_calls": tool_calls})},
        {
            "role": "user",
            "content": f"Tool outputs:\n{tool_results}\n\nNow write ONLY the final answer.",
        },
    ]
    gen = _generate(model, tokenizer, messages)
    parsed = rb._parse_generation(gen)
    if isinstance(parsed, dict):
        return parsed.get("answer", "") or ""
    return str(parsed) if parsed is not None else ""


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
    parser.add_argument(
        "--two-turn",
        action="store_true",
        default=True,
        help="Use generate -> execute -> answer loop (tool calls first, then answer from tool outputs). Default: enabled.",
    )
    parser.add_argument(
        "--no-two-turn",
        action="store_false",
        dest="two_turn",
        help="Use single-turn mode (tool_calls + answer in one generation).",
    )
    parser.add_argument(
        "--decision-gate",
        action="store_true",
        default=True,
        help="Abort with non-zero exit if numeric_faithfulness < 0.9 (spec section 4 decision gate). Default: enabled.",
    )
    parser.add_argument(
        "--no-decision-gate",
        action="store_false",
        dest="decision_gate",
        help="Disable the numeric-faithfulness decision gate.",
    )
    parser.add_argument(
        "--split",
        choices=["dev", "test"],
        default=None,
        help="Only run one split (dev or test). Default: run both.",
    )
    args = parser.parse_args()
    rb = _load_rb_helpers()
    conn = connect()
    model, tokenizer = load(MODEL, adapter_path=args.adapter)

    system = SYSTEM_PROMPT.format(tools=json.dumps(TOOL_SCHEMAS, indent=2))
    records = []
    skip_count = 0
    sidecar = None
    if args.split:
        sidecar = args.out.replace(".json", f"_{args.split}_records.json")
        if os.path.exists(sidecar):
            with open(sidecar) as f:
                records = json.load(f)
            skip_count = len(records)
            print(f"Resuming {args.split} from example {skip_count} ({skip_count} records already saved)")
    splits = [args.split] if args.split else ("dev", "test")
    for split in splits:
        src = os.path.join(ROOT, "data", "splits", f"{split}.jsonl")
        with open(src) as f:
            examples = [json.loads(l) for l in f]
        for i, ex in enumerate(examples):
            if i < skip_count:
                continue
            question = ex["question"]
            if args.two_turn:
                pred_calls = _turn1_tool_calls(model, tokenizer, system, question)
                pred_outputs = _execute(conn, pred_calls)
                pred_answer = _turn2_answer(
                    model, tokenizer, system, question, pred_calls, pred_outputs
                )
            else:
                messages = [
                    {"role": "system", "content": system},
                    {"role": "user", "content": f"Q: {question}\nA:"},
                ]
                gen = _generate(model, tokenizer, messages)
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
                mode = "two-turn" if args.two_turn else "single-turn"
                print(f"  [{mode}] processed {i + 1} examples")
                if args.split and sidecar:
                    with open(sidecar, "w") as f:
                        json.dump(records, f, indent=2, default=str)

    # Save raw records for combination across splits
    if args.split:
        records_out = args.out.replace(".json", f"_{args.split}_records.json")
        with open(records_out, "w") as f:
            json.dump(records, f, indent=2, default=str)
        print(f"Saved {len(records)} records -> {records_out}")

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
        "two_turn": args.two_turn,
        "overall": overall,
        "per_slice": per_slice,
        "per_split": per_split,
    }
    out = args.out
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(json.dumps(report, indent=2))
    print(f"Eval report -> {out}")

    # Decision gate: abort if numeric faithfulness below spec threshold.
    if args.decision_gate:
        nf = overall.get("numeric_faithfulness", 0.0)
        if nf < 0.9:
            print(
                f"DECISION GATE FAILED: numeric_faithfulness {nf:.4f} < 0.9 threshold. "
                f"Aborting.",
                file=sys.stderr,
            )
            sys.exit(1)
        print(f"Decision gate passed: numeric_faithfulness {nf:.4f} >= 0.9")


if __name__ == "__main__":
    main()
