#!/usr/bin/env python3
"""Run the SFT adapter through the section-5 eval harness.

Loads mlx-community/Qwen2.5-3B-Instruct-4bit with an adapter, generates tool
calls + answers for dev/test (or schema_shifted_test), executes them against
the planning database, and reports overall and per-slice metrics to JSON.

By default this runs in aligned two-turn mode using planner.prompts (exact
1:1 match with scripts/prepare_sft_v3.py):

  1. Turn 1: model emits {"tool_calls": [...]} only (compact TOOL_SCHEMAS).
  2. We execute predicted tool calls against the DuckDB planning DB.
  3. Turn 2: model emits {"answer": "..."} using ONLY the real tool outputs.

Usage:
    python3 scripts/eval_v1.py --adapter adapters/sft_v3 --out results/eval_v3.json
    python3 scripts/eval_v1.py --adapter adapters/sft_v3 --split test --limit 100 --no-decision-gate
    python3 scripts/eval_v1.py --adapter adapters/sft_v3 --split schema_shifted_test --no-decision-gate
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
from planner.prompts import turn1_messages, turn2_messages  # noqa: E402
from planner.schemas import TOOL_SCHEMAS  # noqa: E402
from planner.tools import TOOL_FUNCS, call_with_alias_resolution, connect  # noqa: E402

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

MAX_TOKENS = 512


def _load_rb_helpers():
    spec = importlib.util.spec_from_file_location(
        "run_baseline", os.path.join(ROOT, "scripts", "run_baseline.py")
    )
    rb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rb)
    return rb


rb = _load_rb_helpers()


def _generate(model, tokenizer, messages, max_tokens: int = MAX_TOKENS):
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    return generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens, verbose=False)


def _execute(conn, calls, use_aliases: bool = False):
    outs = []
    for c in calls:
        if not isinstance(c, dict) or "name" not in c:
            outs.append({"tool": None, "error": "invalid call object"})
            continue
        args = c.get("args", {})
        if not isinstance(args, dict):
            outs.append({"tool": c.get("name"), "error": "args must be an object"})
            continue
        if use_aliases:
            outs.append(call_with_alias_resolution(c["name"], conn, **args))
        else:
            try:
                outs.append(TOOL_FUNCS[c["name"]](conn, **args))
            except Exception as exc:  # noqa: BLE001
                outs.append({"tool": c.get("name"), "error": str(exc)})
    return outs


def _turn1_tool_calls(model, tokenizer, question: str) -> list[dict]:
    """Two-turn step 1: model emits tool_calls only."""
    messages = turn1_messages(question)
    gen = _generate(model, tokenizer, messages, max_tokens=MAX_TOKENS)
    parsed = rb._parse_generation(gen)
    if isinstance(parsed, list):
        return parsed
    if isinstance(parsed, dict):
        calls = parsed.get("tool_calls", [])
        return calls if isinstance(calls, list) else []
    return []


def _turn2_answer(
    model,
    tokenizer,
    question: str,
    tool_calls: list[dict],
    tool_outputs: list[dict],
) -> str:
    """Two-turn step 2: model writes final answer from real tool outputs."""
    messages = turn2_messages(question, tool_calls, tool_outputs)
    gen = _generate(model, tokenizer, messages, max_tokens=MAX_TOKENS)
    parsed = rb._parse_generation(gen)
    if isinstance(parsed, dict):
        ans = parsed.get("answer", "")
        return ans if isinstance(ans, str) else str(ans)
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
        help="Use aligned generate -> execute -> answer loop. Default: enabled.",
    )
    parser.add_argument(
        "--no-two-turn",
        action="store_false",
        dest="two_turn",
        help="Use legacy single-turn mode (tool_calls + answer in one generation).",
    )
    parser.add_argument(
        "--decision-gate",
        action="store_true",
        default=True,
        help="Abort with non-zero exit if numeric_faithfulness < 0.9. Default: enabled.",
    )
    parser.add_argument(
        "--no-decision-gate",
        action="store_false",
        dest="decision_gate",
        help="Disable the numeric-faithfulness decision gate.",
    )
    parser.add_argument(
        "--split",
        choices=["dev", "test", "schema_shifted_test"],
        default=None,
        help="Only run one split. Default: run dev + test.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on examples per split for fast iteration.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing sidecar records file (only valid when adapter/mode match).",
    )
    args = parser.parse_args()

    conn = connect()
    model, tokenizer = load(MODEL, adapter_path=args.adapter)

    legacy_system = SYSTEM_PROMPT.format(tools=json.dumps(TOOL_SCHEMAS, indent=2))
    records = []
    skip_count = 0
    sidecar = None
    if args.split and args.resume:
        sidecar = args.out.replace(".json", f"_{args.split}_records.json")
        if os.path.exists(sidecar):
            with open(sidecar) as f:
                records = json.load(f)
            skip_count = len(records)
            print(f"Resuming {args.split} from example {skip_count} ({skip_count} records already saved)")
    elif args.split:
        sidecar = args.out.replace(".json", f"_{args.split}_records.json")

    splits = [args.split] if args.split else ("dev", "test")
    for split in splits:
        src = os.path.join(ROOT, "data", "splits", f"{split}.jsonl")
        with open(src) as f:
            examples = [json.loads(l) for l in f]
        if args.limit is not None:
            examples = examples[: args.limit]
        gold_use_aliases = split == "schema_shifted_test"
        for i, ex in enumerate(examples):
            if i < skip_count:
                continue
            question = ex["question"]
            if args.two_turn:
                pred_calls = _turn1_tool_calls(model, tokenizer, question)
                pred_outputs = _execute(conn, pred_calls, use_aliases=False)
                pred_answer = _turn2_answer(
                    model, tokenizer, question, pred_calls, pred_outputs
                )
            else:
                messages = [
                    {"role": "system", "content": legacy_system},
                    {"role": "user", "content": f"Q: {question}\nA:"},
                ]
                gen = _generate(model, tokenizer, messages, max_tokens=MAX_TOKENS)
                parsed = rb._parse_generation(gen)
                pred_calls = parsed.get("tool_calls", []) or []
                pred_answer = parsed.get("answer", "") or ""
                pred_outputs = _execute(conn, pred_calls, use_aliases=False)

            gold_calls = ex.get("gold_tool_calls") or []
            gold_outputs = _execute(conn, gold_calls, use_aliases=gold_use_aliases)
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
                print(f"  [{mode}:{split}] processed {i + 1}/{len(examples)}", flush=True)
                if args.split and sidecar:
                    with open(sidecar, "w") as f:
                        json.dump(records, f, indent=2, default=str)

    if args.split and sidecar:
        with open(sidecar, "w") as f:
            json.dump(records, f, indent=2, default=str)
        print(f"Saved {len(records)} records -> {sidecar}")

    overall = _metrics(records)
    per_slice = {}
    for cat in ("single", "multi", "unanswerable", "ambiguous"):
        sub = [r for r in records if r["category"] == cat]
        if sub:
            per_slice[cat] = _metrics(sub)
    per_split = {}
    for sp in ("dev", "test", "schema_shifted_test"):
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
