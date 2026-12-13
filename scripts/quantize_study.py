#!/usr/bin/env python3
"""Task 5: quantization study (fp16 / bf16 / 8-bit / 4-bit).

Loads mlx-community/Qwen2.5-3B-Instruct-4bit with the adapters/sft_v2 adapter,
applies each precision, runs the section-5 eval on test + schema_shifted_test,
and writes results/quant_study.json incrementally (resumable if interrupted).

Usage:
    python3 scripts/quantize_study.py
"""
from __future__ import annotations

import json
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

import mlx.core as mx
from mlx_lm import generate, load  # noqa: E402
from planner.eval import evaluate  # noqa: E402
from planner.schemas import TOOL_SCHEMAS  # noqa: E402
from planner.tools import TOOL_FUNCS, connect  # noqa: E402

MODEL = "mlx-community/Qwen2.5-3B-Instruct-4bit"
ADAPTER_DIR = os.path.join(ROOT, "adapters", "sft_v2")
OUT = os.path.join(ROOT, "results", "quant_study.json")

QUANTS = ("fp16", "bf16", "8-bit", "4-bit")
SPLITS = ("test", "schema_shifted_test")
EVAL_N = 50  # examples per split (scoped so the study finishes on a 16 GB Air)
MAX_TOKENS = 256

SYSTEM_PROMPT = (
    "You are a meticulous supply-planning assistant. Answer each question "
    "by calling the available tools. Output ONLY a JSON object with keys "
    '"tool_calls" (list of {{"name","args"}}) and "answer" (short explanation). '
    "If the question cannot be answered from the tools, output an empty "
    '"tool_calls" list and a refusal or clarification answer.\n\n'
    "Tools:\n{tools}"
)

_JSON_BLOCK = re_compile = None  # placeholder, replaced below


def _parse_generation(text: str) -> dict:
    """Best-effort parse of the model's JSON output (mirrors run_baseline)."""
    import re

    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{[\s\S]*?\}", text)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass
    return {"tool_calls": [], "answer": text}


def _execute(conn, calls):
    outs = []
    for c in calls:
        try:
            outs.append(TOOL_FUNCS[c["name"]](conn, **c.get("args", {})))
        except Exception:  # noqa: BLE001
            outs.append({"tool": c.get("name"), "error": "execution failed"})
    return outs


def _dir_size(path):
    total = 0
    if os.path.isdir(path):
        for _, _, files in os.walk(path):
            for name in files:
                try:
                    total += os.path.getsize(os.path.join(path, name))
                except OSError:
                    pass
    return total


def _apply_quant(model, quant):
    """Apply precision `quant` to a freshly loaded model (mutates in place)."""
    if quant == "4-bit":
        return model  # already a 4-bit QuantizedLinear model
    if quant == "fp16":
        model.set_dtype(mx.float16)
        return model
    if quant == "bf16":
        model.set_dtype(mx.bfloat16)
        return model
    if quant == "8-bit":
        return _requantize_8bit(model)
    raise ValueError(f"unknown quant: {quant}")


def _requantize_8bit(model):
    """Requantize every base-model QuantizedLinear layer from 4-bit to 8-bit.

    LoRA adapter layers (LoRALinear) are left untouched (fp32). Each QuantizedLinear
    keeps its group_size; only the code width changes 4 -> 8 and bits -> 8.
    """
    for module in model.modules():
        if type(module).__name__ != "QuantizedLinear":
            continue
        w = mx.dequantize(
            module.weight, module.scales, module.biases,
            module.group_size, module.bits,
        )
        q8, s8, b8 = mx.quantize(w, group_size=module.group_size, bits=8)
        module.weight = q8
        module.scales = s8
        module.biases = b8
        module.bits = 8
    return model


def _eval_split(model, tokenizer, conn, split, n):
    src = os.path.join(ROOT, "data", "splits", f"{split}.jsonl")
    with open(src) as f:
        examples = [json.loads(l) for l in f][:n]
    system = SYSTEM_PROMPT.format(tools=json.dumps(TOOL_SCHEMAS, indent=2))
    records = []
    for ex in examples:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": f"Q: {ex['question']}\nA:"},
        ]
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        gen = generate(model, tokenizer, prompt=prompt, max_tokens=MAX_TOKENS, verbose=False)
        parsed = _parse_generation(gen)
        pred_calls = parsed.get("tool_calls", []) or []
        pred_answer = parsed.get("answer", "") or ""
        pred_outputs = _execute(conn, pred_calls)
        gold_calls = ex.get("gold_tool_calls") or []
        gold_outputs = _execute(conn, gold_calls)
        records.append({
            "question": ex["question"],
            "intent_id": ex.get("intent_id"),
            "category": ex.get("category"),
            "answerable": ex.get("answerable"),
            "split": split,
            "predicted_tool_calls": pred_calls,
            "tool_outputs": pred_outputs,
            "predicted_answer": pred_answer,
            "gold_tool_calls": gold_calls,
            "gold_tool_outputs": gold_outputs,
        })
    return records


def _write(results):
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    tmp = OUT + ".tmp"
    with open(tmp, "w") as f:
        json.dump(results, f, indent=2)
    os.replace(tmp, OUT)


def main():
    if os.path.exists(OUT):
        with open(OUT) as f:
            results = json.load(f)
        print(f"Resuming from {OUT} ({len(results)} top-level keys)")
    else:
        results = {
            "model": MODEL,
            "adapter": ADAPTER_DIR,
            "eval_n_per_split": EVAL_N,
            "splits": list(SPLITS),
        }
    conn = connect()
    for quant in QUANTS:
        if quant in results and "numeric_faithfulness" in results[quant]:
            print(f"skip {quant} (already present)")
            continue
        print(f"=== quant {quant} ===", flush=True)
        t0 = time.time()
        model, tokenizer = load(MODEL, adapter_path=ADAPTER_DIR)
        model = _apply_quant(model, quant)
        qu = {"quant": quant}
        for split in SPLITS:
            records = _eval_split(model, tokenizer, conn, split, EVAL_N)
            qu[split] = evaluate(records)
        qu["adapter_size_bytes"] = _dir_size(ADAPTER_DIR)
        qu["elapsed_seconds"] = round(time.time() - t0, 1)
        # flatten primary-split metric so the top-level key carries it (test contract)
        qu["numeric_faithfulness"] = qu["test"]["numeric_faithfulness"]
        qu["schema_validity"] = qu["test"]["schema_validity"]
        results[quant] = qu
        _write(results)  # incremental, resumable
        print(
            f"{quant} done in {qu['elapsed_seconds']}s  "
            f"test numeric_faithfulness={qu['test']['numeric_faithfulness']}  "
            f"shifted numeric_faithfulness={qu['schema_shifted_test']['numeric_faithfulness']}",
            flush=True,
        )
        del model, tokenizer
    _write(results)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
