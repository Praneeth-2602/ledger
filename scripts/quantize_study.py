#!/usr/bin/env python3
"""Quantization study (fp16 / bf16 / 8-bit / 4-bit) on the aligned SFT v3 adapter.

Loads mlx-community/Qwen2.5-3B-Instruct-4bit with adapters/sft_v3, fuses the
LoRA adapter, applies real weight precision conversion (dequantizing
QuantizedLinear layers to nn.Linear for fp16/bf16, requantizing to 8-bit for
8-bit, keeping 4-bit for 4-bit), runs the aligned two-turn eval on test and
schema_shifted_test, and writes results/quant_study.json incrementally.

Usage:
    python3 scripts/quantize_study.py [--n 50] [--fresh]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

import mlx.core as mx
import mlx.nn as nn
from mlx_lm import generate, load  # noqa: E402
from planner.eval import evaluate  # noqa: E402
from planner.prompts import turn1_messages, turn2_messages  # noqa: E402
from planner.tools import TOOL_FUNCS, call_with_alias_resolution, connect  # noqa: E402

MODEL = "mlx-community/Qwen2.5-3B-Instruct-4bit"
ADAPTER_DIR = os.path.join(ROOT, "adapters", "sft_v3")
OUT = os.path.join(ROOT, "results", "quant_study.json")

QUANTS = ("fp16", "bf16", "8-bit", "4-bit")
SPLITS = ("test", "schema_shifted_test")
DEFAULT_EVAL_N = 50
MAX_TOKENS = 512


def _load_rb_helpers():
    spec = importlib.util.spec_from_file_location(
        "run_baseline", os.path.join(ROOT, "scripts", "run_baseline.py")
    )
    rb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rb)
    return rb


rb = _load_rb_helpers()


def _dir_size(path: str) -> int:
    total = 0
    if os.path.isdir(path):
        for _, _, files in os.walk(path):
            for name in files:
                try:
                    total += os.path.getsize(os.path.join(path, name))
                except OSError:
                    pass
    return total


def _model_param_bytes(model) -> int:
    """Estimate total memory footprint (bytes) of model parameters."""
    from mlx.utils import tree_flatten

    total = 0
    for _, arr in tree_flatten(model.parameters()):
        total += arr.nbytes
    return total


def _dequantize_module(module, dtype):
    """Replace QuantizedLinear layers with real full-precision nn.Linear layers."""
    def _recurse(mod):
        for key, child in list(mod.children().items()):
            if isinstance(child, nn.QuantizedLinear):
                w = mx.dequantize(
                    child.weight,
                    child.scales,
                    child.biases,
                    child.group_size,
                    child.bits,
                ).astype(dtype)
                bias = getattr(child, "bias", None)
                out_features, in_features = w.shape
                linear = nn.Linear(in_features, out_features, bias=bias is not None)
                linear.weight = w
                if bias is not None:
                    linear.bias = bias.astype(dtype)
                setattr(mod, key, linear)
            elif isinstance(child, list):
                new_list = []
                for item in child:
                    if isinstance(item, nn.Module):
                        _recurse(item)
                    new_list.append(item)
                setattr(mod, key, new_list)
            elif isinstance(child, nn.Module):
                _recurse(child)

    _recurse(module)
    module.set_dtype(dtype)
    return module


def _requantize_8bit(model):
    """Dequantize 4-bit QuantizedLinear layers and requantize them to 8-bit."""
    def _recurse(mod):
        for key, child in list(mod.children().items()):
            if isinstance(child, nn.QuantizedLinear):
                w = mx.dequantize(
                    child.weight,
                    child.scales,
                    child.biases,
                    child.group_size,
                    child.bits,
                )
                q8, s8, b8 = mx.quantize(w, group_size=child.group_size, bits=8)
                child.weight = q8
                child.scales = s8
                child.biases = b8
                child.bits = 8
            elif isinstance(child, list):
                for item in child:
                    if isinstance(item, nn.Module):
                        _recurse(item)
            elif isinstance(child, nn.Module):
                _recurse(child)

    _recurse(model)
    return model


def _fuse_lora(model, dequantize: bool = True):
    """Fuse any LoRALinear layers into their base layers.

    Using ``dequantize=True`` merges the full-precision LoRA delta into the
    dequantized weight without 4-bit rounding loss.
    """
    def _recurse(mod):
        for key, child in list(mod.children().items()):
            if hasattr(child, "fuse") and type(child).__name__ == "LoRALinear":
                fused = child.fuse(dequantize=dequantize)
                setattr(mod, key, fused)
            elif isinstance(child, list):
                for idx, item in enumerate(child):
                    if hasattr(item, "fuse") and type(item).__name__ == "LoRALinear":
                        child[idx] = item.fuse(dequantize=dequantize)
                    elif isinstance(item, nn.Module):
                        _recurse(item)
            elif isinstance(child, nn.Module):
                _recurse(child)

    _recurse(model)
    return model


def _requantize_linear_to_8bit(model):
    """Convert both nn.Linear and QuantizedLinear layers to 8-bit QuantizedLinear."""
    def _recurse(mod):
        for key, child in list(mod.children().items()):
            if isinstance(child, nn.QuantizedLinear):
                w = mx.dequantize(
                    child.weight,
                    child.scales,
                    child.biases,
                    child.group_size,
                    child.bits,
                )
                q8, s8, b8 = mx.quantize(w, group_size=child.group_size, bits=8)
                child.weight = q8
                child.scales = s8
                child.biases = b8
                child.bits = 8
            elif isinstance(child, nn.Linear):
                # Skip lm_head if huge; quantize transformer projections with group_size=64
                if child.weight.shape[-1] % 64 == 0:
                    q = nn.QuantizedLinear.from_linear(child, group_size=64, bits=8)
                    setattr(mod, key, q)
            elif isinstance(child, list):
                for item in child:
                    if isinstance(item, nn.Module):
                        _recurse(item)
            elif isinstance(child, nn.Module):
                _recurse(child)

    _recurse(model)
    return model


def _apply_quant(model, quant: str):
    """Apply real precision conversion for `quant` while preserving LoRA precision."""
    if quant == "4-bit":
        # Keep LoRALinear unfused on 4-bit base (exact serving mode evaluated on n=500/300).
        return model
    if quant == "fp16":
        model = _fuse_lora(model, dequantize=True)
        return _dequantize_module(model, mx.float16)
    if quant == "bf16":
        model = _fuse_lora(model, dequantize=True)
        return _dequantize_module(model, mx.bfloat16)
    if quant == "8-bit":
        model = _fuse_lora(model, dequantize=True)
        return _requantize_linear_to_8bit(model)
    raise ValueError(f"unknown quant: {quant}")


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


def _generate(model, tokenizer, messages):
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    return generate(model, tokenizer, prompt=prompt, max_tokens=MAX_TOKENS, verbose=False)


def _eval_split(model, tokenizer, conn, split: str, n: int):
    src = os.path.join(ROOT, "data", "splits", f"{split}.jsonl")
    with open(src) as f:
        examples = [json.loads(l) for l in f][:n]
    gold_use_aliases = split == "schema_shifted_test"
    records = []
    for ex in examples:
        question = ex["question"]
        gen1 = _generate(model, tokenizer, turn1_messages(question))
        parsed1 = rb._parse_generation(gen1)
        if isinstance(parsed1, list):
            pred_calls = parsed1
        elif isinstance(parsed1, dict):
            c = parsed1.get("tool_calls", [])
            pred_calls = c if isinstance(c, list) else []
        else:
            pred_calls = []

        pred_outputs = _execute(conn, pred_calls, use_aliases=False)

        gen2 = _generate(model, tokenizer, turn2_messages(question, pred_calls, pred_outputs))
        parsed2 = rb._parse_generation(gen2)
        if isinstance(parsed2, dict):
            ans = parsed2.get("answer", "")
            pred_answer = ans if isinstance(ans, str) else str(ans)
        else:
            pred_answer = str(parsed2) if parsed2 is not None else ""

        gold_calls = ex.get("gold_tool_calls") or []
        gold_outputs = _execute(conn, gold_calls, use_aliases=gold_use_aliases)
        records.append({
            "question": question,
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


def _write(results: dict) -> None:
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    tmp = OUT + ".tmp"
    with open(tmp, "w") as f:
        json.dump(results, f, indent=2)
    os.replace(tmp, OUT)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run real quantization study on SFT v3.")
    parser.add_argument("--n", type=int, default=DEFAULT_EVAL_N, help="Examples per split.")
    parser.add_argument("--fresh", action="store_true", help="Overwrite existing quant_study.json.")
    args = parser.parse_args()

    if not args.fresh and os.path.exists(OUT):
        with open(OUT) as f:
            results = json.load(f)
        print(f"Resuming from {OUT} ({len(results)} top-level keys)")
    else:
        results = {
            "model": MODEL,
            "adapter": ADAPTER_DIR,
            "two_turn": True,
            "eval_n_per_split": args.n,
            "splits": list(SPLITS),
        }

    conn = connect()
    for quant in QUANTS:
        if not args.fresh and quant in results and "numeric_faithfulness" in results[quant]:
            print(f"skip {quant} (already present)")
            continue
        print(f"=== quant {quant} ===", flush=True)
        t0 = time.time()
        model, tokenizer = load(MODEL, adapter_path=ADAPTER_DIR)
        model = _apply_quant(model, quant)
        param_bytes = _model_param_bytes(model)
        mx.eval(model.parameters())
        qu = {"quant": quant, "model_param_bytes": param_bytes}
        for split in SPLITS:
            records = _eval_split(model, tokenizer, conn, split, args.n)
            qu[split] = evaluate(records)
        qu["adapter_size_bytes"] = _dir_size(ADAPTER_DIR)
        qu["elapsed_seconds"] = round(time.time() - t0, 1)
        qu["numeric_faithfulness"] = qu["test"]["numeric_faithfulness"]
        qu["schema_validity"] = qu["test"]["schema_validity"]
        results[quant] = qu
        _write(results)
        print(
            f"{quant} done in {qu['elapsed_seconds']}s  "
            f"param_mb={param_bytes / 1e6:.1f}  "
            f"test nf={qu['test']['numeric_faithfulness']} sv={qu['test']['schema_validity']}  "
            f"shifted nf={qu['schema_shifted_test']['numeric_faithfulness']} ea={qu['schema_shifted_test']['execution_accuracy']}",
            flush=True,
        )
        del model, tokenizer
        mx.clear_cache()
    _write(results)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
