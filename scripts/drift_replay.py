#!/usr/bin/env python3
"""Drift replay: single-turn eval on schema-shifted set vs frozen test.

STREAM mode: processes the first 300 frozen-test requests, then the 300
schema-shifted requests, as a single stream of 600 events. Computes
aggregate metrics per split (for results/drift_replay.json) and per-window
metrics + rolling-window alerts (for results/drift_alert_timeline.json).

Usage:
    python3 scripts/drift_replay.py
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from mlx_lm import generate, load  # noqa: E402

# Reuse eval_v1.py's generation + execution helpers.
spec = importlib.util.spec_from_file_location(
    "eval_v1", os.path.join(ROOT, "scripts", "eval_v1.py")
)
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)  # noqa: F841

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
from planner.dashboard import compute_metrics, stream_alerts, first_alert_index  # noqa: E402
from planner.monitor import schema_fingerprint  # noqa: E402

MODEL = "mlx-community/Qwen2.5-3B-Instruct-4bit"
ADAPTER_DIR = os.path.join(ROOT, "adapters", "sft_v3")

STREAM_FROZEN_N = 300  # first N frozen-test requests in the stream
STREAM_SHIFTED_N = 300  # all shifted requests in the stream
WINDOW_SIZE = 200
MIN_WINDOW = 50
MAX_TOKENS = 512

SYSTEM_PROMPT = (
    "You are a meticulous supply-planning assistant. Answer each question "
    "by calling the available tools. Output ONLY a JSON object with keys "
    '"tool_calls" (list of {{"name","args"}}) and "answer" (short explanation). '
    "If the question cannot be answered from the tools, output an empty "
    '"tool_calls" list and a refusal or clarification answer.\n\n'
    "Tools:\n{tools}"
)


def _generate(model, tokenizer, messages):
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    return generate(model, tokenizer, prompt=prompt, max_tokens=MAX_TOKENS, verbose=False)


def _execute(conn, calls, use_aliases: bool = False):
    outs = []
    for c in calls:
        if use_aliases:
            outs.append(call_with_alias_resolution(c["name"], conn, **c.get("args", {})))
        else:
            try:
                outs.append(TOOL_FUNCS[c["name"]](conn, **c.get("args", {})))
            except Exception:  # noqa: BLE001
                outs.append({"tool": c.get("name"), "error": "exception"})
    return outs


def _metrics(rs):
    return {
        "schema_validity": schema_validity(rs),
        "tool_selection": tool_selection(rs),
        "execution_accuracy": execution_accuracy(rs),
        "numeric_faithfulness": numeric_faithfulness(rs),
        "abstention_f1": abstention_f1(rs),
        "n": len(rs),
    }


def _run_examples(model, tokenizer, conn, system, examples, split_name):
    """Run aligned two-turn eval on a list of examples, returning per-example records."""
    records = []
    for ex in examples:
        question = ex["question"]
        gen1 = _generate(model, tokenizer, turn1_messages(question))
        parsed1 = ev.rb._parse_generation(gen1)
        if isinstance(parsed1, list):
            pred_calls = parsed1
        elif isinstance(parsed1, dict):
            c = parsed1.get("tool_calls", [])
            pred_calls = c if isinstance(c, list) else []
        else:
            pred_calls = []

        pred_outputs = _execute(conn, pred_calls, use_aliases=False)

        gen2 = _generate(model, tokenizer, turn2_messages(question, pred_calls, pred_outputs))
        parsed2 = ev.rb._parse_generation(gen2)
        if isinstance(parsed2, dict):
            ans = parsed2.get("answer", "")
            pred_answer = ans if isinstance(ans, str) else str(ans)
        else:
            pred_answer = str(parsed2) if parsed2 is not None else ""

        gold_calls = ex.get("gold_tool_calls") or []
        gold_outputs = _execute(conn, gold_calls, use_aliases=(split_name == "schema_shifted"))

        # Detect tool execution errors and empty results for event-log fields
        tool_exec_errors = []
        empty_result = False
        unknown_identifier = False
        for out in pred_outputs:
            if isinstance(out, dict) and "error" in out:
                tool_exec_errors.append(out.get("error", "exception"))
            if isinstance(out, dict) and out.get("n", 1) == 0:
                empty_result = True
            if isinstance(out, dict) and out.get("found") is False:
                unknown_identifier = True

        records.append({
            "question": question,
            "intent_id": ex["intent_id"],
            "category": ex["category"],
            "answerable": ex["answerable"],
            "split": split_name,
            "predicted_tool_calls": pred_calls,
            "tool_outputs": pred_outputs,
            "predicted_answer": pred_answer,
            "gold_tool_calls": gold_calls,
            "gold_tool_outputs": gold_outputs,
            # Step-2 drift event fields
            "tool_exec_errors": tool_exec_errors,
            "empty_result": empty_result,
            "unknown_identifier": unknown_identifier,
            "schema_fingerprint": schema_fingerprint(conn),
            "grounding_check_result": True,  # placeholder; computed by planner.eval
            "schema_valid": True,  # placeholder; computed by planner.eval
            "execution_ok": not bool(tool_exec_errors),
            "fallback_used": False,
            "latency_ms": 0,
            "tokens": 0,
        })
    return records


def _enrich_stream_record(r: dict, conn, split_name: str) -> dict:
    """Attach spec §7 monitoring / drift fields to an evaluated record."""
    pred_outputs = r.get("tool_outputs") or []
    tool_exec_errors = []
    empty_result = False
    unknown_identifier = False
    for out in pred_outputs:
        if isinstance(out, dict) and "error" in out:
            tool_exec_errors.append(out.get("error", "exception"))
        if isinstance(out, dict) and out.get("n", 1) == 0:
            empty_result = True
        if isinstance(out, dict) and out.get("found") is False:
            unknown_identifier = True
    rec = dict(r)
    rec["split"] = split_name
    rec.setdefault("tool_exec_errors", tool_exec_errors)
    rec.setdefault("empty_result", empty_result)
    rec.setdefault("unknown_identifier", unknown_identifier)
    rec.setdefault("schema_fingerprint", schema_fingerprint(conn))
    rec["grounding_check_result"] = numeric_faithfulness([r]) == 1.0
    rec["schema_valid"] = (
        schema_validity([r]) == 1.0 if r.get("predicted_tool_calls") else True
    )
    rec["execution_ok"] = not bool(tool_exec_errors)
    rec.setdefault("fallback_used", False)
    rec.setdefault("latency_ms", 0)
    rec.setdefault("tokens", 0)
    return rec


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Drift replay & rolling-window alerts.")
    parser.add_argument(
        "--frozen-records",
        default=None,
        help="Optional pre-evaluated frozen test records JSON (skips GPU re-run).",
    )
    parser.add_argument(
        "--shifted-records",
        default=None,
        help="Optional pre-evaluated schema-shifted records JSON (skips GPU re-run).",
    )
    args = parser.parse_args()

    conn = connect()

    if args.frozen_records and args.shifted_records:
        with open(args.frozen_records) as f:
            frozen_raw = json.load(f)[:STREAM_FROZEN_N]
        with open(args.shifted_records) as f:
            shifted_raw = json.load(f)[:STREAM_SHIFTED_N]
        print(
            f"Replaying saved records: {len(frozen_raw)} frozen + {len(shifted_raw)} shifted "
            f"= {len(frozen_raw) + len(shifted_raw)} events"
        )
        stream_records = [
            _enrich_stream_record(r, conn, "test") for r in frozen_raw
        ] + [
            _enrich_stream_record(r, conn, "schema_shifted") for r in shifted_raw
        ]
    else:
        model, tokenizer = load(MODEL, adapter_path=ADAPTER_DIR)
        system = SYSTEM_PROMPT.format(tools=json.dumps(TOOL_SCHEMAS, indent=2))

        with open(os.path.join(ROOT, "data", "splits", "test.jsonl")) as f:
            frozen_all = [json.loads(l) for l in f]
        with open(os.path.join(ROOT, "data", "splits", "schema_shifted_test.jsonl")) as f:
            shifted_all = [json.loads(l) for l in f]

        frozen_stream = frozen_all[:STREAM_FROZEN_N]
        shifted_stream = shifted_all[:STREAM_SHIFTED_N]

        print(
            f"Running stream: {len(frozen_stream)} frozen + {len(shifted_stream)} shifted "
            f"= {len(frozen_stream) + len(shifted_stream)} events"
        )

        stream_records = []
        stream_records.extend(_run_examples(model, tokenizer, conn, system, frozen_stream, "test"))
        stream_records.extend(_run_examples(model, tokenizer, conn, system, shifted_stream, "schema_shifted"))

    # ---- Aggregate metrics per split (backward compatibility) ----
    frozen_records = [r for r in stream_records if r["split"] == "test"]
    shifted_records = [r for r in stream_records if r["split"] == "schema_shifted"]

    result = {
        "frozen_test": _metrics(frozen_records),
        "schema_shifted": _metrics(shifted_records),
    }

    out = os.path.join(ROOT, "results", "drift_replay.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    print(f"Drift replay -> {out}")

    # ---- Per-window metrics + rolling-window alerts (drift detection) ----
    # Build baseline metrics from the first window of frozen-test data.
    baseline_events = stream_records[:WINDOW_SIZE]
    baseline_metrics = compute_metrics(baseline_events)

    alerts = stream_alerts(
        stream_records, baseline_metrics,
        window_size=WINDOW_SIZE, min_size=MIN_WINDOW, cooldown_windows=1,
    )

    # Per-window metrics
    windows = []
    n = len(stream_records)
    for start in range(0, n - WINDOW_SIZE + 1, WINDOW_SIZE):
        window = stream_records[start:start + WINDOW_SIZE]
        windows.append({
            "window_start": start,
            "window_end": start + len(window) - 1,
            "n": len(window),
            "metrics": compute_metrics(window),
        })
    # Handle trailing partial window
    if n % WINDOW_SIZE != 0:
        start = (n // WINDOW_SIZE) * WINDOW_SIZE
        window = stream_records[start:]
        windows.append({
            "window_start": start,
            "window_end": n - 1,
            "n": len(window),
            "metrics": compute_metrics(window),
        })

    # Alert first-fire index per alert name
    alert_first_fire = {}
    for alert_name in ("exec_error", "empty_result", "grounding_failures", "schema_validity", "fallback_rate"):
        idx = first_alert_index(alerts, alert_name)
        alert_first_fire[alert_name] = idx

    # Time-to-detect: request index where exec_error first fires after drift starts
    drift_start = STREAM_FROZEN_N  # shifted requests begin at index 300
    exec_error_idx = alert_first_fire.get("exec_error")
    time_to_detect = None
    if exec_error_idx is not None and exec_error_idx >= drift_start:
        time_to_detect = exec_error_idx - drift_start

    timeline = {
        "stream_n": n,
        "frozen_n": STREAM_FROZEN_N,
        "shifted_n": STREAM_SHIFTED_N,
        "window_size": WINDOW_SIZE,
        "min_window": MIN_WINDOW,
        "drift_start_index": drift_start,
        "baseline_metrics": baseline_metrics,
        "windows": windows,
        "alerts": alerts,
        "alert_first_fire": alert_first_fire,
        "time_to_detect_requests": time_to_detect,
        "generated_at": time.time(),
    }

    tl_out = os.path.join(ROOT, "results", "drift_alert_timeline.json")
    with open(tl_out, "w") as f:
        json.dump(timeline, f, indent=2, default=str)
    print(f"\nDrift alert timeline -> {tl_out}")
    print(f"Alerts fired: {[a['name'] for a in alerts]}")
    print(f"Alert first-fire: {alert_first_fire}")
    if time_to_detect is not None:
        print(f"Time-to-detect (exec_error after drift): {time_to_detect} requests")
    else:
        print("exec_error alert did not fire after drift start")


if __name__ == "__main__":
    main()
