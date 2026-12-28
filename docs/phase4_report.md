# Phase 4 Final Report — Planner Co-Pilot Fine-Tuning

**Date:** 2026-12-16
**Model:** mlx-community/Qwen2.5-3B-Instruct-4bit
**Adapter:** adapters/sft_v2 (LoRA rank 16, seq 2048, locked at commit bd81ea3)
**Hardware:** MacBook Air M5 (16 GB, fanless, MLX via Metal)

---

## 1. Method

Phase 4 ships six deliverables from the spec:

| Task | Deliverable | Status |
|------|-------------|--------|
| 1 | Interaction event logger (`src/planner/monitor.py`, spec §7) | Complete |
| 2 | Dashboard metrics + alert rules (`src/planner/dashboard.py`, spec §7 thresholds) | Complete |
| 3 | Drift replay on schema-shifted set (`scripts/drift_replay.py`, spec §6) | Complete (results/drift_replay.json + results/drift_alert_timeline.json) |
| 4 | Final report (`docs/phase4_report.md`) | This document |
| 5 | README with clean-clone reproduction path (`README.md`) | Complete |
| 6 | 5-minute demo script (`tools/demo.py`) | Complete |

**Eval harness:** `scripts/eval_v1.py` single-turn mode (generate → execute → answer), run on 1000 examples (train 8000 / dev 500 / test 500 / schema-shifted test 300 splits are frozen). Section-5 metrics computed via `planner.eval`: schema validity, tool selection, execution accuracy, numeric faithfulness, abstention F1.

---

## 2. Results tables

### SFT v2 single-turn (eval_v4.json, accepted checkpoint, n=1000)

| Metric | Overall | single slice | multi slice | unanswerable | ambiguous | dev split | test split | §5 target |
|--------|---------|--------------|-------------|--------------|-----------|-----------|------------|-----------|
| Schema validity | 1.000 | 1.000 | 1.000 | n/a | n/a | 1.000 | 1.000 | ≥98% ✓ |
| Tool selection | 0.950 | 1.000 | 0.908 | 1.000 | 1.000 | 0.948 | 0.952 | ≥95% ✓ |
| Execution accuracy | 0.814 | 0.859 | 0.801 | n/a | n/a | 0.818 | 0.811 | ≥85% ✗ |
| Numeric faithfulness | 0.413 | 0.386 | 0.308 | 1.000 | 0.655 | 0.410 | 0.416 | ≥98% ✗ |
| Abstention F1 | 0.852 | n/a | n/a | 1.000 | 1.000 | 0.857 | 0.846 | ≥0.85 narrow miss |

### Two-turn (eval_v5.json, same adapter, n=1000)

| Metric | Overall | single slice | multi slice | unanswerable | ambiguous | dev split | test split |
|--------|---------|--------------|-------------|--------------|-----------|-----------|------------|
| Schema validity | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Tool selection | 0.889 | 1.000 | 1.000 | 0.371 | 0.000 | 0.880 | 0.898 |
| Execution accuracy | 0.687 | 0.859 | 0.767 | n/a | n/a | 0.670 | 0.704 |
| Numeric faithfulness | 0.493 | 0.669 | 0.292 | 1.000 | 0.673 | 0.504 | 0.482 |
| Abstention F1 | 0.373 | 0.000 | 0.000 | 0.541 | 0.000 | 0.375 | 0.370 |

### SFT v3 two-turn (eval_v3.json, n=1000)

| Metric | Overall | single slice | multi slice | unanswerable | ambiguous | dev split | test split | §5 target |
|--------|---------|--------------|-------------|--------------|-----------|-----------|-----------|------------|
| Schema validity | 0.086 | 0.260 | 0.000 | 0.000 | 0.000 | 0.072 | 0.100 | ≥98% ✗ |
| Tool selection | 0.454 | 1.000 | 0.152 | 0.371 | 0.491 | 0.468 | 0.440 | ≥95% ✗ |
| Execution accuracy | 0.070 | 0.212 | 0.000 | 0.000 | 0.000 | 0.062 | 0.079 | ≥85% ✗ |
| Numeric faithfulness | 0.680 | 0.685 | 0.644 | 1.000 | 0.491 | 0.654 | 0.706 | ≥98% ✗ |
| Abstention F1 | 0.588 | 0.000 | 0.000 | 0.541 | 0.659 | 0.542 | 0.639 | ≥0.85 ✗ |

**Decision gate:** numeric_faithfulness 0.680 < 0.9 → FAILED (exit code 1). `results/eval_v3.json` written before abort.

**SFT v3 vs SFT v2 two-turn:** numeric_faithfulness improved (0.680 vs 0.493) but schema validity collapsed (0.086 vs 1.000), tool selection regressed (0.454 vs 0.889), and execution accuracy collapsed (0.070 vs 0.687). The v3 adapter was trained on chat-format tool-message data ([user] → [assistant tool_call] → [tool result] → [assistant answer]) but evaluated in two-turn mode with turn-1/tool-calls-only system prompting — a format mismatch that degraded schema validity and tool selection. Numeric faithfulness improved because two-turn execution feeds real tool outputs into the answer, but the model rarely emits valid tool calls to execute.

### Drift replay (results/drift_replay.json)

| Metric | schema_shifted | frozen_test | Δ | §5 target (≥70% shifted) |
|--------|----------------|-------------|---|--------------------------|
| Schema validity | 1.000 | 1.000 | 0.000 | — |
| Tool selection | 0.943 | 0.952 | −0.009 | — |
| Execution accuracy | 0.000 | 0.811 | −0.811 | ✗ 70 pts below |
| Numeric faithfulness | 0.380 | 0.416 | −0.036 | — |
| Abstention F1 | 0.862 | 0.846 | +0.016 | — |
| n | 300 | 500 | — | — |

---

## 3. Failure analysis

### Numeric faithfulness is the structural ceiling (0.413 overall)

Single-turn inference must predict unobservable decimal values (e.g. `calc` results, inventory deltas) blind — the model emits an answer without ever seeing tool output. Two-turn eval (v5) improves overall nf to 0.493 but only on slices where the model already knew the tool call (single slice: 0.669). On the multi slice, two-turn nf drops to 0.292 because the model must chain two tool calls and the second call's arguments depend on the first call's real output, which single-turn training never conditions on.

Multi-slice numeric faithfulness is stuck ~0.29–0.31 across both single and two-turn modes. This is not an iteration problem — more training steps on the same single-turn objective will not close it. Closing it requires two-turn training from scratch (generate → execute → answer loop as the training objective), which is out of scope for this phase (DPO and two-turn training are explicitly out of scope per plan constraints).

### Execution accuracy just below target (0.814 vs ≥0.85)

Single-turn execution accuracy is 0.814 overall, 0.859 on single-tool questions but only 0.801 on multi-tool questions. The gap is concentrated in multi-tool chains where the second call's arguments must be correctly derived from the first call's real output — again a single-turn blind-prediction limitation.

### Schema-shift execution collapses to 0.0% (fails ≥70% target)

On `schema_shifted_test.jsonl` (renamed columns, different hierarchy), schema validity holds at 1.000 and tool selection stays strong at 0.943 — but execution accuracy drops to **0.000**. The model generates syntactically valid tool calls for the right tools, but those calls reference the original schema's column names and hierarchy, which no longer exist in the shifted data. Every **gold** tool call returns an error when executed through TOOL_FUNCS (verified by Step 1 triage: 0/479 shifted gold calls executable, 0.0%), so execution accuracy is artificially driven to zero despite perfect schema validity.

This is not fixable with more iterations on the same single-turn objective. The adapter was trained on the original schema and has no mechanism to adapt to column renames or hierarchy changes at inference time. Closing this gap requires either retraining on schema-augmented data or adding a schema-mapping/translation layer between predicted tool calls and tool execution.

### Tool selection degrades in two-turn mode (0.950 → 0.889)

Two-turn eval reduces tool selection from 0.950 to 0.889 overall, with catastrophic drops on unanswerable (1.000 → 0.371) and ambiguous (1.000 → 0.000) slices. The model over-calls tools when it should abstain. Abstention F1 collapses from 0.852 to 0.373. This confirms the adapter was optimized for single-turn tool selection, not for the generate → execute → answer loop.

### Schema-drift triage (Step 1)

The 0.0% schema-shift execution accuracy is a **data/harness bug**, not model brittleness. Step 1 triage (`scripts/triage_drift.py`) verified:

- **Gold self-consistency:** 0/479 shifted gold calls execute through TOOL_FUNCS (0.0%), vs 812/812 on original test (100.0%). Shifted gold calls use renamed argument names (`sku_id`, `period`, `forecast_as_of`, `weeks`) that don't match tool function signatures (`sku_group`, `month`, `cutoff_date`, `horizon`).
- **Prompt audit:** System prompt and `TOOL_SCHEMAS` use original arg names. Shifted names are absent from the prompt at inference time.
- **Faithfulness audit:** `numeric_faithfulness` compares answer numbers against the model's executed predicted tool outputs, not gold outputs. The 0.380 shifted faithfulness is consistent with execution failures — when calls error or return empty results, there are few numbers to match against.
- **Root cause:** data/harness bug — gold calls unexecutable. Recommended fix: either correct gold calls in `schema_shifted_test.jsonl` to use original arg names, or add an alias-resolution layer in `tools.py`.

See `results/drift_triage.json` and `results/drift_triage.md` for full details.

### Drift-detection alerts (Step 2)

Step 2 implemented rolling-window drift detection over a stream of 300 frozen-test then 300 schema-shifted requests (`scripts/drift_replay.py`). Alert rules fire on exec_error (>5% and >3× baseline; critical >15%), empty_result (>10% and >3× baseline), grounding_failures (baseline + 5 points), schema_validity (<97%), and fallback_rate (doubling over baseline).

Alert first-fire indices (window_start of the sliding 200-request window):

| Alert | First fire | Severity |
|-------|-----------|----------|
| exec_error | request 130 | warn |
| empty_result | request 170 | warn |
| grounding_failures | request 187 | warn |
| schema_validity | never fired | — |
| fallback_rate | request 234 | warn |

Drift starts at request 300 (first shifted request). The exec_error alert fires in the first window that includes shifted data (window 130–329), giving a time-to-detect of 0 requests after drift begins. No alerts fired on the clean frozen-test segment beyond baseline noise.

See `results/drift_alert_timeline.json` for per-window metrics and full alert details.

---

## 4. Limitations

1. **Single-turn only:** The adapter was trained and evaluated in single-turn mode. Two-turn results (v5) use the same adapter in a loop it was not trained for, so v5 numbers are a lower bound on what two-turn training could achieve.
2. **Numeric faithfulness unaddressed:** No mitigation for blind decimal prediction is implemented in this phase. The structural gap (0.413 vs ≥98% target) remains open.
3. **Drift replay complete:** Schema-shifted execution accuracy (0.000) is a data/harness bug — all 479 shifted gold calls use renamed arg names that don't match tool function signatures. See results/drift_triage.json and results/drift_alert_timeline.json.
4. **No DPO / no two-turn training:** Explicitly out of scope per plan constraints.
5. **Small drift set:** schema_shifted_test.jsonl has 300 examples; results may not generalize to broader distribution shift.
6. **SFT v3 training/eval format mismatch:** The v3 adapter was trained on chat-format tool messages ([user] → [assistant tool_call] → [tool result] → [assistant answer]) but evaluated in two-turn mode with tool-calls-only turn-1 prompting. Schema validity collapsed to 0.086 (vs 1.000 for v2 two-turn), tool selection to 0.454 (vs 0.889), execution accuracy to 0.070 (vs 0.687); only numeric faithfulness improved (0.680 vs 0.493). The decision gate (nf ≥ 0.9) still failed at 0.680. v3 results are not comparable to v2 until training and eval formats match.

---

## 5. Section-5 target scorecard (test split, SFT v2)

| Metric | Target | v4 (single-turn) | Status | v5 (two-turn, same adapter) |
|--------|--------|------------------|--------|-----------------------------|
| Schema validity | ≥98% | 1.000 | ✓ Met | 1.000 |
| Tool selection | ≥95% | 0.950 | ✓ Met | 0.889 |
| Execution accuracy | ≥85% | 0.811 | ✗ 3.9 pts below | 0.704 |
| Numeric faithfulness | ≥98% | 0.416 | ✗ 56 pts below | 0.482 |
| Abstention F1 | ≥0.85 | 0.846 | ⚠ narrow miss (0.846 vs 0.85 on test, 0.852 overall) | 0.370 |
| Schema-shift execution | ≥70% | — | ✗ 0.000 (data/harness bug — see drift triage) | — |

**SFT v3 two-turn (test split, eval_v3.json):** schema validity 0.100, tool selection 0.440, execution accuracy 0.079, numeric faithfulness 0.706, abstention F1 0.639. Decision gate failed (nf 0.680 < 0.9). Numeric faithfulness improved vs v2 two-turn on test (0.706 vs 0.482) but all other metrics regressed due to a training/eval format mismatch (chat-format tool messages in training vs tool-calls-only turn-1 prompting at eval), which collapsed schema validity to 0.100.

**Split provenance:** All headline numbers above are from the **test split only** (500 examples), not dev+test combined. Dev split numbers appear per-column in §2 results tables; scorecard and bottom-line figures are test-only.

**Bottom line:** Schema validity and tool selection meet section-5 targets on the test split. Abstention F1 (0.846) is a narrow miss (0.004 below 0.85 on test, 0.852 overall). Execution accuracy (0.811 vs ≥85%), numeric faithfulness (0.416 vs ≥98%), and schema-shift execution (0.000 vs ≥70%) are structural gaps — execution accuracy and numeric faithfulness stem from single-turn blind prediction; schema-shift execution is a data/harness bug (shifted gold calls use renamed arg names not matching tool function signatures), not model brittleness. All require two-turn training from scratch or schema-adaptation layers, not more iterations on the current objective.

---

## 6. Locked SFT v3 Two-Turn Results (2026-12-28)

After fixing the training/eval pipeline:
- **Shared prompts (`src/planner/prompts.py`):** single source of truth for Turn 1 (`TOOL_CALLS_ONLY_SYSTEM`, compact `TOOL_SCHEMAS`) and Turn 2 (`ANSWER_FROM_OUTPUTS_SYSTEM`, compact tool outputs).
- **Balanced JSON extraction (`scripts/run_baseline.py`):** replaced non-greedy regex with `json.JSONDecoder().raw_decode` + code-fence stripping.
- **Aligned training (`scripts/prepare_sft_v3.py`, `configs/train_v3_rank16.yaml`):** 16,000 compact examples (8,000 Turn-1 + 8,000 Turn-2, `ABSTAIN_OVERSAMPLE = 1`, canonical arg names, 0 exec errors, 0 unfaithful dropped), format-matched `valid_v3.jsonl` (1,000), `mask_prompt: true`, zero truncation warnings (`val 1.282 → 0.019`, `train 0.013` over 400 iters, 19m31s).
- **Alias-resolved gold execution (`scripts/eval_v1.py`, `scripts/drift_replay.py`):** 479/479 (100.0%) `schema_shifted_test` gold calls now execute cleanly.
- **Real quantization study (`scripts/quantize_study.py`):** uses `LoRALinear.fuse(dequantize=True)` for `fp16`/`bf16`/`8-bit` (avoiding 4-bit rounding loss before dequantization) and keeps `4-bit` in its exact unfused serving mode.

### Full Evaluation Scorecard (SFT v3, `adapters/sft_v3`)

| Metric | Spec Target | Frozen Test (`n=500`, `eval_v3_test_full.json`) | `single` (151) | `multi` (283) | `unanswerable` (40) | `ambiguous` (26) | Shifted (`n=300`, `eval_v3_shifted_full.json`) |
|--------|-------------|--------------------------------------------------|----------------|---------------|---------------------|------------------|-------------------------------------------------|
| Schema validity | ≥98% | **1.000** ✓ | 1.000 | 1.000 | n/a | n/a | **1.000** ✓ |
| Tool selection | ≥95% | 0.928 | 0.768 | **0.996** | **1.000** | **1.000** | 0.940 *(multi: 0.994)* |
| Execution accuracy | ≥85% (≥70% shifted) | 0.780 | **0.871** ✓ | 0.764 | n/a | n/a | **0.809** ✓ *(+10.9 pts over target)* |
| Numeric faithfulness | ≥98% | **0.998** ✓ *(499/500)* | 0.993 | **1.000** | **1.000** | **1.000** | **0.997** ✓ *(299/300)* |
| Abstention F1 | ≥0.85 | 0.790 | n/a | n/a | **1.000** | **1.000** | **0.862** ✓ |

### Quantization Study (`results/quant_study.json`, `n=25` per split)

| Precision | Model Footprint | Time (`n=25×2`) | `test` SV | `test` TS | `test` NF | `test` AF1 | `shifted` NF | `shifted` EA |
|-----------|-----------------|-----------------|-----------|-----------|-----------|------------|--------------|--------------|
| `fp16` | 5,724.6 MB (1.0×) | 587.3s | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | 0.727 |
| `bf16` | 5,724.6 MB (1.0×) | 612.7s | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | 0.727 |
| `8-bit` | 3,123.5 MB (1.8× smaller) | 426.2s | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | 0.727 |
| **`4-bit`** | **1,789.4 MB (3.2× smaller)** | **327.7s (1.8× faster)** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | 0.727 |

**Quantization gate:** 4-bit matches `fp16`/`bf16` with **0.0 pt loss** on numeric faithfulness (spec target: within 2 pts), while reducing parameter memory by **3.2×** and runtime by **1.8×**.

### Documented Residual Gaps (Frozen Splits Unmodified)

1. **`single` false abstentions (`tool_selection` 0.768, `abstention_f1` 0.790 on test):** `intent_20` (unanswerable) uses the same phrasing as `intent_01`/`intent_18` with `cutoff 2026-06-01`, causing the model to over-generalize `2026-*` cutoffs as unanswerable onto valid `2026-01-01` (and a few `2025-*`) queries. Recall on `unanswerable` and `ambiguous` is **1.000**.
2. **`multi` execution accuracy (0.764 test vs 0.871 `single`):** frozen generator data contains uninferable random `calc` expressions (`intent_13`/`intent_14`, e.g., `71 * 56`, `191 / 74`), unmentioned `cutoff_date`/`horizon: 8` args (`intent_07`/`intent_12`), and optional `sku_group` differences on `get_promos` (`intent_09`/`intent_25`).
3. **Unreported §5 items:** prompted frontier-model baseline and calibrated LLM-judge `explanation_quality` (`null`).

---
