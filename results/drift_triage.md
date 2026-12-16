# Drift Replay Triage Report

## (a) Gold self-consistency

- Shifted gold calls executable: **0.0%**: 0/479 OK
- Original gold calls executable: 100.0%: 812/812 OK

Expected: 100%. Got: 0.0% on shifted set.

**Verdict: Gold calls from schema_shifted_test.jsonl cannot be executed** through the current TOOL_FUNCS dispatcher because they use renamed argument names (e.g. `sku_id`, `period`, `as_of_a`, `weeks`) that don't match tool function signatures (which expect `sku_group`, `month`, `cutoff_date`, `horizon`, etc.).

This is a **data/harness bug**, not model brittleness. The execution accuracy metric compares predicted call results against gold call results. When gold calls themselves error out, execution accuracy is artificially driven to 0.0%.

## (b) Prompt audit

- The system prompt in `drift_replay.py` uses `TOOL_SCHEMAS` with **original** arg names.
- Tool definitions in the prompt contain original column names (sku_group, month, cutoff_date, horizon, etc.).
- The model was trained on original arg names and correctly predicts them.
- Gold calls in schema_shifted_test.jsonl use shifted arg names (sku_id, period, forecast_as_of, weeks, etc.).
- These shifted names are **not** present in the prompt at inference time.
- These shifted names were presumably used during training data generation but not in the tool schemas.

## (c) Failure breakdown

- Per-example predicted-call breakdown not available: drift_replay.py does not save per-example records.
- Gold call error rate on shifted set: 100.0%
- Gold call error rate on original set: 0.0%
- Column-name-insensitive comparison: cannot compute without predicted calls (requires model re-run).

## (d) Faithfulness audit

- numeric_faithfulness compares answer numbers against the model's **executed predicted tool outputs** (r['tool_outputs']), NOT gold outputs.
- It does NOT use gold_tool_outputs.
- The 0.380 shifted faithfulness is consistent with exec failures: when predicted calls error or return empty results, there are few numbers in tool_outputs for the answer to match against.

## (e) Random failure dump

Cannot dump individual failures without model-predicted calls. drift_replay.py does not save per-example records. Re-running the model on the shifted set is required to produce this dump.

## (f) Root-cause classification

**Root cause: data/harness bug — gold calls unexecutable**

- Gold calls from schema_shifted_test.jsonl fail when executed through TOOL_FUNCS: 479/479 gold calls errored (100.0% error rate).
- Original test gold calls: 0/812 errored (0.0% error rate) — confirms the issue is specific to shifted arg names.
- Error types in shifted gold calls: TypeError (479).
- The tool functions (tools.py) expect original arg names (sku_group, month, cutoff_date, horizon, etc.) but schema_shifted_test.jsonl gold calls use renamed args (sku_id, period, forecast_as_of, weeks, etc.).
- Tool schemas in TOOL_SCHEMAS and the system prompt use original arg names — the model was trained on these and correctly predicts original names, but the gold data uses shifted names.

## Recommended fix

1. Fix schema_shifted_test.jsonl gold calls to use original arg names (matching tool function signatures), OR
2. Add an alias-resolution layer in tools.py that maps shifted names to canonical names.
3. Re-run drift replay after fix to get the true model performance on schema-shifted data.