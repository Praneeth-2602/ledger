# Planner Co-Pilot: Fine-Tuning Spec

Draft v1, 12 Dec 2026. Local-first project, trained with Apple MLX on a MacBook Air M5.

## 1. Goal

Build and fine-tune a small language model that answers supply planners' questions by calling validated tools over planning data (forecast versions, overrides, promos, inventory) and then explaining the result with numbers that can be traced back to tool output. Prove it with offline evals, then show monitoring and drift detection on replayed traffic.

**Example:** "Why did next month's forecast for SKU group X drop 12%?" The model compares forecast versions, checks overrides and promo events, and writes a short explanation in which every number comes from a tool result.

## 2. Scope

**In scope:** synthetic planning database built from public data, a tool library, a question generator, an eval harness, SFT of a small model with MLX, a quantization study, a local monitoring stack, and a written report.

**Out of scope:** real customer data, production deployment, ERP integration, multi-turn memory, UI beyond a CLI and a dashboard.

## 3. Hardware and stack

- **Machine:** MacBook Air M5 (16 GB base; 24 or 32 GB if configured). Memory is the limit, not compute. The Air is fanless, so long runs throttle: train in chunks with checkpoints.
- **Training:** `mlx-lm` LoRA/QLoRA tooling (`mlx_lm.lora`, `mlx_lm.fuse`, `mlx_lm.convert` for quantization).
- **Dev model:** a 3B-class instruct model with good tool-calling behavior, chosen in Phase 0 by running the baseline.
- **Stretch model:** a 7-8B model, only on 24-32 GB RAM or a short rented GPU run for the final result.
- **Data and tooling:** DuckDB, statsforecast and/or LightGBM, Python, pytest, Streamlit or Grafana for the dashboard.
- **Preference tuning:** DPO is optional. MLX tooling for it is less mature, so the default is rejection-sampling SFT (train on validated or planner-corrected outputs). Run DPO on rented GPU only if needed.

## 4. Data specification

**Source:** the M5 (Walmart) dataset: sales, prices, calendar events.

**Derived tables:**

- **forecast\_versions:** forecasts for each SKU group at 4 or more cutoff dates, produced by two or more models.
- **overrides:** simulated planner edits (rule-based, with reasons).
- **promo\_events:** derived from price drops and calendar events.
- **inventory\_positions:** from a base-stock simulator with service-level outputs.

**Tools:** `get_forecast`, `compare_versions`, `get_overrides`, `get_promos`, `get_inventory`, `calc`. Each tool has a typed JSON schema, unit tests, and deterministic output.

**Questions:** about 25 intents covering single-tool, multi-tool, unanswerable (about 10%) and ambiguous (about 5%) questions.

**Gold labels:** gold tool calls come from code. Paraphrases and explanation drafts come from a teacher LLM. A training example is kept only if its calls execute and its explanation passes the numeric-grounding check.

**Splits:**

| Split | Size | Rule |
| --- | --- | --- |
| Train | about 8,000 | SKU groups and cutoffs not in dev/test |
| Dev | about 500 | held-out SKU groups |
| Test (frozen) | about 500 | held-out SKU groups and cutoffs, never used for tuning |
| Schema-shifted test | about 300 | renamed columns, different hierarchy |

## 5. Eval specification

All metrics are reported overall and per intent slice. The thresholds below are initial targets; they are finalized at the Phase 1 checkpoint once baselines exist.

| Metric | Definition | Target (test) |
| --- | --- | --- |
| Schema validity | valid JSON for the right tool schema | 98% or more |
| Tool selection | correct tool(s) chosen | 95% or more |
| Execution accuracy | predicted calls return the same results as gold | 85% or more |
| Numeric faithfulness | answers with zero numbers absent from tool or `calc` output | 98% or more |
| Abstention | correct refusal or clarification on unanswerable and ambiguous | F1 of 0.85 or more |
| Explanation quality | LLM judge score, calibrated against 50-100 hand ratings | at least baseline plus 1 point |
| Schema-shift robustness | execution accuracy on shifted set | 70% or more |

**Baselines to report:** prompted base 3B, prompted frontier model (few-shot), SFT v1, SFT v2, and the quantized final model.

**Numeric-faithfulness rule:** any number in the answer must appear in a tool result, or be produced by the `calc` tool. The checker normalizes rounding, thousands separators and percentages.

## 6. Phases, deliverables and checkpoints

### Phase 0 (days 1-2): environment and feasibility

**Deliverables:**

- Repo skeleton, pinned environment, `make` targets.
- LoRA smoke test on about 100 examples.
- A memory and throughput log (peak RAM, tokens per second, max sequence length that fits).
- Chosen dev model, with the reason.

**Checkpoint:** a LoRA run completes at the target sequence length without running out of memory, and throughput is recorded. If it fails, drop to a smaller model before continuing.

### Phase 1 (week 1): data, tools, harness, baselines

**Deliverables:**

- Reproducible database build script (one command).
- Tool library with unit tests.
- Intent catalog (about 25 intents) and the question generator.
- Eval harness (all metrics in section 5) and the frozen splits.
- Baseline results table.

**Checkpoint:**

- The harness runs end-to-end on the test split.
- Gold calls score 100% execution accuracy (self-consistency).
- Baseline numbers are recorded and the section 5 thresholds are finalized.
- No training starts before this passes.

### Phase 2 (week 2): dataset and SFT v1

**Deliverables:**

- Training set of about 8,000 filtered examples, plus a filter report (how many rejected, and why).
- SFT v1 adapter and training log.
- Eval report v1 with per-slice results.

**Checkpoint:**

- Schema validity of 95% or more and execution accuracy clearly above the prompted base model.
- If SFT v1 is within about 2 points of the prompted frontier model on execution accuracy and faithfulness, record it as a finding and decide whether to continue or reframe.

### Phase 3 (week 3): error analysis, iteration, quantization

**Deliverables:**

- Error taxonomy from the worst slices.
- Data round 2 targeting those slices, and SFT v2 (with optional rejection-sampling round).
- Quantization study (fp16/bf16 vs 8-bit vs 4-bit) on all metrics, especially numeric faithfulness.
- Optional stretch: one 7-8B run if RAM allows or on rented GPU.

**Checkpoint:**

- SFT v2 meets the section 5 targets on test, or the gap is explained.
- The 4-bit model is within 2 points of full precision on faithfulness, or a higher-precision quant is chosen.

### Phase 4 (week 4): monitoring, drift demo, write-up

**Deliverables:**

- Interaction event logger (see section 7).
- Dashboard and alert rules.
- Drift replay: the schema-shifted set and a shifted question mix streamed through the system.
- Final report (method, results tables, failure analysis, honest limitations).
- README with a clean-clone reproduction path.
- A 5-minute demo script.

**Checkpoint:**

- Injected drift triggers the alerts.
- A fresh clone reproduces the data build, eval and demo from documented commands.
- Report and repo are complete.

## 7. Monitoring specification

**Event fields per interaction:** request id, timestamp, model version, question, tool calls, tool errors, final answer, grounding-check result, latency, fallback used, optional user feedback.

**Dashboards:**

- Schema-validity rate, execution-error rate, and numeric-grounding failures per 1,000 answers.
- Fallback rate, latency percentiles, cost proxy (tokens).
- Question-type mix over time, and an embedding-cluster drift score.

**Alerts (initial):** grounding failures above 2%, validity below 97%, fallback rate doubling over baseline, or a sustained drift score above its threshold.

**Rollout simulation:** shadow mode (model answers silently, compared against a stronger model), then a canary share with fallback to the larger model when confidence is low.

## 8. Risks and mitigations

- **RAM limits:** start at 3B, shorten sequences, and move the 8B run to rented GPU.
- **Thermal throttling:** train in short chunks with frequent checkpoints.
- **Prompting is already good enough:** that is a valid result. Report it and focus the contribution on the eval harness and monitoring.
- **Synthetic-data bias:** keep the schema-shifted test set and hand-check a sample of generated examples.
- **Judge unreliability:** calibrate against hand ratings and rely on the programmatic metrics for gating.

## 9. Final deliverables

1. Repository with database build, tools, generators, harness, training configs.
2. Trained adapter and quantized model.
3. Results report with baseline comparison and per-slice tables.
4. Monitoring stack with a drift demo.
5. README and demo script.
