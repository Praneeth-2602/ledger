# Planner Co-Pilot — Fine-Tuning Project

Local-first fine-tuning of Qwen2.5-3B-Instruct-4bit with Apple MLX on a MacBook Air M5 (16 GB). The model answers supply planners' questions by calling validated tools over planning data and explaining results with numbers traced to tool output.

## Install

```bash
pip install -r requirements.txt
```

Requires macOS with Apple Silicon (MLX runs on the M5 GPU via Metal). Python 3.14.

## Data build

Build the planning database (DuckDB) from the M5 (Walmart) dataset:

```bash
python3 scripts/build_db.py
```

Produces `data/planner.duckdb` with forecast_versions, overrides, promo_events, inventory_positions tables and the six tools (`get_forecast`, `compare_versions`, `get_overrides`, `get_promos`, `get_inventory`, `calc`).

## Eval

Run the section-5 eval on dev + test with the SFT v2 adapter:

```bash
python3 scripts/eval_v1.py --adapter adapters/sft_v2 --out results/eval.json
```

Runs single-turn (generate → execute → answer) on all 1000 examples and writes `results/eval.json` with schema validity, tool selection, execution accuracy, numeric faithfulness, and abstention F1 — overall, per slice, and per split.

Add `--two-turn` for generate → execute → answer loop (tool calls first, answer from real tool outputs).

## Drift replay

Stream the schema-shifted test set through the system and compare against the frozen test split:

```bash
python3 scripts/drift_replay.py
```

Writes `results/drift_replay.json` with per-slice metrics on `schema_shifted_test.jsonl` vs `test.jsonl`, including execution accuracy on the shifted set (section-5 target ≥70%).

## Demo

5-minute end-to-end demo: generate → execute → answer on 5 dev questions:

```bash
python3 tools/demo.py
```

Prints question → predicted tool calls → tool output → answer for each question, plus summary metrics.

## Results

| File | Contents |
|------|----------|
| `results/eval_v4.json` | SFT v2 single-turn eval (accepted checkpoint, n=1000) |
| `results/eval_v5.json` | Two-turn eval comparison (n=1000) |
| `results/drift_replay.json` | Schema-shifted vs frozen test comparison |
| `results/error_taxonomy.json` | Per-slice failure analysis |
| `results/quant_study.json` | fp16/bf16/8-bit/4-bit quantization study |
| `results/filter_report.json` | Training set filter report |
| `data/events.jsonl` | Interaction event log (spec section 7) |

## Section-5 targets (test)

| Metric | Target | SFT v2 (v4) |
|--------|--------|-------------|
| Schema validity | ≥98% | 1.000 ✓ |
| Tool selection | ≥95% | 0.950 ✓ |
| Execution accuracy | ≥85% | 0.814 |
| Numeric faithfulness | ≥98% | 0.413 |
| Abstention F1 | ≥0.85 | 0.852 ✓ |
| Schema-shift execution | ≥70% | see drift_replay.json |

Numeric faithfulness (0.413) is the structural gap — single-turn models must predict unobservable decimals blind. Closing it requires two-turn training from scratch, not more iterations.
