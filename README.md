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

5-minute end-to-end demo: aligned two-turn generate → execute → answer on 5 dev questions (SFT v3):

```bash
python3 tools/demo.py
```

Prints question → predicted tool calls → tool output → answer → grounding check for each question, plus summary metrics.

## Explainability & UI

Score explanation quality (rubric 1–5 + number-level provenance trace) and export a 50-example calibration sample:

```bash
python3 scripts/eval_explanation_quality.py
```

Launch the local React + FastAPI web app (chat + inline number provenance + explainability inspector + CSV/Parquet upload + locked evals):

```bash
uvicorn app.api:app --host 127.0.0.1 --port 8000
```

Then open `http://127.0.0.1:8000` (serves the built `web/dist` bundle directly). For frontend hot-reload during development:

```bash
cd web && npm run dev
```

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

## Section-5 targets (frozen test `n=500` & schema-shifted `n=300`)

| Metric | Target | SFT v2 single-turn (`eval_v4`, test) | **SFT v3 two-turn (`eval_v3_test_full`, test)** | **SFT v3 shifted (`eval_v3_shifted_full`, n=300)** |
|--------|--------|--------------------------------------|------------------------------------------------|----------------------------------------------------|
| Schema validity | ≥98% | 1.000 ✓ | **1.000** ✓ | **1.000** ✓ |
| Tool selection | ≥95% | 0.952 ✓ | 0.928 *(multi: 0.996)* | 0.940 *(multi: 0.994)* |
| Execution accuracy | ≥85% | 0.811 | 0.780 *(single: 0.871)* | **0.809** ✓ *(≥70% shifted)* |
| Numeric faithfulness | ≥98% | 0.416 | **0.998** ✓ *(499/500)* | **0.997** ✓ *(299/300)* |
| Abstention F1 | ≥0.85 | 0.846 | 0.790 *(recall: 1.000)* | **0.862** ✓ |
| Quantization (4-bit vs fp16) | ≤2 pts NF drop | — | **0.0 pt drop** *(1.000 vs 1.000, 3.2× smaller)* | **0.0 pt drop** *(1.000 vs 1.000)* |

Two-turn training with shared prompts (`src/planner/prompts.py`), `mask_prompt: true`, compact JSON (zero truncation), and real dequantization in `scripts/quantize_study.py` resolved the numeric-faithfulness ceiling (0.416 → **0.998**), the SFT v3 format mismatch (schema validity 0.100 → **1.000**), and the schema-shifted gold-call bug (0.000 → **0.809**). See `docs/phase4_report.md` for full failure analysis (remaining gaps: `intent_20` `cutoff 2026-06-01` over-generalization on `single` forecast queries and synthetic random `calc` / unmentioned args in the frozen `multi` split).
