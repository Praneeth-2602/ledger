# Ledger

Fine-tuning a small language model that answers supply planners' questions by calling validated tools over planning data (forecast versions, overrides, promos, inventory) — and explaining the result with numbers that can be traced back to tool output.

Local-first, trained with Apple MLX on a MacBook Air M5.

## What it is

**Ledger** is a fine-tuning project for a "Planner Co-Pilot" model. Given a question like *"Why did next month's forecast for SKU group X drop 12%?"*, the model:

1. Chooses and calls validated tools over planning data (`get_forecast`, `compare_versions`, `get_overrides`, `get_promos`, `get_inventory`, `calc`)
2. Writes a short explanation in which **every number comes from a tool result**

It's proven with offline evals, then demonstrated with monitoring and drift detection on replayed traffic.

## Status

Draft v1 (12 Dec 2026). This repo currently holds the fine-tuning spec under `docs/`. Implementation (database build, tool library, eval harness, SFT training, quantization study, monitoring stack) is tracked by the phases in the spec.

## Spec

The full fine-tuning spec lives in `docs/Planner Co-Pilot Fine-Tuning Spec.md`. It covers:

- **Goal & scope** — in scope: synthetic planning database (from the public M5/Walmart dataset), tool library, question generator, eval harness, MLX LoRA/QLoRA SFT, quantization study, local monitoring stack, written report. Out of scope: real customer data, production deployment, ERP integration, multi-turn memory, UI beyond CLI and dashboard.
- **Hardware & stack** — MacBook Air M5 (16 GB base; memory is the limit), `mlx-lm` LoRA/QLoRA, DuckDB, statsforecast / LightGBM, Python, pytest, Streamlit or Grafana.
- **Data spec** — derived tables (`forecast_versions`, `overrides`, `promo_events`, `inventory_positions`), six typed tools, ~25 intents, train/dev/test/schema-shifted splits.
- **Eval spec** — schema validity (≥98%), tool selection (≥95%), execution accuracy (≥85%), numeric faithfulness (≥98%), abstention F1 (≥0.85), explanation quality, schema-shift robustness (≥70%).
- **Phases & checkpoints** — Phase 0 environment/feasibility → Phase 1 data/tools/harness/baselines → Phase 2 dataset/SFT v1 → Phase 3 error analysis/SFT v2/quantization → Phase 4 monitoring/drift demo/write-up.
- **Monitoring** — interaction event logger, dashboards, alert rules (grounding failures >2%, validity <97%, fallback-rate doubling, sustained drift), shadow-mode then canary rollout simulation.
- **Risks & mitigations** — RAM limits, thermal throttling, synthetic-data bias, judge unreliability.

## Reproducing

A clean-clone reproduction path (data build, eval, demo from documented commands) is a Phase 4 checkpoint and will be added here as implementation progresses.

## License

To be determined.
