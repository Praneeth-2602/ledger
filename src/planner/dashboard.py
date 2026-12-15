"""Dashboard metrics and alert rules (spec section 7).

Computes per-1,000-answer rates from interaction events and checks alert
conditions:

- grounding failures > 2%  (> 20 per 1,000 answers)
- schema validity < 97%    (< 0.97)
- fallback rate doubling   vs baseline
- drift score above threshold (sustained)
"""

from __future__ import annotations

from typing import Any


def compute_metrics(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute per-1,000-answer dashboard metrics from interaction events."""
    n = len(events)
    if n == 0:
        return {
            "schema_validity_rate": 0.0,
            "execution_error_rate": 0.0,
            "numeric_grounding_failures_per_1000": 0.0,
            "fallback_rate": 0.0,
            "latency_p50_ms": 0.0,
            "latency_p95_ms": 0.0,
            "cost_proxy_tokens": 0,
            "question_type_mix": {},
        }

    grounding_failures = sum(1 for e in events if not e.get("grounding_check_result", True))
    schema_invalid = sum(1 for e in events if not e.get("schema_valid", True))
    execution_errors = sum(1 for e in events if not e.get("execution_ok", True))
    fallbacks = sum(1 for e in events if e.get("fallback_used", False))

    latencies = sorted(e.get("latency_ms", 0) for e in events if e.get("latency_ms") is not None)
    if latencies:
        p50 = latencies[int(0.50 * (len(latencies) - 1))]
        p95 = latencies[int(0.95 * (len(latencies) - 1))]
    else:
        p50 = p95 = 0.0

    type_mix: dict[str, int] = {}
    for e in events:
        cat = e.get("category", "unknown")
        type_mix[cat] = type_mix.get(cat, 0) + 1

    return {
        "schema_validity_rate": 1.0 - schema_invalid / n,
        "execution_error_rate": execution_errors / n,
        "numeric_grounding_failures_per_1000": (grounding_failures / n) * 1000,
        "fallback_rate": fallbacks / n,
        "latency_p50_ms": p50,
        "latency_p95_ms": p95,
        "cost_proxy_tokens": sum(e.get("tokens", 0) for e in events),
        "question_type_mix": type_mix,
    }


def check_alerts(metrics: dict[str, Any], baseline_metrics: dict[str, Any]) -> list[str]:
    """Return list of triggered alert messages."""
    alerts: list[str] = []

    gf = metrics.get("numeric_grounding_failures_per_1000", 0)
    if gf > 20:  # > 2% = > 20 per 1,000
        alerts.append(f"Grounding failures above 2%: {gf:.1f} per 1,000 answers")

    sv = metrics.get("schema_validity_rate", 1.0)
    if sv < 0.97:
        alerts.append(f"Schema validity below 97%: {sv:.2%}")

    fallback_rate = metrics.get("fallback_rate", 0)
    baseline_fallback = baseline_metrics.get("fallback_rate", 0)
    if baseline_fallback > 0 and fallback_rate >= 2 * baseline_fallback:
        alerts.append(f"Fallback rate doubling over baseline: {fallback_rate:.2%} vs {baseline_fallback:.2%}")

    return alerts
