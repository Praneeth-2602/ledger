"""Dashboard metrics and alert rules (spec section 7).

Computes per-1,000-answer rates from interaction events and checks alert
conditions over rolling windows of 200 requests (minimum 50 before
evaluating, with cooldown to avoid repeat firing):

- exec errors: warn if rate > 5% and > 3x baseline; critical if > 15%
- empty results: warn if rate > 10% and > 3x baseline
- grounding failures: relative alert when rate exceeds baseline by > 5 points
  absolute (2% remains the quality TARGET, not an alert threshold)
- schema validity: < 97%
- fallback rate: doubling over baseline

Each alert is a dict with schema: name, severity, window_size, observed_value,
threshold, baseline, timestamp.
"""

from __future__ import annotations

import time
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
            "tool_exec_error_rate": 0.0,
            "empty_result_rate": 0.0,
            "unknown_identifier_rate": 0.0,
            "latency_p50_ms": 0.0,
            "latency_p95_ms": 0.0,
            "cost_proxy_tokens": 0,
            "question_type_mix": {},
        }

    grounding_failures = sum(1 for e in events if not e.get("grounding_check_result", True))
    schema_invalid = sum(1 for e in events if not e.get("schema_valid", True))
    execution_errors = sum(1 for e in events if not e.get("execution_ok", True))
    fallbacks = sum(1 for e in events if e.get("fallback_used", False))
    tool_exec_errors = sum(1 for e in events if e.get("tool_exec_errors"))
    empty_results = sum(1 for e in events if e.get("empty_result", False))
    unknown_identifiers = sum(1 for e in events if e.get("unknown_identifier", False))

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
        "tool_exec_error_rate": tool_exec_errors / n,
        "empty_result_rate": empty_results / n,
        "unknown_identifier_rate": unknown_identifiers / n,
        "latency_p50_ms": p50,
        "latency_p95_ms": p95,
        "cost_proxy_tokens": sum(e.get("tokens", 0) for e in events),
        "question_type_mix": type_mix,
    }


def _alert(
    name: str,
    severity: str,
    window_size: int,
    observed_value: float,
    threshold: float | None,
    baseline: float | None,
) -> dict[str, Any]:
    """Build an alert dict with the standard alert-event schema."""
    return {
        "name": name,
        "severity": severity,
        "window_size": window_size,
        "observed_value": observed_value,
        "threshold": threshold,
        "baseline": baseline,
        "timestamp": time.time(),
    }


def check_window_alerts(
    metrics: dict[str, Any],
    baseline_metrics: dict[str, Any],
    window_size: int = 200,
) -> list[dict[str, Any]]:
    """Check alert conditions for a single window of events.

    Returns a list of alert dicts (name, severity, window_size, observed_value,
    threshold, baseline, timestamp). Returns an empty list when no alerts fire.
    """
    alerts: list[dict[str, Any]] = []

    # ---- exec errors: warn if > 5% and > 3x baseline; critical if > 15% ----
    eer = metrics.get("tool_exec_error_rate", 0.0)
    baseline_eer = baseline_metrics.get("tool_exec_error_rate", 0.0)
    if eer > 0.15:
        alerts.append(_alert(
            "exec_error", "critical", window_size, eer, 0.15, baseline_eer,
        ))
    elif eer > 0.05 and baseline_eer > 0 and eer > 3 * baseline_eer:
        alerts.append(_alert(
            "exec_error", "warn", window_size, eer, 3 * baseline_eer, baseline_eer,
        ))

    # ---- empty results: warn if > 10% and > 3x baseline ----
    err = metrics.get("empty_result_rate", 0.0)
    baseline_err = baseline_metrics.get("empty_result_rate", 0.0)
    if err > 0.10 and baseline_err > 0 and err > 3 * baseline_err:
        alerts.append(_alert(
            "empty_result", "warn", window_size, err, 3 * baseline_err, baseline_err,
        ))

    # ---- grounding failures: relative alert, baseline + 5 points absolute ----
    # 2% (20 per 1000) remains the quality TARGET, not an alert threshold.
    gf = metrics.get("numeric_grounding_failures_per_1000", 0.0)
    baseline_gf = baseline_metrics.get("numeric_grounding_failures_per_1000", 0.0)
    if baseline_gf > 0 and (gf - baseline_gf) > 50:  # > 5 points per 1000
        alerts.append(_alert(
            "grounding_failures", "warn", window_size, gf / 1000,
            (baseline_gf + 50) / 1000, baseline_gf / 1000,
        ))

    # ---- schema validity: < 97% ----
    sv = metrics.get("schema_validity_rate", 1.0)
    if sv < 0.97:
        alerts.append(_alert(
            "schema_validity", "warn", window_size, sv, 0.97, None,
        ))

    # ---- fallback rate: doubling over baseline ----
    fr = metrics.get("fallback_rate", 0.0)
    baseline_fr = baseline_metrics.get("fallback_rate", 0.0)
    if baseline_fr > 0 and fr >= 2 * baseline_fr:
        alerts.append(_alert(
            "fallback_rate", "warn", window_size, fr, 2 * baseline_fr, baseline_fr,
        ))

    return alerts


def stream_alerts(
    events: list[dict[str, Any]],
    baseline_metrics: dict[str, Any],
    window_size: int = 200,
    min_size: int = 50,
    cooldown_windows: int = 1,
) -> list[dict[str, Any]]:
    """Process events in sliding windows and return all triggered alerts.

    Slides a window of ``window_size`` events across the stream, computing
    metrics and checking alert conditions for each full window. A cooldown
    suppresses repeat firing of the same alert name on consecutive windows
    unless ``cooldown_windows`` windows have passed since the last fire.

    Returns a list of alert dicts, each augmented with ``window_start`` and
    ``window_end`` indices into the event stream.
    """
    alerts: list[dict[str, Any]] = []
    n = len(events)
    if n < min_size:
        return alerts

    # Track the last window index at which each alert name fired (for cooldown).
    last_fired: dict[str, int] = {}

    for start in range(0, n - window_size + 1):
        window = events[start : start + window_size]
        metrics = compute_metrics(window)
        window_alerts = check_window_alerts(metrics, baseline_metrics, window_size)

        for alert in window_alerts:
            name = alert["name"]
            last = last_fired.get(name, -cooldown_windows - 1)
            if start - last > cooldown_windows:
                alert["window_start"] = start
                alert["window_end"] = start + window_size - 1
                alerts.append(alert)
                last_fired[name] = start

    return alerts


def first_alert_index(
    alerts: list[dict[str, Any]], alert_name: str
) -> int | None:
    """Return the request index (window_start) where ``alert_name`` first fired,
    or None if it never fired."""
    for a in alerts:
        if a["name"] == alert_name:
            return a.get("window_start")
    return None
