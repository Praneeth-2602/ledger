"""Interaction event logger (spec section 7).

Appends one JSONL line per interaction with all section-7 fields:
request id, timestamp, model version, question, tool calls, tool errors,
final answer, grounding-check result, latency, fallback used, optional user
feedback.
"""
from __future__ import annotations

import json
import os
from typing import Any


def log_event(event: dict[str, Any], path: str = "data/events.jsonl") -> None:
    """Append one interaction event as a JSONL line."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(event, default=str) + "\n")


def load_events(path: str = "data/events.jsonl") -> list[dict[str, Any]]:
    """Read all interaction events from the JSONL log."""
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]
