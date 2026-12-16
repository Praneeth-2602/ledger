"""Interaction event logger (spec section 7).

Appends one JSONL line per interaction with all section-7 fields:
request id, timestamp, model version, question, tool calls, tool errors,
final answer, grounding-check result, latency, fallback used, optional user
feedback.

New drift-detection fields (spec section 7, Step 2):
tool_exec_errors  list[str] — error types raised while executing predicted tool calls
empty_result      bool      — whether the executed tool returned no rows / empty result
schema_fingerprint str      — hash of the DB schema executed against, for drift detection
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Any


def schema_fingerprint(conn) -> str:
    """Hash of the database schema, for detecting schema drift between requests.

    Introspects every table's column names and types, sorts them for
    determinism, and returns a short hex digest. Same schema → same fingerprint;
    renamed columns/tables → different fingerprint.
    """
    tables = conn.execute("SHOW TABLES").fetchall()
    parts: list[str] = []
    for (table,) in tables:
        cols = conn.execute(f"DESCRIBE {table}").fetchall()
        col_defs = sorted(f"{c[0]}:{c[1]}" for c in cols)
        parts.append(f"{table}::{','.join(col_defs)}")
    blob = "|".join(sorted(parts))
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def log_event(event: dict[str, Any], path: str = "data/events.jsonl") -> None:
    """Append one interaction event as a JSONL line.

    The event dict may carry any section-7 fields plus the Step-2 drift fields:
    ``tool_exec_errors``, ``empty_result``, ``schema_fingerprint``.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(event, default=str) + "\n")


def load_events(path: str = "data/events.jsonl") -> list[dict[str, Any]]:
    """Read all interaction events from the JSONL log."""
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]
