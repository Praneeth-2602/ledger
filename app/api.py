#!/usr/bin/env python3
"""FastAPI backend for the Ledger Planner Co-Pilot React UI.

Serves:
  - GET  /api/health          Model & DB readiness
  - POST /api/chat            Two-turn SFT v3 inference + explainability & provenance trace
  - GET  /api/tables          DuckDB table list with row counts
  - GET  /api/tables/{name}   Preview rows for a DuckDB table
  - POST /api/upload          Upload CSV/Parquet, save to data/uploads/, load staging table
  - GET  /api/evals           Locked SFT v3 evals, explanation quality, quant study, drift
  - GET  /api/events          Recent interaction events from data/events.jsonl

If web/dist exists, serves the built React SPA on /.

Run with:
    uvicorn app.api:app --host 127.0.0.1 --port 8000
"""
from __future__ import annotations

import importlib.util
import io
import json
import os
import re
import sys
import threading
import time
import uuid
from typing import Any

import duckdb
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from planner.eval import schema_validity  # noqa: E402
from planner.explain import score_record_rubric, trace_numbers  # noqa: E402
from planner.prompts import turn1_messages, turn2_messages  # noqa: E402
from planner.tools import DEFAULT_DB, TOOL_FUNCS, connect  # noqa: E402

MODEL_ID = "mlx-community/Qwen2.5-3B-Instruct-4bit"
ADAPTER_DIR = os.path.join(ROOT, "adapters", "sft_v3")
DB_PATH = os.path.join(ROOT, DEFAULT_DB)
UPLOAD_DIR = os.path.join(ROOT, "data", "uploads")
EVENTS_PATH = os.path.join(ROOT, "data", "events.jsonl")
WEB_DIST = os.path.join(ROOT, "web", "dist")
MAX_TOKENS = 512

app = FastAPI(title="Ledger Planner Co-Pilot API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Lazy singleton for MLX model (only loads on first /api/chat request)
_model_lock = threading.Lock()
_model_bundle: tuple[Any, Any] | None = None
_parse_gen_fn = None


def _get_parser():
    global _parse_gen_fn
    if _parse_gen_fn is None:
        spec = importlib.util.spec_from_file_location(
            "run_baseline", os.path.join(ROOT, "scripts", "run_baseline.py")
        )
        rb = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(rb)
        _parse_gen_fn = rb._parse_generation
    return _parse_gen_fn


def _get_model():
    global _model_bundle
    if _model_bundle is None:
        with _model_lock:
            if _model_bundle is None:
                from mlx_lm import load

                _model_bundle = load(MODEL_ID, adapter_path=ADAPTER_DIR)
    return _model_bundle


def _execute_calls(conn, calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    outs: list[dict[str, Any]] = []
    for c in calls:
        if not isinstance(c, dict) or "name" not in c:
            outs.append({"tool": None, "error": "invalid call object"})
            continue
        args = c.get("args", {})
        if not isinstance(args, dict):
            outs.append({"tool": c.get("name"), "error": "args must be an object"})
            continue
        try:
            outs.append(TOOL_FUNCS[c["name"]](conn, **args))
        except Exception as exc:  # noqa: BLE001
            outs.append({"tool": c.get("name"), "error": str(exc)})
    return outs


def _load_json(rel_path: str) -> dict[str, Any] | None:
    path = os.path.join(ROOT, rel_path)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def _safe_identifier(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_]+", "_", name or "").strip("_").lower()
    if not cleaned:
        raise HTTPException(status_code=400, detail="Invalid table name")
    return cleaned


def _json_safe(df: pd.DataFrame) -> list[dict[str, Any]]:
    return json.loads(df.to_json(orient="records", date_format="iso"))


class ChatRequest(BaseModel):
    question: str


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model": MODEL_ID,
        "adapter": "adapters/sft_v3",
        "model_loaded": _model_bundle is not None,
        "db_exists": os.path.exists(DB_PATH),
    }


@app.post("/api/chat")
def chat(req: ChatRequest) -> dict[str, Any]:
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    if not os.path.exists(DB_PATH):
        raise HTTPException(status_code=503, detail="Planning database not found")

    try:
        from mlx_lm import generate

        parse_gen = _get_parser()
        model, tokenizer = _get_model()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=503, detail=f"Model load failed: {exc}") from exc

    conn = connect(DB_PATH, read_only=True)
    t0 = time.time()
    try:
        with _model_lock:
            p1 = tokenizer.apply_chat_template(
                turn1_messages(question), tokenize=False, add_generation_prompt=True
            )
            gen1 = generate(model, tokenizer, prompt=p1, max_tokens=MAX_TOKENS, verbose=False)
            parsed1 = parse_gen(gen1)
            if isinstance(parsed1, list):
                pred_calls = parsed1
            elif isinstance(parsed1, dict):
                c = parsed1.get("tool_calls", [])
                pred_calls = c if isinstance(c, list) else []
            else:
                pred_calls = []

            pred_outputs = _execute_calls(conn, pred_calls)

            p2 = tokenizer.apply_chat_template(
                turn2_messages(question, pred_calls, pred_outputs),
                tokenize=False,
                add_generation_prompt=True,
            )
            gen2 = generate(model, tokenizer, prompt=p2, max_tokens=MAX_TOKENS, verbose=False)
            parsed2 = parse_gen(gen2)
            if isinstance(parsed2, dict):
                ans = parsed2.get("answer", "")
                pred_answer = ans if isinstance(ans, str) else str(ans)
            else:
                pred_answer = str(parsed2) if parsed2 is not None else ""
    finally:
        conn.close()

    latency_ms = round((time.time() - t0) * 1000, 1)
    rec = {
        "question": question,
        "predicted_tool_calls": pred_calls,
        "tool_outputs": pred_outputs,
        "predicted_answer": pred_answer,
    }
    is_schema_valid = schema_validity([rec]) == 1.0 if pred_calls else True
    explain = score_record_rubric(rec)
    traced = trace_numbers(pred_answer, pred_calls, pred_outputs)

    request_id = str(uuid.uuid4())
    try:
        os.makedirs(os.path.dirname(EVENTS_PATH), exist_ok=True)
        event = {
            "request_id": request_id,
            "timestamp": time.time(),
            "model_version": "sft_v3",
            "question": question,
            "tool_calls": pred_calls,
            "tool_errors": [
                o["error"] for o in pred_outputs if isinstance(o, dict) and "error" in o
            ],
            "final_answer": pred_answer,
            "grounding_check_result": len(explain["ungrounded_numbers"]) == 0,
            "schema_valid": is_schema_valid,
            "latency_ms": latency_ms,
            "fallback_used": False,
        }
        with open(EVENTS_PATH, "a") as f:
            f.write(json.dumps(event, default=str) + "\n")
    except OSError:
        pass

    return {
        "request_id": request_id,
        "question": question,
        "answer": pred_answer,
        "tool_calls": pred_calls,
        "tool_outputs": pred_outputs,
        "schema_valid": is_schema_valid,
        "latency_ms": latency_ms,
        "explain": explain,
        "traced_numbers": traced,
    }


@app.get("/api/tables")
def list_tables() -> dict[str, Any]:
    if not os.path.exists(DB_PATH):
        raise HTTPException(status_code=503, detail="Planning database not found")
    conn = connect(DB_PATH, read_only=True)
    try:
        names = [r[0] for r in conn.execute("SHOW TABLES").fetchall()]
        tables = []
        for name in names:
            cnt = conn.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0]
            cols = [r[0] for r in conn.execute(f'DESCRIBE "{name}"').fetchall()]
            tables.append({"name": name, "rows": int(cnt), "columns": cols})
        return {"tables": tables}
    finally:
        conn.close()


@app.get("/api/tables/{name}")
def preview_table(name: str, limit: int = Query(default=50, ge=1, le=500)) -> dict[str, Any]:
    if not os.path.exists(DB_PATH):
        raise HTTPException(status_code=503, detail="Planning database not found")
    conn = connect(DB_PATH, read_only=True)
    try:
        existing = {r[0] for r in conn.execute("SHOW TABLES").fetchall()}
        if name not in existing:
            raise HTTPException(status_code=404, detail=f"Table '{name}' not found")
        df = conn.execute(f'SELECT * FROM "{name}" LIMIT {int(limit)}').fetchdf()
        total = conn.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0]
        return {
            "name": name,
            "total_rows": int(total),
            "columns": list(df.columns),
            "rows": _json_safe(df),
        }
    finally:
        conn.close()


@app.post("/api/upload")
async def upload_data(
    file: UploadFile = File(...),
    table_name: str = Form(default=""),
) -> dict[str, Any]:
    filename = os.path.basename(file.filename or "upload.csv")
    lower = filename.lower()
    if not (lower.endswith(".csv") or lower.endswith(".parquet")):
        raise HTTPException(status_code=400, detail="Only .csv and .parquet files are supported")

    raw = await file.read()
    try:
        if lower.endswith(".csv"):
            df = pd.read_csv(io.BytesIO(raw))
        else:
            df = pd.read_parquet(io.BytesIO(raw))
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Failed to parse file: {exc}") from exc

    stem = os.path.splitext(filename)[0]
    target = _safe_identifier(table_name or f"uploaded_{stem}")
    if not target.startswith("uploaded_"):
        target = f"uploaded_{target}"

    os.makedirs(UPLOAD_DIR, exist_ok=True)
    saved_path = os.path.join(UPLOAD_DIR, filename)
    with open(saved_path, "wb") as f:
        f.write(raw)

    wconn = duckdb.connect(DB_PATH, read_only=False)
    try:
        wconn.register("tmp_upload_df", df)
        wconn.execute(f'CREATE OR REPLACE TABLE "{target}" AS SELECT * FROM tmp_upload_df')
    finally:
        wconn.close()

    return {
        "filename": filename,
        "table_name": target,
        "total_rows": int(len(df)),
        "columns": list(df.columns),
        "preview": _json_safe(df.head(25)),
    }


@app.get("/api/evals")
def get_evals() -> dict[str, Any]:
    return {
        "test": _load_json("results/eval_v3_test_full.json"),
        "shifted": _load_json("results/eval_v3_shifted_full.json"),
        "explanation_quality": _load_json("results/explanation_quality_v3.json"),
        "quant_study": _load_json("results/quant_study.json"),
        "drift_replay": _load_json("results/drift_replay.json"),
    }


@app.get("/api/events")
def get_events(limit: int = Query(default=30, ge=1, le=200)) -> dict[str, Any]:
    if not os.path.exists(EVENTS_PATH):
        return {"events": []}
    with open(EVENTS_PATH) as f:
        lines = [line.strip() for line in f if line.strip()]
    events = [json.loads(line) for line in lines[-limit:]][::-1]
    return {"events": events}


# Serve built React app when present
if os.path.isdir(WEB_DIST):
    assets_dir = os.path.join(WEB_DIST, "assets")
    if os.path.isdir(assets_dir):
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API route not found")
        target = os.path.join(WEB_DIST, full_path)
        if full_path and os.path.isfile(target):
            return FileResponse(target)
        return FileResponse(os.path.join(WEB_DIST, "index.html"))
