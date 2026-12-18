#!/usr/bin/env python3
"""Phase 4 Step 4: SFT v3 -- LoRA fine-tune Qwen2.5-3B-Instruct-4bit on round-3 data.

Trains on data/sft/train_v3.jsonl (chat format with tool messages:
[user] → [assistant tool_call] → [tool result] → [assistant answer]).
mlx-lm expects train.jsonl/valid.jsonl in the --data directory, so we stage a
v3 directory with symlinks to the round-3 files.

Only the 3B model is fine-tuned (spec section 3; larger models are out of
scope on this 16 GB fanless Air). Runs are checkpointed every --save-every
iterations and resume from adapters/sft_v3/adapters.safetensors if present,
so long runs can be continued across thermal-throttling pauses.

Saves the adapter to adapters/sft_v3/, the training config to
adapters/sft_v3/train_v3_config.json, and a training log to
results/sft_v3_training_log.txt.

Usage:
    python3 scripts/train_sft_v3.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

MODEL = "mlx-community/Qwen2.5-3B-Instruct-4bit"
DATA_DIR = os.path.join(ROOT, "data", "sft")
V3_DATA_DIR = os.path.join(DATA_DIR, "v3")  # staged train.jsonl/valid.jsonl
ADAPTER_DIR = os.path.join(ROOT, "adapters", "sft_v3")
ADAPTER_FILE = os.path.join(ADAPTER_DIR, "adapters.safetensors")
LOG_PATH = os.path.join(ROOT, "results", "sft_v3_training_log.txt")
CONFIG_PATH = os.path.join(ADAPTER_DIR, "train_v3_config.json")
YAML_CONFIG_PATH = os.path.join(ROOT, "configs", "train_v3_rank16.yaml")


def _stage_v3_data() -> None:
    """Create data/sft/v3/ with train.jsonl -> train_v3.jsonl, valid.jsonl -> valid.jsonl."""
    os.makedirs(V3_DATA_DIR, exist_ok=True)
    for name, src in (("train.jsonl", "train_v3.jsonl"), ("valid.jsonl", "valid.jsonl")):
        link = os.path.join(V3_DATA_DIR, name)
        target = os.path.join(DATA_DIR, src)
        if not os.path.exists(link):
            os.symlink(os.path.relpath(target, V3_DATA_DIR), link)


def _resolve_resume() -> str | None:
    """Determine whether to resume from an existing adapter.

    If adapters.safetensors exists but its LoRA rank doesn't match the
    YAML config rank, delete it and start fresh. mlx-lm cannot change
    LoRA rank mid-run, so resuming would silently train rank-8 tensors
    while advertising rank 16, producing an adapter that can't be loaded
    for evaluation.
    """
    if not os.path.exists(ADAPTER_FILE):
        return None

    # Read target rank from YAML config
    with open(YAML_CONFIG_PATH) as f:
        yaml_config = yaml.safe_load(f)
    target_rank = yaml_config.get("lora_parameters", {}).get("rank")

    # Read existing adapter's declared rank
    config_path = os.path.join(ADAPTER_DIR, "adapter_config.json")
    existing_rank = None
    if os.path.exists(config_path):
        with open(config_path) as f:
            adapter_config = json.load(f)
        existing_rank = adapter_config.get("lora_parameters", {}).get("rank")

    if existing_rank == target_rank:
        return ADAPTER_FILE

    # Rank mismatch — remove stale adapter and start fresh
    print(
        f"WARNING: existing adapter rank ({existing_rank}) != target rank ({target_rank}); "
        f"removing {ADAPTER_FILE} and starting fresh"
    )
    os.remove(ADAPTER_FILE)
    return None


def _build_cmd(resume: str | None) -> list[str]:
    cmd = [
        sys.executable, "-m", "mlx_lm.lora",
        "--model", MODEL,
        "--data", V3_DATA_DIR,
        "--train",
        "--batch-size", "1",
        "--grad-accumulation-steps", "4",
        "--grad-checkpoint",
        "--iters", "800",
        "--learning-rate", "1e-5",
        "--max-seq-length", "2048",
        "--steps-per-report", "10",
        "--steps-per-eval", "100",
        "--save-every", "100",
        "--val-batches", "25",
        "--adapter-path", ADAPTER_DIR,
        "--seed", "42",
        "-c", YAML_CONFIG_PATH,
    ]
    if resume:
        cmd += ["--resume-adapter-file", resume]
    return cmd


def _build_config(resume: str | None) -> dict:
    return {
        "model": MODEL,
        "iters": 800,
        "batch_size": 1,
        "grad_accumulation_steps": 4,
        "grad_checkpoint": True,
        "learning_rate": 1e-5,
        "max_seq_length": 2048,
        "adapter_dir": ADAPTER_DIR,
        "resume": resume,
        "data_dir": V3_DATA_DIR,
        "train_file": "train_v3.jsonl",
    }


def main() -> None:
    _stage_v3_data()
    os.makedirs(ADAPTER_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)

    resume = _resolve_resume()

    cmd = _build_cmd(resume)
    config = _build_config(resume)
    with open(CONFIG_PATH, "w") as f:
        json.dump(config, f, indent=2)

    print("Command:", " ".join(cmd))
    start = time.time()
    with open(LOG_PATH, "w") as log:
        proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, text=True)
    elapsed = time.time() - start
    print(f"mlx-lm LoRA exited with code {proc.returncode} in {elapsed:.1f}s")
    print(f"Training log -> {LOG_PATH}")
    print(f"Adapter -> {ADAPTER_FILE}")
    if proc.returncode != 0:
        sys.exit(proc.returncode)


if __name__ == "__main__":
    main()
