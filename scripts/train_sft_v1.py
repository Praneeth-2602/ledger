#!/usr/bin/env python3
"""Phase 2: SFT v1 -- LoRA fine-tune Qwen2.5-3B-Instruct-4bit via mlx-lm.

Only the 3B model is fine-tuned (spec section 3; larger models are out of
scope on this 16 GB fanless Air). Runs are checkpointed every --save-every
iterations and resume from adapters/sft_v1/adapters.safetensors if present,
so long runs can be continued across thermal-throttling pauses.

Saves the adapter to adapters/sft_v1/, the training config to
adapters/sft_v1/train_v1_config.json, and a training log to
results/sft_v1_training_log.txt.

Usage:
    python3 scripts/train_sft_v1.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

MODEL = "mlx-community/Qwen2.5-3B-Instruct-4bit"
DATA_DIR = os.path.join(ROOT, "data", "sft")
ADAPTER_DIR = os.path.join(ROOT, "adapters", "sft_v1")
ADAPTER_FILE = os.path.join(ADAPTER_DIR, "adapters.safetensors")
LOG_PATH = os.path.join(ROOT, "results", "sft_v1_training_log.txt")
CONFIG_PATH = os.path.join(ADAPTER_DIR, "train_v1_config.json")


def main() -> None:
    os.makedirs(ADAPTER_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)

    resume = ADAPTER_FILE if os.path.exists(ADAPTER_FILE) else None

    cmd = [
        sys.executable, "-m", "mlx_lm.lora",
        "--model", MODEL,
        "--data", DATA_DIR,
        "--train",
        "--batch-size", "1",
        "--grad-accumulation-steps", "4",
        "--grad-checkpoint",
        "--iters", "600",
        "--learning-rate", "1e-5",
        "--max-seq-length", "1024",
        "--steps-per-report", "10",
        "--steps-per-eval", "100",
        "--save-every", "100",
        "--val-batches", "25",
        "--adapter-path", ADAPTER_DIR,
        "--seed", "42",
    ]
    if resume:
        cmd += ["--resume-adapter-file", resume]

    config = {
        "model": MODEL,
        "iters": 600,
        "batch_size": 1,
        "grad_accumulation_steps": 4,
        "grad_checkpoint": True,
        "learning_rate": 1e-5,
        "max_seq_length": 1024,
        "adapter_dir": ADAPTER_DIR,
        "resume": resume,
    }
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
