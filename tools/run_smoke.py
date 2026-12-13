"""Phase 0 smoke test: run mlx-lm LoRA fine-tuning while logging peak RAM + throughput.

Usage:
    python3 tools/run_smoke.py [model] [iters]

Runs a short LoRA fine-tune and prints:
  - peak resident set size (MB)
  - wall-clock seconds
  - parsed iters/sec / tokens/sec from mlx-lm output
  - final training loss
"""

import json
import os
import re
import subprocess
import sys
import threading
import time


def peak_rss_mb(pid, stop):
    peak = 0
    while not stop.is_set():
        try:
            out = subprocess.run(
                ["ps", "-o", "rss=", "-p", str(pid)],
                capture_output=True, text=True, timeout=2,
            )
            rss = int(out.stdout.strip() or "0")
            if rss > peak:
                peak = rss
        except Exception:
            pass
        stop.wait(0.4)
    return peak / 1024.0  # KiB -> MiB


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else "mlx-community/Qwen2.5-0.5B-Instruct"
    iters = int(sys.argv[2]) if len(sys.argv) > 2 else 60

    cmd = [
        sys.executable, "-m", "mlx_lm", "lora",
        "--model", model,
        "--train",
        "--data", "data/smoke",
        "--max-seq-length", "256",
        "--batch-size", "4",
        "--iters", str(iters),
        "--learning-rate", "1e-4",
        "--fine-tune-type", "lora",
        "--adapter-path", "adapters/smoke",
        "--steps-per-report", "10",
        "--seed", "42",
    ]

    print(f"SMOKE TEST: model={model} iters={iters}")
    print(" ".join(cmd), "\n")

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    stop = threading.Event()
    sampler = threading.Thread(target=lambda: None, daemon=True)
    # capture peak in a list so the thread can write it
    peak = {"mb": 0.0}

    def sample():
        p = 0
        while not stop.is_set():
            try:
                out = subprocess.run(
                    ["ps", "-o", "rss=", "-p", str(proc.pid)],
                    capture_output=True, text=True, timeout=2,
                )
                rss = int(out.stdout.strip() or "0")
                if rss > p:
                    p = rss
            except Exception:
                pass
            stop.wait(0.4)
        peak["mb"] = p / 1024.0

    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()

    lines = []
    for line in proc.stdout:
        print(line, end="")
        lines.append(line)
    proc.wait()
    stop.set()
    sampler.join()

    full = "\n".join(lines)
    print("\n=== PHASE 0 SMOKE TEST RESULT ===")
    print(f"model        : {model}")
    print(f"iters        : {iters}")
    print(f"peak RAM     : {peak['mb']:.1f} MB")
    m = re.search(r"(\d+\.\d+)\s*iters/sec", full)
    print(f"throughput   : {m.group(0) if m else 'n/a'}")
    m2 = re.search(r"loss = ([\d.]+)", full)
    print(f"final loss   : {m2.group(1) if m2 else 'n/a'}")
    print("ok")


if __name__ == "__main__":
    main()
