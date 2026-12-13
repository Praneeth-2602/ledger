"""Tests for train_sft_v2 script (Task 4)."""

from __future__ import annotations

import os
import sys

import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)


def test_sft_v2_adapter_exists():
    assert os.path.exists("adapters/sft_v2/adapters.safetensors")


def test_training_uses_max_seq_length_2048():
    from scripts.train_sft_v2 import _build_cmd

    cmd = _build_cmd(None)
    assert "--max-seq-length" in cmd
    idx = cmd.index("--max-seq-length")
    assert cmd[idx + 1] == "2048"


def test_training_uses_lora_rank_16():
    from scripts.train_sft_v2 import _build_cmd

    cmd = _build_cmd(None)
    assert "-c" in cmd
    config_path = cmd[cmd.index("-c") + 1]
    with open(config_path) as f:
        config = yaml.safe_load(f)
    assert config["lora_parameters"]["rank"] == 16


def test_config_dict_has_max_seq_length_2048():
    from scripts.train_sft_v2 import _build_config

    config = _build_config(None)
    assert config["max_seq_length"] == 2048
