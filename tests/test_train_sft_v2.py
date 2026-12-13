"""Tests for train_sft_v2 script (Task 4)."""

from __future__ import annotations

import os


def test_sft_v2_adapter_exists():
    assert os.path.exists("adapters/sft_v2/adapters.safetensors")
