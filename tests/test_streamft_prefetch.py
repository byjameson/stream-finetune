"""Tests for the double-buffered block prefetch path."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from streamft.disk_quant_store import LayerCache

ROOT = Path(__file__).resolve().parents[1]


def test_prefetch_requires_two_slots():
    cache = LayerCache(None, ["a", "b"], capacity=1)
    called = []
    cache.stage = lambda layer, i: called.append(i)
    cache.prefetch("b", 1)
    assert called == []
    cache.capacity = 2
    cache.prefetch("b", 1)
    assert called == [1]


def test_cli_exposes_prefetch_flag():
    proc = subprocess.run(
        [sys.executable, "-m", "streamft", "train", "--help"],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
        errors="replace")
    assert proc.returncode == 0
    assert "--prefetch" in proc.stdout
