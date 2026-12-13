"""Tests for mmap shard closing (14B on a small-RAM host)."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from streamft.disk_quant_store import DiskQuantStore

ROOT = Path(__file__).resolve().parents[1]


class FakeHandle:
    def __init__(self):
        self.closed = False

    def __exit__(self, *args):
        self.closed = True


def test_close_handles_closes_and_clears():
    store = DiskQuantStore.__new__(DiskQuantStore)
    first, second = FakeHandle(), FakeHandle()
    store._handles = {"a": first, "b": second}
    store.close_handles()
    assert store._handles == {}
    assert first.closed and second.closed


def test_cli_exposes_close_shards_flag():
    proc = subprocess.run(
        [sys.executable, "-m", "streamft", "train", "--help"],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
        errors="replace")
    assert proc.returncode == 0
    assert "--close-shards" in proc.stdout
