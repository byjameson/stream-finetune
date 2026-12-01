"""Version metadata must agree across the package and pyproject."""
from __future__ import annotations

import subprocess
import sys
import tomllib
from pathlib import Path

import streamft


def test_package_version_matches_pyproject():
    root = Path(__file__).resolve().parents[1]
    data = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    assert streamft.__version__ == data["project"]["version"]


def test_readme_mentions_current_release():
    root = Path(__file__).resolve().parents[1]
    text = (root / "README.md").read_text(encoding="utf-8")
    assert f"release-{streamft.__version__}" in text
    assert f"streamft/{streamft.__version__}/" in text


def test_module_version_flag():
    root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [sys.executable, "-m", "streamft", "--version"],
        cwd=root, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    assert f"streamft {streamft.__version__}" in proc.stdout
