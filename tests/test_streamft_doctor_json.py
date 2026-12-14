"""`streamft doctor --json`: machine-readable environment report."""
from __future__ import annotations

import json

from streamft import __version__
from streamft.doctor import _environment_report, main as doctor_main


def test_environment_json(capsys):
    assert doctor_main(["--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["streamft"] == __version__
    assert data["python"]
    assert data["platform"]
    assert isinstance(data["packages"], dict)
    assert "torch" in data["packages"]
    assert isinstance(data["cuda"], dict)
    assert "available" in data["cuda"]
    assert len(data["tips"]) == 2


def test_environment_report_is_serializable():
    report = _environment_report()
    json.dumps(report)
    assert report["streamft"] == __version__
    assert all(key in report["packages"] for key in
               ("torch", "transformers", "bitsandbytes", "safetensors",
                "datasets", "peft"))


def test_text_environment_still_works(capsys):
    assert doctor_main([]) == 0
    out = capsys.readouterr().out
    assert f"streamft {__version__}" in out
    assert "tip:" in out
