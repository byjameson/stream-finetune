"""SFT resume must pin a local dataset by content (streamft 1.3.0)."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from streamft.cli import sft_checkpoint_config
from streamft.lm_resume import sft_data_fingerprint, validate_sft_resume


def _write(path, rows):
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def _args(dataset: str) -> SimpleNamespace:
    return SimpleNamespace(
        lora_r=8, lora_alpha=16, targets="all", seq=128,
        dataset=dataset, train_size=10, eval_size=2, lr=1e-4)


def test_local_sft_fingerprint_is_content_addressed(tmp_path):
    path = _write(tmp_path / "train.jsonl", [{"messages": []}])
    first = sft_data_fingerprint(str(path))
    assert first["name"] == "train.jsonl"
    assert first["bytes"] == path.stat().st_size
    assert len(first["sha256"]) == 64
    assert sft_data_fingerprint(str(path)) == first

    _write(path, [{"messages": []}, {"messages": [{"role": "user"}]}])
    second = sft_data_fingerprint(str(path))
    assert second["sha256"] != first["sha256"]
    assert second["bytes"] != first["bytes"]


def test_hub_dataset_and_missing_file_have_no_fingerprint(tmp_path):
    assert sft_data_fingerprint("dolly") is None
    assert sft_data_fingerprint(str(tmp_path / "missing.jsonl")) is None
    assert sft_data_fingerprint("") is None
    assert validate_sft_resume({}, None, "dolly") is None


def test_same_local_file_resumes_without_a_warning(tmp_path):
    path = _write(tmp_path / "train.jsonl", [{"messages": []}])
    fingerprint = sft_data_fingerprint(str(path))
    config = {"dataset": str(path), "data": fingerprint}
    assert validate_sft_resume(config, fingerprint, str(path)) is None


def test_changed_local_file_is_rejected(tmp_path):
    path = _write(tmp_path / "train.jsonl", [{"messages": []}])
    old = sft_data_fingerprint(str(path))
    _write(path, [{"messages": [{"role": "assistant", "content": "x"}]}])
    new = sft_data_fingerprint(str(path))
    with pytest.raises(ValueError, match="SFT data changed"):
        validate_sft_resume({"data": old}, new, str(path))


def test_legacy_checkpoint_without_fingerprint_warns(tmp_path):
    path = _write(tmp_path / "train.jsonl", [{"messages": []}])
    fingerprint = sft_data_fingerprint(str(path))
    warning = validate_sft_resume({}, fingerprint, str(path))
    assert warning and "no SFT data fingerprint" in warning


def test_sft_checkpoint_config_pins_local_data(tmp_path):
    path = _write(tmp_path / "train.jsonl", [{"messages": []}])
    config = sft_checkpoint_config(_args(str(path)), "checkpoints/tiny")
    assert config["dataset"] == str(path)
    assert config["data"] == sft_data_fingerprint(str(path))
    assert config["base"] == "tiny"


def test_sft_checkpoint_config_leaves_hub_data_unpinned():
    config = sft_checkpoint_config(_args("dolly"), "checkpoints/tiny")
    assert config["data"] is None
