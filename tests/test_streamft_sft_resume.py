"""SFT resume must pin a local dataset by content (streamft 1.3.0)."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from streamft.checkpoint import load_checkpoint
from streamft.cli import save_sft_checkpoint, sft_checkpoint_config
from streamft.lm_resume import sft_data_fingerprint, validate_sft_resume
from streamft.lora import apply_lora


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


def test_sft_checkpoint_config_accepts_the_pinned_fingerprint(tmp_path):
    path = _write(tmp_path / "train.jsonl", [{"messages": []}])
    pinned = sft_data_fingerprint(str(path))
    _write(path, [{"messages": [{"role": "user", "content": "B"}]}])
    config = sft_checkpoint_config(
        _args(str(path)), "checkpoints/tiny", data_fingerprint=pinned)
    assert config["data"] == pinned


class _Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(8, 8, bias=False)

    def forward(self, x):
        return self.self_attn.q_proj(x)


def test_saves_reuse_the_fingerprint_pinned_at_run_start(tmp_path):
    """Replacing the JSONL mid-run must not re-pin later checkpoints to it."""
    path = _write(tmp_path / "train.jsonl", [{"messages": []}])
    pinned = sft_data_fingerprint(str(path))
    args = _args(str(path))
    model = apply_lora(_Tiny(), r_attn=2, alpha_attn=4)
    trainer = SimpleNamespace(opt=torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=1e-3))
    run = tmp_path / "run"

    def save(step, losses):
        save_sft_checkpoint(
            run, model, trainer, step=step, args=args,
            model_dir="checkpoints/tiny", losses=losses,
            times=[0.1] * len(losses), peaks=[0.5] * len(losses), ce0=None,
            sha_before="", wall_s=0.0, data_fingerprint=pinned)

    save(1, [1.0])
    first = load_checkpoint(run)["config"]["data"]

    _write(path, [{"messages": [{"role": "user", "content": "B"}]}])
    replaced = sft_data_fingerprint(str(path))
    assert replaced["sha256"] != pinned["sha256"]
    save(2, [1.0, 0.9])
    second = load_checkpoint(run)["config"]["data"]

    assert first == pinned
    assert second == pinned


def test_pinned_local_checkpoint_rejects_hub_or_missing_data(tmp_path):
    path = _write(tmp_path / "train.jsonl", [{"messages": []}])
    pinned = sft_data_fingerprint(str(path))
    with pytest.raises(ValueError, match="SFT data changed"):
        validate_sft_resume({"data": pinned}, None, "dolly")
    missing = tmp_path / "missing.jsonl"
    with pytest.raises(ValueError, match="SFT data changed"):
        validate_sft_resume(
            {"data": pinned}, sft_data_fingerprint(str(missing)), str(missing))
    assert validate_sft_resume(
        {"data": pinned}, sft_data_fingerprint(str(path)), str(path)) is None
