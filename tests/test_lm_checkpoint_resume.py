"""Resumable LM-shard checkpoints: periodic save + resume (CPU only).

The real LM path streams a quantized base on the GPU, so these tests drive the
same `train_lm_shard` helper with a tiny CPU model and synthetic random batches.
"""
from __future__ import annotations

import json
from argparse import Namespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from streamft import lm_resume
from streamft.adapter import load_adapter_with_config
from streamft.checkpoint import (apply_checkpoint_adapter, load_optimizer,
                                 load_resume, restore_rng)
from streamft.lm_resume import (lm_checkpoint_config, shard_fingerprint,
                                train_lm_shard, validate_lm_resume)
from streamft.lora import apply_lora, lora_state_dict


class _TinyLM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(8, 8, bias=False)
        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(8, 8, bias=False)

    def forward(self, x):
        return self.mlp.gate_proj(self.self_attn.q_proj(x))


def _model(seed: int = 0) -> _TinyLM:
    torch.manual_seed(seed)
    model = _TinyLM()
    apply_lora(model, r_attn=2, r_mlp=0, alpha_attn=4)
    return model


class _Trainer:
    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self.opt = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=1e-2)

    def step(self, xs, ys):
        self.opt.zero_grad(set_to_none=True)
        loss = F.mse_loss(self.model(xs), ys)
        loss.backward()
        self.opt.step()
        return float(loss.detach()), 0.0, 0.0


class _Sampler:
    """Same random-window contract as data.TrainSampler, tiny and CPU-only."""

    def __init__(self, seed: int = 1234) -> None:
        self.g = torch.Generator().manual_seed(seed)

    def batch(self, batch_size):
        return (torch.randn(2, 3, 8, generator=self.g),
                torch.randn(2, 3, 8, generator=self.g))


def _args(data) -> Namespace:
    return Namespace(lora_r=2, lora_alpha=4, targets="attn", seq=8, lr=1e-2,
                     data=str(data), eval_chunks=0, eval_seq=8)


def _shard(tmp_path, name: str = "train.pt", start: int = 0):
    path = tmp_path / name
    torch.save(torch.arange(start, start + 64, dtype=torch.int32), path)
    return path


def _run(model, sampler, *, start_step, total_steps, args, fingerprint,
         save_dir=None, save_every=0, losses=None, times=None, peaks=None,
         resume_sampler_state=None, trainer=None):
    trainer = trainer if trainer is not None else _Trainer(model)
    code = train_lm_shard(
        trainer, model, sampler, start_step=start_step, total_steps=total_steps,
        args=args, model_dir="tiny", fingerprint=fingerprint,
        save_dir=save_dir, save_every=save_every, losses=losses, times=times,
        peaks=peaks, resume_sampler_state=resume_sampler_state,
        log=lambda *a, **k: None)
    return trainer, code


def test_lm_periodic_saves_record_step_and_sampler_state(tmp_path, monkeypatch):
    data = _shard(tmp_path)
    fingerprint = shard_fingerprint(data)
    args = _args(data)
    saved_steps = []
    real_save = lm_resume.save_lm_checkpoint

    def spy(*a, **kw):
        saved_steps.append(kw["step"])
        return real_save(*a, **kw)

    monkeypatch.setattr(lm_resume, "save_lm_checkpoint", spy)
    model = _model()
    trainer, code = _run(
        model, _Sampler(), start_step=0, total_steps=5, args=args,
        fingerprint=fingerprint, save_dir=tmp_path / "run", save_every=2)
    assert code == 0
    assert saved_steps == [2, 4, 5]

    payload = load_resume(tmp_path / "run")[0]
    assert payload["step"] == 5
    assert payload["config"]["mode"] == "lm"
    assert len(payload["history"]["losses"]) == 5
    assert payload["extra"]["kind"] == "lm"
    assert "sampler_rng" in payload["extra"]
    assert trainer.opt.state_dict()["state"]


def test_lm_resume_continues_optimizer_and_reaches_total_target(tmp_path):
    data = _shard(tmp_path)
    fingerprint = shard_fingerprint(data)
    args = _args(data)

    # Uninterrupted reference run.
    full = _model()
    full_losses, full_times, full_peaks = [], [], []
    full_trainer, code = _run(
        full, _Sampler(), start_step=0, total_steps=5, args=args,
        fingerprint=fingerprint, losses=full_losses, times=full_times,
        peaks=full_peaks)
    assert code == 0

    # Save a checkpoint after two steps, then resume to the same 5-step target.
    partial = _model()
    run = tmp_path / "run"
    _, code = _run(
        partial, _Sampler(), start_step=0, total_steps=2, args=args,
        fingerprint=fingerprint, save_dir=run, save_every=0)
    assert code == 0

    payload, state, meta, step, warm = load_resume(run)
    assert step == 2 and warm is False
    assert len(payload["history"]["losses"]) == 2
    resumed = _model()
    apply_checkpoint_adapter(resumed, state, meta)
    resumed_trainer = _Trainer(resumed)
    load_optimizer(resumed_trainer.opt, payload)
    restore_rng(payload["rng"])
    resumed_losses = list(payload["history"]["losses"])
    resumed_times = list(payload["history"]["times"])
    resumed_peaks = list(payload["history"]["peaks"])

    _, code = _run(
        resumed, _Sampler(), start_step=step, total_steps=5, args=args,
        fingerprint=fingerprint, losses=resumed_losses, times=resumed_times,
        peaks=resumed_peaks,
        resume_sampler_state=payload["extra"]["sampler_rng"],
        trainer=resumed_trainer)
    assert code == 0
    assert len(resumed_losses) == 5  # total target, not 2 + 5

    expected = lora_state_dict(full)
    got = lora_state_dict(resumed)
    assert set(got) == set(expected)
    for key in expected:
        assert torch.allclose(got[key], expected[key], atol=1e-6), key

    full_state = full_trainer.opt.state_dict()
    resumed_state = resumed_trainer.opt.state_dict()
    for key in full_state["state"]:
        for field in ("exp_avg", "exp_avg_sq"):
            assert torch.allclose(resumed_state["state"][key][field],
                                  full_state["state"][key][field], atol=1e-6)
        assert resumed_state["state"][key]["step"] == full_state["state"][key]["step"]
    assert resumed_losses[2:] == pytest.approx(full_losses[2:], abs=1e-5)


def test_lm_resume_rejects_changed_dataset_and_sequence(tmp_path):
    data_a = _shard(tmp_path, "a.pt", start=0)
    data_b = _shard(tmp_path, "b.pt", start=1)
    fp_a = shard_fingerprint(data_a)
    fp_b = shard_fingerprint(data_b)
    assert fp_a["sha256"] != fp_b["sha256"]
    args = _args(data_a)
    config = lm_checkpoint_config(args, "tiny", fp_a)

    validate_lm_resume(config, fp_a, 8)  # matching shard is accepted

    with pytest.raises(ValueError, match="fingerprint changed"):
        validate_lm_resume(config, fp_b, 8)
    with pytest.raises(ValueError, match="seq"):
        validate_lm_resume(config, fp_a, 16)
    with pytest.raises(ValueError, match="SFT"):
        validate_lm_resume({"dataset": "rows.jsonl", "seq": 8}, fp_a, 8)
    with pytest.raises(ValueError, match="no LM dataset fingerprint"):
        validate_lm_resume({}, fp_a, 8)


def test_lm_corrupt_checkpoint_has_a_clear_error(tmp_path):
    run = tmp_path / "broken"
    run.mkdir()
    (run / "trainer_state.pt").write_bytes(b"not a torch file")
    with pytest.raises(ValueError, match="could not read"):
        load_resume(run)


def test_lm_save_every_zero_keeps_compatible_final_artifacts(
        tmp_path, monkeypatch):
    data = _shard(tmp_path)
    fingerprint = shard_fingerprint(data)
    args = _args(data)
    saved_steps = []
    real_save = lm_resume.save_lm_checkpoint

    def spy(*a, **kw):
        saved_steps.append(kw["step"])
        return real_save(*a, **kw)

    monkeypatch.setattr(lm_resume, "save_lm_checkpoint", spy)
    model = _model()
    run = tmp_path / "run"
    _, code = _run(
        model, _Sampler(), start_step=0, total_steps=3, args=args,
        fingerprint=fingerprint, save_dir=run, save_every=0)
    assert code == 0
    assert saved_steps == [3]  # no periodic saves, one final checkpoint
    assert not list(run.glob("*.tmp"))

    state, meta, resolved = load_adapter_with_config(run / "adapter.pt")
    assert resolved == run / "adapter.pt"
    expected = lora_state_dict(model)
    assert set(state) == set(expected)
    for key in expected:
        assert torch.equal(state[key], expected[key])
    config = json.loads((run / "adapter_config.json").read_text(encoding="utf-8"))
    assert config["r"] == 2 and config["alpha"] == 4
    assert config["targets"] == "attn" and config["base"] == "tiny"
    assert config["step"] == 3 and config["mode"] == "lm"
    assert meta["alpha"] == 4

    # No --save directory: the old behaviour must not write anything.
    saved_steps.clear()
    _, code = _run(
        _model(seed=1), _Sampler(seed=7), start_step=0, total_steps=2,
        args=args, fingerprint=fingerprint, save_dir=None)
    assert code == 0
    assert saved_steps == []
