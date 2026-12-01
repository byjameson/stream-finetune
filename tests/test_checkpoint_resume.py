"""Resumable SFT checkpoints: atomic adapter/optimizer state (CPU only)."""
from __future__ import annotations

import json

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from streamft.checkpoint import (apply_checkpoint_adapter, load_checkpoint,
                                 load_optimizer, load_resume, restore_rng,
                                 save_checkpoint)
from streamft.lora import apply_lora, lora_state_dict


class _Tiny(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(8, 8, bias=False)
        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(8, 16, bias=False)

    def forward(self, x):
        return self.mlp.gate_proj(self.self_attn.q_proj(x))


def _model(rank: int = 2, alpha: int = 4) -> _Tiny:
    model = _Tiny()
    apply_lora(model, r_attn=rank, r_mlp=rank, alpha_attn=alpha, alpha_mlp=alpha)
    return model


def _optimizer(model: nn.Module) -> torch.optim.AdamW:
    return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)


def _step(model, optimizer) -> None:
    torch.manual_seed(7)
    model(torch.randn(3, 8)).sum().backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)


def test_checkpoint_roundtrip_restores_adapter_and_optimizer(tmp_path):
    model = _model()
    opt = _optimizer(model)
    _step(model, opt)
    history = {"losses": [1.0] * 7, "times": [0.1] * 7, "peaks": [0.5] * 7,
               "ce_before": 2.5, "adapter_sha_before": "abc", "wall_s": 3.5}
    out = save_checkpoint(tmp_path / "run", model, opt, step=7,
                          config={"r": 2, "alpha": 4, "targets": "all"},
                          history=history)
    assert out == tmp_path / "run"
    assert not list(out.glob("*.tmp"))

    payload = load_checkpoint(out)
    assert payload["step"] == 7
    assert payload["history"]["ce_before"] == 2.5
    assert payload["config"]["step"] == 7
    assert json.loads((out / "adapter_config.json").read_text())["alpha"] == 4

    fresh = _model()
    rank, alpha, has_mlp = apply_checkpoint_adapter(
        fresh, payload["adapter"], payload["config"])
    assert (rank, alpha, has_mlp) == (2, 4, True)
    expected = lora_state_dict(model)
    got = lora_state_dict(fresh)
    assert set(got) == set(expected)
    for key in expected:
        assert torch.equal(got[key], expected[key])

    fresh_opt = _optimizer(fresh)
    load_optimizer(fresh_opt, payload)
    before = opt.state_dict()["state"][0]["exp_avg"]
    after = fresh_opt.state_dict()["state"][0]["exp_avg"]
    assert torch.allclose(before, after)


def _train_step(model, optimizer, x, y) -> float:
    loss = F.mse_loss(model(x), y)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return float(loss.detach())


def test_resume_continues_with_identical_parameters(tmp_path):
    """Adapter + AdamW + RNG restore must reproduce the uninterrupted next step."""
    torch.manual_seed(0)
    full = _model()
    opt = _optimizer(full)
    x1, x2 = torch.randn(3, 8), torch.randn(3, 8)
    y1, y2 = torch.randn(3, 16), torch.randn(3, 16)
    # The first step is copied by hand; the two models must share the frozen base.
    _train_step(full, opt, x1, y1)
    save_checkpoint(tmp_path / "run", full, opt, step=1,
                    config={"r": 2, "alpha": 4, "targets": "all"})
    _train_step(full, opt, x2, y2)

    payload = load_checkpoint(tmp_path / "run")
    resumed = _model()
    base = {k: v for k, v in full.state_dict().items()
            if not k.endswith((".A", ".B"))}
    resumed.load_state_dict(base, strict=False)
    apply_checkpoint_adapter(resumed, payload["adapter"], payload["config"])
    resumed_opt = _optimizer(resumed)
    load_optimizer(resumed_opt, payload)
    restore_rng(payload["rng"])
    _train_step(resumed, resumed_opt, x2, y2)

    for (name, a), (_, b) in zip(full.named_parameters(), resumed.named_parameters()):
        assert torch.allclose(a, b, atol=1e-7), name


def test_save_sft_checkpoint_records_geometry_and_history(tmp_path):
    from argparse import Namespace

    from streamft.cli import save_sft_checkpoint

    model = _model()
    opt = _optimizer(model)
    _step(model, opt)
    trainer = type("Trainer", (), {"opt": opt})()
    args = Namespace(lora_r=2, lora_alpha=4, targets="all", seq=32, lr=1e-4,
                     dataset="data/tiny.jsonl", train_size=4, eval_size=2)
    save_sft_checkpoint(
        tmp_path / "run", model, trainer, step=3, args=args,
        model_dir=tmp_path / "qwen0.5b_nf4", losses=[1.0, 0.9, 0.8],
        times=[0.1, 0.2, 0.3], peaks=[0.4, 0.4, 0.5], ce0=2.5,
        sha_before="abc123", wall_s=12.34)

    payload = load_checkpoint(tmp_path / "run")
    assert payload["step"] == 3
    assert payload["config"]["r"] == 2 and payload["config"]["alpha"] == 4
    assert payload["config"]["dataset"] == "data/tiny.jsonl"
    assert payload["history"]["losses"] == [1.0, 0.9, 0.8]
    assert payload["history"]["wall_s"] == 12.3
    _, _, _, step, warm = load_resume(tmp_path / "run")
    assert step == 3 and warm is False


def test_load_resume_accepts_a_plain_adapter_as_warm_start(tmp_path):
    model = _model()
    run = tmp_path / "legacy"
    run.mkdir()
    torch.save(lora_state_dict(model), run / "adapter.pt")
    (run / "adapter_config.json").write_text(
        json.dumps({"r": 2, "alpha": 4, "targets": "all"}), encoding="utf-8")

    payload, state, meta, step, warm = load_resume(run)
    assert payload is None and warm is True and step == 0
    assert meta["alpha"] == 4
    assert set(state) == set(lora_state_dict(model))


def test_load_resume_accepts_a_standalone_quantized_adapter(tmp_path):
    from streamft.adapter import save_quantized

    model = _model()
    path = tmp_path / "adapter_q4.pt"
    save_quantized(lora_state_dict(model), path, 8,
                   meta={"alpha": 4, "targets": "all"})
    payload, state, meta, step, warm = load_resume(path)
    assert payload is None and warm is True and step == 0
    assert meta["alpha"] == 4
    assert set(state) == set(lora_state_dict(model))


def test_corrupt_checkpoint_has_a_clear_error(tmp_path):
    run = tmp_path / "broken"
    run.mkdir()
    (run / "trainer_state.pt").write_bytes(b"not a torch file")
    with pytest.raises(ValueError, match="could not read"):
        load_checkpoint(run)


def test_adapter_geometry_mismatch_is_rejected(tmp_path):
    model = _model(rank=2, alpha=4)
    opt = _optimizer(model)
    _step(model, opt)
    save_checkpoint(tmp_path / "run", model, opt, step=1,
                    config={"r": 2, "alpha": 4, "targets": "all"})
    payload = load_checkpoint(tmp_path / "run")

    wrong_rank = _model(rank=3, alpha=4)
    with pytest.raises(ValueError, match="does not match"):
        apply_checkpoint_adapter(wrong_rank, payload["adapter"], payload["config"])

    wrong_alpha = _model(rank=2, alpha=2)
    with pytest.raises(ValueError, match="scaling"):
        apply_checkpoint_adapter(wrong_alpha, payload["adapter"], payload["config"])


def test_optimizer_mismatch_is_rejected(tmp_path):
    model = _model()
    opt = _optimizer(model)
    _step(model, opt)
    save_checkpoint(tmp_path / "run", model, opt, step=1,
                    config={"r": 2, "alpha": 4, "targets": "all"})
    payload = load_checkpoint(tmp_path / "run")

    unrelated = torch.optim.AdamW([nn.Parameter(torch.zeros(2))], lr=1e-3)
    with pytest.raises(ValueError, match="does not match"):
        load_optimizer(unrelated, payload)
