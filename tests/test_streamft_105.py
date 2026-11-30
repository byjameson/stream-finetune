"""1.0.5 regression tests: adapter geometry and fail-soft SFT rows (CPU only)."""
from __future__ import annotations

import json

import pytest
import torch
from torch import nn

from streamft.adapter import load_adapter_with_config
from streamft.cli import _format_messages, sft_schedule
from streamft.lora import LoRALinear, apply_adapter_state, merge_lora


class _Tiny(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(8, 8, bias=False)
        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(8, 16, bias=False)


def _state(rank: int = 2):
    torch.manual_seed(3)
    return {
        "self_attn.q_proj.A": torch.randn(rank, 8),
        "self_attn.q_proj.B": torch.randn(8, rank),
        "mlp.gate_proj.A": torch.randn(rank, 8),
        "mlp.gate_proj.B": torch.randn(16, rank),
    }


def test_apply_adapter_state_uses_stored_alpha_and_mlp():
    model = _Tiny()
    base_q = model.self_attn.q_proj.weight.detach().clone()
    base_g = model.mlp.gate_proj.weight.detach().clone()
    state = _state()
    rank, alpha, has_mlp = apply_adapter_state(model, state, {"alpha": 4})
    assert (rank, alpha, has_mlp) == (2, 4, True)
    assert isinstance(model.self_attn.q_proj, LoRALinear)
    assert isinstance(model.mlp.gate_proj, LoRALinear)
    assert model.self_attn.q_proj.scaling == pytest.approx(2.0)
    merge_lora(model)
    expected_q = base_q + (state["self_attn.q_proj.B"] @ state["self_attn.q_proj.A"]) * 2.0
    expected_g = base_g + (state["mlp.gate_proj.B"] @ state["mlp.gate_proj.A"]) * 2.0
    assert torch.allclose(model.self_attn.q_proj.base.weight, expected_q, atol=1e-5)
    assert torch.allclose(model.mlp.gate_proj.base.weight, expected_g, atol=1e-5)


def test_apply_adapter_state_rejects_unknown_tensors():
    model = _Tiny()
    state = _state()
    state["missing.proj.A"] = torch.randn(2, 8)
    state["missing.proj.B"] = torch.randn(8, 2)
    with pytest.raises(ValueError, match="did not match"):
        apply_adapter_state(model, state, {"alpha": 4})


def test_load_adapter_with_config_reads_sibling_file(tmp_path):
    state = _state()
    torch.save(state, tmp_path / "adapter.pt")
    (tmp_path / "adapter_config.json").write_text(
        json.dumps({"r": 2, "alpha": 4, "targets": "all"}), encoding="utf-8")
    loaded, meta, resolved = load_adapter_with_config(tmp_path / "adapter.pt")
    assert resolved == tmp_path / "adapter.pt"
    assert set(loaded) == set(state)
    assert meta["alpha"] == 4 and meta["targets"] == "all"


def test_format_messages_rejects_empty_and_non_list():
    with pytest.raises(ValueError, match="empty|no usable"):
        _format_messages({"messages": []})
    with pytest.raises(ValueError, match="must be a list"):
        _format_messages({"messages": "not-a-list"})
    with pytest.raises(ValueError, match="instruction"):
        _format_messages({"response": "a"})


def test_format_messages_normalizes_text_parts_and_skips_none():
    row = {"messages": [
        {"role": "user", "content": [{"type": "text", "text": "hello"},
                                     {"type": "text", "text": "world"}]},
        {"role": "assistant", "content": None},
        {"role": "assistant", "content": "answer"},
    ]}
    messages = _format_messages(row)
    assert messages == [
        {"role": "user", "content": "hello\nworld"},
        {"role": "assistant", "content": "answer"},
    ]


def test_sft_schedule_drops_bad_rows_instead_of_raising():
    rows = [
        {"instruction": "q", "response": "a"},
        {"messages": []},
        {"messages": [{"role": "user", "content": "u"}]},
        {"response": "no instruction"},
    ]
    def encode(row):
        _format_messages(row)
        return {"ok": True}

    valid, dropped = sft_schedule(rows, encode)
    assert len(valid) == 1 and dropped == 3
