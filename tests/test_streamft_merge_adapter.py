"""`streamft merge` must read the same adapter formats as serve/verify.

Packed adapters from `streamft adapter --bits 4/8` and `{"lora": ...}` files
from `lora.save_adapter` used to die with "adapter has no LoRA A tensors"
because merge bypassed `streamft.adapter.load_adapter_with_config`.
"""

import json

import pytest
import torch

from streamft.adapter import FORMAT, save_quantized
from streamft.merge import load_merge_adapter


def _state(rank: int = 2):
    torch.manual_seed(5)
    return {
        "self_attn.q_proj.A": torch.randn(rank, 8),
        "self_attn.q_proj.B": torch.randn(8, rank),
        "mlp.gate_proj.A": torch.randn(rank, 8),
        "mlp.gate_proj.B": torch.randn(16, rank),
    }


def test_packed_8bit_adapter_loads_with_embedded_meta(tmp_path):
    path = tmp_path / "adapter_q8.pt"
    saved = save_quantized(_state(), path, 8, group=64,
                           meta={"alpha": 4, "targets": "all"})
    assert saved["format"] == FORMAT

    state, meta, resolved = load_merge_adapter(path)

    assert set(state) == set(_state())
    assert meta["alpha"] == 4
    assert meta["targets"] == "all"
    assert resolved == path


def test_plain_adapter_dir_loads_with_sidecar_config(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    state_in = _state()
    torch.save(state_in, run / "adapter.pt")
    (run / "adapter_config.json").write_text(
        json.dumps({"r": 2, "alpha": 4, "targets": "attn"}), encoding="utf-8")

    state, meta, resolved = load_merge_adapter(run)

    assert set(state) == set(state_in)
    assert meta["alpha"] == 4
    assert resolved == run / "adapter.pt"


def test_plain_adapter_file_loads(tmp_path):
    path = tmp_path / "adapter.pt"
    state_in = _state()
    torch.save(state_in, path)

    state, meta, resolved = load_merge_adapter(path)

    assert set(state) == set(state_in)
    assert meta == {}
    assert resolved == path


def test_lora_wrapped_adapter_file_loads(tmp_path):
    """`lora.save_adapter` writes {"lora": state, "config": ...}, not a raw state."""
    path = tmp_path / "adapter.pt"
    state_in = _state()
    torch.save({"lora": state_in, "config": {"r": 2, "alpha": 4}}, path)

    state, meta, resolved = load_merge_adapter(path)

    assert set(state) == set(state_in)
    assert resolved == path


def test_empty_adapter_exits_clearly(tmp_path):
    path = tmp_path / "empty.pt"
    torch.save({}, path)

    with pytest.raises(SystemExit, match="adapter is empty"):
        load_merge_adapter(path)


def test_missing_adapter_exits_clearly(tmp_path):
    missing = tmp_path / "does-not-exist.pt"

    with pytest.raises(SystemExit, match="adapter not found") as exc:
        load_merge_adapter(missing)

    assert "does-not-exist.pt" in str(exc.value)
