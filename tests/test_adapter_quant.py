import torch
from torch import nn

from streamft.adapter import load_adapter, save_quantized, tensor_error
from streamft.lora import LoRALinear, apply_lora


def _state():
    torch.manual_seed(0)
    return {
        "model.layers.0.self_attn.q_proj.A": torch.randn(8, 2048) * 0.02,
        "model.layers.0.self_attn.q_proj.B": torch.randn(2048, 8) * 0.02,
    }


def test_roundtrip_8bit(tmp_path):
    state = _state()
    path = tmp_path / "a8.pt"
    save_quantized(state, path, 8, group=64)
    back, meta = load_adapter(path)
    assert set(back) == set(state)
    for k in state:
        assert back[k].shape == state[k].shape
        assert tensor_error(state[k], back[k]) < 0.02
    assert path.stat().st_size < sum(v.numel() for v in state.values()) * 4


def test_roundtrip_4bit(tmp_path):
    state = _state()
    path = tmp_path / "a4.pt"
    save_quantized(state, path, 4, group=64)
    back, _ = load_adapter(path)
    for k in state:
        assert back[k].shape == state[k].shape
        assert tensor_error(state[k], back[k]) < 0.15
    assert path.stat().st_size < sum(v.numel() for v in state.values()) * 2


def test_plain_adapter_load(tmp_path):
    state = _state()
    path = tmp_path / "plain.pt"
    torch.save({"lora": state, "meta": {"tag": "x"}}, path)
    back, meta = load_adapter(path)
    assert set(back) == set(state)
    assert meta["tag"] == "x"


def test_lora_linear_shapes():
    m = LoRALinear(nn.Linear(8, 4), r=2)
    assert m.A.shape == (2, 8)
    assert m.B.shape == (4, 2)
    assert m(torch.randn(3, 8)).shape == (3, 4)


def test_cli_accepts_save_dir(tmp_path):
    from streamft.adapter import main

    save_dir = tmp_path / "run"
    save_dir.mkdir()
    torch.save(_state(), save_dir / "adapter.pt")
    out = tmp_path / "adapter_q8.pt"
    assert main(["--adapter", str(save_dir), "--bits", "8", "--out", str(out)]) == 0
    assert out.exists()
    back, _ = load_adapter(out)
    assert set(back) == set(_state())


def test_cli_packs_sibling_adapter_geometry(tmp_path):
    """A non-default alpha must survive packing, or serve scales at alpha=rank."""
    import json

    from streamft.adapter import main

    save_dir = tmp_path / "run"
    save_dir.mkdir()
    torch.save(_state(), save_dir / "adapter.pt")
    (save_dir / "adapter_config.json").write_text(
        json.dumps({"r": 8, "alpha": 16, "targets": "attn"}), encoding="utf-8")
    out = tmp_path / "adapter_q4.pt"
    assert main(["--adapter", str(save_dir), "--bits", "4", "--out", str(out)]) == 0
    back, meta = load_adapter(out)
    assert meta["alpha"] == 16
    assert meta["targets"] == "attn"
    assert set(back) == set(_state())


def test_cli_rejects_non_lora_state(tmp_path):
    import pytest

    from streamft.adapter import main

    path = tmp_path / "plain.pt"
    torch.save({"weight": torch.zeros(4, 4)}, path)
    with pytest.raises(SystemExit, match="no LoRA"):
        main(["--adapter", str(path), "--bits", "8", "--out", str(tmp_path / "q.pt")])


def test_apply_lora_freezes_everything_else():
    class Attn(nn.Module):
        def __init__(self):
            super().__init__()
            for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                setattr(self, name, nn.Linear(8, 8))

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = Attn()
            self.mlp = nn.Linear(8, 8)

    class Inner(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([Layer()])

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = Inner()

    m = M()
    apply_lora(m, r_attn=2, r_mlp=0)
    trainable = [n for n, p in m.named_parameters() if p.requires_grad]
    assert trainable
    assert all(n.endswith((".A", ".B")) for n in trainable)


def test_lora_fast_path():
    m = LoRALinear(nn.Linear(8, 4).to(torch.bfloat16), r=2)
    m.set_fast(torch.bfloat16)
    out = m(torch.randn(3, 8, dtype=torch.bfloat16))
    assert out.shape == (3, 4)
    assert out.dtype == torch.bfloat16
