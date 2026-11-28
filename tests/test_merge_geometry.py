import torch
from torch import nn

from streamft.merge import adapter_geometry, merge_state_into_model


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(8, 8, bias=False)
        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(8, 16, bias=False)


def _state(rank=2):
    torch.manual_seed(7)
    return {
        "self_attn.q_proj.A": torch.randn(rank, 8),
        "self_attn.q_proj.B": torch.randn(8, rank),
        "mlp.gate_proj.A": torch.randn(rank, 8),
        "mlp.gate_proj.B": torch.randn(16, rank),
    }


def test_geometry_reads_alpha_and_mlp():
    state = _state()
    rank, alpha, has_mlp = adapter_geometry(state, {"alpha": 4})
    assert (rank, alpha, has_mlp) == (2, 4, True)
    rank, alpha, has_mlp = adapter_geometry(state, None)
    assert (rank, alpha, has_mlp) == (2, 2, True)


def test_merge_folds_mlp_with_configured_alpha():
    torch.manual_seed(11)
    model = Tiny()
    base_q = model.self_attn.q_proj.weight.detach().clone()
    base_g = model.mlp.gate_proj.weight.detach().clone()
    state = _state(rank=2)
    expected_q = base_q + (state["self_attn.q_proj.B"] @ state["self_attn.q_proj.A"]) * 2.0
    expected_g = base_g + (state["mlp.gate_proj.B"] @ state["mlp.gate_proj.A"]) * 2.0

    rank, alpha, has_mlp = merge_state_into_model(model, state, {"alpha": 4})
    assert (rank, alpha, has_mlp) == (2, 4, True)
    merged_q = model.self_attn.q_proj.base.weight.detach()
    merged_g = model.mlp.gate_proj.base.weight.detach()
    assert torch.allclose(merged_q, expected_q, atol=1e-5)
    assert torch.allclose(merged_g, expected_g, atol=1e-5)


def test_attention_only_adapter_does_not_touch_mlp():
    torch.manual_seed(13)
    model = Tiny()
    base_g = model.mlp.gate_proj.weight.detach().clone()
    state = {
        "self_attn.q_proj.A": torch.randn(2, 8),
        "self_attn.q_proj.B": torch.randn(8, 2),
    }
    rank, alpha, has_mlp = merge_state_into_model(model, state, {"alpha": 2})
    assert (rank, alpha, has_mlp) == (2, 2, False)
    assert torch.allclose(model.mlp.gate_proj.weight.detach(), base_g)
