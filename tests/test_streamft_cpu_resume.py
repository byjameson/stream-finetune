"""`streamft cpu` checkpoints: interval saves, resume, legacy warm starts.

The CPU on-ramp is the path most likely to be interrupted, so it uses the same
adapter/config/optimizer/history format as `train --sft`. These tests keep the
model and tokenizer tiny and deterministic; no download is involved.
"""
from __future__ import annotations

import json
import sys
import types

import pytest
import torch
from torch import nn

from streamft import easy
from streamft.checkpoint import load_checkpoint
from streamft.lora import apply_lora, lora_state_dict


class _CpuTok:
    pad_token = None
    eos_token = "</s>"


class _Dataset:
    def __init__(self, rows):
        self.rows = rows

    def shuffle(self, seed):
        return self

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


class _Model(nn.Module):
    """A deterministic tiny LM whose loss depends on a real LoRA q_proj."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.embed = nn.Embedding(16, 4)
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(4, 4, bias=False)

    def forward(self, input_ids=None, labels=None):
        x = self.embed(input_ids).float()
        return types.SimpleNamespace(loss=self.self_attn.q_proj(x).pow(2).mean())


def _row(index: int = 0) -> dict:
    return {"messages": [
        {"role": "user", "content": f"u{index}"},
        {"role": "assistant", "content": f"a{index}"},
    ]}


@pytest.fixture
def cpu_env(monkeypatch, tmp_path):
    rows = [_row(i) for i in range(4)]
    datasets = types.ModuleType("datasets")
    datasets.load_dataset = lambda *args, **kwargs: _Dataset(rows)
    transformers = types.ModuleType("transformers")
    transformers.AutoTokenizer = types.SimpleNamespace(
        from_pretrained=lambda _name: _CpuTok())
    monkeypatch.setitem(sys.modules, "datasets", datasets)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setattr(easy, "_load_tiny", lambda _name: _Model())
    monkeypatch.setattr(
        easy, "_encode_chat",
        lambda tok, row, seq, reasons=None: (
            torch.tensor([[1, 2, 3]]), torch.tensor([[-100, 2, 3]])))
    monkeypatch.setattr(easy, "_eval_masked", lambda *args, **kwargs: 1.0)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _run(*args) -> int:
    return easy.cpu_main([
        "--model", "tiny", "--train_size", "4", "--eval_size", "0", "--seq", "8",
        *[str(a) for a in args]])


def _json_row(out: str) -> dict:
    for line in reversed(out.strip().splitlines()):
        if line.startswith("{"):
            return json.loads(line)
    raise AssertionError(f"no JSON result row in output:\n{out}")


def _record_saves(monkeypatch) -> list[int]:
    steps: list[int] = []
    real = easy.save_cpu_checkpoint

    def wrapper(save_dir, model, opt, **kwargs):
        steps.append(kwargs["step"])
        return real(save_dir, model, opt, **kwargs)

    monkeypatch.setattr(easy, "save_cpu_checkpoint", wrapper)
    return steps


def _adapter(path) -> dict:
    return torch.load(path / "adapter.pt", map_location="cpu", weights_only=True)


def _assert_adapters_equal(a: dict, b: dict) -> None:
    assert set(a) == set(b)
    for key in a:
        assert torch.allclose(a[key], b[key], atol=1e-7), key


def test_cpu_interval_saves_and_final_adapter_match_straight_run(
        cpu_env, monkeypatch, capsys):
    steps = _record_saves(monkeypatch)
    run = cpu_env / "run"
    assert _run("--steps", 6, "--save", run, "--save-every", 2) == 0
    assert steps == [2, 4, 6]
    row = _json_row(capsys.readouterr().out)

    payload = load_checkpoint(run)
    assert payload["step"] == 6
    assert payload["config"]["mode"] == "cpu"
    assert payload["history"]["losses"] == row["losses"]

    ref = cpu_env / "ref"
    assert _run("--steps", 6, "--save", ref) == 0
    ref_row = _json_row(capsys.readouterr().out)
    assert row["losses"] == ref_row["losses"]
    _assert_adapters_equal(_adapter(run), _adapter(ref))


def test_cpu_resume_from_step_two_reaches_total_and_keeps_history(cpu_env, capsys):
    run = cpu_env / "run"
    assert _run("--steps", 2, "--save", run) == 0
    first = _json_row(capsys.readouterr().out)
    assert len(first["losses"]) == 2

    assert _run("--steps", 6, "--resume", run) == 0
    out = capsys.readouterr().out
    resumed = _json_row(out)
    assert "[resume]" in out
    assert "step 2/6" in out
    assert len(resumed["losses"]) == 6
    assert resumed["losses"][:2] == first["losses"]

    ref = cpu_env / "ref"
    assert _run("--steps", 6, "--save", ref) == 0
    ref_row = _json_row(capsys.readouterr().out)
    assert resumed["losses"] == ref_row["losses"]
    _assert_adapters_equal(_adapter(run), _adapter(ref))

    payload = load_checkpoint(run)
    assert payload["step"] == 6
    assert payload["history"]["losses"] == resumed["losses"]


def test_cpu_resume_from_legacy_adapter_warns_and_continues(cpu_env, capsys):
    legacy = cpu_env / "legacy"
    legacy.mkdir()
    model = _Model()
    apply_lora(model, r_attn=4, r_mlp=0)
    torch.save(lora_state_dict(model), legacy / "adapter.pt")

    assert _run("--steps", 2, "--resume", legacy) == 0
    out = capsys.readouterr().out
    assert "warm start" in out
    assert "optimizer and loss history are not restored" in out

    payload = load_checkpoint(legacy)
    assert payload["step"] == 2
    assert len(payload["history"]["losses"]) == 2


def test_cpu_save_every_zero_writes_only_the_final_checkpoint(
        cpu_env, monkeypatch, capsys):
    steps = _record_saves(monkeypatch)
    run = cpu_env / "run"
    assert _run("--steps", 3, "--save", run, "--save-every", 0) == 0
    assert steps == [3]
    assert load_checkpoint(run)["step"] == 3
    assert {p.name for p in run.iterdir()} == {
        "adapter.pt", "adapter_config.json", "trainer_state.pt"}


def test_cpu_keyboard_interrupt_writes_a_recovery_checkpoint(
        cpu_env, monkeypatch, capsys):
    class _InterruptModel(_Model):
        calls = 0

        def forward(self, input_ids=None, labels=None):
            type(self).calls += 1
            if type(self).calls == 3:
                raise KeyboardInterrupt
            return super().forward(input_ids=input_ids, labels=labels)

    _InterruptModel.calls = 0
    monkeypatch.setattr(easy, "_load_tiny", lambda _name: _InterruptModel())
    run = cpu_env / "run"
    assert _run("--steps", 4, "--save", run, "--save-every", 10) == 130
    out = capsys.readouterr().out
    assert "interrupted at step 2" in out
    assert load_checkpoint(run)["step"] == 2

    _InterruptModel.calls = -10 ** 9
    assert _run("--steps", 4, "--resume", run) == 0
    assert len(_json_row(capsys.readouterr().out)["losses"]) == 4


def test_cpu_resume_missing_checkpoint_fails_clearly(cpu_env):
    with pytest.raises(SystemExit, match="expected trainer_state.pt or adapter.pt"):
        _run("--steps", 2, "--resume", cpu_env / "missing")


def test_cpu_resume_corrupt_checkpoint_fails_clearly(cpu_env):
    run = cpu_env / "broken"
    run.mkdir()
    (run / "trainer_state.pt").write_bytes(b"not a torch file")
    with pytest.raises(SystemExit, match="could not read"):
        _run("--steps", 2, "--resume", run)


def test_cpu_resume_refuses_a_changed_local_jsonl(cpu_env, capsys):
    data = cpu_env / "tiny.jsonl"
    data.write_text('{"instruction": "q", "response": "a"}\n', encoding="utf-8")
    run = cpu_env / "run"
    assert _run("--dataset", data, "--steps", 1, "--save", run) == 0
    capsys.readouterr()

    data.write_text('{"instruction": "q", "response": "b"}\n', encoding="utf-8")
    with pytest.raises(SystemExit, match="SFT data changed"):
        _run("--dataset", data, "--steps", 2, "--resume", run)
