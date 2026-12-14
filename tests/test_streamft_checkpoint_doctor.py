"""`streamft doctor --checkpoint`: resume-readiness audit (CPU only)."""
from __future__ import annotations

import json
from argparse import Namespace

import pytest
import torch
from torch import nn

from streamft.checkpoint import FORMAT, inspect_checkpoint, save_checkpoint
from streamft.doctor import main as doctor_main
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


def _step(model, optimizer) -> None:
    torch.manual_seed(7)
    model(torch.randn(3, 8)).sum().backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)


def _save(tmp_path, *, name: str = "run", steps: int = 3, config=None,
          extra=None, history=None):
    model = _model()
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=1e-3)
    for _ in range(steps):
        _step(model, opt)
    hist = {"losses": [1.0] * steps, "times": [0.1] * steps,
            "peaks": [0.2] * steps, "wall_s": 1.0}
    if history is not None:
        hist.update(history)
    run = tmp_path / name
    save_checkpoint(
        run, model, opt, step=steps,
        config=config or {"r": 2, "alpha": 4, "targets": "all"},
        history=hist, extra=extra)
    return run, model


def test_inspect_good_checkpoint_reports_resume_ready(tmp_path, capsys):
    run, _ = _save(tmp_path)
    report = inspect_checkpoint(run)
    assert report["ok"] is True
    assert report["resumable"] is True
    assert report["warm_start"] is False
    assert report["format"] == "streamft-train-state-v1"
    assert report["step"] == 3
    assert report["adapter_tensors"] == 4
    assert report["adapter_rank"] == 2
    assert report["history"]["losses"] == 3
    assert {item["name"] for item in report["files"]} == {
        "trainer_state.pt", "adapter.pt", "adapter_config.json"}
    assert all(item["sha256"] for item in report["files"])
    assert any(check["name"] == "adapter.pt vs state" and check["status"] == "ok"
               for check in report["checks"])

    assert doctor_main(["--checkpoint", str(run)]) == 0
    out = capsys.readouterr().out
    assert "resume-ready" in out
    assert "step 3" in out

    assert doctor_main(["--checkpoint", str(run), "--json"]) == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["ok"] is True and parsed["step"] == 3


def test_inspect_handles_missing_corrupt_and_adapter_only_dirs(tmp_path, capsys):
    missing = inspect_checkpoint(tmp_path / "nope")
    assert missing["ok"] is False
    assert any("not a directory" in error for error in missing["errors"])
    assert doctor_main(["--checkpoint", str(tmp_path / "nope")]) == 1

    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "trainer_state.pt").write_bytes(b"not a torch file")
    report = inspect_checkpoint(broken)
    assert report["ok"] is False
    assert any("could not read" in error for error in report["errors"])
    assert doctor_main(["--checkpoint", str(broken)]) == 1

    legacy = tmp_path / "legacy"
    legacy.mkdir()
    torch.save(lora_state_dict(_model()), legacy / "adapter.pt")
    (legacy / "adapter_config.json").write_text(
        json.dumps({"r": 2, "alpha": 4, "targets": "all"}), encoding="utf-8")
    report = inspect_checkpoint(legacy)
    assert report["ok"] is True
    assert report["warm_start"] is True and report["resumable"] is True
    assert any("warm start" in warning for warning in report["warnings"])
    assert doctor_main(["--checkpoint", str(legacy)]) == 0
    out = capsys.readouterr().out
    assert "warm start only" in out

    not_lora = tmp_path / "not_lora"
    not_lora.mkdir()
    torch.save({"layer.weight": torch.zeros(2, 2)}, not_lora / "adapter.pt")
    bad = inspect_checkpoint(not_lora)
    assert bad["ok"] is False and bad["resumable"] is False
    assert any("no .A/.B tensors" in error for error in bad["errors"])

    empty = tmp_path / "empty"
    empty.mkdir()
    torch.save({}, empty / "adapter.pt")
    bad = inspect_checkpoint(empty)
    assert bad["ok"] is False
    assert any("no .A/.B tensors" in error for error in bad["errors"])


def test_inspect_flags_history_optimizer_and_rng_problems(tmp_path):
    run, _ = _save(tmp_path)
    payload = torch.load(run / "trainer_state.pt", map_location="cpu",
                         weights_only=True)
    payload["history"]["losses"] = [1.0]
    payload["optimizer"] = None
    payload["rng"] = {}
    torch.save(payload, run / "trainer_state.pt")

    report = inspect_checkpoint(run, check_hashes=False)
    assert report["ok"] is False
    assert any("history.losses" in error for error in report["errors"])
    assert any("optimizer" in warning for warning in report["warnings"])
    assert any("rng" in warning for warning in report["warnings"])
    assert all("sha256" not in item for item in report["files"])


def test_inspect_detects_stale_adapter_and_sidecar(tmp_path, capsys):
    run, _ = _save(tmp_path)
    stale = torch.load(run / "adapter.pt", map_location="cpu",
                       weights_only=True)
    stale = {key: (value + 1 if key.endswith(".A") else value)
             for key, value in stale.items()}
    torch.save(stale, run / "adapter.pt")
    side = json.loads((run / "adapter_config.json").read_text(encoding="utf-8"))
    side.update({"step": 99, "r": 3, "alpha": 0, "targets": "attn"})
    (run / "adapter_config.json").write_text(json.dumps(side), encoding="utf-8")

    report = inspect_checkpoint(run)
    assert report["ok"] is True  # resume uses the embedded config, not the sidecar
    assert report["resumable"] is True
    assert any("differs from the embedded adapter" in warning
               for warning in report["warnings"])
    assert any("adapter_config.step" in warning for warning in report["warnings"])
    assert any("adapter_config.r" in warning for warning in report["warnings"])
    assert any("adapter_config.alpha" in warning for warning in report["warnings"])
    assert doctor_main(["--checkpoint", str(run)]) == 0
    out = capsys.readouterr().out
    assert "resume-ready" in out
    assert "warn: adapter_config.alpha" in out


def test_inspect_keeps_state_resumable_when_artifacts_are_missing(tmp_path):
    run, _ = _save(tmp_path)
    (run / "adapter.pt").unlink()
    (run / "adapter_config.json").unlink()
    (run / "trainer_state.pt.tmp").write_bytes(b"partial")

    report = inspect_checkpoint(run)
    assert report["ok"] is True and report["resumable"] is True
    assert any("temporary files" in warning for warning in report["warnings"])
    assert any("merge/serve have no artifact" in warning
               for warning in report["warnings"])
    assert any("adapter_config.json" in warning
               for warning in report["warnings"])


def test_inspect_validates_lm_shard_fingerprint(tmp_path, capsys):
    from streamft.lm_resume import lm_checkpoint_config, shard_fingerprint

    shard_a = tmp_path / "a.pt"
    shard_b = tmp_path / "b.pt"
    torch.save(torch.arange(64, dtype=torch.int32), shard_a)
    torch.save(torch.arange(1, 65, dtype=torch.int32), shard_b)
    fingerprint = shard_fingerprint(shard_a)
    args = Namespace(lora_r=2, lora_alpha=4, targets="all", seq=8, lr=1e-2,
                     eval_chunks=0, eval_seq=8)
    config = lm_checkpoint_config(args, "tiny", fingerprint)
    run, _ = _save(tmp_path, config=config, extra={"kind": "lm"})

    report = inspect_checkpoint(run, data_path=shard_a)
    assert report["ok"] is True and report["mode"] == "lm"
    assert any("shard fingerprint matches" in check["detail"]
               for check in report["checks"] if check["status"] == "ok")
    assert any("sampler_rng" in warning for warning in report["warnings"])

    changed = inspect_checkpoint(run, data_path=shard_b)
    assert changed["ok"] is False
    assert any("fingerprint changed" in error for error in changed["errors"])
    assert doctor_main(["--checkpoint", str(run), "--data", str(shard_b)]) == 1
    out = capsys.readouterr().out
    assert "fingerprint changed" in out

    wrong_seq = inspect_checkpoint(run, data_path=shard_a, seq=16)
    assert wrong_seq["ok"] is False
    assert any("seq" in error for error in wrong_seq["errors"])

    mixed = inspect_checkpoint(run, dataset=tmp_path / "rows.jsonl")
    assert mixed["ok"] is False
    assert any("LM-shard run" in error for error in mixed["errors"])


def test_inspect_validates_sft_file_fingerprint(tmp_path, capsys):
    from streamft.lm_resume import sft_data_fingerprint

    data = tmp_path / "tiny.jsonl"
    data.write_text('{"instruction": "q", "response": "a"}\n', encoding="utf-8")
    fingerprint = sft_data_fingerprint(data)
    config = {"mode": "sft", "r": 2, "alpha": 4, "targets": "all", "seq": 8,
              "dataset": str(data), "data": fingerprint}
    run, _ = _save(tmp_path, config=config, extra={"kind": "sft"})

    report = inspect_checkpoint(run, dataset=data)
    assert report["ok"] is True and report["mode"] == "sft"
    assert any("SFT fingerprint matches" in check["detail"]
               for check in report["checks"])

    data.write_text('{"instruction": "q", "response": "b"}\n', encoding="utf-8")
    changed = inspect_checkpoint(run, dataset=data)
    assert changed["ok"] is False
    assert any("SFT data changed" in error for error in changed["errors"])
    assert doctor_main(["--checkpoint", str(run), "--dataset", str(data)]) == 1
    out = capsys.readouterr().out
    assert "SFT data changed" in out

    legacy = {"mode": "sft", "r": 2, "alpha": 4, "targets": "all", "seq": 8,
              "dataset": str(data)}
    legacy_run, _ = _save(tmp_path, name="legacy_sft", config=legacy,
                          extra={"kind": "sft"})
    legacy_report = inspect_checkpoint(legacy_run)
    assert legacy_report["ok"] is True
    assert any("no SFT fingerprint" in warning
               for warning in legacy_report["warnings"])


def test_inspect_rejects_broken_embedded_adapter(tmp_path):
    run, _ = _save(tmp_path)
    payload = torch.load(run / "trainer_state.pt", map_location="cpu",
                         weights_only=True)
    key = next(key for key in payload["adapter"] if key.endswith(".B"))
    payload["adapter"][key] = payload["adapter"][key][:, :-1]
    torch.save(payload, run / "trainer_state.pt")

    report = inspect_checkpoint(run)
    assert report["ok"] is False and report["resumable"] is False
    assert any("does not match A rank" in error for error in report["errors"])
    assert doctor_main(["--checkpoint", str(run)]) == 1


def test_inspect_reads_rank_from_a_tensor_even_when_b_comes_first(tmp_path):
    """Dict insertion order must not matter: only .A carries the LoRA rank."""
    adapter = {
        "self_attn.q_proj.B": torch.zeros(8, 2),
        "self_attn.q_proj.A": torch.zeros(2, 8),
    }
    assert list(adapter) == ["self_attn.q_proj.B", "self_attn.q_proj.A"]
    run = tmp_path / "b_first"
    run.mkdir()
    torch.save({
        "format": FORMAT,
        "step": 1,
        "adapter": adapter,
        "config": {"r": 2, "alpha": 4, "targets": "attn"},
        "history": {"losses": [1.0], "times": [0.1], "peaks": [0.2]},
        "optimizer": {"state": {}, "param_groups": []},
        "rng": {"torch": torch.get_rng_state()},
    }, run / "trainer_state.pt")

    report = inspect_checkpoint(run, check_hashes=False)
    assert report["adapter_rank"] == 2
    assert report["ok"] is True and report["resumable"] is True
    assert not any("config.r" in warning for warning in report["warnings"])
    assert any(check["name"] == "adapter" and check["status"] == "ok"
               and "rank 2" in check["detail"] for check in report["checks"])


def test_inspect_rejects_bad_embedded_config(tmp_path):
    run, _ = _save(tmp_path, config={"r": 2, "alpha": 0, "targets": "all"})
    report = inspect_checkpoint(run)
    assert report["ok"] is False
    assert any("config.alpha" in error for error in report["errors"])

    payload = torch.load(run / "trainer_state.pt", map_location="cpu",
                         weights_only=True)
    payload.pop("config")
    torch.save(payload, run / "trainer_state.pt")
    report = inspect_checkpoint(run)
    assert report["ok"] is False
    assert any(error.startswith("config:") for error in report["errors"])


def _base_config(tmp_path, *, name="base", hidden=8, intermediate=16,
                 layers=2):
    base = tmp_path / name
    base.mkdir()
    (base / "config.json").write_text(json.dumps({
        "hidden_size": hidden,
        "intermediate_size": intermediate,
        "num_hidden_layers": layers,
    }), encoding="utf-8")
    return base


def test_base_geometry_matches_the_adapter(tmp_path, capsys):
    run, _ = _save(tmp_path)
    base = _base_config(tmp_path)
    report = inspect_checkpoint(run, base_model=base)
    assert report["ok"] is True
    assert report["base_model"] == str(base)
    assert any(check["name"] == "base geometry"
               and check["status"] == "ok" for check in report["checks"])
    assert doctor_main(["--checkpoint", str(run), "--model", str(base)]) == 0
    out = capsys.readouterr().out
    assert "base geometry" not in out or "resume-ready" in out


def test_base_geometry_rejects_a_shape_mismatch(tmp_path, capsys):
    run, _ = _save(tmp_path)
    base = _base_config(tmp_path, name="bad", hidden=12)
    report = inspect_checkpoint(run, base_model=base)
    assert report["ok"] is False
    assert any("q_proj" in error for error in report["errors"])
    assert doctor_main(
        ["--checkpoint", str(run), "--model", str(base)]) == 1


def test_base_geometry_missing_config_is_an_error(tmp_path):
    run, _ = _save(tmp_path)
    empty = tmp_path / "empty_base"
    empty.mkdir()
    report = inspect_checkpoint(run, base_model=empty)
    assert report["ok"] is False
    assert any("could not read base config" in error
               for error in report["errors"])


def test_base_geometry_handles_grouped_query_attention():
    from streamft.checkpoint import _base_geometry_problems

    pairs = {
        "q_proj": (8, 8), "k_proj": (8, 4), "v_proj": (8, 4),
        "o_proj": (8, 8), "gate_proj": (8, 16), "up_proj": (8, 16),
        "down_proj": (16, 8),
    }
    adapter = {}
    for module, (src, dst) in pairs.items():
        base_key = f"model.layers.0.self_attn.{module}"
        if module in ("gate_proj", "up_proj", "down_proj"):
            base_key = f"model.layers.0.mlp.{module}"
        adapter[base_key + ".A"] = torch.zeros(2, src)
        adapter[base_key + ".B"] = torch.zeros(dst, 2)
    base = {
        "hidden_size": 8, "intermediate_size": 16, "num_hidden_layers": 2,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 2,
    }
    assert _base_geometry_problems(adapter, base) == []

    wrong = dict(base, num_key_value_heads=4)
    problems = _base_geometry_problems(adapter, wrong)
    assert any("k_proj" in problem for problem in problems)


def test_doctor_data_flags_require_a_checkpoint(tmp_path):
    with pytest.raises(SystemExit):
        doctor_main(["--data", str(tmp_path / "a.pt")])
    with pytest.raises(SystemExit):
        doctor_main(["--dataset", str(tmp_path / "rows.jsonl")])
