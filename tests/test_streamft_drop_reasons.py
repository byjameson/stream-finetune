"""SFT drop reasons: truncation must be distinguishable from template bugs."""
from __future__ import annotations

from types import SimpleNamespace

from streamft.cli import _encode_chat, sft_schedule


class _Tok:
    def __init__(self, full, prompt):
        self.full = list(full)
        self.prompt = list(prompt)

    def apply_chat_template(self, messages, tokenize=False,
                            add_generation_prompt=False):
        return "prompt" if add_generation_prompt else "full"

    def __call__(self, text, add_special_tokens=False):
        ids = self.full if text == "full" else self.prompt
        return SimpleNamespace(input_ids=ids)


def _row():
    return {"messages": [
        {"role": "user", "content": "u"},
        {"role": "assistant", "content": "a"},
    ]}


def test_row_longer_than_seq_is_reported_as_truncation():
    reasons = []
    tok = _Tok(full=[1, 2, 3, 4, 5], prompt=[1, 2, 3, 4])
    assert _encode_chat(tok, _row(), 3, reasons) is None
    assert reasons == ["longer_than_seq"]


def test_prompt_mismatch_is_reported_separately():
    reasons = []
    tok = _Tok(full=[1, 2, 3, 4], prompt=[1, 9])
    assert _encode_chat(tok, _row(), 8, reasons) is None
    assert reasons == ["prompt_mismatch"]


def test_matching_prefix_keeps_completion_labels():
    reasons = []
    tok = _Tok(full=[1, 2, 3, 4], prompt=[1, 2])
    ids, labels = _encode_chat(tok, _row(), 8, reasons)
    assert reasons == []
    assert ids.tolist() == [[1, 2, 3, 4]]
    assert labels.tolist() == [[-100, -100, 3, 4]]


def test_schedule_records_invalid_rows():
    reasons = []
    tok = _Tok(full=[1, 2, 3, 4], prompt=[1, 2])
    rows = [_row(), {"messages": []}]
    valid, dropped = sft_schedule(
        rows, lambda r: _encode_chat(tok, r, 8, reasons), reasons=reasons)
    assert len(valid) == 1 and dropped == 1
    assert reasons == ["invalid_row"]


def test_cpu_main_drops_malformed_rows_instead_of_aborting(
        tmp_path, monkeypatch, capsys):
    """`streamft cpu` must fail soft like `train --sft` and count invalid_row."""
    import sys
    import types

    import torch
    from torch import nn

    from streamft import easy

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
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(()))

        def forward(self, input_ids=None, labels=None):
            return types.SimpleNamespace(loss=self.weight.square().sum())

    def _encode(tok, row, seq, reasons=None):
        if not row.get("messages"):
            raise ValueError("messages row has no usable turns")
        return (torch.tensor([[1, 2, 3]]), torch.tensor([[-100, 2, 3]]))

    rows = [_row(), {"messages": []}]
    datasets = types.ModuleType("datasets")
    datasets.load_dataset = lambda *args, **kwargs: _Dataset(rows)
    transformers = types.ModuleType("transformers")
    transformers.AutoTokenizer = types.SimpleNamespace(
        from_pretrained=lambda _name: _CpuTok())
    monkeypatch.setitem(sys.modules, "datasets", datasets)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setattr(easy, "_load_tiny", lambda _name: _Model())
    monkeypatch.setattr(easy, "apply_lora", lambda model, **kwargs: model)
    monkeypatch.setattr(easy, "lora_parameters", lambda model: list(model.parameters()))
    monkeypatch.setattr(easy, "_encode_chat", _encode)
    monkeypatch.setattr(easy, "_eval_masked", lambda *args, **kwargs: 1.0)
    monkeypatch.chdir(tmp_path)

    code = easy.cpu_main(["--model", "tiny", "--train_size", "2", "--eval_size", "0",
                          "--steps", "1", "--seq", "8"])
    assert code == 0
    out = capsys.readouterr().out
    assert "1/2 rows dropped (invalid_row=1)" in out


def test_eval_masked_skips_malformed_rows(monkeypatch, capsys):
    import torch
    from torch import nn

    from streamft import easy

    class _Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(()))

        def forward(self, input_ids=None, labels=None):
            return SimpleNamespace(loss=self.weight.square().sum())

    def _encode(tok, row, seq, reasons=None):
        if row.get("bad"):
            raise ValueError("invalid row")
        return (torch.tensor([[1, 2, 3]]), torch.tensor([[-100, 2, 3]]))

    monkeypatch.setattr(easy, "_encode_chat", _encode)
    loss = easy._eval_masked(_Model(), [{"bad": True}, {"bad": False}],
                             object(), 8)
    assert loss == 1.0
    assert "skipped 1/2 eval rows" in capsys.readouterr().out


def test_cpu_main_accepts_local_jsonl(tmp_path, monkeypatch):
    import sys
    import types

    import torch
    from torch import nn

    from streamft import easy

    class _CpuTok:
        pad_token = None
        eos_token = "</s>"

    class _Dataset:
        def shuffle(self, seed):
            return self

        def __len__(self):
            return 1

        def __getitem__(self, index):
            return _row()

    class _Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(()))

        def forward(self, input_ids=None, labels=None):
            return types.SimpleNamespace(loss=self.weight.square().sum())

    calls = []

    def _load_dataset(*args, **kwargs):
        calls.append((args, kwargs))
        return _Dataset()

    datasets = types.ModuleType("datasets")
    datasets.load_dataset = _load_dataset
    transformers = types.ModuleType("transformers")
    transformers.AutoTokenizer = types.SimpleNamespace(
        from_pretrained=lambda _name: _CpuTok())
    monkeypatch.setitem(sys.modules, "datasets", datasets)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setattr(easy, "_load_tiny", lambda _name: _Model())
    monkeypatch.setattr(easy, "apply_lora", lambda model, **kwargs: model)
    monkeypatch.setattr(easy, "lora_parameters", lambda model: list(model.parameters()))
    monkeypatch.setattr(easy, "_encode_chat", lambda *args, **kwargs: (
        torch.tensor([[1, 2, 3]]), torch.tensor([[-100, 2, 3]])))
    monkeypatch.setattr(easy, "_eval_masked", lambda *args, **kwargs: 1.0)
    monkeypatch.chdir(tmp_path)

    dataset = tmp_path / "synth.jsonl"
    code = easy.cpu_main(["--model", "tiny", "--dataset", str(dataset),
                          "--train_size", "1", "--eval_size", "0",
                          "--steps", "1", "--seq", "8"])
    assert code == 0
    assert calls
    assert calls[0][0] == ("json",)
    assert calls[0][1]["data_files"] == str(dataset)
    assert calls[0][1]["split"] == "train"
