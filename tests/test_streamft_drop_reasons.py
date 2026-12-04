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
