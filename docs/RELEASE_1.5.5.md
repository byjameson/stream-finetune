# Streamft 1.5.5 - correct LoRA rank in the checkpoint doctor

Released 2026-12-14.

## What changed

- `streamft doctor --checkpoint` read the embedded adapter rank from the first
  key ending in `.A`/`.B` in dict insertion order. A B-before-A checkpoint made
  it report `out_features` as the rank (for example 8 instead of 2) and emit a
  false `config.r: 2 != adapter rank 8` warning.
- The in-memory doctor path now selects the first `.A` tensor, matching
  `streamft.lora.adapter_geometry` and the disk `adapter.pt` path. Adapters
  without `.A` keep the old first-tensor fallback.
- Resume, merge, serve and the checkpoint format are unchanged.

## Example

A rank-2 adapter saved with B before A:

```
before 1.5.5: adapter_rank 8, warning "config.r: 2 != adapter rank 8"
after  1.5.5: adapter_rank 2, no config.r warning
```

## Tests

- New regression:
  `tests/test_streamft_checkpoint_doctor.py::test_inspect_reads_rank_from_a_tensor_even_when_b_comes_first`
- Focused doctor tests: **15 passed**.
- Full suite: **280 passed**.

## Install

```bash
pip install -U streamft==1.5.5
```

## Published

| target | URL |
|---|---|
| PyPI | https://pypi.org/project/streamft/1.5.5/ |
| GitHub | https://github.com/byjameson/stream-finetune/releases/tag/v1.5.5 |
| dev.to | https://dev.to/mycute_97b39c4e34027570f9/streamft-155-fixing-a-silent-lora-rank-bug-in-the-checkpoint-doctor-4k7f |
