# Streamft 1.2.3 — CPU on-ramp parity

Patch release for the two remaining gaps in the no-GPU loop.

## Fixes

1. **Fail-soft CPU evaluation.** `streamft cpu` evaluated held-out rows with a
   bare `_encode_chat` call. One malformed row raised `ValueError` and aborted
   the run after training. The evaluator now catches `KeyError`, `TypeError`
   and `ValueError`, skips the row, prints how many rows were skipped, and
   still raises if no row has a valid prompt mask. This mirrors the GPU
   `_masked_eval` path (1.2.2 fixed the training rows, not the eval rows).
2. **Local JSONL datasets on the CPU path.** `streamft cpu --dataset` always
   called `load_dataset(name, split="train")`, so the `.jsonl` output of
   `streamft synth` could not be fed back into `streamft cpu`. Both paths now
   use the same local-file branch as `train --sft`:
   `load_dataset("json", data_files=..., split="train")`.

The no-GPU loop is now:

```bash
streamft synth --out data/synth.jsonl
streamft cpu --model <small-model> --dataset data/synth.jsonl --steps 20
```

## Verification

```text
python -m pytest tests -q
234 passed
```

- New regression test feeds one malformed and one valid eval row to
  `_eval_masked` and asserts the loss plus the skip report.
- New regression test drives `cpu_main` with a `.jsonl` dataset and asserts
  `load_dataset("json", data_files=..., split="train")` is used.
- Full CPU suite: 234 passed (was 232 in 1.2.2).
- Wheel and sdist build and pass `twine check`.

## Install

```bash
pip install streamft==1.2.3
```

PyPI: <https://pypi.org/project/streamft/1.2.3/>
Write-up: <https://dev.to/mycute_97b39c4e34027570f9/streamft-123-the-no-gpu-loop-now-closes-2272>
X: <https://x.com/aigokhan/status/2130964915703722421>
LinkedIn: <https://www.linkedin.com/feed/update/urn:li:activity:7536730749639680000/>

## Scope

CPU on-ramp only. No GPU training, model quality, or new adapter claims.
