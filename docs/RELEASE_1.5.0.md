# Streamft 1.5.0 — checkpoint doctor / resume preflight

Streamft is a CPU-first fine-tuning toolkit. 1.5.0 adds a preflight audit for
checkpoints, so a long `--resume` run can fail before it starts instead of after
the model and optimizer have loaded.

## Why

A checkpoint can look complete and still be a bad resume target: a missing RNG
state, an optimizer moment with the wrong shape, a step counter that disagrees
with the loss history, a stale `adapter.pt`, or a data file that changed since
the run started. The trainer used to discover those problems halfway through
resume.

## What `streamft doctor --checkpoint` checks

- `trainer_state.pt` is readable and has the expected format.
- The embedded adapter has valid A/B pair shapes.
- The step counter agrees with the loss, time and peak-memory history.
- Optimizer state is structurally valid; missing or empty AdamW moments are
  reported.
- RNG state and the LM sampler RNG are present (LM resume replays completed
  batches when the sampler RNG is missing).
- `adapter.pt` matches the embedded adapter; a stale serving artifact is a
  warning because resume uses `trainer_state.pt`.
- `adapter_config.json` step, rank, alpha and target modules agree with the
  embedded state.
- With `--data` or `--dataset`, the shard/JSONL is re-hashed and the existing
  LM/SFT fingerprint rules are applied; mode and `--seq` changes are rejected.
- Leftover `.tmp` files, missing artifacts, file sizes and optional SHA-256
  values are reported.

## Usage

```bash
streamft doctor --checkpoint checkpoints/run
streamft doctor --checkpoint checkpoints/lm_run --data data/wt2_train.pt
streamft doctor --checkpoint checkpoints/cpu_run --dataset data/train.jsonl --json
```

Exit code is `0` for a healthy checkpoint or warnings only, and `1` when a
resume-blocking error is found. `--json` emits `ok`, `resumable`, `warm_start`,
`errors`, `warnings`, `files` and `checks`.

The existing environment report is unchanged when `--checkpoint` is omitted:

```bash
streamft doctor
```

## Compatibility

The checkpoint format is unchanged. Existing saves still load, and `merge`,
`serve` and `adapter` are unaffected. An adapter-only legacy directory is a
valid warm start, not an exact resume; the JSON report says `warm_start: true`
and `resumable: false`.

`doctor` cannot validate adapter dimensions against the actual base model; it
checks internal A/B consistency. `apply_checkpoint_adapter` remains the final
geometry gate.

## Verification

- New CPU-only tests: `tests/test_streamft_checkpoint_doctor.py` (10 tests).
- Targeted checkpoint/resume group: **93 passed**.
- Full suite: **268 passed** in 17.74s.
- No GPU required for the doctor path.

## Links

- GitHub: <https://github.com/byjameson/stream-finetune>
- PyPI: <https://pypi.org/project/streamft/1.5.0/>
- Previous release: <https://github.com/byjameson/stream-finetune/releases/tag/v1.4.0>
