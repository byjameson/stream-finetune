# streamft 1.3.0 - SFT resume pins local data

Status: **1.3.0 published to PyPI on 2026-12-11.** GitHub release and the
dev.to write-up are prepared from this branch. The package version, changelog
and README are updated.

## What changed

`streamft train --sft` checkpoints now record a content fingerprint (name,
bytes and SHA-256) of a local `--dataset` JSONL. On `--resume`, the file is
hashed again:

- unchanged file: resume proceeds exactly as before;
- changed file: the run is refused with an `SFT data changed: ... refusing to
  resume on a different row set` error instead of warning and continuing;
- checkpoint written before 1.3.0: one warning that the fingerprint is
  missing, then the old behavior;
- Hub datasets: no remote hash; the existing `dataset`/`seq`/`train_size`
  warnings still apply.

The LM-shard path already had this protection (`lm_resume.validate_lm_resume`);
1.3.0 extends it to the SFT on-ramp.

## Usage

```bash
streamft train --model-dir checkpoints/qwen0.5b_nf4 --sft \
  --dataset data/tool_use_sft/train.jsonl --steps 2000 \
  --save checkpoints/run --save-every 100

# later, with the same file:
streamft train --model-dir checkpoints/qwen0.5b_nf4 --sft \
  --dataset data/tool_use_sft/train.jsonl --steps 4000 \
  --resume checkpoints/run
```

If `data/tool_use_sft/train.jsonl` changed in between, the resume stops before
training and reports the old/new SHA-256 prefixes.

## Verification

- `tests/test_streamft_sft_resume.py`: 7 new regression tests.
- The SFT resume/drop-reason/1.0.5/smoke/version group: **47 passed**.
- Full streamft suite was not run in the release environment; the targeted
  group covers the changed resume path and the version/README checks.

## Limits

- The fingerprint is for local files. Hub datasets are identified by name only.
- The check detects content changes, not intent: replacing a file with
  byte-identical content is still a valid resume.
- No training-quality or speed claim is attached to this release.
