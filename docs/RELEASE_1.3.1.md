# streamft 1.3.1 - SFT data pinned at run start + merge reads packed adapters

Status: **published to PyPI and GitHub on 2026-12-11; the dev.to
write-up is live.** The package version, changelog and README are updated.

## What changed

### The SFT data pin is computed once, at run start

`streamft train --sft` now hashes a local `--dataset` JSONL once, before resume
validation and before the dataset is loaded, and passes that fingerprint to
every checkpoint save. Previously each save re-hashed whatever was on disk at
that moment. If the JSONL was replaced during a long run, a later checkpoint
could be pinned to bytes the model never trained on.

The resume side is stricter in the other direction. When a checkpoint was
pinned to a local file and the current `--dataset` is a Hub name or a missing
or unreadable local file, resume is refused with an `SFT data changed: ...`
error. It no longer falls back to warning and continuing on a different row set.

Compatibility: the checkpoint format is unchanged. Legacy checkpoints without a
saved fingerprint still warn once and keep the old resume behavior. Hub-dataset
checkpoints are not pinned remotely and keep the existing
`dataset`/`seq`/`train_size` warnings.

### `streamft merge` uses the shared adapter reader

`streamft merge` now calls `streamft.adapter.load_adapter_with_config`, the same
reader used by serving and verification, instead of loading `adapter.pt`
directly with `torch.load`. It accepts:

- a save directory containing `adapter.pt` and an optional
  `adapter_config.json`;
- a plain `adapter.pt` containing the LoRA state dictionary;
- a `{"lora": ..., "config": ...}` file written by `lora.save_adapter`;
- a packed 8-, 4- or 2-bit `.pt` file from `streamft adapter`.

Metadata embedded in a packed adapter (`alpha`, `targets`) wins over the sidecar
config, so merging a packed adapter keeps the geometry it was packed with.
Missing, empty and non-LoRA adapters now exit with a clear error instead of
surfacing `torch.load` internals or an empty geometry.

## Usage

### Stricter SFT resume

```bash
# First run: the JSONL fingerprint is recorded once at run start.
streamft train --model-dir checkpoints/qwen0.5b_nf4 --sft \
  --dataset data/tool_use_sft/train.jsonl --steps 2000 \
  --save checkpoints/run --save-every 100

# Later, with the same file: resume continues to the total --steps target.
streamft train --model-dir checkpoints/qwen0.5b_nf4 --sft \
  --dataset data/tool_use_sft/train.jsonl --steps 4000 \
  --resume checkpoints/run

# A Hub name, a missing file, or changed bytes after a local pin: refused
# before training starts.
streamft train --model-dir checkpoints/qwen0.5b_nf4 --sft \
  --dataset dolly --steps 4000 --resume checkpoints/run
```

The refusal names the pinned file and hash prefix, for example:

```text
SFT data changed: checkpoint was trained on local file train.jsonl (3f2a1b7c9d0e),
but dolly is not a readable local file; refusing to resume on a different row set
```

### Merge formats

```bash
# 1. Save directory: adapter.pt + optional adapter_config.json
streamft merge --model Qwen/Qwen2.5-0.5B \
  --adapter checkpoints/run --out merged/q05

# 2. Plain adapter.pt, or a {"lora": ..., "config": ...} file
streamft merge --model Qwen/Qwen2.5-0.5B \
  --adapter checkpoints/my_adapter.pt --out merged/q05

# 3. Packed adapter from `streamft adapter` (8, 4 or 2 bits)
streamft adapter --adapter checkpoints/run --bits 4 \
  --out checkpoints/run_q4.pt
streamft merge --model Qwen/Qwen2.5-0.5B \
  --adapter checkpoints/run_q4.pt --out merged/q05
```

## Verification

Run from the repository root:

```text
python -m pytest tests -q -k "streamft or checkpoint_resume or merge_geometry or adapter_quant or lm_checkpoint"
70 passed, 180 deselected

python -m pytest tests/test_version.py -q
3 passed
```

- `tests/test_streamft_sft_resume.py` gained three tests: the pinned fingerprint
  is reused by later saves, a local-pinned checkpoint rejects Hub or missing
  data, and the checkpoint config accepts an explicit run-start pin.
- `tests/test_streamft_merge_adapter.py` adds six tests covering packed 8-bit
  metadata, a plain save directory with a sidecar, a plain file, a
  `{"lora": ...}` file, an empty adapter and a missing path.
- The full suite was not run for this patch; the targeted group above covers the
  changed SFT resume and merge paths, and `tests/test_version.py` covers the
  version/README alignment.

## Published

- PyPI: <https://pypi.org/project/streamft/1.3.1/>
- GitHub release: <https://github.com/byjameson/stream-finetune/releases/tag/v1.3.1>
- dev.to: <https://dev.to/mycute_97b39c4e34027570f9/resuming-an-sft-run-should-never-silently-switch-datasets-1bbo>

## Limits

- The SFT fingerprint applies to local files. Hub datasets are identified by
  name only and are not hashed remotely.
- The pin detects content changes, not intent: replacing a file with
  byte-identical content is still a valid resume.
- `streamft merge` now accepts packed 2-bit adapters, but 2-bit packing is not
  behaviourally validated; 8-bit remains the conservative choice.
- No training-quality or speed claim is attached to this release.
