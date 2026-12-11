# Resuming an SFT run should never silently switch datasets, and merge should accept packed adapters

Streamft is a small fine-tuning trainer for GPUs that cannot hold the whole model. It streams a pre-quantized checkpoint from disk, materializes one transformer block at a time, and trains a LoRA adapter. The 1.3.1 patch fixes two sharp edges in that workflow: one can make a resumed run train on the wrong rows, and the other can make `merge` reject adapter files the rest of the package already writes.

Both fixes are small. Both are the kind of thing you only notice after a long run, which is exactly why they are worth writing down.

## Fix 1: pin the dataset once, at the start

A resumable SFT checkpoint stores two things: the adapter and enough context to continue safely. Since 1.3.0, that context includes a SHA-256 fingerprint of a local `--dataset` JSONL. On `--resume`, the file is hashed again and a changed file is refused.

That covered the normal case. It missed a subtler one: the fingerprint was recomputed at every checkpoint save.

Imagine a run that saves every 100 steps. You start it on `train.jsonl`, then replace that file while the run is still going. The next checkpoint save hashes the new file. The adapter still contains what it learned from the old rows, but the checkpoint now claims the new file is its data. Resume later validates the new file, sees a match, and continues with a history that no longer describes the adapter.

1.3.1 computes the fingerprint once, before resume validation and before the dataset is loaded, and reuses it for every save. Replacing the JSONL mid-run cannot rewrite the pin.

The resume check is stricter in the other direction too. If the checkpoint was pinned to a local file and you now pass a Hub dataset name, or a path that no longer exists, resume stops instead of warning and continuing:

```text
SFT data changed: checkpoint was trained on local file train.jsonl (3f2a1b7c9d0e),
but dolly is not a readable local file; refusing to resume on a different row set
```

The commands are unchanged:

```bash
# First run: the local JSONL is pinned once.
streamft train --model-dir checkpoints/qwen0.5b_nf4 --sft \
  --dataset data/tool_use_sft/train.jsonl --steps 2000 \
  --save checkpoints/run --save-every 100

# Same file later: resume continues to the total --steps target.
streamft train --model-dir checkpoints/qwen0.5b_nf4 --sft \
  --dataset data/tool_use_sft/train.jsonl --steps 4000 \
  --resume checkpoints/run

# A Hub name, a missing file, or changed bytes: refused before training.
streamft train --model-dir checkpoints/qwen0.5b_nf4 --sft \
  --dataset dolly --steps 4000 --resume checkpoints/run
```

Checkpoint format did not change. A checkpoint written before fingerprints existed still warns once and keeps the old behavior. Hub-dataset checkpoints are not pinned remotely, so the existing `dataset`/`seq`/`train_size` warnings still apply.

## Fix 2: merge should read the formats the package writes

`streamft merge` folds a LoRA adapter into the base weights and writes a plain HF checkpoint, which is what GGUF conversion expects. The old merge path called `torch.load` on `adapter.pt` directly. That worked for a raw state dictionary, but not for the other formats streamft already produces:

- `streamft adapter` writes a packed container with quantization metadata, not raw `.A`/`.B` tensors;
- `lora.save_adapter` writes `{"lora": state, "config": ...}`;
- a save directory may carry `adapter_config.json` next to `adapter.pt`.

So a packed adapter that served fine could fail in `merge` with a message about missing LoRA A tensors. The fix is to use the same reader as serving and verification: `load_adapter_with_config`. Merge now accepts save directories, plain `adapter.pt`, `{"lora": ...}` files and packed 8/4/2-bit adapters.

```bash
# Save directory: adapter.pt + optional adapter_config.json
streamft merge --model Qwen/Qwen2.5-0.5B \
  --adapter checkpoints/run --out merged/q05

# Plain adapter.pt, or a {"lora": ..., "config": ...} file
streamft merge --model Qwen/Qwen2.5-0.5B \
  --adapter checkpoints/my_adapter.pt --out merged/q05

# Packed adapter from `streamft adapter`
streamft adapter --adapter checkpoints/run --bits 4 \
  --out checkpoints/run_q4.pt
streamft merge --model Qwen/Qwen2.5-0.5B \
  --adapter checkpoints/run_q4.pt --out merged/q05
```

If the packed file embeds `alpha` and `targets`, those values win over a sidecar `adapter_config.json`. That matters: folding with the wrong alpha silently rescales the update, and folding an MLP adapter as attention-only leaves tensors behind. Merge now also exits clearly when the adapter is missing, empty, or has no LoRA A/B tensors.

## What this patch does not claim

- The SFT pin covers local files. Hub datasets are identified by name only.
- The pin detects content changes, not intent. Replacing a file with byte-identical content is still a valid resume.
- Packed 2-bit adapters are accepted by merge, but 2-bit packing is not behaviourally validated; 8-bit is the conservative choice.
- This is a correctness patch. It makes no training-quality or speed claim.

## Verification

The changed paths were tested from the repository root:

```text
python -m pytest tests -q -k "streamft or checkpoint_resume or merge_geometry or adapter_quant or lm_checkpoint"
70 passed, 180 deselected

python -m pytest tests/test_version.py -q
3 passed
```

The SFT resume tests cover the run-start pin, a mid-run file replacement, and the Hub/missing-file refusal. The merge tests cover packed 8-bit metadata, a save directory with a sidecar, a plain adapter file, a `{"lora": ...}` file, and the missing/empty error paths.

## Status

This is a draft for the 1.3.1 patch. The version, changelog, README and release notes are prepared locally, but 1.3.1 has not been published to PyPI or GitHub yet, so there are no release links to include here.

Streamft is Apache-2.0. It is a trainer, not a model: the dataset and base model you point it at keep their own licences.
