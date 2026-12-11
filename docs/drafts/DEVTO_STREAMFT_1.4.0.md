# Checkpoint/resume for CPU fine-tuning

Streamft is a small fine-tuning trainer for machines that cannot hold the whole model. It streams a pre-quantized checkpoint from disk, materializes one transformer block at a time, and trains a LoRA adapter. The GPU paths already had resumable checkpoints. The CPU path did not, which was backwards: CPU runs are the ones most likely to be interrupted by a laptop sleeping, a shared machine, or a long-running shell.

1.4.0 fixes that. `streamft cpu` now saves a full checkpoint every N steps and can resume it later.

## What gets saved

A checkpoint contains the adapter, the optimizer state, the RNG state, the step number, and the loss/time history. That is the same contract as the GPU SFT path. The new flags are:

```bash
streamft cpu --model Qwen/Qwen2.5-0.5B \
  --dataset data/tool_use_sft/train.jsonl --steps 600 \
  --save checkpoints/cpu_run --save-every 100
```

This writes a checkpoint at steps 100, 200, 300, 400, 500 and 600. `--save-every 0` keeps the old behavior: only the final save. The adapter is also written on `KeyboardInterrupt` and on an unexpected exception, so a crashed run leaves a recovery point.

Resume continues to the total step target:

```bash
streamft cpu --model Qwen/Qwen2.5-0.5B \
  --dataset data/tool_use_sft/train.jsonl --steps 1000 \
  --resume checkpoints/cpu_run
```

The optimizer moments and loss history come back, so the run continues instead of restarting from a warm adapter.

## The data pin

A local `--dataset` JSONL is hashed once at the start of the run and stored in the checkpoint. On resume, the file is hashed again; if the bytes changed, the run stops with an `SFT data changed: ...` error. Resume is not allowed to silently switch the rows under a checkpoint that learned from different data.

Hub datasets are identified by name and size only; they are not hashed remotely. The SFT data pin and the adapter-aware `merge` reader are the 1.3.1 fixes, and they are included in 1.4.0.

## Legacy saves

Older `streamft cpu --save DIR` runs wrote only `adapter.pt`. Those directories still load, but as a step-0 warm start: the adapter is restored, and the trainer explicitly warns that the optimizer and loss history cannot be recovered. A directory with a corrupt or inconsistent `trainer_state.pt` is refused rather than half-loaded.

`adapter.pt` itself is still a plain LoRA state dictionary. `merge`, `serve` and `adapter` keep working with the new checkpoints.

## Verification and limits

The new CPU resume tests cover interval saves, resume to the total target, legacy warm starts, final-only saves, interrupt recovery, missing/corrupt checkpoints, and a changed local JSONL. The targeted CPU/SFT/checkpoint group passes 32 tests; the full suite collects 258.

This is a correctness and ergonomics release, not a speed or quality claim. CPU training is still for small models and small runs. The pin covers local files, not a remote dataset's contents.

If you run `streamft cpu` on a laptop and have a checkpoint story that still breaks, the issue tracker is the right place: <https://github.com/byjameson/stream-finetune/issues>.

---

Published at <https://dev.to/mycute_97b39c4e34027570f9/checkpointresume-for-cpu-fine-tuning-55of>; PyPI 1.4.0 and GitHub `v1.4.0` are live.
