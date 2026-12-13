# Streamft 1.5.3 - 14B shard-handle fix and a valid 14B profile

Released 2026-12-13.

## What changed

- **Large-model fix:** `DiskQuantStore.close_handles()` drops mmap shard handles
  after a block has been copied to the GPU. On Windows, the mmap page cache was
  retained and host memory fell ~0.14 GB per layer; 14B crashed after ~24/48
  blocks even though VRAM stayed under 2 GB.
- **`streamft train --close-shards`** enables that after every block. The CLI
  also enables it automatically when the checkpoint is larger than 90% of
  currently available host RAM, so a 9.9 GB 14B NF4 checkpoint is handled
  without a flag on a 31.7 GB host.
- **Incompatible with `--prefetch`:** the prefetch worker can still hold a shard
  handle; combining them raises a clear error instead of racing.
- No checkpoint/adapter/merge/serve format changes.

## Measured 14B on RTX 3050 6 GB

Qwen2.5-14B NF4, 48 layers, seq 32, LoRA r=8, fp16 compute, bf16 head,
as-stored shared weights, CPU activation cache, one block at a time:

| metric | value |
|---|---:|
| step median (5 steps) | **11.643 s** |
| peak VRAM | **2.458 GB** |
| host RSS | **2.2 GB** |
| host private | **7.75 GB** |
| layers with LoRA grads | **48 / 48** |

The 3-step run measured 12.196 s/step; the 1-step auto-shard run measured
12.90 s. Before the fix, the same 14B runs died with exit `-1073741819` at
~24/48 blocks.

Details: [`docs/STREAMFT_14B_PROFILE.md`](STREAMFT_14B_PROFILE.md).

## Compatibility

- `--close-shards` is opt-in, and auto-enabled only for checkpoints larger than
  90% of available host RAM. Small checkpoints (0.5B/7B) keep the existing mmap
  page-cache behavior.
- `--prefetch` remains the 7B/large-VRAM optimization; do not combine it with
  shard closing.
- Checkpoint, adapter, merge and serve formats are unchanged.

## Tests

- Full suite: **276 passed**.
- New tests: `tests/test_streamft_close_shards.py` (handle closing + CLI flag).

## Install

```bash
pip install -U streamft==1.5.3
```

```bash
streamft train --model-dir checkpoints/qwen14b_nf4 --sft --steps 1000 \
  --seq 512 --blocks-on-gpu 1 --activation-cache cpu \
  --head bf16 --shared-dtype as-stored --close-shards
```

## Links

- PyPI: <https://pypi.org/project/streamft/1.5.3/>
- GitHub: <https://github.com/byjameson/stream-finetune/releases/tag/v1.5.3>
- Write-up: <https://dev.to/mycute_97b39c4e34027570f9/streamft-153-why-14b-training-died-at-layer-31-and-the-mmap-fix-that-made-it-run-1kk7>
- 14B profile: <https://github.com/byjameson/stream-finetune/blob/main/docs/STREAMFT_14B_PROFILE.md>
