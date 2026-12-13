# Streamft 14B streaming profile (1.5.3, 2026-12-13)

Hardware: RTX 3050 Laptop 6 GB, 31.7 GB host RAM, Windows, CUDA 12.6, torch
2.13.0+cu126. Checkpoint: `checkpoints/qwen14b_nf4` (48 layers, 6 shards,
9.9 GB, NF4). Smoke tokens, seq 32, LoRA r=8/alpha=16 on attention, batch 1,
`--head bf16 --shared-dtype as-stored --activation-cache cpu
--compute-dtype fp16`.

## Why the first 14B runs crashed

The first 14B runs died with exit `-1073741819` after roughly 24 of 48 blocks.
Instrumenting the layer loop showed the cause was **host memory**, not VRAM:

```
layer 28 ok reserved=1.85GB rss=7.02GB private=12.32GB avail=3.26GB
layer 29 ok reserved=1.85GB rss=7.17GB private=12.32GB avail=3.11GB
layer 30 ok reserved=1.85GB rss=7.31GB private=12.32GB avail=2.97GB
layer 31 stage
```

The process RSS grew ~0.14 GB per layer while avail fell. The mmap shard pages
were never released; at layer 31 the next shard pushed the host over the
available/page-file headroom and the process died. The 7B checkpoint (4 GB)
never reached this limit.

## The fix: close mmap shard handles

`DiskQuantStore.close_handles()` drops the `safe_open` handles for all shards.
`streamft train --close-shards` calls it after each block, once the block's
weights have been copied to the GPU and the block is released. The CLI also
enables it automatically when the checkpoint's total size exceeds 90% of
currently available host RAM:

```
[shards] weights 9.9GB vs available 9.5GB: closing mmap handles after each block
```

The 48/48 block loop then completes with a flat host footprint. `--prefetch`
and shard closing are mutually exclusive (the prefetch worker could still hold a
handle).

## Measured 14B

| metric | value |
|---|---|
| step median (5 steps) | **11.643 s** |
| step 1-5 | 13.03, 11.15, 11.36, 11.64, 12.05 s |
| peak VRAM | **2.458 GB** |
| host RSS | **2.2 GB** |
| host private | **7.75 GB** |
| layers receiving LoRA grads | **48 / 48** |
| sequence | 32 tokens |
| proposal quality | not measured; this is a throughput/feasibility profile |

The 3-step run measured 12.196 s/step; the 1-step auto-shard run measured
12.90 s. Losses across the 5 steps were
`[4.618872, 4.88964, 5.012938, 4.726134, 3.191502]`; this is not a quality
claim, only evidence that all blocks ran.

## What this proves

- A 14B NF4 base can be trained on a 6 GB laptop GPU with a 31.7 GB host and
  Windows, at seq 32, without the 24-block crash.
- Peak VRAM stays bounded (2.46 GB); the previous failure was host mmap
  retention, not the GPU.
- The same seed produces the same first-step loss in the 1-, 3- and 5-step
  close-shards runs.

## What it does not prove

- No 14B speed-up comparison to a non-close-shards run: that run crashes on
  this host, so there is no valid baseline.
- 14B at seq 512 or long context is not measured. 11.6 s/step is a seq-32
  number on a laptop 3050, not a general throughput claim.
- No 10x/20x claim. The 7B prefetch/adaptive profile remains the speed story;
  this is the 14B feasibility result.

## Reproduce

```bash
python -m streamft train --model-dir checkpoints/qwen14b_nf4 \
  --data data/streamft_smoke_tokens.pt --steps 5 --seq 32 \
  --lora_r 8 --lora_alpha 16 --targets attn --blocks-on-gpu 1 \
  --activation-cache cpu --head bf16 --shared-dtype as-stored \
  --compute-dtype fp16 --seed 123 --close-shards \
  --tag bench_14b_close_shards5 --verbose
```

Auto mode (no explicit `--close-shards`):

```bash
python -m streamft train --model-dir checkpoints/qwen14b_nf4 \
  --data data/streamft_smoke_tokens.pt --steps 1 --seq 32 \
  --lora_r 8 --lora_alpha 16 --targets attn --blocks-on-gpu 1 \
  --activation-cache cpu --head bf16 --shared-dtype as-stored \
  --compute-dtype fp16 --seed 123 --tag bench_14b_auto --verbose
```

## Artifacts

- `tmp/streamft_14b_close_shards5.log`
- `tmp/streamft_14b_close_shards.log`
- `tmp/streamft_14b_auto.log`
- `tmp/debug_14b_layers2.log` (pre-fix crash at layer 31)
- `tmp/debug_14b_layers3.log` (post-fix all 48 layers)
