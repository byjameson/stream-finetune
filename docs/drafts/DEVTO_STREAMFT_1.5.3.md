# Streamft 1.5.3: why 14B training died at layer 31, and the mmap fix that made it run

The 14B NF4 run kept dying with exit -1073741819 after roughly 24 of 48 blocks.
VRAM was never the problem: peak was under 2 GB on a 6 GB card. The problem was
host memory, and the fix turned out to be one mmap lifecycle detail.

This release adds shard-handle closing and a valid 14B profile.

## The symptom

A 14B NF4 checkpoint is 9.9 GB on disk across six safetensors shards. Streamft
memory-maps the shards and materializes one decoder block on the GPU at a time.
The 7B checkpoint (4 GB) works; the 14B one crashed around layer 31.

Instrumenting the layer loop made it obvious:

```
layer 28 ok reserved=1.85GB rss=7.02GB private=12.32GB avail=3.26GB
layer 29 ok reserved=1.85GB rss=7.17GB private=12.32GB avail=3.11GB
layer 30 ok reserved=1.85GB rss=7.31GB private=12.32GB avail=2.97GB
layer 31 stage
```

Host RSS grew about 0.14 GB per layer while available memory fell. The mmap
pages from the six shards were never released. At layer 31 the next shard
pushed the process over the available host/page-file headroom, and Windows
killed it with an access violation.

## The fix

`DiskQuantStore.close_handles()` drops the `safe_open` handles for all shards.
`streamft train --close-shards` calls it after each block, once the block's
weights have been copied to the GPU and the block is released. The CLI also
enables it automatically when the checkpoint is larger than 90% of currently
available host RAM:

```
[shards] weights 9.9GB vs available 9.5GB: closing mmap handles after each block
```

The block loop then completes with a flat host footprint. `--prefetch` and
shard closing are mutually exclusive, because the prefetch worker can still hold
a shard handle; combining them raises a clear error instead of racing.

## Measured 14B

Qwen2.5-14B NF4, 48 layers, seq 32, LoRA r=8 on attention, fp16 compute, bf16
head, as-stored shared weights, CPU activation cache, one block at a time:

| metric | value |
|---|---:|
| step median (5 steps) | 11.643 s |
| peak VRAM | 2.458 GB |
| host RSS | 2.2 GB |
| host private | 7.75 GB |
| layers with LoRA grads | 48 / 48 |

The 3-step run measured 12.196 s/step; the 1-step auto-shard run measured
12.90 s. Before the fix, the same runs died at ~24/48 blocks.

This is a feasibility/throughput result at seq 32, not a quality claim. Losses
over the five steps were 4.618872, 4.88964, 5.012938, 4.726134, 3.191502; all
48 blocks received LoRA gradients.

## What this does and does not prove

- It proves a 14B NF4 base can be trained on a 6 GB laptop GPU with a 31.7 GB
  host on Windows, at seq 32, without the host-mmapped shard crash.
- It does not provide a before/after speed-up: the non-close-shards run crashes
  on this host, so there is no valid baseline.
- 14B at seq 512/long context is still unmeasured. 11.6 s/step is a seq-32
  laptop 3050 number.
- No 10x claim. The 7B prefetch/adaptive profile remains the speed story.

## Reproduce

```bash
python -m streamft train --model-dir checkpoints/qwen14b_nf4 \
  --data data/streamft_smoke_tokens.pt --steps 5 --seq 32 \
  --lora_r 8 --lora_alpha 16 --targets attn --blocks-on-gpu 1 \
  --activation-cache cpu --head bf16 --shared-dtype as-stored \
  --compute-dtype fp16 --seed 123 --close-shards \
  --tag bench_14b_close_shards5 --verbose
```

Without `--close-shards`, the CLI auto-enables it when the checkpoint is larger
than 90% of available host RAM.

## Links

- PyPI: https://pypi.org/project/streamft/1.5.3/
- GitHub release: https://github.com/byjameson/stream-finetune/releases/tag/v1.5.3
- 14B profile: https://github.com/byjameson/stream-finetune/blob/main/docs/STREAMFT_14B_PROFILE.md

The 7B profile and the 1.5.2 prefetch work remain available; this release is the
large-model memory-lifecycle fix.
