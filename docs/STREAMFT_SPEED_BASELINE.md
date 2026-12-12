# Streamft speed baseline (1.5.1, 2026-12-12)

Local RTX 3050 6GB, CUDA 12.6, torch 2.13.0+cu126. Checkpoint:
`checkpoints/qwen0.5b_nf4` (457 MB, NF4). Command:

```bash
python -m streamft train --model-dir checkpoints/qwen0.5b_nf4 \
  --data data/streamft_smoke_tokens.pt --steps 3 --seq 64 \
  --lora_r 8 --lora_alpha 16 --targets attn --tag bench_v151 --verbose
```

## Measured

| metric | value |
|---|---|
| step time (median) | **0.615 s** |
| wall (3 steps) | 2.6 s |
| peak VRAM | **0.937 GB** |
| host RSS | 2.02 GB |
| blocks on GPU | 24 / 24 |
| trainable LoRA | 1.08 M |
| sequence | 64 tokens |
| streaming needed? | no (whole 4-bit base fits) |

The first step is 1.33 s (warm-up/autotune); steady state is 0.51-0.62 s. This
run does **not** exercise disk streaming because the 0.5B model fits entirely.

## What to profile next

A streaming bottleneck only appears when the model does not fit:

- `checkpoints/qwen7b_nf4` (~4 GB) with a small block cache;
- `checkpoints/qwen14b_nf4` (~8 GB) with `blocks_on_gpu=1` and CPU activation
  cache.

Measure per step: block load, H2D, forward, backward, optimizer, tokens/s and
peak VRAM. Do not quote a speed-up before that profile.

## Optimization plan

1. Double-buffered prefetch: load block N+1 on a CPU thread while block N
   computes; pinned memory + a separate CUDA stream.
2. Cache embedding/lm_head and the hottest blocks; avoid re-reading the same
   block in forward and backward when memory allows.
3. `torch.compile` or fused LoRA ops per block to cut launch overhead.
4. Increase tokens per step where VRAM allows; gradient accumulation alone does
   not reduce step time.
5. NVMe/large reads if the profile is disk-bound.
6. Multi-GPU pipeline for near-linear scaling.

Realistic target: **1.5x-3x** for the streaming path, 4-5x in a strongly
I/O-bound setup. 10x-20x is only plausible if the model fits in VRAM, uses
multiple GPUs, or trains a much smaller parameter subset; it will not be claimed
without a measured before/after.

## Baseline artifact

The run wrote `tmp/streamft_bench` (adapter + config) and the JSON line above
with `step_s_med=0.615`, `peak_gb_max=0.937`.
