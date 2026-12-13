# Streamft 7B streaming profile (1.5.2, 2026-12-13)

Hardware: RTX 3050 Laptop 6 GB, CUDA 12.6, torch 2.13.0+cu126. Checkpoint:
`checkpoints/qwen7b_nf4` (28 layers, NF4 base, ~4 GB on disk). Smoke tokens:
`data/streamft_smoke_tokens.pt`, seq 64, LoRA r=8/alpha=16 on attention,
batch 1, `--head bf16 --shared-dtype as-stored --activation-cache cpu`.

The 7B base does **not** fit with its bf16 head, so this is the real streaming
path. The 0.5B baseline in `STREAMFT_SPEED_BASELINE.md` stays entirely on the
GPU and does not exercise streaming.

## Measured

| configuration | step median | peak VRAM | note |
|---|---:|---:|---|
| 1 block, no prefetch | **2.787 s** | 1.636 GB | baseline streaming |
| 2 blocks, static | 2.589 s | 1.745 GB | slightly fewer reloads |
| 1 block + `--prefetch` | **2.242 s** | 1.992 GB | 1.17x vs baseline |
| adaptive cache (5 steps) | **1.133 s** | 4.849 GB | steady state 1.04-1.13 s |
| adaptive cache (3 steps, seed) | 2.034 s | 4.849 GB | warm-up dominates the median |

The adaptive run starts at one block, measures the marginal block cost, and
grows to all 28 blocks after step 1. Its first step is 3.85 s, the second 2.00 s,
and the steady state is 1.04-1.13 s. The 3-step median is therefore not the
steady-state number.

## Correctness

With `--seed 123`, the 1-block baseline and the prefetch run produced exactly
the same losses and the same adapter hash:

```
baseline  [4.277251, 3.45343, 3.571127]  adapter_sha_before=0eb9c213f1ff450a
prefetch  [4.277251, 3.45343, 3.571127]  adapter_sha_before=0eb9c213f1ff450a
```

The adaptive 3-step run with the same seed also matched those losses. Prefetch
changes who loads the next block, not the math.

## Commands

Baseline:

```bash
python -m streamft train --model-dir checkpoints/qwen7b_nf4 \
  --data data/streamft_smoke_tokens.pt --steps 3 --seq 64 \
  --lora_r 8 --lora_alpha 16 --targets attn --blocks-on-gpu 1 \
  --activation-cache cpu --head bf16 --shared-dtype as-stored \
  --seed 123 --tag bench_7b_seed_base --verbose
```

Prefetch:

```bash
python -m streamft train --model-dir checkpoints/qwen7b_nf4 \
  --data data/streamft_smoke_tokens.pt --steps 3 --seq 64 \
  --lora_r 8 --lora_alpha 16 --targets attn --blocks-on-gpu 1 --prefetch \
  --activation-cache cpu --head bf16 --shared-dtype as-stored \
  --seed 123 --tag bench_7b_seed_prefetch --verbose
```

Adaptive cache:

```bash
python -m streamft train --model-dir checkpoints/qwen7b_nf4 \
  --data data/streamft_smoke_tokens.pt --steps 5 --seq 64 \
  --lora_r 8 --lora_alpha 16 --targets attn --blocks-on-gpu adaptive \
  --adapt-every 1 --activation-cache cpu --head bf16 \
  --shared-dtype as-stored --tag bench_7b_adaptive --verbose
```

## 14B status

The 14B adaptive attempt (`qwen14b_nf4`, same flags) crashed on Windows with
exit `-1073741819` after roughly 24 of 48 blocks. The host had ~8.9 GB free RAM
for a 9.9 GB mmap base and the page file was already small (the 7B run reported
~10 GB private commit). This is **not** a valid 14B benchmark and no 14B number
is claimed. Re-run on a host with more RAM/page file before profiling 14B.

## Interpretation

- The 1-block path is streaming-bound; the prefetch worker hides part of the
  next block load behind the current block's compute. The measured gain is
  **1.17x** with ~0.36 GB extra VRAM for the second resident block.
- The adaptive block cache is the larger 7B win: **2.3-2.5x** in steady state at
  4.85 GB peak, leaving headroom on a 6 GB card.
- These are 7B seq-64 smoke numbers. Do not generalize them to 14B/32B or long
  contexts without a matching measurement.
- No 10x/20x claim. The realistic target remains 1.5-3x for the streaming path.

## Artifacts

- `tmp/streamft_7b_before2.log` (1-block baseline)
- `tmp/streamft_7b_blocks2.log` (2-block static)
- `tmp/streamft_7b_seed_base.log` (seed 123 baseline)
- `tmp/streamft_7b_seed_prefetch.log` (seed 123 prefetch)
- `tmp/streamft_7b_adaptive.log` (5-step adaptive)
- `tmp/streamft_7b_seed_adaptive.log` (seed 123 adaptive)
- `tmp/streamft_14b_adaptive.log` (failed 14B attempt)
