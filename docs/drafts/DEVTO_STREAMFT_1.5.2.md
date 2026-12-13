# Streamft 1.5.2: double-buffered prefetch and a real 7B streaming profile

The Streamft 1.5.1 baseline trained a 0.5B NF4 model on a 6 GB laptop GPU at
0.615 s/step. There was one problem with that number: the whole 0.5B model fit
in VRAM, so the run never touched the disk-streaming path. It was a fast path
for a model that did not need Streamft.

This release measures the path that actually streams. I ran Qwen2.5-7B NF4
(28 decoder blocks, ~4 GB on disk) on an RTX 3050 Laptop with 6 GB, sequence 64,
LoRA r=8 on attention, `--head bf16 --shared-dtype as-stored
--activation-cache cpu`. The 7B base plus a bf16 head does not fit, so every
block comes from the mmap store on demand.

## The numbers

| configuration | step median | peak VRAM |
|---|---:|---:|
| 1 block, no prefetch | **2.787 s** | 1.636 GB |
| 1 block + `--prefetch` | **2.242 s** | 1.992 GB |
| adaptive block cache, steady state | **1.04–1.13 s** | 4.849 GB |

The strict one-block path is streaming-bound. The new `--prefetch` flag hides
part of the next block load behind the current block's compute: **1.17x** on
this run, for about 0.36 GB of extra VRAM for the second resident block.

The adaptive block cache is the bigger 7B win: it starts at one block, measures
the marginal cost of another block, and grows to all 28 blocks after the first
step. Steady state is **2.3–2.5x** faster than the one-block baseline, at
4.849 GB peak. Its first step is 3.85 s and the second is 2.00 s, so a 3-step
median is not the steady-state number.

## Correctness first

A faster loader is only useful if it trains the same model. With `--seed 123`,
the one-block baseline and the prefetch run produced exactly the same losses and
the same adapter hash:

```text
baseline  [4.277251, 3.45343, 3.571127]  adapter_sha_before=0eb9c213f1ff450a
prefetch  [4.277251, 3.45343, 3.571127]  adapter_sha_before=0eb9c213f1ff450a
```

The adaptive 3-step run with the same seed matched those losses too. Prefetch
changes who loads the next block, not the math.

## How prefetch works

`--prefetch` raises the resident block window to two. While block N computes on
the main CUDA stream, a single worker thread loads block N+1 from the mmap/NF4
store on a dedicated CUDA stream. The main stream waits only when block N+1 is
actually needed. The `LayerCache` still owns the LRU, so the current block is
never evicted by the prefetch of its successor.

The flag is opt-in and off by default. It needs at least two resident block
slots; on a 4 GB card, stay on one block without prefetch or reduce the
sequence length.

## The 14B attempt is not a result

I also tried the same adaptive profile with Qwen2.5-14B NF4. It crashed on
Windows with exit `-1073741819` after roughly 24 of 48 blocks. The host had
about 8.9 GB free RAM for a 9.9 GB mmap base and a small page file. That is a
host-memory failure, not a valid 14B benchmark, so I am not quoting a 14B
number. The next step there is a host with more RAM/page file, not a bigger
claim.

## Reproduce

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

## What changed

- `--prefetch`: double-buffered next-block loading (worker thread + dedicated
  CUDA stream), with a two-block window.
- `--seed`: reproducible LoRA initialization for before/after runs.
- New `docs/STREAMFT_7B_PROFILE.md` with the full profile, including the failed
  14B attempt.

Checkpoint, adapter, merge and serve formats are unchanged.

## Links

- PyPI: <https://pypi.org/project/streamft/1.5.2/>
- GitHub release: <https://github.com/byjameson/stream-finetune/releases/tag/v1.5.2>
- 7B profile: <https://github.com/byjameson/stream-finetune/blob/main/docs/STREAMFT_7B_PROFILE.md>

No 10x claim. The realistic target is still 1.5–3x for the streaming path; 7B
adaptive caching is already in that range, and prefetch is the smaller win for
the strict one-block mode.
