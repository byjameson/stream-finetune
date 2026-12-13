# Streamft 1.5.2 - 7B streaming profile + double-buffered prefetch

Released 2026-12-13.

## What changed

- **`--prefetch`**: double-buffers the next decoder block. A worker thread loads
  block N+1 from the mmap/NF4 store on a dedicated CUDA stream while block N
  computes; the main stream waits only when the next block is actually needed.
  The block window is raised to 2 while prefetch is enabled.
- **`--seed`**: optional torch seed for reproducible LoRA initialization and
  comparison runs.
- **7B profile**: measured the real streaming path (the 0.5B baseline fits in
  VRAM and does not exercise it).

## Measured on RTX 3050 6 GB, Qwen2.5-7B NF4, seq 64

| configuration | step median | peak VRAM |
|---|---:|---:|
| 1 block, no prefetch | **2.787 s** | 1.636 GB |
| 1 block + `--prefetch` | **2.242 s** | 1.992 GB |
| adaptive cache, steady state | **1.04-1.13 s** | 4.849 GB |

- Prefetch: **1.17x** on the strict 1-block path, with identical losses and
  adapter hash at `--seed 123`.
- Adaptive cache: **2.3-2.5x** in steady state after warm-up; the 3-step median
  is dominated by cache growth and is not the steady-state number.
- No 10x/20x claim. The 14B run was not valid on this host (page-file crash) and
  is not quoted.

Details: [`docs/STREAMFT_7B_PROFILE.md`](STREAMFT_7B_PROFILE.md).

## Compatibility

- Additive CLI flags only; checkpoint, adapter and merge/serve formats are
  unchanged.
- `--prefetch` is off by default. It needs at least two resident block slots;
  on a 4 GB card keep `--blocks-on-gpu 1` **without** prefetch or lower the
  sequence length.
- `--seed` is optional; without it behavior is unchanged.

## Tests

- Full suite: **274 passed**.
- New tests: `tests/test_streamft_prefetch.py` (prefetch needs two slots; CLI
  exposes the flag).

## Install

```bash
pip install -U streamft==1.5.2
```

```bash
streamft train --model-dir checkpoints/qwen7b_nf4 --sft --steps 1000 \
  --seq 512 --blocks-on-gpu adaptive --activation-cache cpu \
  --head bf16 --shared-dtype as-stored
```

For a strict one-block stream, add `--prefetch` (and enough VRAM for a second
resident block).

## Links

- PyPI: <https://pypi.org/project/streamft/1.5.2/>
- GitHub: <https://github.com/byjameson/stream-finetune/releases/tag/v1.5.2>
- Write-up: <https://dev.to/mycute_97b39c4e34027570f9/streamft-152-double-buffered-prefetch-and-a-real-7b-streaming-profile-50nn>
