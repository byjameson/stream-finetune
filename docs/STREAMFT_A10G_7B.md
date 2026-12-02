# Streamft 7B on Modal A10G

Date: 2026-12-02. A smoke benchmark of the streaming NF4 + LoRA trainer on a
rented GPU, not a quality claim.

## Setup

- GPU: **NVIDIA A10 (24 GB)** on Modal.
- Model: `Qwen/Qwen2.5-7B-Instruct`, prepared as NF4 with Streamft's own
  `--prepare` path.
- Trainer: Streamft 1.2.0, LoRA `r=8`, `alpha=16`, attention targets.
- Data: `databricks/databricks-dolly-15k`, `train_size=8`, `eval_size=2`.
- Sequence: 512; 5 optimizer steps.

## Result

```json
{
  "gpu": "NVIDIA A10",
  "model": "qwen7b_nf4",
  "blocks_on_gpu": 28,
  "blocks_on_gpu_initial": 1,
  "peak_gb_max": 6.245,
  "step_s_med": 0.657,
  "steps": 5,
  "wall_s": 9.8,
  "trainable_params": 5046272,
  "ce_before": 1.93965,
  "ce_after": 1.80424,
  "ce_delta": -0.135414
}
```

Streamft's autotuner reported `gpu-full` / "the whole 4-bit base fits: no
streaming needed" and grew the resident window from 1 to 28 blocks. Peak VRAM
was **6.245 GB**, median step time **0.657 s** at 512 tokens.

For comparison, the reference 6 GB RTX 3050 laptop measurement for 7B is
5.51 GB peak and 1.55 s/step (all resident). The A10G is roughly 2.4x faster
per step at a similar memory footprint.

## Next

- Run the same path for `Qwen/Qwen2.5-14B-Instruct` on an A100-40GB, where the
  base no longer fits and the streaming path is actually exercised.
- Keep the benchmark in the evidence log; do not treat a 5-step loss drop as a
  model-quality result.
