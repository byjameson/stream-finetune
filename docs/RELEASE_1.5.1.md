# Streamft 1.5.1 - base-model geometry validation in the doctor

Streamft is a CPU-first fine-tuning toolkit. 1.5.0 added the checkpoint
preflight; 1.5.1 closes its one documented gap by validating the adapter
against the actual base model instead of only checking internal A/B
consistency.

## Why

An adapter can be internally consistent and still be unusable on the model you
are about to load: wrong `hidden_size`, a LoRA pair on `gate_proj` with the
wrong intermediate dimension, or a layer index beyond `num_hidden_layers`. The
old doctor could only catch those at `apply_checkpoint_adapter` time, after the
full model and optimizer had loaded.

## What's new

```bash
streamft doctor --checkpoint checkpoints/run --model models/qwen2.5-1.5b
streamft doctor --checkpoint checkpoints/run --model Qwen/Qwen2.5-1.5B --json
```

`--model` accepts a local model directory or a Hugging Face id. The doctor
reads `config.json` and checks:

- `hidden_size` / `n_embd` / `d_model` is present;
- `q_proj`, `k_proj`, `v_proj` and `o_proj` adapter pairs match the attention
  geometry; grouped-query attention uses `num_key_value_heads * head_dim` for
  `k_proj`/`v_proj` instead of `hidden_size`;
- `gate_proj` and `up_proj` are `hidden -> intermediate`, and `down_proj` is
  `intermediate -> hidden`, when `intermediate_size` is available;
- every `layers.N` / `h.N` index is below `num_hidden_layers`.

A mismatch is a resume-blocking error (exit code `1`); a missing or unreadable
`config.json` is also an error. Checkpoints without `--model` behave exactly as
in 1.5.0.

## Compatibility

The checkpoint format is unchanged. `--model` is additive. `merge`, `serve`,
`adapter` and `--resume` are unaffected. The JSON report adds `base_model` and
`base_geometry` fields when `--model` is used.

## Verification

- New CPU-only tests: base geometry match, GQA shapes, shape mismatch, missing
  config, and CLI exit codes.
- `tests/test_streamft_checkpoint_doctor.py`: **14 passed**.
- Full suite: **272 passed** in 12.47s.
- Real checkpoint check: `streamft doctor --checkpoint checkpoints/streamft_lm_reference --model models/Qwen2.5-0.5B`
  returns `ok: true` and `base geometry: hidden 896, layers 24`.
- No GPU required.

## Links

- GitHub: <https://github.com/byjameson/stream-finetune>
- PyPI: <https://pypi.org/project/streamft/1.5.1/>
- Write-up: <https://dev.to/mycute_97b39c4e34027570f9/streamft-151-check-a-lora-adapter-against-its-base-model-before-you-resume-db0>
- Previous release: <https://github.com/byjameson/stream-finetune/releases/tag/v1.5.0>
