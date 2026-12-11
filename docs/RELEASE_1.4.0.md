# streamft 1.4.0 - CPU checkpoint/resume

Status: **published to PyPI, GitHub and dev.to on 2026-12-12.** The package
version, changelog, README and release notes are updated.

## What changed

`streamft cpu` is the no-GPU on-ramp: it loads a small model in RAM, trains a
LoRA adapter on a CPU, and saves `adapter.pt`. It had no resumable checkpoint,
so an interrupted run lost the optimizer state and the step history.

1.4.0 adds the same checkpoint contract as the GPU paths:

- `--save-every N` writes a full checkpoint every N steps. `0` keeps the old
  final-save-only behavior.
- `--resume DIR` loads the adapter, optimizer, RNG, step and loss/time history
  and continues to the **total** `--steps`.
- A checkpoint is also written on `KeyboardInterrupt`, on an unexpected
  exception, and at the final step.
- A local `--dataset` JSONL is pinned by SHA-256 at run start; a changed file
  is refused on resume. Hub datasets keep the existing name/size warnings.
- A legacy adapter-only save loads as a step-0 warm start with a clear warning;
  the optimizer and loss history cannot be restored from it.

The `adapter.pt` content is unchanged. `streamft merge`, `serve` and `adapter`
keep working with the new checkpoints.

## Usage

```bash
# Save a resumable checkpoint every 100 CPU steps.
streamft cpu --model Qwen/Qwen2.5-0.5B \
  --dataset data/tool_use_sft/train.jsonl --steps 600 \
  --save checkpoints/cpu_run --save-every 100

# Continue to the total 1,000-step target after an interruption.
streamft cpu --model Qwen/Qwen2.5-0.5B \
  --dataset data/tool_use_sft/train.jsonl --steps 1000 \
  --resume checkpoints/cpu_run

# Final save only (old behavior).
streamft cpu --model Qwen/Qwen2.5-0.5B \
  --dataset data/tool_use_sft/train.jsonl --steps 200 \
  --save checkpoints/cpu_run --save-every 0
```

If the JSONL changed between runs, the resume stops before training with an
`SFT data changed: ...` error. A checkpoint without `trainer_state.pt` is
treated as a step-0 warm start; a corrupt or incompatible state is refused.

## Verification

```text
python -m pytest tests/test_streamft_cpu_resume.py tests/test_streamft_smoke.py tests/test_checkpoint_resume.py -q
32 passed in 7.48s

python -m pytest tests/test_streamft_drop_reasons.py tests/test_streamft_105.py tests/test_lora.py tests/test_merge_geometry.py tests/test_adapter_quant.py -q
27 passed in 9.71s

python -m pytest tests --collect-only -q
258 tests collected
```

The 8 new CPU resume tests cover interval saves, resume to the total target,
legacy warm starts, final-only saves, KeyboardInterrupt recovery, missing and
corrupt checkpoints, and a changed local JSONL.

## Compatibility

- Checkpoint format is unchanged; `adapter_config.json` and `trainer_state.pt`
  follow the existing save format.
- `streamft cpu --save DIR` now writes the full checkpoint trio instead of only
  `adapter.pt`. `adapter.pt` itself is still a plain LoRA state dictionary.
- Legacy adapter-only directories still load, but as step-0 warm starts.

## Limits

- CPU training is for small models and small runs; this release makes it
  resumable, not faster.
- The dataset pin applies to local files. Hub datasets are identified by name
  only.
- No training-quality or speed claim is attached to this release.

## Published

- PyPI: <https://pypi.org/project/streamft/1.4.0/>
- GitHub release: <https://github.com/byjameson/stream-finetune/releases/tag/v1.4.0>
- dev.to: <https://dev.to/mycute_97b39c4e34027570f9/checkpointresume-for-cpu-fine-tuning-55of>
