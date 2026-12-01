# streamft 1.1.0: resumable SFT checkpoints

Status: **released 2026-12-01**. PyPI, GitHub tag/release, dev.to, X and
LinkedIn are published.

- PyPI: <https://pypi.org/project/streamft/1.1.0/>
- GitHub: <https://github.com/byjameson/stream-finetune/releases/tag/v1.1.0>
- dev.to: <https://dev.to/mycute_97b39c4e34027570f9/streamft-110-resumable-sft-checkpoints-on-a-6-gb-gpu-1beo>
- X: <https://x.com/aigokhan/status/2127802408738660438>
- LinkedIn: <https://www.linkedin.com/feed/update/urn:li:activity:7533568283577311233/>

Long SFT runs on a 6 GB card take hours. Before this release `--save` only wrote
the adapter after the last step, so a crash, an OOM or Ctrl+C lost the whole run
(and the AdamW moments). 1.1.0 makes the SFT path resumable.

## What changed

- `--save DIR --save-every N` writes a checkpoint every N steps:
  `adapter.pt` (still a plain LoRA state for `serve` / `merge`),
  `adapter_config.json` (geometry plus the step) and `trainer_state.pt`
  (adapter + AdamW state + step + RNG + loss history).
- `--resume DIR` continues to the **total** `--steps` target. The checkpoint
  geometry (`r`, `alpha`, attention/MLP targets) is applied automatically; a
  mismatched model or optimizer state is rejected instead of silently loading
  the wrong adapter.
- A directory from an older release with only `adapter.pt` is accepted as a
  step-0 warm start.
- Ctrl+C and training exceptions save the last completed step. The periodic
  files are written atomically, and `trainer_state.pt` embeds the adapter so a
  crash between writes cannot pair new weights with an old optimizer state.
- `--save-every 0` keeps the old "only at the end" behaviour.
- `streamft adapter` now reads a sibling `adapter_config.json` while packing and
  embeds `alpha`/`targets` in the quantized file. Previously a packed adapter
  trained with `--lora_alpha 16 --lora_r 8` was served at `alpha = rank`, i.e.
  half strength.

## Usage

```bash
# checkpoint every 50 steps
streamft train --model-dir checkpoints/qwen0.5b_nf4 --sft --steps 2000 \
  --seq 512 --save checkpoints/run --save-every 50

# after Ctrl+C / OOM / a reboot: --steps is the total target
streamft train --model-dir checkpoints/qwen0.5b_nf4 --sft --steps 2000 \
  --seq 512 --resume checkpoints/run
```

An interrupted step is re-run on resume; completed steps are not repeated.

## Validation

```bash
python -m pytest tests/test_checkpoint_resume.py tests/test_streamft_105.py \
  tests/test_streamft_smoke.py tests/test_lora.py \
  tests/test_merge_geometry.py tests/test_adapter_quant.py -q
```

Result for this branch: **46 passed** in the focused local CPU suite. The new tests
cover the adapter/optimizer round-trip, resume-continuity after an interrupted
step, legacy and quantized warm starts, corrupt checkpoint files, rank/alpha
mismatches, optimizer mismatches and packed-adapter geometry.

## Honest limits

- Resume is implemented for the SFT path (`--sft`); the LM-shard path still
  saves only at the end.
- Changing `--seq`, `--dataset` or `--train_size` is allowed but prints a
  warning: the row order or prompt mask may differ from the original run.
- Optimizer state is tied to the checkpoint geometry. Resume with a different
  rank or target set is rejected; start a new run (or warm-start from
  `adapter.pt`) instead. The checkpoint also restores its learning rate and
  prints a warning when `--lr` differs; start a new run to change it.
- No new GPU benchmark is claimed. The format and failure paths are CPU-tested;
  a real 6 GB SFT run has not been measured on this branch.
- The checkpoint embeds the adapter, so `trainer_state.pt` is roughly the size
  of `adapter.pt`. Delete the checkpoints after a finished run if disk space
  matters.
