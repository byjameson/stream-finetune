# streamft 1.0.5: adapter geometry everywhere, fail-soft SFT rows

streamft 1.0.5 closes the gap between `merge` and the rest of the adapter
tools. 1.0.3 fixed `merge` so it used the stored `alpha` and folded MLP LoRA
tensors. `serve`, `verify` and `verify-server` still assumed `alpha = rank` and
attention-only adapters, so a default `--lora_alpha 16 --lora_r 8` adapter was
served or verified at half strength.

## What changed

- `serve`, `verify` and `verify-server` now load a sibling
  `adapter_config.json` and apply the adapter with its stored `alpha` and
  target geometry.
- `apply_adapter_state` is the shared path for serving and merging. It raises
  if adapter tensors do not match the model instead of silently dropping them.
- `--sft` accepts OpenAI-style `messages` rows and text-part content, rejects
  empty or non-list `messages` with a clear error, and skips/counts malformed
  rows instead of aborting the whole run.
- `__version__`, `pyproject.toml`, README and the changelog agree on 1.0.5.

## Install

```bash
pip install --upgrade streamft==1.0.5
streamft doctor
```

## Validation

```bash
python -m pytest tests/test_streamft_105.py tests/test_lora.py \
  tests/test_merge_geometry.py tests/test_streamft_smoke.py -q
```

Result for this release: **27 passed** in the local CPU suite. The tests cover
alpha/MLP geometry, unknown adapter tensors, sidecar loading, malformed
`messages` rows and the SFT drop counter.

## Honest limits

- This is a packaging and correctness release, not a speed release.
- No new GPU benchmark is claimed.
- The 1.0.3 merge fix is required for adapters trained with a non-default
  alpha; 1.0.5 extends the same rule to serving and verification.

## Links

- GitHub: <https://github.com/byjameson/stream-finetune/releases/tag/v1.0.5>
- PyPI: <https://pypi.org/project/streamft/1.0.5/>
- dev.to: <https://dev.to/mycute_97b39c4e34027570f9/streamft-105-serve-adapters-with-the-alpha-they-were-trained-with-3m55>
- X: <https://x.com/aigokhan/status/2127547425304744043>
- LinkedIn: <https://www.linkedin.com/feed/update/urn:li:activity:7533313263288082432/>
- Trainer guide: <https://github.com/byjameson/stream-finetune/blob/main/GUIDE_6GB_32B.md>
- 7B demo: <https://github.com/byjameson/stream-finetune/blob/main/docs/DEMO_7B.md>
