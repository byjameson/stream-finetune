# streamft 1.5.4: a machine-readable doctor for the awkward GPU machine

`streamft` trains a LoRA adapter on a model that does not fit in VRAM: it
memory-maps a pre-quantized NF4 checkpoint, materializes one transformer block
on the GPU at a time, and keeps only the adapter trainable. Before you run a
long job, `streamft doctor` tells you what the machine actually has.

That report was human-readable only. 1.5.4 makes the environment report
machine-readable too:

```bash
streamft doctor --json
```

```json
{
  "streamft": "1.5.4",
  "python": "3.11.9",
  "platform": "Windows-10-...",
  "packages": {
    "torch": "2.x",
    "transformers": "4.x",
    "bitsandbytes": "0.x",
    "safetensors": "0.x",
    "datasets": null,
    "peft": "0.x"
  },
  "cuda": {
    "available": true,
    "version": "12.1",
    "gpu": {
      "name": "NVIDIA GeForce RTX 3050 6GB Laptop GPU",
      "total_gb": 6.44,
      "free_gb": 5.8,
      "capability": [8, 6],
      "sdpa": true
    }
  },
  "tips": [
    "streamft fit --model <dir|hf-id> --gpu <GB> --seq <tokens>",
    "streamft doctor --checkpoint <save-dir>"
  ]
}
```

## What is in the object

- `streamft`, `python` and `platform` identify the environment.
- `packages` maps the optional dependencies (`torch`, `transformers`,
  `bitsandbytes`, `safetensors`, `datasets`, `peft`) to their version or
  `null` when the import fails.
- `cuda` reports whether CUDA is available and which CUDA version torch sees.
  When a GPU is present it adds `name`, `total_gb`, `free_gb`, `capability`
  and `sdpa`.
- A failed torch probe is recorded as `cuda.error`; the command still exits 0
  so a diagnostic script can inspect the object instead of parsing a
  traceback.

The checkpoint audit already had `streamft doctor --checkpoint DIR --json`;
that output is unchanged. The plain text report is also unchanged.

## Why it matters here

The machines that need this tool are the awkward ones: a 6 GB laptop, a shared
A10G, a machine where `bitsandbytes` imports but CUDA is misconfigured. A JSON
report can be copied into a CI job or an issue without screenshots, and a
script can fail fast when `cuda.available` is false or a package is `null`.

It is not a benchmark and says nothing about model quality. It reports what is
installed and what the GPU exposes.

## Verification

- New `tests/test_streamft_doctor_json.py` covers JSON parsing, required keys,
  serializability and the unchanged text report.
- Full suite: **279 passed**.
- Clean wheel install checked: `streamft 1.5.4`, `doctor --json` exits 0 and
  returns the six top-level keys.

## Install

```bash
pip install -U streamft==1.5.4
```

- PyPI: https://pypi.org/project/streamft/1.5.4/
- Release: https://github.com/byjameson/stream-finetune/releases/tag/v1.5.4
- Release notes: https://github.com/byjameson/stream-finetune/blob/main/docs/RELEASE_1.5.4.md

If you run `streamft doctor --json` on a machine that used to need a
screenshot, I would like to see the object, especially the `cuda` part.
