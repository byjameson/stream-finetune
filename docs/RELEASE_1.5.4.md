# Streamft 1.5.4 - machine-readable `doctor` environment report

Released 2026-12-14.

## What changed

- `streamft doctor --json` now returns the environment report as JSON when no
  checkpoint is given. Before this release the flag was only honored for
  `doctor --checkpoint`; the plain environment report always printed text.
- The JSON object contains `streamft`, `python`, `platform`, `packages`,
  `cuda` and `tips`. `packages` maps each optional dependency to its version
  or `null`. `cuda` contains `available`, `version`, an optional `gpu` object
  (`name`, `total_gb`, `free_gb`, `capability`, `sdpa`) and an `error` string
  when the torch probe fails.
- The text report is unchanged in content and still returns exit code 0.
- The checkpoint report (`doctor --checkpoint --json`) is unchanged.
- No checkpoint, adapter, merge, serve or training-format changes.

## Example

```bash
streamft doctor --json
```

```json
{
  "streamft": "1.5.4",
  "python": "3.11.9",
  "platform": "Windows-10-...",
  "packages": {"torch": "2.x", "transformers": "4.x", "...": null},
  "cuda": {
    "available": true,
    "version": "12.1",
    "gpu": {"name": "NVIDIA GeForce RTX 3050 ...", "total_gb": 6.44,
            "free_gb": 5.8, "capability": [8, 6], "sdpa": true}
  },
  "tips": ["streamft fit ...", "streamft doctor --checkpoint ..."]
}
```

## Tests

- New `tests/test_streamft_doctor_json.py`: JSON parse, required keys,
  serializability, and the unchanged text report.
- Full suite: **279 passed**.

## Install

```bash
pip install -U streamft==1.5.4
```

## Published

| target | URL |
|---|---|
| PyPI | https://pypi.org/project/streamft/1.5.4/ |
| GitHub | https://github.com/byjameson/stream-finetune/releases/tag/v1.5.4 |
| dev.to | https://dev.to/mycute_97b39c4e34027570f9/streamft-154-a-machine-readable-doctor-for-the-awkward-gpu-machine-g1c |
