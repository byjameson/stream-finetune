# Changelog

## 1.5.5 - doctor reads the LoRA rank from `.A` (2026-12-14)

- `streamft doctor --checkpoint` read the embedded adapter rank from the first
  `.A`/`.B` tensor in dict insertion order. When a checkpoint's adapter was
  saved B-before-A, it reported `out_features` as the rank (8 instead of 2) and
  warned `config.r: 2 != adapter rank 8`. The in-memory path now selects the
  first `.A` tensor, matching `lora.adapter_geometry` and the `adapter.pt` path;
  adapters without `.A` fall back to the first tensor as before.
- Regression test:
  `test_inspect_reads_rank_from_a_tensor_even_when_b_comes_first`.
- Focused doctor tests: **15 passed**.
- Write-up: <https://dev.to/mycute_97b39c4e34027570f9/streamft-155-fixing-a-silent-lora-rank-bug-in-the-checkpoint-doctor-4k7f>

## 1.5.4 - machine-readable doctor environment report (2026-12-14)

- `streamft doctor --json` now emits the environment report as JSON when no
  checkpoint is given: `streamft`, `python`, `platform`, `packages`, `cuda`,
  `tips`. The text report is unchanged; checkpoint JSON is unchanged.
- `cuda.gpu` includes name, total/free GB, capability and SDPA; a failed torch
  probe is recorded as `cuda.error` instead of raising.
- New `tests/test_streamft_doctor_json.py`; full suite **279 passed**.
- Release notes: [`docs/RELEASE_1.5.4.md`](docs/RELEASE_1.5.4.md).
- Write-up: <https://dev.to/mycute_97b39c4e34027570f9/streamft-154-a-machine-readable-doctor-for-the-awkward-gpu-machine-g1c>

## 1.5.3 - 14B shard-handle fix and valid 14B profile (2026-12-13)

- `DiskQuantStore.close_handles()` drops mmap shard handles after a block is
  copied to the GPU. On Windows the mmap page cache was retained (host RSS grew
  ~0.14 GB/layer), so 14B NF4 crashed at ~24/48 blocks despite <2 GB VRAM.
- `streamft train --close-shards` enables it after every block; the CLI also
  auto-enables it when the checkpoint is larger than 90% of available host RAM.
  `--prefetch` and shard closing are mutually exclusive.
- Valid 14B run: Qwen2.5-14B NF4, seq 32, fp16, RTX 3050 6 GB / 31.7 GB host:
  **11.643 s/step** median (5 steps), **2.458 GB** peak VRAM, **48/48** layers
  with LoRA gradients, host RSS 2.2 GB. Before the fix the same runs exited
  `-1073741819` at ~24/48 blocks.
- Tests: new `tests/test_streamft_close_shards.py`; full suite **276 passed**.
- Write-up: <https://dev.to/mycute_97b39c4e34027570f9/streamft-153-why-14b-training-died-at-layer-31-and-the-mmap-fix-that-made-it-run-1kk7>
- Release notes: [`docs/RELEASE_1.5.3.md`](docs/RELEASE_1.5.3.md).

## 1.5.2 - 7B streaming profile + double-buffered prefetch (2026-12-13)

- `streamft train --prefetch` double-buffers the next decoder block: a worker
  thread loads block N+1 from the mmap/NF4 store on a dedicated CUDA stream
  while block N computes. The block window is raised to 2 while prefetch is
  enabled. Measured on Qwen2.5-7B NF4, seq 64, RTX 3050 6 GB: **2.787 s ->
  2.242 s** median (1.17x), peak 1.636 -> 1.992 GB, identical losses/adapter
  hash at `--seed 123`.
- `--seed` added for reproducible LoRA initialization and before/after runs.
- New `docs/STREAMFT_7B_PROFILE.md`: 7B 1-block, 2-block, prefetch and adaptive
  cache measurements. Adaptive cache reaches **1.04-1.13 s/step** in steady
  state (2.3-2.5x) at 4.849 GB peak; the 14B attempt is not a valid benchmark
  on this host and is not quoted.
- Tests: new `tests/test_streamft_prefetch.py`; full suite **274 passed**.
- Write-up: <https://dev.to/mycute_97b39c4e34027570f9/streamft-152-double-buffered-prefetch-and-a-real-7b-streaming-profile-50nn>
- Release notes: [`docs/RELEASE_1.5.2.md`](docs/RELEASE_1.5.2.md).

## 1.5.1 - doctor base-model geometry validation (2026-12-12)

- `streamft doctor --checkpoint DIR --model DIR|HF-ID` now validates the
  adapter against the actual base model: `hidden_size`, `intermediate_size`,
  `num_hidden_layers`, and the in/out shapes of `q/k/v/o_proj` and
  `gate/up/down_proj` LoRA A/B pairs. Grouped-query attention is handled with
  `num_key_value_heads * head_dim` for `k_proj`/`v_proj`.
- A shape mismatch or an out-of-range layer index is a resume-blocking error;
  a base directory without `config.json` is reported as an error. HF ids are
  read through `huggingface_hub`.
- `streamft.__all__` now exports the public modules, including `doctor`,
  `merge`, `serve` and `verify`.
- Tests: `tests/test_streamft_checkpoint_doctor.py` (14 tests); full suite
  **272 passed** in 12.47s.
- Release notes: [`docs/RELEASE_1.5.1.md`](docs/RELEASE_1.5.1.md).

## 1.5.0 - checkpoint doctor / resume preflight (2026-12-12)

- `streamft doctor --checkpoint DIR` audits a checkpoint before a long
  `--resume`: trainer-state readability, embedded adapter A/B shapes, step and
  loss/time history agreement, optimizer moments, RNG and LM sampler RNG,
  `adapter.pt` consistency, `adapter_config.json` step/rank/alpha/targets,
  data fingerprints for `--data`/`--dataset`, and leftover `.tmp` files.
- Exit code is `0` for healthy/warning-only checkpoints and `1` for a
  resume-blocking error. `--json` reports `ok`, `resumable`, `warm_start`,
  `errors`, `warnings`, `files` and `checks`.
- The checkpoint format is unchanged; `merge`, `serve` and `adapter` remain
  compatible. `doctor` without `--checkpoint` keeps the environment report.
- Tests: new `tests/test_streamft_checkpoint_doctor.py` (10 tests); full suite
  **268 passed** in 17.74s.
- Release notes: [`docs/RELEASE_1.5.0.md`](docs/RELEASE_1.5.0.md).

## 1.4.0 - CPU checkpoint/resume (2026-12-12)

- `streamft cpu` now supports `--save-every N` and `--resume DIR`. The full
  checkpoint (adapter, optimizer, RNG, step and loss/time history) is written
  at the interval, on `KeyboardInterrupt`, on an unexpected exception, and at
  the final step; `--resume` continues to the total `--steps`.
- A checkpoint pinned to a local JSONL is validated with the same SHA-256
  fingerprint as the SFT path; a changed file is refused. Legacy adapter-only
  saves load as a step-0 warm start with an explicit warning.
- `--save-every 0` keeps the old "final save only" behavior. The `adapter.pt`
  content is unchanged, so `merge`, `serve` and `adapter` remain compatible.
- Includes the 1.3.1 fixes: the SFT data pin is computed once at run start and
  `streamft merge` reads packed/plain/wrapped adapters through the shared
  reader.
- Tests: `tests/test_streamft_cpu_resume.py` (8 tests); the targeted CPU/SFT/
  checkpoint group passes **32 tests**; the full suite collects **258** tests.
- Release notes: [`docs/RELEASE_1.4.0.md`](docs/RELEASE_1.4.0.md).

## 1.3.1 - SFT pin at run start + merge adapter formats (2026-12-11)

- `streamft train --sft` now computes the local `--dataset` fingerprint once at
  run start and reuses it for every checkpoint. Replacing the JSONL while a run
  is in progress can no longer re-pin later checkpoints to rows the model never
  trained on.
- A checkpoint pinned to a local file refuses to resume when the current
  `--dataset` is a Hub name or an unreadable local file, instead of warning and
  continuing on a different row set.
- `streamft merge` now uses the shared adapter reader and accepts packed
  8/4/2-bit `.pt` files from `streamft adapter`, plain `adapter.pt`,
  `{"lora": ..., "config": ...}` files and save directories. Metadata embedded
  in a packed adapter wins over the sidecar; missing, empty and non-LoRA
  adapters exit with a clear error.
- Checkpoint format is unchanged. Legacy checkpoints without a data fingerprint
  still warn once and keep the old resume behavior.
- Release notes: [`docs/RELEASE_1.3.1.md`](docs/RELEASE_1.3.1.md).

## 1.3.0 - SFT resume pins local data (2026-12-11)

- `streamft train --sft` checkpoints now record a SHA-256 fingerprint (name,
  bytes, sha256) of a local `--dataset` JSONL. Resuming with a changed file is
  refused instead of warning and continuing; a checkpoint written before this
  change warns once and keeps the old behavior.
- Hub datasets keep the existing dataset/seq/train_size warnings; they are not
  hashed remotely.
- Regression tests: `tests/test_streamft_sft_resume.py`; the SFT
  resume/drop-reason/1.0.5 group passes **28 tests**.

## 1.2.3 - CPU on-ramp parity (2026-12-10)

- `streamft cpu` evaluation is now fail-soft: a malformed or unmaskable
  held-out row is skipped and counted instead of aborting the run. This closes
  the gap left open in 1.2.2.
- `streamft cpu --dataset` now accepts local `.jsonl` files using the same
  `load_dataset("json", data_files=...)` branch as `train --sft`. A file made
  by `streamft synth --out data/synth.jsonl` can now be trained on the CPU
  without an intermediate Hub dataset.
- Added regression tests for skipped eval rows and local-JSONL loading.
- Fixed the repository `NOTICE` so it describes streamft instead of the Atom
  Zero chat corpus.

## 1.2.2 - fail-soft CPU SFT rows (2026-12-09)

- `streamft cpu` now uses the same fail-soft SFT row filter as `train --sft`,
  so a malformed row is counted as `invalid_row` instead of aborting the run
  before the drop report can be printed. This makes the 1.2.1 `invalid_row`
  diagnostic reachable on the CPU path.
- Added the same `prompt_mismatch` guidance the GPU path already printed.
- Added a regression test that drives the CPU path with one valid and one
  malformed row and asserts `invalid_row=1` with exit code 0.
- README version badge and PyPI links now match the package version.

## 1.2.1 - SFT drop diagnostics (2026-12-05)

- `streamft train --sft` and `streamft cpu` now report **why** rows were
  dropped: `longer_than_seq`, `prompt_mismatch`, `empty_mask` or
  `invalid_row`, instead of claiming every drop was a template mismatch.
- When rows are longer than `--seq`, the message says to rerun with a larger
  `--seq`. Measured on `data/tool_use_sft/train_mbpp41_70.jsonl`: 48/130 rows
  dropped at seq 512 were all truncation (46 fit at 768, 2 at 1024); at
  seq 1024 zero rows are dropped.
- `_encode_chat` / `sft_schedule` take an optional `reasons` list; existing
  callers are unchanged.
- Added `tests/test_streamft_drop_reasons.py`.

## 1.2.0 - resumable LM-shard checkpoints

- `streamft train --data ... --save DIR --save-every N` now writes the same
  atomic `trainer_state.pt` / `adapter.pt` / `adapter_config.json` triple as the
  SFT path every N steps (and at the final step), instead of saving only once.
- `--resume DIR` now also works without `--sft`: it restores the adapter, AdamW
  state, completed step, global RNG, loss history and the LM sampler RNG, and
  continues to the **total** `--steps` target.
- LM checkpoints record a SHA-256 fingerprint of the token shard and the
  sequence length; resuming against a changed `--data` shard or `--seq` is
  refused instead of silently continuing on different text.
- `--save-every 0` keeps the old final-only save, and `adapter.pt` /
  `adapter_config.json` stay compatible with serving, merging and older save
  directories (a plain adapter is still accepted as a step-0 warm start).
- Added `tests/test_lm_checkpoint_resume.py` (CPU, synthetic shards) covering
  the periodic save cadence, exact weight/AdamW/loss continuation, fingerprint
  mismatch, corrupt checkpoints, and final-only / no-save behaviour.

## 1.1.0 - resumable SFT checkpoints (2026-12-01)

- `streamft train --sft --save DIR --save-every N` now writes a resumable
  checkpoint every N steps: `adapter.pt`, `adapter_config.json` and
  `trainer_state.pt` (adapter + AdamW state + step + RNG + loss history).
- `streamft train --sft --resume DIR` continues from the checkpoint to the
  total `--steps` target. The checkpoint geometry (`r`, `alpha`, attention/MLP
  targets) is used automatically, and a mismatch is reported instead of
  silently loading the wrong adapter.
- A `DIR` with only `adapter.pt` from an older release is accepted as a step-0
  warm start, so existing saved adapters still work.
- Checkpoint files are written atomically; `trainer_state.pt` embeds the
  adapter, so a crash between writes cannot pair new weights with an old
  optimizer state. Ctrl+C and training errors save the last completed step.
- `streamft adapter` now reads a sibling `adapter_config.json` when packing and
  embeds `alpha`/`targets` in the quantized file, so serving a packed adapter no
  longer falls back to `alpha = rank`.
- Added `tests/test_checkpoint_resume.py` covering adapter/optimizer round-trip,
  warm starts, corrupt files, geometry mismatches and optimizer mismatches, plus
  a regression test for packed adapter metadata.
- Release notes: [`docs/RELEASE_1.1.0.md`](docs/RELEASE_1.1.0.md).

## 1.0.5 - adapter geometry in serve/verify + fail-soft SFT rows (2026-12-01)

- `streamft serve`, `streamft verify` and `streamft verify-server` now apply
  adapters with the stored `alpha` and MLP target geometry instead of assuming
  `alpha = rank` and attention-only. A raw `adapter.pt` with a sibling
  `adapter_config.json` keeps its geometry.
- `apply_adapter_state` raises when adapter tensors do not match the model
  instead of silently dropping them.
- `--sft` accepts text-part content, rejects empty or non-list `messages` with a
  clear error, and skips/counts malformed rows instead of aborting the whole
  run.
- Version metadata, README and release notes are aligned at 1.0.5.
- Release notes: [`docs/RELEASE_1.0.5.md`](docs/RELEASE_1.0.5.md).

## 1.0.4 - multi-turn SFT rows (2026-11-29)

- `streamft train --sft` accepts OpenAI-style `{"messages": [...]}` rows with
  `system`, `user` and `assistant` turns; the prompt mask still covers every
  turn before the final assistant message.
- A row that does not end with an assistant turn raises a clear error.
- Added a regression test for valid and invalid multi-turn rows.

## 1.0.3 - merge honours adapter geometry (2026-11-29)

- `streamft merge` now reads `adapter_config.json` and folds with the stored
  `alpha`; previously it assumed `alpha = rank`, which silently rescaled
  adapters trained with a different alpha.
- `streamft merge` now folds **MLP** LoRA tensors as well as attention, so
  adapters trained with `--targets all` merge correctly.
- Added `adapter_geometry` / `merge_state_into_model` helpers and three tests
  covering alpha, MLP folding and attention-only adapters.

## 1.0.1 - trainer-only metadata cleanup (2026-11-22)

- Removed the last assistant references from the package description, README,
  project URLs, docstrings and GitHub repository metadata.
- The source tree no longer contains the assistant package, docs, examples or
  tests; those live in the separate assistant repository.
- No trainer behavior changed.
- Release notes: [`docs/RELEASE_1.0.1.md`](docs/RELEASE_1.0.1.md).

## 1.0.0 - streamft trainer only (2026-11-22)

- Removed the bundled assistant modules and assistant console script from the
  streamft wheel; `streamft` is now the low-VRAM trainer only.
- Removed `pypdf` and `python-docx` from the default dependencies.
- The assistant continues as a separate distribution.
- `streamft 0.9.2` remains the final compatibility release with the bundled
  assistant.
- Release notes: [`docs/RELEASE_1.0.0.md`](docs/RELEASE_1.0.0.md).
