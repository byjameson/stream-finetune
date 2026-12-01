# Quickstart — the published CLI only

This page uses nothing but `streamft` and files it creates. No `scripts/`, no `tools/`,
no repository checkout.

## 0. Install and look at the machine

```bash
pip install streamft
streamft doctor
```

`doctor` prints torch/CUDA/bitsandbytes versions and the free VRAM. The trainer needs a
CUDA GPU; the unit tests are CPU-only.

## 1. Will it fit?

```bash
streamft fit --model Qwen/Qwen2.5-14B-Instruct --gpu 6 --seq 512
```

Output (reference card):

```text
13.99B params, 48 layers
NF4 blocks ~7.5 GB + bf16 head ~1.6 GB + reserve 0.9 GB (embedding stays on CPU)
-> whole model needs ~9.9 GB on 6 GB
verdict: needs streaming
measured on RTX 3050 6 GB: 6 block(s), 3.86 GB peak, 6.726 s/step at seq 512
```

The memory part is arithmetic from `config.json`. Treat a "fits" verdict as a **budget
check, not a guarantee** — activations and allocator headroom are not fully modelled.
Speed is printed only where a measurement exists.

## 2. Prepare an NF4 checkpoint (once per model)

```bash
streamft prepare --model Qwen/Qwen2.5-0.5B --save-quant checkpoints/qwen0.5b_nf4
```

This writes a bitsandbytes NF4 checkpoint (sharded, or a single `model.safetensors` for
small models — both are supported).

## 3. Train on Dolly (SFT path, no data prep)

```bash
streamft train --model-dir checkpoints/qwen0.5b_nf4 \
  --sft --steps 20 --seq 512 --tag quickstart
```

Every run appends one JSON row to `results/results.jsonl` (created next to the current
directory) with losses, step times, peak VRAM, `grad_layers`, and the adapter hash.

## 4. Language-modelling path (optional)

```bash
streamft data --model Qwen/Qwen2.5-0.5B --out data
streamft train --model-dir checkpoints/qwen0.5b_nf4 --steps 20 --seq 256 --tag lm
```

## 5. Save the adapter

```bash
streamft train ... --save checkpoints/my_adapter
```

`adapter.pt` + `adapter_config.json` land in that directory. Long SFT and
LM-shard runs can checkpoint every 50 steps and resume after Ctrl+C or a crash:

```bash
streamft train ... --sft --steps 2000 --save checkpoints/my_adapter --save-every 50
streamft train ... --sft --steps 2000 --resume checkpoints/my_adapter

streamft train ... --data data/wt2_train.pt --steps 2000 \
  --save checkpoints/my_lm_adapter --save-every 50
streamft train ... --data data/wt2_train.pt --steps 2000 \
  --resume checkpoints/my_lm_adapter
```

On resume `--steps` is the total target, and `trainer_state.pt` restores the
AdamW state and loss history as well. The LM path also stores the sampler RNG
and a fingerprint of the token shard; resuming with a different `--data` file
or `--seq` is refused.

## Troubleshooting

- **CUDA out of memory at startup** — lower `--blocks-on-gpu` (start at 1) and keep
  `--vram-hard-gb` at `5.3` on a 6 GB card.
- **Slow first step** — the weights are read from disk; the first step is cold. Throughput
  numbers are warm medians.
- **`fit` says "fits" but training spills** — the calculator does not model activations;
  reduce the sequence length or the resident blocks.


## No GPU? (or no dataset)

```bash
# 0.5B on the CPU, no CUDA at all: ~1.7-2.4 s/step on a Ryzen laptop
streamft cpu --model Qwen/Qwen2.5-0.5B --steps 50 --seq 128 --save checkpoints/cpu_adapter

# generate a small instruction set locally, then train on it
streamft synth --model Qwen/Qwen2.5-1.5B-Instruct --n 200 --out data/synth.jsonl
streamft train --model-dir checkpoints/qwen0.5b_nf4 --sft --dataset data/synth.jsonl \
  --train_size 150 --eval_size 20 --steps 200 --seq 512
```

`fit --mode inference` answers the same "will it fit?" question for serving
(weights + KV cache) instead of training.


## 7. Run it in a browser (no server, no install)

```bash
streamft merge --model Qwen/Qwen2.5-0.5B --adapter checkpoints/cpu_adapter --out merged/q05
powershell -ExecutionPolicy Bypass -File scripts/export_gguf.ps1
python scripts/serve_static.py --port 8765
# open http://127.0.0.1:8765/wasm/index.html?model=../q05-q4_k_m.gguf
```

0.5B Q4_K_M (379 MB) loads in ~38 s and generates at **6.0 tok/s** with 12 threads,
1.3 tok/s with a plain `http.server`. The COOP/COEP headers in `serve_static.py` are what
enable multi-threaded WASM.


## 8. Share it on the LAN (one machine serves, others connect)

```bash
streamft serve --model merged/q05_cpu --port 8000
# on another device in the same network: http://<ip-of-this-machine>:8000
```

There is a chat page and `POST /v1/chat/completions` (OpenAI-compatible subset). One machine
does the work; the others are clients. Not a peer-to-peer network.

## 9. Send a measured row

If you run this on a different GPU, one command produces a report we can add to the
measured tables:

```bash
python scripts/hardware_report.py --model Qwen/Qwen2.5-7B-Instruct --seq 512
```

Paste the JSON into the hardware-report issue template. No private data is collected.

## 10. Share one base, ship 5 MB adapters

```bash
streamft adapter --adapter checkpoints/my_adapter.pt --bits 4 --out checkpoints/my_adapter_q4.pt
streamft serve --model checkpoints/qwen3b_bnb4bit --adapter checkpoints/my_adapter_q4.pt
```

The 4-bit Qwen2.5-3B adapter is **4.88 MB = 0.0126 bit per base parameter**; 8-bit is
8.56 MB. On 870 held-out Dolly rows the 8-bit adapter is 2.3401 vs 2.3403 for the original
(no measurable loss, p = 0.81); 4-bit is 2.3420 (+0.0018, p = 0.001). On SST-2 both packed
adapters keep **93.75%** accuracy (base 71.25%) with loss within noise; on AG News they
keep 62.00% (adapter 62.25%). The LoRA path is ~26% slower than the base on the reference
card (8.75 vs 11.79 tok/s); merge it into a bf16 base for zero per-token overhead.

**Try a prompt first.** On the same base, a 441-byte 4-shot SST-2 prompt reaches 94.0% and
a 242-byte 4-shot AG News prompt reaches 61.75% — equal to the adapter at ~10,000x less
storage. Use the adapter when a prompt cannot express the behaviour.
