"""streamft.cli: disk-backed (mmap) streaming QLoRA -- weights live on the SSD.

Companion to `exp52`. Instead of keeping the 4-bit base in host RAM, the
pre-quantized bnb-4bit safetensors are memory-mapped and each decoder block is
materialized on the GPU on demand and dropped afterwards. Host RAM becomes a
free, OS-managed page cache for the hot blocks, so the model size is bounded by
disk space (and step time), not by RAM.

Usage:
  # 1) turn a local bf16 model into a bnb-4bit checkpoint (once)
  python -m streamft.cli --prepare --model models/Qwen2.5-3B \
      --save-quant checkpoints/qwen3b_bnb4bit
  # 2) train LoRA on it straight from disk
  python -m streamft.cli --model-dir checkpoints/qwen3b_bnb4bit \
      --steps 5 --seq 128 --eval_chunks 1 --tag disk_qlora3b
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from streamft.data import TrainSampler, chunks_from_tokens, load_tokens  # noqa: E402
from streamft.disk_quant_store import (  # noqa: E402
    DiskQuantStore,
    LayerCache,
    build_skeleton,
    load_layer,
    materialize_shared,
    release_layer,
)
from streamft.autotune import plan_for  # noqa: E402
from streamft.lora import adapter_geometry, count_lora_params  # noqa: E402
from streamft.metrics import append_jsonl, now  # noqa: E402
from streamft.lm_resume import sft_data_fingerprint  # noqa: E402
from streamft.stream_quant_lora import StreamingQuantLoRATrainer  # noqa: E402
from streamft.stream_train import stream_eval_ce  # noqa: E402

try:
    import psutil
    _proc = psutil.Process()

    def host_rss_gb():
        return round(_proc.memory_info().rss / 1e9, 2)

    def host_private_gb():
        # private (non-shared) bytes: excludes the mmap'd weight pages, which the
        # OS can evict -- that is the number that matters for "does it fit in RAM"
        try:
            return round(_proc.memory_info().private / 1e9, 2)
        except Exception:
            return None
except Exception:
    def host_rss_gb():
        return None

    def host_private_gb():
        return None


def adapter_sha(model) -> str:
    """Stable fingerprint of the trainable (adapter) tensors."""
    h = hashlib.sha256()
    for n, p in sorted(model.named_parameters()):
        if p.requires_grad:
            h.update(n.encode())
            h.update(p.detach().float().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


def user_path(value) -> Path:
    """Resolve a CLI argument against the current directory (absolute paths unchanged).

    The package root (`ROOT`) is where *this file* lives; for a pip-installed wheel that
    is site-packages, which must never be used to resolve user paths.
    """
    q = Path(value).expanduser()
    return q if q.is_absolute() else Path.cwd() / q


def resolve_model(value: str) -> str:
    """A local directory if one exists at that path, otherwise an HF model id.

    `user_path` must not be used for models: `Qwen/Qwen2.5-0.5B` is an id, not
    `./Qwen/Qwen2.5-0.5B`. Absolute paths and existing directories win; everything else
    is passed through to transformers/huggingface_hub unchanged.
    """
    p = Path(value).expanduser()
    local = p if p.is_absolute() else Path.cwd() / p
    return str(local) if local.exists() else value


def prepare(model: str, save_quant: str) -> int:
    """Quantize a local bf16 model into a bnb-4bit checkpoint (uint8 + qstate)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    src = resolve_model(model)
    dst = user_path(save_quant)
    print(f"[prepare] {model} -> {save_quant}", flush=True)
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
        llm_int8_enable_fp32_cpu_offload=True,
    )
    t0 = time.time()
    m = AutoModelForCausalLM.from_pretrained(
        src, quantization_config=bnb, device_map="cpu", low_cpu_mem_usage=True)
    print(f"[prepare] loaded {time.time()-t0:.1f}s rss={host_rss_gb()}GB", flush=True)
    dst.mkdir(parents=True, exist_ok=True)
    m.save_pretrained(str(dst), safe_serialization=True, max_shard_size="2GB")
    AutoTokenizer.from_pretrained(src).save_pretrained(str(dst))
    print(f"[prepare] saved {dst} rss={host_rss_gb()}GB", flush=True)
    return 0


def _clean_content(value) -> str:
    """Normalize OpenAI-style string or text-part content to a string."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        parts = []
        for part in value:
            if isinstance(part, dict) and part.get("type") in (None, "text"):
                text = part.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(parts).strip()
    return str(value).strip()


def _format_messages(row: dict) -> list[dict]:
    if "messages" in row and row["messages"] is not None:
        raw = row["messages"]
        if not isinstance(raw, list):
            raise ValueError("messages must be a list")
        messages = []
        for item in raw:
            if not isinstance(item, dict):
                raise ValueError("each messages item must be an object")
            role = str(item.get("role", "")).strip()
            content = _clean_content(item.get("content"))
            if role in {"system", "user", "assistant"} and content:
                messages.append({"role": role, "content": content})
        if not messages:
            raise ValueError("messages row has no usable system/user/assistant turns")
        if len(messages) >= 2 and messages[-1]["role"] == "assistant":
            return messages
        raise ValueError("messages row must end with an assistant message")
    user = row.get("instruction")
    response = row.get("response")
    if not isinstance(user, str) or not user.strip():
        raise ValueError("row needs messages or a non-empty instruction")
    if not isinstance(response, str) or not response.strip():
        raise ValueError("row needs a non-empty response")
    user = user.strip()
    if row.get("context"):
        user = f"{user}\n\nContext:\n{row['context']}"
    return [
        {"role": "user", "content": user},
        {"role": "assistant", "content": response.strip()},
    ]


def sft_schedule(rows, encode, reasons=None):
    """Split rows into trainable ones and a count of dropped ones.

    The caller loops `for i in range(steps)` over the returned rows, so `--steps N`
    always means N optimizer updates regardless of how many rows the prompt mask
    rejects. Kept separate from the training loop so it can be tested without a GPU.

    `reasons` (optional list) collects one label per dropped row so the caller can
    distinguish a row that is longer than `--seq` from a broken template.
    """
    valid = []
    dropped = 0
    for row in rows:
        try:
            encoded = encode(row)
        except (KeyError, TypeError, ValueError):
            dropped += 1
            if reasons is not None:
                reasons.append("invalid_row")
            continue
        if encoded is None:
            dropped += 1
        else:
            valid.append(row)
    return valid, dropped


_FINGERPRINT_UNSET = object()


def sft_checkpoint_config(args, model_dir, data_fingerprint=_FINGERPRINT_UNSET) -> dict:
    """Geometry plus the data settings a resumed run should keep stable.

    `data_fingerprint` is the pin computed once when the run starts; every save
    must reuse it so replacing the JSONL mid-run cannot re-pin later checkpoints
    to rows the model never trained on. Omitted means "compute from args.dataset"
    for callers outside the training loop.
    """
    if data_fingerprint is _FINGERPRINT_UNSET:
        data_fingerprint = sft_data_fingerprint(args.dataset)
    return {
        "r": args.lora_r,
        "alpha": args.lora_alpha,
        "targets": args.targets,
        "base": Path(model_dir).name,
        "seq": args.seq,
        "dataset": args.dataset,
        "train_size": args.train_size,
        "eval_size": args.eval_size,
        "lr": args.lr,
        "data": data_fingerprint,
    }


def save_sft_checkpoint(save_dir, model, trainer, *, step: int, args, model_dir,
                        losses, times, peaks, ce0, sha_before, wall_s,
                        data_fingerprint=_FINGERPRINT_UNSET):
    """Write the adapter plus optimizer/step history for `--resume`."""
    from streamft.checkpoint import save_checkpoint

    return save_checkpoint(
        save_dir, model, trainer.opt, step=step,
        config=sft_checkpoint_config(
            args, model_dir, data_fingerprint=data_fingerprint),
        history={
            "losses": list(losses),
            "times": list(times),
            "peaks": list(peaks),
            "ce_before": ce0,
            "adapter_sha_before": sha_before,
            "wall_s": round(wall_s, 1),
        },
        extra={"kind": "sft"},
    )


def _encode_chat(tokenizer, row: dict, seq: int, reasons=None):
    """Chat-template encode with the prompt tokens masked out of the loss."""
    messages = _format_messages(row)
    full_text = tokenizer.apply_chat_template(messages, tokenize=False,
                                              add_generation_prompt=False)
    full = tokenizer(full_text, add_special_tokens=False).input_ids
    prompt_text = tokenizer.apply_chat_template(messages[:-1], tokenize=False,
                                                add_generation_prompt=True)
    prompt = tokenizer(prompt_text, add_special_tokens=False).input_ids
    full = full[:seq]
    # The prompt must be an exact prefix of the templated row. If it is not, the mask
    # would silently cover nothing and the model would be trained on its own prompt, so
    # the example is dropped instead (and counted by the caller).
    if len(prompt) >= len(full):
        if reasons is not None:
            reasons.append("longer_than_seq")
        return None
    if full[: len(prompt)] != prompt:
        if reasons is not None:
            reasons.append("prompt_mismatch")
        return None
    labels = [-100] * len(prompt) + list(full[len(prompt):])
    if len(labels) < 2 or all(v == -100 for v in labels):
        if reasons is not None:
            reasons.append("empty_mask")
        return None
    return (torch.tensor([full], dtype=torch.long),
            torch.tensor([labels], dtype=torch.long))


@torch.no_grad()
def _masked_eval(trainer, rows, tokenizer, seq: int) -> float:
    """Masked SFT loss through the streaming (disk-backed) forward."""
    trainer.model.eval()
    total, n, skipped = 0.0, 0, 0
    for row in rows:
        try:
            enc = _encode_chat(tokenizer, row, seq)
        except (KeyError, TypeError, ValueError):
            skipped += 1
            continue
        if enc is None:
            skipped += 1
            continue
        ids, labels = enc
        ys = torch.full_like(ids, -100)
        ys[:, :-1] = labels[:, 1:]
        h, _cache, _pos = trainer._forward_cached(ids)
        z = trainer.norm(h)
        logits = trainer.lm_head(z).float()
        tgt = ys.reshape(-1)
        valid = tgt != -100
        v = int(valid.sum())
        if v == 0:
            continue
        total += float(torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1])[valid],
            tgt[valid].to(logits.device), reduction="sum"))
        n += v
    trainer.model.train()
    if skipped:
        print(f"[eval] skipped {skipped}/{len(rows)} rows: prompt is not an exact prefix "
              f"of the templated row (would train on the prompt)", flush=True)
    if n == 0:
        raise RuntimeError(
            "_masked_eval: every row was skipped (no valid prompt mask), so there is no "
            "loss to report. Returning 0.0 here would look like a perfect model."
        )
    return total / n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--model", default="models/Qwen2.5-3B")
    ap.add_argument("--save-quant", default="checkpoints/qwen3b_bnb4bit")
    ap.add_argument("--model-dir", default="checkpoints/qwen3b_bnb4bit")
    ap.add_argument("--data", default="data/wt2_train.pt")
    ap.add_argument("--eval_data", default="data/wt2_test.pt")
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=None,
                    help="optional torch seed for reproducible LoRA init/order")
    ap.add_argument("--lora_r", type=int, default=8)
    ap.add_argument("--lora_alpha", type=int, default=16)
    ap.add_argument("--targets", choices=["attn", "all"], default="attn")
    ap.add_argument("--head", choices=["bf16", "nf4"], default="bf16")
    ap.add_argument("--compute-dtype", choices=["bf16", "fp16", "fp32"], default="bf16",
                    help="matmul precision for the 4-bit base; use fp16 on pre-Ampere GPUs "
                         "(GTX 10/16-series), which have no bf16 units")
    ap.add_argument("--shared-dtype", choices=["fp32", "as-stored"], default="fp32",
                    help="fp32 matches prepare_model_for_kbit_training; 'as-stored' "
                         "keeps embed/head in the checkpoint dtype (big models)")
    ap.add_argument("--blocks-on-gpu", default="adaptive",
                    help="'adaptive' = start at 1 block and grow from the measured "
                         "peak; 'auto' = static plan from free VRAM; or an integer")
    ap.add_argument("--adapt-every", type=int, default=10,
                    help="re-measure and resize the block window every N steps "
                         "(0 = only after the first step)")
    ap.add_argument("--vram-soft-gb", type=float, default=0.0,
                    help="grow towards this VRAM budget (0 = 80%% of the device)")
    ap.add_argument("--vram-hard-gb", type=float, default=0.0,
                    help="never exceed this VRAM budget (0 = 88%% of the device); "
                         "useful to leave room for the display/other apps")
    ap.add_argument("--eval_chunks", type=int, default=0)
    ap.add_argument("--eval_seq", type=int, default=0,
                    help="evaluation sequence length (default = --seq); set it to a "
                         "common value to compare runs trained at different lengths")
    ap.add_argument("--activation-cache", choices=["gpu", "cpu"], default="gpu",
                    help="where the per-layer inputs for the recompute-backward live; "
                         "'cpu' frees VRAM at a PCIe round-trip per layer and is what "
                         "lets context beyond ~1k fit on a 6 GB card")
    ap.add_argument("--prefetch", action="store_true",
                    help="double-buffer the next block: load it on a worker "
                         "thread/stream while the current block computes; needs "
                         "at least two resident block slots")
    ap.add_argument("--close-shards", action="store_true",
                    help="close mmap shard handles after each block so Windows "
                         "can release the page cache (needed when the 4-bit "
                         "weights exceed available host RAM); incompatible with "
                         "--prefetch")
    ap.add_argument("--sft", action="store_true",
                    help="train on instruction data (Dolly-15k) with prompt masking")
    ap.add_argument("--dataset", default="databricks/databricks-dolly-15k")
    ap.add_argument("--train_size", type=int, default=256)
    ap.add_argument("--eval_size", type=int, default=8)
    ap.add_argument("--save", default="",
                    help="write adapter.pt/adapter_config.json (and trainer_state.pt) here")
    ap.add_argument("--save-every", type=int, default=50,
                    help="write a resumable checkpoint every N steps when --save is set "
                         "(0 = only at the end); applies to SFT and LM-shard runs")
    ap.add_argument("--resume", default="",
                    help="checkpoint dir from --save; continues to the total --steps "
                         "target (SFT or LM-shard runs). A dir with only adapter.pt is a "
                         "step-0 warm start")
    ap.add_argument("--tag", default="disk_qlora")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    if args.seed is not None:
        torch.manual_seed(args.seed)
    if args.eval_seq <= 0:
        args.eval_seq = args.seq
    if args.save_every < 0:
        raise SystemExit("--save-every must be >= 0")
    if args.resume and not args.save:
        args.save = args.resume

    if args.prepare:
        return prepare(args.model, args.save_quant)

    model_dir = resolve_model(args.model_dir)
    print(f"[exp54] model_dir={Path(model_dir).name} steps={args.steps} seq={args.seq} "
          f"lora_r={args.lora_r} targets={args.targets} head={args.head}", flush=True)

    # Pin the SFT rows before resume validation or dataset load. Later saves must
    # record the data the model actually trained on, even if the JSONL is
    # replaced while the run is in progress.
    sft_fingerprint = sft_data_fingerprint(args.dataset) if args.sft else None

    resume_payload = None
    resume_state = None
    resume_meta: dict = {}
    resume_history: dict = {}
    resume_config: dict = {}
    lm_fingerprint = None
    start_step = 0
    if args.resume:
        from streamft.checkpoint import load_resume

        requested = (args.lora_r, args.lora_alpha, args.targets)
        try:
            resume_payload, resume_state, resume_meta, start_step, warm = load_resume(
                user_path(args.resume))
            rank, alpha, has_mlp = adapter_geometry(resume_state, resume_meta)
        except (OSError, ValueError) as e:
            raise SystemExit(f"[resume] {e}")
        args.lora_r, args.lora_alpha = rank, alpha
        args.targets = "all" if has_mlp else "attn"
        if requested != (rank, alpha, args.targets):
            print(f"[resume] using checkpoint geometry r={rank} alpha={alpha} "
                  f"targets={args.targets} (CLI was r={requested[0]} alpha={requested[1]} "
                  f"targets={requested[2]})", flush=True)
        if args.steps <= start_step:
            raise SystemExit(
                f"[resume] checkpoint is already at step {start_step}; "
                f"--steps {args.steps} would not add a step")
        resume_history = dict((resume_payload or {}).get("history") or {})
        resume_config = dict((resume_payload or {}).get("config") or {})
        if warm:
            print("[resume] no trainer_state.pt: warm start from adapter.pt at step 0",
                  flush=True)
        else:
            print(f"[resume] {args.resume} at step {start_step}/{args.steps}", flush=True)
            if args.sft:
                if resume_config.get("mode") == "lm":
                    raise SystemExit("[resume] checkpoint is an LM-shard run; "
                                     "drop --sft to resume it")
                from streamft.lm_resume import validate_sft_resume

                try:
                    warning = validate_sft_resume(
                        resume_config, sft_fingerprint,
                        args.dataset)
                except ValueError as e:
                    raise SystemExit(f"[resume] {e}")
                if warning:
                    print(f"[resume] warning: {warning}", flush=True)
                for key, value in (("dataset", args.dataset), ("seq", args.seq),
                                   ("train_size", args.train_size),
                                   ("eval_size", args.eval_size)):
                    if key in resume_config and resume_config[key] != value:
                        print(f"[resume] warning: {key} changed "
                              f"({resume_config[key]} -> {value}); row order/mask may differ",
                              flush=True)
            else:
                from streamft.lm_resume import shard_fingerprint, validate_lm_resume

                try:
                    lm_fingerprint = shard_fingerprint(user_path(args.data))
                    validate_lm_resume(resume_config, lm_fingerprint, args.seq)
                except (OSError, ValueError) as e:
                    raise SystemExit(f"[resume] {e}")
            if "lr" in resume_config and resume_config["lr"] != args.lr:
                print(f"[resume] warning: the checkpoint restores lr="
                      f"{resume_config['lr']}; --lr {args.lr} is not applied", flush=True)

    t0 = time.time()
    compute_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16,
                     "fp32": torch.float32}[args.compute_dtype]
    if args.compute_dtype == "bf16" and torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability(0)
        if major < 8:
            print(f"[warn] this GPU (compute capability {major}.x) has no bf16 units; "
                  f"use --compute-dtype fp16", flush=True)
    model, cfg = build_skeleton(
        model_dir, lora_r=args.lora_r, lora_alpha=args.lora_alpha,
        targets=args.targets, head=args.head,
        low_precision_shared=(args.shared_dtype == "as-stored"),
        compute_dtype=compute_dtype,
    )
    if resume_state is not None:
        from streamft.checkpoint import apply_checkpoint_adapter

        try:
            r, a, m = apply_checkpoint_adapter(model, resume_state, resume_meta)
        except ValueError as e:
            raise SystemExit(f"[resume] {e}")
        print(f"[resume] adapter loaded (r={r} alpha={a} mlp={m})", flush=True)
    store = DiskQuantStore(model_dir, device="cuda")
    close_shards = bool(args.close_shards)
    if not close_shards:
        try:
            import psutil
            available = psutil.virtual_memory().available
            if store.total_size and store.total_size > 0.9 * available:
                close_shards = True
                print(f"[shards] weights {store.total_size/1e9:.1f}GB vs "
                      f"available {available/1e9:.1f}GB: closing mmap handles "
                      f"after each block", flush=True)
        except Exception:
            pass
    elif store.total_size:
        print(f"[shards] closing mmap handles after each block "
              f"(weights {store.total_size/1e9:.1f}GB)", flush=True)
    if close_shards and args.prefetch:
        raise SystemExit("--prefetch cannot be combined with shard closing; "
                         "drop one of them")

    # Plan before anything is materialized: torch.cuda.mem_get_info() then sees
    # the real free VRAM (the LM head is loaded *after* this, and plan_for
    # accounts for its size itself).
    mode_blocks = str(args.blocks_on_gpu).lower()
    if mode_blocks in ("auto", "adaptive"):
        plan = plan_for(model_dir, seq=args.seq, lora_r=args.lora_r,
                        head=args.head, loss_chunk=args.chunk)
        print(plan.summary(), flush=True)
        n_blocks = plan.blocks_on_gpu
        block_gb, n_layers = plan.block_gb, plan.n_layers
    else:
        plan = None
        n_blocks = int(args.blocks_on_gpu)
        block_gb, n_layers = 0.0, 0

    # measured autotune: always start from the safest window (1 block) and let
    # the first real step tell us how much room is actually left
    start_blocks = 1 if mode_blocks == "adaptive" else n_blocks

    base = materialize_shared(model, store, cfg, device="cuda")
    print(f"[load] skeleton+shared {time.time()-t0:.1f}s keys={len(store.weight_map)} "
          f"rss={host_rss_gb()}GB", flush=True)

    layers = list(base.model.layers)
    if args.prefetch and start_blocks < 2:
        start_blocks = 2
        print("[prefetch] double-buffering needs 2 block slots; using 2",
              flush=True)
    cache = LayerCache(store, layers, device="cuda", capacity=start_blocks)

    # --- measured autotune -------------------------------------------------
    adapt = None
    adapt_hist: list = []
    if mode_blocks == "adaptive" and plan is not None:
        dev_total_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        soft_gb = args.vram_soft_gb or dev_total_gb * 0.80   # grow towards this
        hard_gb = args.vram_hard_gb or dev_total_gb * 0.88   # never exceed this
        every = max(0, int(args.adapt_every))
        state = {"step": 0, "hist": []}
        adapt_hist = state["hist"]

        def _marginal_gb() -> float:
            """Measured VRAM cost of one extra resident block (fallback: nominal).

            Scan back for the most recent pair of measurements taken at *different*
            capacities; consecutive steps usually share the same window.
            """
            h = state["hist"]
            for k in range(len(h) - 1, 0, -1):
                c1, p1 = h[k]
                c0, p0 = h[k - 1]
                if c1 != c0:
                    return max(1e-6, (p1 - p0) / (c1 - c0))
            return block_gb or 0.25

        def adapt(peak_gb: float, i: int) -> None:
            state["step"] += 1
            n = state["step"]
            state["hist"].append((cache.capacity, round(peak_gb, 3)))
            if not (n == 1 or (every > 0 and n % every == 0)):
                return
            margin = _marginal_gb()
            if peak_gb > hard_gb:
                shrink = int((peak_gb - hard_gb) // max(margin, 1e-9)) + 1
                cache.set_capacity(max(1, cache.capacity - shrink))
                torch.cuda.empty_cache()  # release what the allocator still holds
                print(f"[autotune] step {n}: peak {peak_gb:.2f}GB > hard "
                      f"{hard_gb:.2f}GB -> {cache.capacity} blocks", flush=True)
                return
            head = soft_gb - peak_gb
            extra = int((head * 0.9) // max(margin, 1e-9)) if head > 0 else 0
            # never *grow* past the hard limit either: otherwise soft > hard
            # configurations oscillate between grow and shrink
            if extra > 0 and peak_gb + extra * margin > hard_gb:
                extra = max(0, int((hard_gb - peak_gb) // max(margin, 1e-9)))
            if extra >= 1 and cache.capacity < n_layers:
                before = cache.capacity
                cache.set_capacity(min(n_layers, before + extra))
                print(f"[autotune] step {n}: peak {peak_gb:.2f}GB, marginal "
                      f"{margin * 1024:.0f}MB/block -> {before}->{cache.capacity} blocks",
                      flush=True)

    def stage(layer, i):
        cache.stage(layer, i)

    def release(layer, i):
        cache.release(layer, i)
        if close_shards:
            store.close_handles()

    print(f"[cache] keeping up to {cache.capacity} block(s) resident on the GPU",
          flush=True)

    tr = StreamingQuantLoRATrainer(
        model, device="cuda", loss_chunk=args.chunk, lr=args.lr, clip=1.0,
        verbose=args.verbose, stage=stage, release=release,
        cache_device=args.activation_cache,
        prefetch=cache.prefetch if args.prefetch else None,
    )
    if resume_payload is not None:
        from streamft.checkpoint import load_optimizer, restore_rng

        try:
            load_optimizer(tr.opt, resume_payload)
        except ValueError as e:
            raise SystemExit(f"[resume] {e}")
        restore_rng(resume_payload.get("rng"))
        print("[resume] optimizer and RNG state restored", flush=True)
    sha_before = resume_history.get("adapter_sha_before") or adapter_sha(model)
    print(f"[trainer] layers={len(tr.layers)} lora_params={tr.n_lora/1e6:.2f}M "
          f"tied={tr.tied} rss={host_rss_gb()}GB params={count_lora_params(model)/1e6:.2f}M",
          flush=True)

    losses = list(resume_history.get("losses") or [])
    times = list(resume_history.get("times") or [])
    peaks = list(resume_history.get("peaks") or [])
    previous_wall = float(resume_history.get("wall_s") or 0.0)
    if start_step and not (len(losses) == len(times) == len(peaks) == start_step):
        raise SystemExit(
            "[resume] trainer_state.pt history is inconsistent with its step "
            f"({start_step}); refusing to resume a partial checkpoint")
    ce0 = ce1 = None
    wall = 0.0
    t_all = time.time()
    save_dir = user_path(args.save) if args.save else None

    if args.sft:
        from datasets import load_dataset
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model_dir)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        if str(args.dataset).lower().endswith(".jsonl"):
            # local {"instruction","response"} file, e.g. from `streamft synth`
            ds = load_dataset("json", data_files=args.dataset, split="train").shuffle(seed=1234)
        else:
            ds = load_dataset(args.dataset, split="train").shuffle(seed=1234)
        train_rows = [ds[i] for i in range(min(args.train_size, len(ds)))]
        eval_rows = [ds[len(train_rows) + i]
                     for i in range(min(args.eval_size, len(ds) - len(train_rows)))]
        print(f"[sft] {Path(args.dataset).name} train={len(train_rows)} "
              f"eval={len(eval_rows)}", flush=True)
        same_data = not resume_config or all(
            resume_config.get(key, value) == value
            for key, value in (("dataset", args.dataset), ("seq", args.seq),
                               ("train_size", args.train_size),
                               ("eval_size", args.eval_size)))
        if same_data and resume_history.get("ce_before") is not None:
            ce0 = float(resume_history["ce_before"])
            print(f"[eval] before loss={ce0:.4f} (from checkpoint)", flush=True)
        elif eval_rows:
            ce0 = _masked_eval(tr, eval_rows, tok, args.seq)
            print(f"[eval] before loss={ce0:.4f}", flush=True)
        else:
            ce0 = None
            print(f"[sft] no held-out rows (dataset has {len(train_rows)} rows); skipping eval",
                  flush=True)
        # Filter once so `--steps N` means N optimizer updates, not "N attempts minus
        # whatever the mask rejected". A silently short run is a lie about the budget.
        drop_reasons: list[str] = []
        valid_rows, skipped_train = sft_schedule(
            train_rows,
            lambda r: _encode_chat(tok, r, args.seq, drop_reasons),
            reasons=drop_reasons)
        if not valid_rows:
            raise SystemExit("[sft] no training row has a valid prompt mask; refusing to run")
        if skipped_train:
            counts = Counter(drop_reasons)
            detail = ", ".join(f"{name}={counts[name]}" for name in sorted(counts))
            print(f"[sft] {skipped_train}/{len(train_rows)} rows dropped ({detail})",
                  flush=True)
            if counts.get("longer_than_seq"):
                print(f"[sft] {counts['longer_than_seq']} rows are longer than --seq "
                      f"{args.seq}; rerun with a larger --seq to train on them",
                      flush=True)
            if counts.get("prompt_mismatch"):
                print("[sft] prompt_mismatch means the chat template is not a stable "
                      "prefix; keep the template identical between base and adapter",
                      flush=True)
        prior_losses = len(losses)
        try:
            for i in range(start_step, args.steps):
                enc = _encode_chat(tok, valid_rows[i % len(valid_rows)], args.seq)
                ids, labels = enc
                ys = torch.full_like(ids, -100)
                ys[:, :-1] = labels[:, 1:]
                loss, dt, peak = tr.step(ids, ys, ignore_index=-100)
                losses.append(round(loss, 6))
                times.append(round(dt, 3))
                peaks.append(round(peak, 3))
                if adapt is not None:
                    adapt(peak, i)
                if (i + 1) % 10 == 0:
                    print(f"[step] {i+1}/{args.steps} loss={loss:.4f} {dt:.2f}s "
                          f"peak={peak:.2f}GB rss={host_rss_gb()}GB", flush=True)
                if (save_dir is not None and args.save_every > 0
                        and (i + 1) % args.save_every == 0 and i + 1 < args.steps):
                    save_sft_checkpoint(
                        save_dir, model, tr, step=i + 1, args=args, model_dir=model_dir,
                        losses=losses, times=times, peaks=peaks, ce0=ce0,
                        sha_before=sha_before,
                        wall_s=previous_wall + (time.time() - t_all),
                        data_fingerprint=sft_fingerprint)
                    print(f"[save] step {i+1} -> {save_dir}", flush=True)
        except KeyboardInterrupt:
            done = len(losses) - prior_losses
            if save_dir is not None:
                try:
                    save_sft_checkpoint(
                        save_dir, model, tr, step=len(losses), args=args,
                        model_dir=model_dir, losses=losses, times=times, peaks=peaks,
                        ce0=ce0, sha_before=sha_before,
                        wall_s=previous_wall + (time.time() - t_all),
                        data_fingerprint=sft_fingerprint)
                    print(f"[save] interrupted at step {len(losses)} -> {save_dir}; "
                          f"resume with --resume {args.save}", flush=True)
                except Exception as e:
                    print(f"[save] could not write interrupted checkpoint: {e}", flush=True)
            print(f"[train] interrupted after {done} new step(s)", flush=True)
            return 130
        except Exception:
            if save_dir is not None:
                try:
                    save_sft_checkpoint(
                        save_dir, model, tr, step=len(losses), args=args,
                        model_dir=model_dir, losses=losses, times=times, peaks=peaks,
                        ce0=ce0, sha_before=sha_before,
                        wall_s=previous_wall + (time.time() - t_all),
                        data_fingerprint=sft_fingerprint)
                    print(f"[save] progress saved at step {len(losses)} -> {save_dir}; "
                          f"resume with --resume {args.save}", flush=True)
                except Exception as e:
                    print(f"[save] could not write recovery checkpoint: {e}", flush=True)
            raise
        if eval_rows and ce0 is not None:
            ce1 = _masked_eval(tr, eval_rows, tok, args.seq)
            print(f"[eval] after loss={ce1:.4f} (delta {ce1-ce0:+.4f})", flush=True)
        else:
            ce1 = None
        wall = previous_wall + (time.time() - t_all)
    else:
        from streamft.lm_resume import shard_fingerprint, train_lm_shard

        if lm_fingerprint is None:
            try:
                lm_fingerprint = shard_fingerprint(user_path(args.data))
            except OSError as e:
                raise SystemExit(f"[data] {e}")
        tokens = load_tokens(str(user_path(args.data)))
        sampler = TrainSampler(tokens, args.seq, generator=torch.Generator().manual_seed(1234))

        if args.eval_chunks > 0:
            ev = chunks_from_tokens(load_tokens(str(user_path(args.eval_data))), args.eval_seq,
                                    args.eval_chunks)
            ce0 = sum(stream_eval_ce(tr, ev[i].unsqueeze(0), args.chunk)
                      for i in range(len(ev))) / len(ev)
            print(f"[eval] before CE={ce0:.4f} on {args.eval_chunks} chunks of "
                  f"{args.eval_seq}", flush=True)

        def lm_step_done(i, loss, dt, peak):
            if adapt is not None:
                adapt(peak, i)
            print(f"[step] {i+1}/{args.steps} loss={loss:.4f} {dt:.2f}s peak={peak:.2f}GB "
                  f"rss={host_rss_gb()}GB", flush=True)

        code = train_lm_shard(
            tr, model, sampler, start_step=start_step, total_steps=args.steps,
            args=args, model_dir=model_dir, fingerprint=lm_fingerprint,
            save_dir=save_dir, save_every=args.save_every,
            losses=losses, times=times, peaks=peaks, ce0=ce0,
            sha_before=sha_before, previous_wall=previous_wall,
            resume_sampler_state=((resume_payload or {}).get("extra") or {}).get(
                "sampler_rng"),
            on_step=lm_step_done,
            elapsed=lambda: previous_wall + (time.time() - t_all))
        if code != 0:
            return code

        if args.eval_chunks > 0:
            ce1 = sum(stream_eval_ce(tr, ev[i].unsqueeze(0), args.chunk)
                      for i in range(len(ev))) / len(ev)
            print(f"[eval] after CE={ce1:.4f} (delta {ce1-ce0:+.4f})", flush=True)

        wall = previous_wall + (time.time() - t_all)

    saved = None
    if save_dir is not None:
        if args.sft:
            save_sft_checkpoint(
                save_dir, model, tr, step=len(losses), args=args, model_dir=model_dir,
                losses=losses, times=times, peaks=peaks, ce0=ce0, sha_before=sha_before,
                wall_s=wall, data_fingerprint=sft_fingerprint)
            print(f"[save] {save_dir} (step {len(losses)})", flush=True)
        # The LM path writes adapter.pt + adapter_config.json + trainer_state.pt
        # inside train_lm_shard (periodically and once at the final step).
        saved = args.save

    row = {
        "exp": "exp54_disk_qlora",
        "tag": args.tag,
        "mode": "sft" if args.sft else "lm",
        "dataset": args.dataset if args.sft else None,
        "model": Path(model_dir).name,
        "weights": "mmap from disk (no RAM-resident base)",
        "base_quant": "nf4",
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "targets": args.targets,
        "head": args.head,
        "compute_dtype": args.compute_dtype,
        "shared_dtype": args.shared_dtype,
        "blocks_mode": args.blocks_on_gpu,
        "blocks_on_gpu": cache.capacity,
        "blocks_on_gpu_initial": start_blocks,
        "blocks_history": adapt_hist,
        "trainable_params": tr.n_lora,
        "grad_layers": len(tr.grad_layers),
        "n_layers": len(tr.layers),
        "adapter_sha_before": sha_before,
        "adapter_sha_after": adapter_sha(model),
        "steps": len(losses),
        "resumed_from_step": start_step,
        "resumed": bool(args.resume),
        "sft_skipped": skipped_train if args.sft else 0,
        "seq": args.seq,
        "lr": args.lr,
        "losses": losses,
        "step_s_med": sorted(times)[len(times) // 2] if times else None,
        "wall_s": round(wall, 1),
        "peak_gb_max": max(peaks) if peaks else None,
        "host_rss_gb": host_rss_gb(),
        "host_private_gb": host_private_gb(),
        "ce_before": round(ce0, 5) if ce0 is not None else None,
        "ce_after": round(ce1, 5) if ce1 is not None else None,
        "ce_delta": round(ce1 - ce0, 6) if (ce0 is not None and ce1 is not None) else None,
        "saved": saved,
        "license": "Apache-2.0",
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "ts": now(),
    }
    print(json.dumps(row, ensure_ascii=True), flush=True)
    results_dir = user_path("results")
    append_jsonl(str(results_dir / "results.jsonl"), row)
    with open(results_dir / "exp54_disk_qlora.log", "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
