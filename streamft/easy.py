"""Two on-ramps for people without a training GPU.

  streamft cpu    SFT a small model on the CPU (the model must fit in RAM)
  streamft synth  generate training pairs locally with a small model (no API, no data hunt)

Both are deliberately simple: plain transformers forward/backward, our LoRA module, the
same prompt masking as the GPU path. The streaming engine is not involved.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
from collections import Counter
from pathlib import Path

import torch

from .cli import (  # noqa: F401  (same masking rules)
    _encode_chat,
    _format_messages,
    sft_schedule,
)
from .lora import apply_lora, lora_parameters


# --------------------------------------------------------------------------- cpu train

def _load_tiny(model_dir: str):
    from transformers import AutoModelForCausalLM

    dtype = torch.float32  # CPU: bf16 is slow and fp16 is unsupported on many CPUs
    model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=dtype)
    model.eval()
    return model


@torch.no_grad()
def _eval_masked(model, rows, tok, seq: int) -> float:
    model.eval()
    total, n, skipped = 0.0, 0, 0
    for row in rows:
        try:
            enc = _encode_chat(tok, row, seq)
        except (KeyError, TypeError, ValueError):
            skipped += 1
            continue
        if enc is None:
            skipped += 1
            continue
        ids, labels = enc
        loss = model(input_ids=ids, labels=labels).loss
        v = int((labels != -100).sum())
        total += float(loss) * v
        n += v
    model.train()
    if skipped:
        print(f"[cpu] skipped {skipped}/{len(rows)} eval rows: invalid or "
              f"unmaskable prompt", flush=True)
    if n == 0:
        raise RuntimeError("no eval row has a valid prompt mask")
    return total / n


def cpu_checkpoint_config(args, model_dir, rank: int, alpha: int, has_mlp: bool,
                          data_fingerprint: dict | None) -> dict:
    """Geometry plus the data settings a resumed CPU run should keep stable."""
    return {
        "mode": "cpu",
        "r": rank,
        "alpha": alpha,
        "targets": "all" if has_mlp else "attn",
        "base": Path(model_dir).name,
        "seq": args.seq,
        "dataset": args.dataset,
        "train_size": args.train_size,
        "eval_size": args.eval_size,
        "lr": args.lr,
        "data": data_fingerprint,
    }


def save_cpu_checkpoint(save_dir, model, opt, *, step, args, model_dir,
                        rank, alpha, has_mlp, losses, times, ce0, wall_s,
                        data_fingerprint) -> Path:
    """Write adapter + optimizer + step + loss history for `--resume`."""
    from .checkpoint import save_checkpoint

    return save_checkpoint(
        save_dir, model, opt, step=step,
        config=cpu_checkpoint_config(args, model_dir, rank, alpha, has_mlp,
                                     data_fingerprint),
        history={
            "losses": list(losses),
            "times": list(times),
            "ce_before": ce0,
            "wall_s": round(float(wall_s), 1),
        },
        extra={"kind": "cpu"},
    )


def cpu_main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="streamft cpu")
    ap.add_argument("--model", required=True, help="small model dir or HF id (fits in RAM)")
    ap.add_argument("--dataset", default="databricks/databricks-dolly-15k")
    ap.add_argument("--train_size", type=int, default=128)
    ap.add_argument("--eval_size", type=int, default=8)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lora_r", type=int, default=8)
    ap.add_argument("--save", default="")
    ap.add_argument("--save-every", type=int, default=0,
                    help="write a resumable checkpoint every N steps when --save is "
                         "set (0 = only at the end)")
    ap.add_argument("--resume", default="",
                    help="checkpoint dir from --save; continues to the total --steps "
                         "target (a dir with only adapter.pt is a step-0 warm start)")
    ap.add_argument("--tag", default="cpu_sft")
    args = ap.parse_args(argv)
    if args.save_every < 0:
        raise SystemExit("--save-every must be >= 0")
    if args.resume and not args.save:
        args.save = args.resume

    # Pin local SFT data before resume validation or dataset load, matching the
    # `train --sft` path.
    from .lm_resume import sft_data_fingerprint, validate_sft_resume

    data_fingerprint = sft_data_fingerprint(args.dataset)
    resume_payload = None
    resume_state = None
    resume_meta: dict = {}
    resume_history: dict = {}
    resume_config: dict = {}
    start_step = 0
    rank, alpha, has_mlp = args.lora_r, args.lora_r, False
    if args.resume:
        from .checkpoint import load_resume
        from .lora import adapter_geometry

        requested_r = args.lora_r
        try:
            resume_payload, resume_state, resume_meta, start_step, warm = load_resume(
                Path(args.resume).expanduser())
            rank, alpha, has_mlp = adapter_geometry(resume_state, resume_meta)
        except (OSError, ValueError) as e:
            raise SystemExit(f"[resume] {e}")
        targets = "all" if has_mlp else "attn"
        if requested_r != rank or has_mlp:
            print(f"[resume] using checkpoint geometry r={rank} alpha={alpha} "
                  f"targets={targets} (CLI was r={requested_r})", flush=True)
        args.lora_r = rank
        if args.steps <= start_step:
            raise SystemExit(
                f"[resume] checkpoint is already at step {start_step}; "
                f"--steps {args.steps} would not add a step")
        resume_history = dict((resume_payload or {}).get("history") or {})
        resume_config = dict((resume_payload or {}).get("config") or {})
        if warm:
            print(f"[resume] warning: no trainer_state.pt in {args.resume}; "
                  "loading adapter.pt as a step-0 warm start (optimizer and loss "
                  "history are not restored)", flush=True)
        else:
            print(f"[resume] {args.resume} at step {start_step}/{args.steps}",
                  flush=True)
            if resume_config.get("mode") == "lm":
                raise SystemExit(
                    "[resume] checkpoint is an LM-shard run; resume it with "
                    "`streamft train --data`, not `streamft cpu`")
            try:
                warning = validate_sft_resume(resume_config, data_fingerprint,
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
                          f"({resume_config[key]} -> {value}); "
                          "row order/mask may differ", flush=True)
            if ("base" in resume_config
                    and resume_config["base"] != Path(args.model).name):
                print(f"[resume] warning: base model changed "
                      f"({resume_config['base']} -> {Path(args.model).name}); "
                      "the adapter was trained against the checkpoint base",
                      flush=True)
            if "lr" in resume_config and resume_config["lr"] != args.lr:
                print(f"[resume] warning: the checkpoint restores lr="
                      f"{resume_config['lr']}; --lr {args.lr} is not applied",
                      flush=True)

    from datasets import load_dataset
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    t0 = time.time()
    model = _load_tiny(args.model)
    apply_lora(model, r_attn=rank, alpha_attn=alpha,
               r_mlp=rank if has_mlp else 0,
               alpha_mlp=alpha if has_mlp else None)
    params = list(lora_parameters(model))
    opt = torch.optim.AdamW(params, lr=args.lr)
    print(f"[cpu] {args.model} loaded in {time.time()-t0:.1f}s, "
          f"{sum(p.numel() for p in params)/1e6:.2f}M adapter params", flush=True)
    if resume_state is not None:
        from .checkpoint import apply_checkpoint_adapter

        try:
            r, a, m = apply_checkpoint_adapter(model, resume_state, resume_meta)
        except ValueError as e:
            raise SystemExit(f"[resume] {e}")
        print(f"[resume] adapter loaded (r={r} alpha={a} mlp={m})", flush=True)
    if resume_payload is not None:
        from .checkpoint import load_optimizer, restore_rng

        try:
            load_optimizer(opt, resume_payload)
        except ValueError as e:
            raise SystemExit(f"[resume] {e}")
        restore_rng(resume_payload.get("rng"))
        print("[resume] optimizer and RNG state restored", flush=True)

    if str(args.dataset).lower().endswith(".jsonl"):
        # local {"instruction","response"} file, e.g. from `streamft synth`
        ds = load_dataset("json", data_files=args.dataset,
                          split="train").shuffle(seed=1234)
    else:
        ds = load_dataset(args.dataset, split="train").shuffle(seed=1234)
    train_rows = [ds[i] for i in range(min(args.train_size, len(ds)))]
    eval_rows = [ds[len(train_rows) + i]
                 for i in range(min(args.eval_size, len(ds) - len(train_rows)))]
    print(f"[cpu] {Path(args.dataset).name} train={len(train_rows)} "
          f"eval={len(eval_rows)}", flush=True)

    reasons: list[str] = []
    # Same fail-soft schedule as `train --sft`: a malformed row is a counted
    # `invalid_row` drop, not an exception that aborts the whole CPU run.
    valid, dropped = sft_schedule(
        train_rows,
        lambda r: _encode_chat(tok, r, args.seq, reasons),
        reasons=reasons)
    if not valid:
        raise SystemExit("[cpu] no training row has a valid prompt mask")
    if dropped:
        counts = Counter(reasons)
        detail = ", ".join(f"{name}={counts[name]}" for name in sorted(counts))
        print(f"[cpu] {dropped}/{len(train_rows)} rows dropped ({detail})", flush=True)
        if counts.get("longer_than_seq"):
            print(f"[cpu] {counts['longer_than_seq']} rows are longer than --seq "
                  f"{args.seq}; rerun with a larger --seq to train on them",
                  flush=True)
        if counts.get("prompt_mismatch"):
            print("[cpu] prompt_mismatch means the chat template is not a stable "
                  "prefix; keep the template identical between base and adapter",
                  flush=True)

    same_data = not resume_config or all(
        resume_config.get(key, value) == value
        for key, value in (("dataset", args.dataset), ("seq", args.seq),
                           ("train_size", args.train_size),
                           ("eval_size", args.eval_size)))
    if same_data and resume_history.get("ce_before") is not None:
        ce0 = float(resume_history["ce_before"])
        print(f"[cpu] eval before {ce0:.4f} (from checkpoint)", flush=True)
    else:
        ce0 = _eval_masked(model, eval_rows, tok, args.seq)
        print(f"[cpu] eval before {ce0:.4f}", flush=True)

    model.train()
    losses = list(resume_history.get("losses") or [])
    times = list(resume_history.get("times") or [])
    if start_step and not (len(losses) == len(times) == start_step):
        raise SystemExit(
            "[resume] trainer_state.pt history is inconsistent with its step "
            f"({start_step}); refusing to resume a partial checkpoint")
    previous_wall = float(resume_history.get("wall_s") or 0.0)
    save_dir = Path(args.save).expanduser() if args.save else None
    t_all = time.time()
    prior_losses = len(losses)

    def save(step: int) -> None:
        save_cpu_checkpoint(
            save_dir, model, opt, step=step, args=args, model_dir=args.model,
            rank=rank, alpha=alpha, has_mlp=has_mlp, losses=losses, times=times,
            ce0=ce0, wall_s=previous_wall + (time.time() - t_all),
            data_fingerprint=data_fingerprint)

    try:
        for i in range(start_step, args.steps):
            enc = _encode_chat(tok, valid[i % len(valid)], args.seq)
            ids, labels = enc
            t = time.time()
            loss = model(input_ids=ids, labels=labels).loss
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            losses.append(round(float(loss.detach()), 6))
            times.append(round(time.time() - t, 3))
            if (i + 1) % 5 == 0 or i == 0:
                print(f"[cpu] step {i+1}/{args.steps} loss={losses[-1]:.4f} "
                      f"{times[-1]:.2f}s", flush=True)
            if (save_dir is not None and args.save_every > 0
                    and (i + 1) % args.save_every == 0 and i + 1 < args.steps):
                save(i + 1)
                print(f"[save] step {i+1} -> {save_dir}", flush=True)
    except KeyboardInterrupt:
        done = len(losses) - prior_losses
        if save_dir is not None:
            try:
                save(len(losses))
                print(f"[save] interrupted at step {len(losses)} -> {save_dir}; "
                      f"resume with --resume {args.save}", flush=True)
            except Exception as e:
                print(f"[save] could not write interrupted checkpoint: {e}",
                      flush=True)
        print(f"[cpu] interrupted after {done} new step(s)", flush=True)
        return 130
    except Exception:
        if save_dir is not None:
            try:
                save(len(losses))
                print(f"[save] progress saved at step {len(losses)} -> {save_dir}; "
                      f"resume with --resume {args.save}", flush=True)
            except Exception as e:
                print(f"[save] could not write recovery checkpoint: {e}",
                      flush=True)
        raise

    ce1 = _eval_masked(model, eval_rows, tok, args.seq)
    if save_dir is not None:
        save(len(losses))
        print(f"[save] {save_dir} (step {len(losses)})", flush=True)
    row = {
        "engine": "cpu-dense", "tag": args.tag, "model": args.model, "steps": len(losses),
        "seq": args.seq, "lr": args.lr, "lora_r": args.lora_r,
        "step_s_med": sorted(times)[len(times) // 2] if times else None,
        "ce_before": round(ce0, 5), "ce_after": round(ce1, 5),
        "ce_delta": round(ce1 - ce0, 5), "losses": losses,
        "sft_skipped": dropped, "saved": args.save or None,
        "license": "Apache-2.0", "device": "cpu",
    }
    print(json.dumps(row, ensure_ascii=True), flush=True)
    out = Path("results")
    out.mkdir(exist_ok=True)
    with open(out / "results.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    return 0


# --------------------------------------------------------------------------- synth

PROMPT = """You write training data. Produce ONE example as JSON with keys
"instruction" and "response". Topic: {task}.
Rules: the instruction is a short request; the response is a direct answer of 1-3
sentences; no markdown, no preamble, no extra keys.
JSON:"""


PLACEHOLDER_MARKERS = ("<instruction>", "<response>", "<your", "your instruction",
                      "lorem ipsum", "example.com")


def parse_pair(text: str):
    """Extract one {"instruction","response"} object; reject template junk.

    Small models happily echo the schema back ("<instruction>"), and a single such row
    poisons a dataset. Everything is filtered here so the caller only has to dedupe.
    """
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return None
    if not isinstance(obj, dict):
        return None
    ins = str(obj.get("instruction", "")).strip()
    res = str(obj.get("response", "")).strip()
    low = (ins + " " + res).lower()
    if any(p in low for p in PLACEHOLDER_MARKERS):
        return None
    if "{" in ins or "{" in res or "}" in ins or "}" in res:
        return None
    if not (5 <= len(ins) <= 200 and 10 <= len(res) <= 1200):
        return None
    return {"instruction": ins, "response": res}


def synth_main(argv=None) -> int:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ap = argparse.ArgumentParser(prog="streamft synth")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--out", default="data/synth.jsonl")
    ap.add_argument("--n", type=int, default=50, help="examples to attempt")
    ap.add_argument("--task", default="practical everyday knowledge")
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16 if args.device == "cuda" else torch.float32,
    ).to(args.device).eval()

    seen, kept = set(), []
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for i in range(args.n):
        prompt = PROMPT.format(task=args.task)
        ids = tok(prompt, return_tensors="pt").to(args.device)
        with torch.no_grad():
            gen = model.generate(**ids, max_new_tokens=args.seq, do_sample=True,
                                 temperature=args.temperature, top_p=0.95,
                                 pad_token_id=tok.eos_token_id)
        text = tok.decode(gen[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
        pair = parse_pair(text)
        if pair is None:
            continue
        key = pair["instruction"].lower()
        if key in seen:
            continue
        seen.add(key)
        kept.append(pair)
        if (len(kept) % 10) == 0:
            print(f"[synth] {len(kept)} kept / {i+1} attempts", flush=True)

    with open(out, "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({
        "out": str(out), "attempts": args.n, "kept": len(kept),
        "keep_rate": round(len(kept) / max(args.n, 1), 3),
        "seconds": round(time.time() - t0, 1), "model": args.model, "task": args.task,
    }, indent=1))
    return 0
