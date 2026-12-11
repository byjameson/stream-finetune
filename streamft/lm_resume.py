"""Resumable checkpoints for the LM-shard (`--data`) training path.

The SFT path walks rows in a fixed order. The LM path samples random windows
from a token shard, so a checkpoint is only valid for the same shard content and
sequence length: moving to a different `--data` file at the same step would
silently continue on unrelated text. This module records a content fingerprint
of the shard plus the sampler RNG state, and runs only the missing steps up to
the *total* `--steps` target.

Files are the same three used by the SFT path (`trainer_state.pt`,
`adapter.pt`, `adapter_config.json`) and are written atomically by
`streamft.checkpoint.save_checkpoint`.
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

from .checkpoint import save_checkpoint


def file_sha256(path, chunk_size: int = 1 << 20) -> str:
    """SHA-256 of a shard file, streamed so multi-GB shards do not need RAM."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def shard_fingerprint(path) -> dict:
    """Content fingerprint for one token shard (`--data`)."""
    p = Path(path).expanduser()
    stat = p.stat()
    return {"name": p.name, "bytes": int(stat.st_size), "sha256": file_sha256(p)}


def lm_checkpoint_config(args, model_dir, fingerprint: dict) -> dict:
    """Geometry plus the shard identity a resumed LM run must keep stable."""
    return {
        "mode": "lm",
        "r": args.lora_r,
        "alpha": args.lora_alpha,
        "targets": args.targets,
        "base": Path(model_dir).name,
        "seq": args.seq,
        "data": dict(fingerprint),
        "lr": args.lr,
        "eval_chunks": int(getattr(args, "eval_chunks", 0) or 0),
        "eval_seq": int(getattr(args, "eval_seq", args.seq) or args.seq),
    }


def validate_lm_resume(config: dict | None, fingerprint: dict, seq: int) -> None:
    """Reject a resume whose shard content or sequence length changed.

    A different shard is not a resumable continuation: the sampler windows would
    refer to different tokens. Failing loudly is safer than silently training on
    a mixture and reporting it as one run.
    """
    if not config:
        raise ValueError(
            "checkpoint has no LM dataset fingerprint; refusing to guess which "
            "shard it was trained on (start a fresh --save directory)")
    if config.get("mode") == "sft" or ("dataset" in config and "data" not in config):
        raise ValueError("checkpoint is an SFT run; resume it with --sft")
    old = config.get("data")
    if not isinstance(old, dict) or not old.get("sha256"):
        raise ValueError(
            "checkpoint has no LM dataset fingerprint; refusing to guess which "
            "shard it was trained on (start a fresh --save directory)")
    old_sha = str(old.get("sha256"))
    new_sha = str(fingerprint.get("sha256"))
    if old_sha != new_sha:
        raise ValueError(
            "dataset fingerprint changed since the checkpoint "
            f"({old.get('name', '?')} {old_sha[:12]} -> "
            f"{fingerprint.get('name', '?')} {new_sha[:12]}); "
            "use a fresh --save directory or the original --data shard")
    try:
        old_seq = int(config.get("seq", seq))
    except (TypeError, ValueError) as e:
        raise ValueError(f"checkpoint has no usable seq: {e}") from e
    if old_seq != int(seq):
        raise ValueError(
            f"checkpoint seq={old_seq} does not match --seq {int(seq)}; "
            "sample windows differ, so this is not a resumable continuation")


def save_lm_checkpoint(save_dir, model, trainer, *, step: int, args, model_dir,
                       fingerprint: dict, losses, times, peaks, ce0, sha_before,
                       wall_s, sampler_state=None):
    """Write adapter + optimizer + step + sampler RNG for the LM-shard path."""
    extra = {"kind": "lm"}
    if sampler_state is not None:
        extra["sampler_rng"] = sampler_state
    return save_checkpoint(
        save_dir, model, trainer.opt, step=step,
        config=lm_checkpoint_config(args, model_dir, fingerprint),
        history={
            "losses": list(losses),
            "times": list(times),
            "peaks": list(peaks),
            "ce_before": ce0,
            "adapter_sha_before": sha_before,
            "wall_s": round(float(wall_s), 1),
        },
        extra=extra,
    )


def train_lm_shard(trainer, model, sampler, *, start_step: int, total_steps: int,
                   args, model_dir, fingerprint: dict, save_dir=None,
                   save_every: int = 0, losses=None, times=None, peaks=None,
                   ce0=None, sha_before: str = "", previous_wall: float = 0.0,
                   resume_sampler_state=None, on_step=None, elapsed=None,
                   log=print) -> int:
    """Run LM-shard steps from `start_step` to `total_steps`, saving periodically.

    `start_step` is read from the checkpoint, so `total_steps` is the absolute
    target, not an additional budget. Returns 0 on completion and 130 when
    interrupted (after writing a recovery checkpoint when `save_dir` is set).
    """
    if total_steps < start_step:
        raise ValueError(
            f"start_step {start_step} is beyond total_steps {total_steps}")
    # Mutate the caller's history lists in place: the CLI reports the full
    # (resumed + new) history in its JSON row after this helper returns.
    losses = [] if losses is None else losses
    times = [] if times is None else times
    peaks = [] if peaks is None else peaks
    started = time.time()
    generator = getattr(sampler, "g", None)

    def wall_now() -> float:
        if elapsed is not None:
            return float(elapsed())
        return previous_wall + (time.time() - started)

    # Resume exactly where the sampler stopped. A checkpoint without the stored
    # state (e.g. one written before this field existed) is advanced by replaying
    # the already-completed number of batches from the same seed.
    if start_step > 0:
        if resume_sampler_state is not None and generator is not None:
            generator.set_state(resume_sampler_state)
        elif generator is not None:
            for _ in range(start_step):
                sampler.batch(1)

    completed_state = generator.get_state() if generator is not None else None

    def save(step: int) -> None:
        save_lm_checkpoint(
            save_dir, model, trainer, step=step, args=args, model_dir=model_dir,
            fingerprint=fingerprint, losses=losses, times=times, peaks=peaks,
            ce0=ce0, sha_before=sha_before, wall_s=wall_now(),
            sampler_state=completed_state)

    prior = len(losses)
    try:
        for i in range(start_step, total_steps):
            xs, ys = sampler.batch(1)
            loss, dt, peak = trainer.step(xs, ys)
            # Only advance the saved sampler state after the optimizer step has
            # completed: an interrupt mid-step must replay that same batch.
            if generator is not None:
                completed_state = generator.get_state()
            losses.append(round(float(loss), 6))
            times.append(round(float(dt), 3))
            peaks.append(round(float(peak), 3))
            if on_step is not None:
                on_step(i, loss, dt, peak)
            if (save_dir is not None and save_every > 0
                    and (i + 1) % save_every == 0 and i + 1 < total_steps):
                save(i + 1)
                log(f"[save] step {i+1} -> {save_dir}", flush=True)
    except KeyboardInterrupt:
        if save_dir is not None:
            try:
                save(len(losses))
                log(f"[save] interrupted at step {len(losses)} -> {save_dir}; "
                    f"resume with --resume {save_dir}", flush=True)
            except Exception as e:
                log(f"[save] could not write interrupted checkpoint: {e}", flush=True)
        log(f"[train] interrupted after {len(losses) - prior} new step(s)", flush=True)
        return 130
    except Exception:
        if save_dir is not None:
            try:
                save(len(losses))
                log(f"[save] progress saved at step {len(losses)} -> {save_dir}; "
                    f"resume with --resume {save_dir}", flush=True)
            except Exception as e:
                log(f"[save] could not write recovery checkpoint: {e}", flush=True)
        raise
    if save_dir is not None:
        save(len(losses))
        log(f"[save] {save_dir} (step {len(losses)})", flush=True)
    return 0

def sft_data_fingerprint(dataset: str) -> dict | None:
    """Content fingerprint for a local SFT JSONL; None for Hub datasets."""
    if not dataset:
        return None
    p = Path(dataset).expanduser()
    if not p.is_file():
        return None
    stat = p.stat()
    return {"name": p.name, "bytes": int(stat.st_size), "sha256": file_sha256(p)}


def validate_sft_resume(config: dict | None, fingerprint: dict | None,
                        dataset: str = "") -> str | None:
    """Reject a resume whose local SFT file changed content.

    Returns a warning for a checkpoint written before data fingerprints existed;
    raises ValueError on a mismatch. A checkpoint that pinned a local file cannot
    be resumed when the current dataset has no fingerprint (Hub name or missing
    file): that would silently train on a different row set. Hub checkpoints and
    legacy checkpoints without a saved fingerprint keep the old behavior.
    """
    saved = (config or {}).get("data")
    pinned = isinstance(saved, dict) and bool(saved.get("sha256"))
    if not fingerprint:
        if pinned:
            raise ValueError(
                "SFT data changed: checkpoint was trained on local file "
                f"{saved.get('name', '?')} "
                f"({str(saved.get('sha256'))[:12]}), but "
                f"{dataset or 'the current dataset'} is not a readable local "
                "file; refusing to resume on a different row set")
        return None
    if not pinned:
        return ("checkpoint has no SFT data fingerprint; cannot verify that "
                f"{dataset or fingerprint.get('name', '?')} is unchanged")
    if (str(saved.get("sha256")) != str(fingerprint.get("sha256"))
            or int(saved.get("bytes", -1)) != int(fingerprint.get("bytes", -2))):
        raise ValueError(
            "SFT data changed: "
            f"{saved.get('name', dataset or '?')} "
            f"{str(saved.get('sha256'))[:12]} -> "
            f"{str(fingerprint.get('sha256'))[:12]}; "
            "refusing to resume on a different row set")
    return None
