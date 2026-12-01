"""Resumable training checkpoints: adapter, optimizer and step in one atomic file.

`streamft train --save DIR` writes three files:

  adapter.pt          the deployment artifact (plain LoRA state, no wrapper)
  adapter_config.json rank/alpha/targets plus the step that wrote the adapter
  trainer_state.pt    the resume source of truth: adapter + optimizer + RNG + history

`trainer_state.pt` embeds the adapter as well, so a crash between the two
writes cannot pair new weights with an old optimizer state. A resumed run
loads the embedded adapter and ignores a stale `adapter.pt`.

SFT and the LM-shard path share this format; the LM path adds its shard
fingerprint and sampler RNG through `streamft.lm_resume`.

    streamft train ... --sft --steps 2000 --save checkpoints/run --save-every 50
    streamft train ... --sft --steps 2000 --resume checkpoints/run
    streamft train ... --data data/wt2_train.pt --steps 2000 \\
        --save checkpoints/lm --save-every 50

`--steps` is the total target on resume, not the number of new steps.
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import torch

FORMAT = "streamft-train-state-v1"
STATE_FILE = "trainer_state.pt"
ADAPTER_FILE = "adapter.pt"
CONFIG_FILE = "adapter_config.json"


def checkpoint_dir(path) -> Path:
    """Accept a checkpoint directory or a file inside it."""
    p = Path(path).expanduser()
    if p.is_file() or p.suffix in (".pt", ".json"):
        return p.parent
    return p


def _atomic_torch_save(obj, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "wb") as f:
            torch.save(obj, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _atomic_write_text(text: str, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _rng_state() -> dict:
    state = {"torch": torch.get_rng_state(), "python": random.getstate()}
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        try:
            state["cuda"] = torch.cuda.get_rng_state_all()
        except Exception:
            pass
    return state


def restore_rng(state: dict | None) -> None:
    """Best-effort RNG restore; SFT row order is deterministic anyway."""
    if not state:
        return
    if "torch" in state:
        torch.set_rng_state(state["torch"])
    if "python" in state:
        random.setstate(state["python"])
    cuda = state.get("cuda")
    if cuda and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all(cuda)
        except Exception:
            pass


def save_checkpoint(path, model, optimizer, *, step: int, config: dict | None = None,
                    history: dict | None = None, extra: dict | None = None) -> Path:
    """Write a resumable state; returns the checkpoint directory.

    `trainer_state.pt` is written first and is self-contained. The plain
    `adapter.pt` / `adapter_config.json` are written afterwards for serving and
    merging. If the process dies between the writes, resume still uses the
    complete embedded state.
    """
    from .lora import lora_state_dict

    out = Path(path).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    adapter = {k: v.detach().cpu() for k, v in lora_state_dict(model).items()}
    if not adapter:
        raise ValueError("model has no LoRA A/B tensors to checkpoint")

    cfg = dict(config or {})
    cfg["step"] = int(step)
    payload = {
        "format": FORMAT,
        "step": int(step),
        "adapter": adapter,
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "rng": _rng_state(),
        "config": cfg,
        "history": dict(history or {}),
        "extra": dict(extra or {}),
    }
    _atomic_torch_save(payload, out / STATE_FILE)
    _atomic_torch_save(adapter, out / ADAPTER_FILE)
    _atomic_write_text(json.dumps(cfg, indent=2) + "\n", out / CONFIG_FILE)
    return out


def load_checkpoint(path) -> dict | None:
    """Load `trainer_state.pt`, or return None when it does not exist."""
    state_path = checkpoint_dir(path) / STATE_FILE
    if not state_path.is_file():
        return None
    try:
        payload = torch.load(state_path, map_location="cpu", weights_only=True)
    except Exception as e:
        raise ValueError(f"could not read {state_path}: {e}") from e
    if not isinstance(payload, dict) or payload.get("format") != FORMAT:
        raise ValueError(f"{state_path}: not a {FORMAT} checkpoint")
    if not payload.get("adapter"):
        raise ValueError(f"{state_path}: checkpoint has no adapter tensors")
    payload["step"] = int(payload.get("step", 0))
    return payload


def _load_adapter_state(path):
    from .adapter import load_adapter_with_config

    try:
        return load_adapter_with_config(path)
    except (OSError, ValueError):
        raise
    except Exception as e:
        raise ValueError(f"could not read adapter {path}: {e}") from e


def load_resume(path):
    """Resolve a resume directory into (payload, adapter, meta, step, warm_start).

    A directory with `trainer_state.pt` resumes exactly. A directory with only
    `adapter.pt`, or a standalone adapter/quantized `.pt` file, is accepted as
    a step-0 warm start, which is what a pre-1.1.0 `--save` directory provides.
    """
    p = Path(path).expanduser()
    if p.is_file() and p.name != STATE_FILE:
        # An explicit adapter file (plain or quantized) is a warm start, even
        # when the same directory also contains a trainer_state.pt.
        state, meta, _resolved = _load_adapter_state(p)
        return None, state, meta, 0, True

    payload = load_checkpoint(p)
    if payload is not None:
        return payload, payload["adapter"], dict(payload.get("config") or {}), \
            payload["step"], False

    if p.is_file():
        raise FileNotFoundError(f"{p}: expected a {STATE_FILE} checkpoint")
    adapter_path = p / ADAPTER_FILE
    if not adapter_path.is_file():
        raise FileNotFoundError(
            f"{p}: expected {STATE_FILE} or {ADAPTER_FILE} to resume")
    state, meta, _resolved = _load_adapter_state(adapter_path)
    return None, state, meta, 0, True


def apply_checkpoint_adapter(model, adapter: dict, meta: dict | None = None):
    """Load an embedded adapter into a model built with the checkpoint geometry."""
    from .lora import LoRALinear, adapter_geometry, lora_state_dict

    rank, alpha, has_mlp = adapter_geometry(adapter, meta)
    if rank <= 0:
        raise ValueError("checkpoint adapter has rank 0")
    expected = lora_state_dict(model)
    actual = {k: v for k, v in adapter.items() if k.endswith((".A", ".B"))}
    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    bad_shape = sorted(k for k in expected
                       if k in actual and tuple(expected[k].shape) != tuple(actual[k].shape))
    if missing or extra or bad_shape:
        parts = []
        if missing:
            parts.append(f"missing {len(missing)} ({', '.join(missing[:2])})")
        if extra:
            parts.append(f"unexpected {len(extra)} ({', '.join(extra[:2])})")
        if bad_shape:
            parts.append(f"wrong shape {len(bad_shape)} ({', '.join(bad_shape[:2])})")
        raise ValueError("checkpoint adapter does not match the model: " + "; ".join(parts))

    model.load_state_dict(actual, strict=False)
    want = alpha / rank
    for module in model.modules():
        if isinstance(module, LoRALinear) and abs(module.scaling - want) > 1e-9:
            raise ValueError(
                "checkpoint adapter scaling does not match the model: "
                f"checkpoint alpha/rank={alpha}/{rank}, model scaling={module.scaling}")
    return rank, alpha, has_mlp


def load_optimizer(optimizer, payload: dict | None) -> None:
    """Restore AdamW state with a clear error when the geometry changed."""
    state = (payload or {}).get("optimizer")
    if not state:
        return
    try:
        optimizer.load_state_dict(state)
    except (KeyError, RuntimeError, ValueError) as e:
        raise ValueError(
            "checkpoint optimizer state does not match the current model "
            f"(rank/targets changed?): {e}") from e
