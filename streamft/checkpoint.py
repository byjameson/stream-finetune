"""Resumable training checkpoints: adapter, optimizer and step in one atomic file.

`streamft train --save DIR` writes three files:

  adapter.pt          the deployment artifact (plain LoRA state, no wrapper)
  adapter_config.json rank/alpha/targets plus the step that wrote the adapter
  trainer_state.pt    the resume source of truth: adapter + optimizer + RNG + history

`trainer_state.pt` embeds the adapter as well, so a crash between the two
writes cannot pair new weights with an old optimizer state. A resumed run
loads the embedded adapter and ignores a stale `adapter.pt`.

`inspect_checkpoint` audits a save directory without training: it reports
whether `--resume` can restore the run exactly, whether the deployment
artifacts are stale, and whether the recorded data pin still matches.
`streamft doctor --checkpoint DIR` prints that report.

SFT and the LM-shard path share this format; the LM path adds its shard
fingerprint and sampler RNG through `streamft.lm_resume`.

    streamft train ... --sft --steps 2000 --save checkpoints/run --save-every 50
    streamft train ... --sft --steps 2000 --resume checkpoints/run
    streamft train ... --data data/wt2_train.pt --steps 2000 \\
        --save checkpoints/lm --save-every 50

`--steps` is the total target on resume, not the number of new steps.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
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


def file_sha256(path, chunk_size: int = 1 << 20) -> str:
    """SHA-256 of a file, streamed so multi-GB checkpoints do not need RAM."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def _adapter_shape_problems(state: dict) -> list[str]:
    """Structural checks that do not need the model the adapter was trained on."""
    problems: list[str] = []
    a_bases: set[str] = set()
    b_bases: set[str] = set()
    for key, value in state.items():
        if not isinstance(value, torch.Tensor):
            problems.append(f"{key} is not a tensor")
            continue
        if value.dim() != 2:
            problems.append(f"{key} has shape {tuple(value.shape)}, expected 2-D")
        if key.endswith(".A"):
            a_bases.add(key[:-2])
        elif key.endswith(".B"):
            b_bases.add(key[:-2])
    for base in sorted(a_bases - b_bases):
        problems.append(f"{base}.A has no matching .B tensor")
    for base in sorted(b_bases - a_bases):
        problems.append(f"{base}.B has no matching .A tensor")
    ranks: set[int] = set()
    for base in sorted(a_bases & b_bases):
        a, b = state[base + ".A"], state[base + ".B"]
        if not (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)):
            continue
        if a.dim() == 2 and b.dim() == 2:
            rank = int(a.shape[0])
            ranks.add(rank)
            if rank <= 0:
                problems.append(f"{base}: A has rank 0")
            if int(b.shape[1]) != rank:
                problems.append(
                    f"{base}: B shape {tuple(b.shape)} does not match A rank {rank}")
    if len(ranks) > 1:
        problems.append(f"mixed LoRA ranks {sorted(ranks)}; the model is built with one rank")
    return problems


def _target_problems(state: dict, targets: str) -> list[str]:
    """Check a saved `targets` label against the A/B keys actually present."""
    if targets not in ("attn", "all"):
        return [f"unknown targets value {targets!r}"]
    from .lora import MLP_SUFFIXES

    has_mlp = any(k.rsplit(".", 1)[0].endswith(MLP_SUFFIXES) for k in state)
    if targets == "attn" and has_mlp:
        return ["targets=attn but the adapter has MLP tensors"]
    if targets == "all" and not has_mlp:
        return ["targets=all but the adapter has no MLP tensors"]
    return []


_MODULE_GEOMETRY = ("q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj")


def _read_base_config(model) -> dict:
    path = Path(str(model)).expanduser()
    local = path / "config.json"
    if local.is_file():
        return json.loads(local.read_text(encoding="utf-8"))
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as e:
        raise ValueError(
            "huggingface_hub is required to read an HF model id") from e
    cached = hf_hub_download(str(model), "config.json")
    return json.loads(Path(cached).read_text(encoding="utf-8"))


def _base_geometry_problems(adapter: dict, base: dict) -> list[str]:
    """Compare LoRA A/B shapes with the base model config."""
    hidden = (base.get("hidden_size") or base.get("n_embd")
              or base.get("d_model"))
    intermediate = base.get("intermediate_size") or base.get("n_inner")
    layers = base.get("num_hidden_layers") or base.get("n_layer")
    if hidden is None:
        return ["base config has no hidden_size/n_embd/d_model"]
    hidden = int(hidden)
    heads = base.get("num_attention_heads") or base.get("n_head")
    kv_heads = base.get("num_key_value_heads") or heads
    head_dim = base.get("head_dim")
    if head_dim is None and heads:
        try:
            head_dim = hidden // int(heads)
        except (TypeError, ValueError, ZeroDivisionError):
            head_dim = None
    try:
        q_out = int(heads) * int(head_dim) if heads and head_dim else hidden
        kv_out = int(kv_heads) * int(head_dim) if kv_heads and head_dim else hidden
    except (TypeError, ValueError):
        q_out = kv_out = hidden
    expected = {
        "q_proj": (hidden, q_out),
        "k_proj": (hidden, kv_out),
        "v_proj": (hidden, kv_out),
        "o_proj": (q_out, hidden),
    }
    if intermediate is not None:
        intermediate = int(intermediate)
        expected.update({
            "gate_proj": (hidden, intermediate),
            "up_proj": (hidden, intermediate),
            "down_proj": (intermediate, hidden),
        })
    problems: list[str] = []
    for key, tensor in adapter.items():
        if not key.endswith(".A") or not isinstance(tensor, torch.Tensor):
            continue
        base_key = key[:-2]
        module = base_key.rsplit(".", 1)[-1]
        b = adapter.get(base_key + ".B")
        if not isinstance(b, torch.Tensor):
            continue
        if tensor.ndim != 2 or b.ndim != 2:
            continue
        in_features = int(tensor.shape[1])
        out_features = int(b.shape[0])
        if layers is not None:
            match = re.search(r"(?:layers|h)\.(\d+)\.", base_key)
            if match and int(match.group(1)) >= int(layers):
                problems.append(
                    f"{base_key}: layer {match.group(1)} is outside "
                    f"num_hidden_layers {layers}")
        pair = expected.get(module)
        if pair is not None and (in_features, out_features) != pair:
            problems.append(
                f"{module}: adapter in/out=({in_features},{out_features}) "
                f"!= base ({pair[0]},{pair[1]})")
    return problems


def _adapter_differences(embedded: dict, disk: dict) -> list[str]:
    """Compare the embedded adapter with a deployment adapter. First difference wins."""
    embedded = {k: v for k, v in embedded.items() if k.endswith((".A", ".B"))}
    disk = {k: v for k, v in disk.items() if k.endswith((".A", ".B"))}
    missing = sorted(set(embedded) - set(disk))
    extra = sorted(set(disk) - set(embedded))
    if missing:
        return [f"{len(missing)} tensor(s) missing, e.g. {missing[0]}"]
    if extra:
        return [f"{len(extra)} unexpected tensor(s), e.g. {extra[0]}"]
    for key in sorted(embedded):
        a, b = embedded[key], disk[key]
        if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
            return [f"{key} is not a tensor"]
        if tuple(a.shape) != tuple(b.shape):
            return [f"{key} shape {tuple(b.shape)} != embedded {tuple(a.shape)}"]
        if not torch.equal(a.detach().cpu(), b.detach().cpu()):
            return [f"{key} values differ"]
    return []


def inspect_checkpoint(path, *, data_path=None, dataset=None, seq=None,
                       check_hashes: bool = True, base_model=None) -> dict:
    """Audit a save directory without training and return a JSON-friendly report.

    `errors` mean `--resume` would refuse or load structurally invalid state.
    `warnings` mean the state still loads but a deployment artifact, history or
    RNG detail is degraded (the embedded `trainer_state.pt` wins).

    This deliberately never raises for a bad checkpoint: the caller (for example
    `streamft doctor --checkpoint DIR`) prints the report and exits non-zero on
    `report["errors"]`.
    """
    root = checkpoint_dir(path)
    report: dict = {
        "path": str(root),
        "format": None,
        "step": None,
        "mode": None,
        "kind": None,
        "ok": False,
        "resumable": False,
        "warm_start": False,
        "adapter_tensors": 0,
        "adapter_rank": None,
        "base_model": None,
        "base_geometry": None,
        "config": {},
        "history": {},
        "files": [],
        "checks": [],
        "errors": [],
        "warnings": [],
    }
    checks = report["checks"]

    def add(name: str, status: str, detail: str) -> None:
        checks.append({"name": name, "status": status, "detail": detail})
        if status == "error":
            report["errors"].append(f"{name}: {detail}")
        elif status == "warn":
            report["warnings"].append(f"{name}: {detail}")

    if not root.is_dir():
        add("directory", "error", f"{root} is not a directory")
        return report

    def record(name: str):
        p = root / name
        try:
            if not p.is_file():
                return None
            size = int(p.stat().st_size)
        except OSError as e:
            add(f"{name} stat", "warn", f"could not stat: {e}")
            return None
        item = {"name": name, "bytes": size}
        if check_hashes:
            try:
                item["sha256"] = file_sha256(p)
            except OSError as e:
                add(f"{name} hash", "warn", f"could not read: {e}")
        report["files"].append(item)
        return p

    state_path = record(STATE_FILE)
    adapter_path = record(ADAPTER_FILE)
    config_path = record(CONFIG_FILE)
    try:
        leftovers = sorted(p.name for p in root.glob("*.tmp"))
    except OSError:
        leftovers = []
    if leftovers:
        add("temporary files", "warn",
            "leftover " + ", ".join(leftovers) + " (a save may have been interrupted)")
    else:
        add("temporary files", "ok", "none")

    payload = None
    adapter: dict = {}
    adapter_ok = False
    step = 0
    config: dict = {}
    extra: dict = {}
    mode = None
    if state_path is not None:
        try:
            payload = torch.load(state_path, map_location="cpu", weights_only=True)
        except Exception as e:
            add(STATE_FILE, "error", f"could not read: {e}")
        else:
            if not isinstance(payload, dict) or payload.get("format") != FORMAT:
                got = (payload.get("format") if isinstance(payload, dict)
                       else type(payload).__name__)
                add(STATE_FILE, "error", f"not a {FORMAT} checkpoint (got {got!r})")
                payload = None
            elif not isinstance(payload.get("adapter"), dict) or not payload["adapter"]:
                add("adapter", "error", "checkpoint has no embedded adapter tensors")
                payload = None
            else:
                report["format"] = FORMAT
                add(STATE_FILE, "ok", f"{FORMAT} readable")
    elif adapter_path is not None:
        report["warm_start"] = True
        add("trainer_state.pt", "warn",
            "missing; this is an adapter-only step-0 warm start "
            "(optimizer, RNG and loss history are not restored)")
    else:
        add("trainer_state.pt", "error",
            f"missing {STATE_FILE} (and there is no {ADAPTER_FILE})")
        return report

    if payload is not None:
        try:
            step = int(payload.get("step", 0))
        except (TypeError, ValueError):
            add("step", "error", f"not an integer: {payload.get('step')!r}")
            step = 0
        else:
            if step < 0:
                add("step", "error", f"negative step {step}")
            else:
                add("step", "ok", str(step))
            report["step"] = step

        cfg = payload.get("config")
        if isinstance(cfg, dict):
            config = dict(cfg)
            add("config", "ok", f"{len(config)} field(s)")
        elif cfg is None:
            add("config", "error",
                "no config dict; resume cannot restore alpha/geometry or check data")
        else:
            add("config", "error", f"config is {type(cfg).__name__}, not a dict")
        report["config"] = config

        extra = payload.get("extra") if isinstance(payload.get("extra"), dict) else {}
        kind = extra.get("kind")
        mode = config.get("mode") or kind
        if mode is None:
            if "dataset" in config:
                mode = "sft"
            elif isinstance(config.get("data"), dict):
                mode = "lm"
        report["mode"] = mode
        report["kind"] = kind
        add("mode", "ok" if mode else "warn",
            str(mode) if mode else "not recorded (legacy checkpoint)")

        adapter = payload["adapter"]
        tensors = [k for k in adapter if k.endswith((".A", ".B"))]
        report["adapter_tensors"] = len(tensors)
        extras = sorted(k for k in adapter if not k.endswith((".A", ".B")))
        if extras:
            add("adapter extras", "warn",
                f"{len(extras)} non-LoRA tensor(s) will be ignored, e.g. {extras[0]}")
        if not tensors:
            add("adapter", "error",
                "no .A/.B tensors; apply_checkpoint_adapter cannot load it")
        else:
            problems = _adapter_shape_problems(adapter)
            if problems:
                add("adapter", "error",
                    "; ".join(problems[:3]) + (" ..." if len(problems) > 3 else ""))
            else:
                adapter_ok = True
                a_key = next((k for k in tensors if k.endswith(".A")),
                             tensors[0])
                report["adapter_rank"] = int(adapter[a_key].shape[0])
                add("adapter", "ok",
                    f"{len(tensors)} tensors, rank {report['adapter_rank']}")

        if config:
            alpha = config.get("alpha")
            if alpha is None:
                add("config.alpha", "warn",
                    "missing; resume falls back to alpha=rank (adapter strength may change)")
            else:
                try:
                    alpha_i = int(alpha)
                except (TypeError, ValueError):
                    add("config.alpha", "error", f"not an integer: {alpha!r}")
                else:
                    if alpha_i <= 0:
                        add("config.alpha", "error",
                            f"alpha {alpha_i} would disable the adapter")
            cfg_rank = config.get("r")
            if cfg_rank is not None and report["adapter_rank"] is not None:
                try:
                    cfg_rank_i = int(cfg_rank)
                except (TypeError, ValueError):
                    add("config.r", "warn", f"not an integer: {cfg_rank!r}")
                else:
                    if cfg_rank_i != report["adapter_rank"]:
                        add("config.r", "warn",
                            f"{cfg_rank_i} != adapter rank {report['adapter_rank']} "
                            "(resume uses the stored tensors)")
            targets = config.get("targets")
            if targets:
                for problem in _target_problems(adapter, str(targets)):
                    add("config.targets", "warn", problem)

        if base_model and adapter:
            report["base_model"] = str(base_model)
            try:
                base_cfg = _read_base_config(base_model)
            except Exception as e:
                add("base geometry", "error",
                    f"could not read base config: {e}")
            else:
                report["base_geometry"] = {
                    "hidden_size": base_cfg.get("hidden_size"),
                    "intermediate_size": base_cfg.get("intermediate_size"),
                    "num_hidden_layers": base_cfg.get("num_hidden_layers"),
                }
                problems = _base_geometry_problems(adapter, base_cfg)
                if problems:
                    add("base geometry", "error",
                        "; ".join(problems[:3])
                        + (" ..." if len(problems) > 3 else ""))
                else:
                    add("base geometry", "ok",
                        f"hidden {report['base_geometry']['hidden_size']}, "
                        f"layers {report['base_geometry']['num_hidden_layers']}")

        hist = payload.get("history")
        if isinstance(hist, dict):
            for key in ("losses", "times", "peaks"):
                value = hist.get(key)
                if value is None:
                    continue
                if not isinstance(value, list):
                    add(f"history.{key}", "warn",
                        f"{type(value).__name__}, not a list")
                    continue
                report["history"][key] = len(value)
                if len(value) != step:
                    add(f"history.{key}", "error",
                        f"{len(value)} entries for step {step}")
            for key in ("ce_before", "wall_s", "adapter_sha_before"):
                if hist.get(key) is not None:
                    report["history"][key] = hist[key]
            if step > 0 and not isinstance(hist.get("losses"), list):
                add("history.losses", "warn",
                    "no loss list; a resumed run starts its report empty")
            add("history", "ok",
                f"losses={report['history'].get('losses', 0)} "
                f"times={report['history'].get('times', 0)} "
                f"peaks={report['history'].get('peaks', 0)}")
        elif hist is None:
            add("history", "warn", "no history dict")
        else:
            add("history", "warn", f"history is {type(hist).__name__}, not a dict")

        opt = payload.get("optimizer")
        if opt is None:
            add("optimizer", "warn",
                "none; resume restores the adapter/RNG but not AdamW moments")
        elif not isinstance(opt, dict) or "state" not in opt or "param_groups" not in opt:
            add("optimizer", "error", "not a torch optimizer.state_dict()")
        elif step > 0 and not opt.get("state"):
            add("optimizer", "warn",
                "empty state at step > 0; AdamW moments are missing")
        else:
            add("optimizer", "ok",
                f"{len(opt.get('state') or {})} tensor(s), "
                f"{len(opt.get('param_groups') or [])} group(s)")

        rng = payload.get("rng")
        if not isinstance(rng, dict) or not rng:
            add("rng", "warn", "no RNG state; resumed sampling may differ")
        else:
            add("rng", "ok", "torch/python RNG captured")
        if mode == "lm" and step > 0:
            if extra.get("sampler_rng") is None:
                add("sampler_rng", "warn",
                    "missing; resume replays the completed batches from the seed")
            else:
                add("sampler_rng", "ok", "LM sampler position captured")

        cfg_step = config.get("step")
        if cfg_step is None:
            add("config.step", "warn", "no step in config")
        else:
            try:
                cfg_step_i = int(cfg_step)
            except (TypeError, ValueError):
                add("config.step", "warn", f"not an integer: {cfg_step!r}")
            else:
                if cfg_step_i != step:
                    add("config.step", "warn",
                        f"{cfg_step_i} != state step {step} (stale config?)")
                else:
                    add("config.step", "ok", str(step))

        if mode == "lm":
            pinned = isinstance(config.get("data"), dict) and bool(
                config["data"].get("sha256"))
            if not pinned:
                add("data pin", "error",
                    "no LM shard fingerprint; --resume refuses to guess which shard was used")
            else:
                add("data pin", "ok",
                    f"shard {config['data'].get('name', '?')} "
                    f"{str(config['data'].get('sha256'))[:12]}")
        elif mode in ("sft", "cpu"):
            pinned = isinstance(config.get("data"), dict) and bool(
                config["data"].get("sha256"))
            local = str(config.get("dataset", "")).lower().endswith(".jsonl")
            if pinned:
                add("data pin", "ok",
                    f"SFT file {config['data'].get('name', '?')} "
                    f"{str(config['data'].get('sha256'))[:12]}")
            elif local:
                add("data pin", "warn",
                    "checkpoint has no SFT fingerprint; cannot verify the JSONL is unchanged")
            else:
                add("data pin", "ok", "no local SFT file to pin")

    # ---------------------------------------------------------- deployment files
    packed = False
    disk_state = None
    if adapter_path is None:
        add(ADAPTER_FILE, "warn",
            "missing; resume still uses trainer_state.pt, but merge/serve have no artifact")
    else:
        try:
            raw = torch.load(adapter_path, map_location="cpu", weights_only=True)
        except Exception as e:
            add(ADAPTER_FILE, "error" if payload is None else "warn",
                f"could not read: {e}")
        else:
            from .adapter import FORMAT as ADAPTER_FORMAT

            if isinstance(raw, dict) and raw.get("format") == ADAPTER_FORMAT:
                packed = True
                try:
                    from .adapter import load_adapter

                    disk_state, _meta = load_adapter(adapter_path)
                except Exception as e:
                    add(ADAPTER_FILE, "error", f"could not dequantize: {e}")
                else:
                    add(ADAPTER_FILE, "ok", f"packed {raw.get('bits')}-bit adapter artifact")
            elif isinstance(raw, dict) and "lora" in raw:
                disk_state = raw["lora"]
                add(ADAPTER_FILE, "ok", "wrapped adapter artifact")
            elif isinstance(raw, dict):
                disk_state = raw
                add(ADAPTER_FILE, "ok", "plain adapter artifact")
            else:
                add(ADAPTER_FILE, "error",
                    f"not an adapter state ({type(raw).__name__})")

            if disk_state is not None:
                lora_keys = [k for k in disk_state if k.endswith((".A", ".B"))]
                problems = _adapter_shape_problems(disk_state)
                if not lora_keys:
                    add(ADAPTER_FILE, "error" if payload is None else "warn",
                        "no .A/.B tensors; load_resume cannot use this artifact")
                    disk_state = None
                elif problems:
                    add(ADAPTER_FILE, "error" if payload is None else "warn",
                        "invalid LoRA state: " + "; ".join(problems[:3]))
                    disk_state = None
                elif payload is None:
                    a_key = next(k for k in lora_keys if k.endswith(".A"))
                    report["adapter_tensors"] = len(lora_keys)
                    report["adapter_rank"] = int(disk_state[a_key].shape[0])
                    adapter_ok = True
            if payload is not None and disk_state is not None and not packed:
                diffs = _adapter_differences(adapter, disk_state)
                if diffs:
                    add("adapter.pt vs state", "warn",
                        "differs from the embedded adapter (" + diffs[0] +
                        "); resume uses trainer_state.pt, merge/serve use adapter.pt")
                else:
                    add("adapter.pt vs state", "ok", "matches the embedded adapter")

    if config_path is None:
        add(CONFIG_FILE, "warn",
            "missing; merge/serve fall back to alpha=rank and attention targets")
    else:
        try:
            side = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            add(CONFIG_FILE, "warn", f"could not read: {e}")
        else:
            if not isinstance(side, dict):
                add(CONFIG_FILE, "warn", "not a JSON object")
            else:
                add(CONFIG_FILE, "ok", f"{len(side)} field(s)")
                if payload is not None:
                    if side.get("step") is not None:
                        try:
                            side_step = int(side["step"])
                        except (TypeError, ValueError):
                            add("adapter_config.step", "warn",
                                f"not an integer: {side['step']!r}")
                        else:
                            if side_step != step:
                                add("adapter_config.step", "warn",
                                    f"{side_step} != state step {step} (stale sidecar?)")
                    if side.get("r") is not None and report["adapter_rank"] is not None:
                        try:
                            side_rank = int(side["r"])
                        except (TypeError, ValueError):
                            add("adapter_config.r", "warn",
                                f"not an integer: {side['r']!r}")
                        else:
                            if side_rank != report["adapter_rank"]:
                                add("adapter_config.r", "warn",
                                    f"{side_rank} != adapter rank {report['adapter_rank']}")
                    alpha = side.get("alpha")
                    if alpha is not None:
                        try:
                            alpha_i = int(alpha)
                        except (TypeError, ValueError):
                            add("adapter_config.alpha", "warn",
                                f"not an integer: {alpha!r}")
                        else:
                            if alpha_i <= 0:
                                add("adapter_config.alpha", "warn",
                                    "alpha <= 0 would disable the adapter in serving; "
                                    "resume uses the embedded config")
                    targets = side.get("targets")
                    if targets:
                        for problem in _target_problems(adapter, str(targets)):
                            add("adapter_config.targets", "warn", problem)

    # ------------------------------------------------------------- data pin check
    if data_path is not None or dataset is not None:
        if payload is None:
            add("data pin", "warn",
                "no trainer_state.pt/config; cannot compare the data fingerprint")
        elif data_path is not None:
            from .lm_resume import shard_fingerprint, validate_lm_resume

            if mode not in (None, "lm"):
                add("data", "error",
                    f"checkpoint mode is {mode}; --data is for LM-shard runs")
            else:
                try:
                    fingerprint = shard_fingerprint(data_path)
                except OSError as e:
                    add("data", "error", f"could not read {data_path}: {e}")
                else:
                    try:
                        current_seq = int(
                            seq if seq is not None else (config.get("seq") or 0))
                    except (TypeError, ValueError):
                        add("seq", "error", f"not an integer: {seq!r}")
                    else:
                        try:
                            validate_lm_resume(config, fingerprint, current_seq)
                        except (TypeError, ValueError) as e:
                            add("data", "error", str(e))
                        else:
                            add("data", "ok",
                                f"shard fingerprint matches "
                                f"({fingerprint.get('name', '?')} "
                                f"{str(fingerprint.get('sha256'))[:12]})")
        elif dataset is not None:
            from .lm_resume import sft_data_fingerprint, validate_sft_resume

            if mode == "lm":
                add("dataset", "error",
                    "checkpoint is an LM-shard run; pass --data instead of --dataset")
            else:
                saved_dataset = config.get("dataset")
                if saved_dataset and str(saved_dataset) != str(dataset):
                    add("dataset name", "warn",
                        f"checkpoint dataset {saved_dataset} != --dataset {dataset}")
                try:
                    fingerprint = sft_data_fingerprint(dataset)
                except OSError as e:
                    add("dataset", "error", f"could not read {dataset}: {e}")
                else:
                    try:
                        warning = validate_sft_resume(config, fingerprint, str(dataset))
                    except ValueError as e:
                        add("dataset", "error", str(e))
                    else:
                        if warning:
                            add("dataset", "warn", warning)
                        elif fingerprint is None:
                            if str(dataset).lower().endswith(".jsonl"):
                                add("dataset", "warn",
                                    "not a readable local JSONL; cannot verify the row set")
                            else:
                                add("dataset", "ok",
                                    "Hub dataset: identified by name, not hashed")
                        else:
                            add("dataset", "ok",
                                f"SFT fingerprint matches ({fingerprint.get('name', '?')} "
                                f"{str(fingerprint.get('sha256'))[:12]})")

    report["ok"] = not report["errors"]
    report["resumable"] = bool(
        report["ok"] and adapter_ok and (payload is not None or report["warm_start"]))
    return report
