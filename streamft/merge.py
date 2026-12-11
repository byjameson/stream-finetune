"""`streamft merge` — fold a saved LoRA adapter into the base model (CPU is fine).

The merged directory is a plain HF checkpoint, which is what GGUF conversion expects.

    streamft merge --model Qwen/Qwen2.5-0.5B --adapter checkpoints/cpu_cookbook --out merged/q05

The adapter may be a save directory, a plain `adapter.pt` (`lora_state_dict`),
a `{"lora": ..., "config": ...}` file from `lora.save_adapter`, or a packed
8/4/2-bit `.pt` from `streamft adapter`. An optional `adapter_config.json`
carries `r`, `alpha` and `targets`; metadata embedded in a packed adapter wins
over the sidecar. The checkpoint is merged with the same rank, alpha and target
groups: attention-only adapters stay attention-only, and `--targets all`
adapters also fold their MLP tensors.

    streamft merge --model Qwen/Qwen2.5-0.5B --adapter checkpoints/cpu_cookbook --out merged/q05
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .adapter import load_adapter_with_config
from .lora import (LoRALinear, adapter_geometry, apply_adapter_state,
                   merge_lora)


def load_merge_adapter(path: str | Path) -> tuple[dict, dict, Path]:
    """Load a merge adapter from a save dir or a plain/packed ``.pt`` file.

    Returns ``(state, meta, resolved_path)``. Missing or empty adapters exit
    loudly instead of surfacing ``torch.load`` internals or an empty geometry.
    """
    resolved = Path(path)
    candidate = resolved / "adapter.pt" if resolved.is_dir() else resolved
    if not candidate.is_file():
        raise SystemExit(f"adapter not found: {candidate}")
    try:
        state, meta, resolved = load_adapter_with_config(resolved)
    except (OSError, ValueError) as e:
        raise SystemExit(f"could not load adapter {candidate}: {e}") from e
    if not state:
        raise SystemExit(f"adapter is empty: {resolved}")
    if not any(k.endswith((".A", ".B")) for k in state):
        raise SystemExit(f"adapter has no LoRA A/B tensors: {resolved}")
    return state, meta, resolved


def merge_state_into_model(model, state: dict, meta: dict | None = None) -> tuple[int, int, bool]:
    """Apply and fold a saved LoRA state into ``model`` in place."""
    rank, alpha, has_mlp = apply_adapter_state(model, state, meta)
    merge_lora(model)
    return rank, alpha, has_mlp


def main(argv=None) -> int:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ap = argparse.ArgumentParser(prog="streamft merge")
    ap.add_argument("--model", required=True, help="base model (HF id or local dir)")
    ap.add_argument("--adapter", required=True,
                    help="adapter dir, plain .pt, or packed .pt from `streamft adapter`")
    ap.add_argument("--out", required=True, help="output directory for the merged model")
    ap.add_argument("--dtype", choices=["fp32", "fp16", "bf16"], default="fp16",
                    help="storage dtype of the merged weights (fp16 halves the file)")
    args = ap.parse_args(argv)

    state, meta, adapter_path = load_merge_adapter(args.adapter)

    dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[args.dtype]
    print(f"[merge] {args.model} + {adapter_path.name} -> {args.out} [{args.dtype}]",
          flush=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype)
    rank, alpha, has_mlp = merge_state_into_model(model, state, meta)
    print(f"[merge] r={rank} alpha={alpha} mlp={has_mlp}", flush=True)

    # After a real merge every LoRA factor is exactly zero; the base absorbed the delta.
    not_merged = [n for n, p in model.named_parameters()
                  if (n.endswith(".A") or n.endswith(".B")) and float(p.detach().abs().sum()) > 0]
    if not_merged:
        raise SystemExit(f"adapter tensors left unmerged: {not_merged[:3]}")
    for p in model.parameters():
        p.requires_grad_(False)

    # Unwrap: after merge the LoRA factors are zero, but `save_pretrained` would still
    # write them, and GGUF converters refuse unknown tensors (`...k_proj.A`).
    stripped = 0
    for name, mod in list(model.named_modules()):
        if isinstance(mod, LoRALinear):
            parent_name, _, attr = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, attr, mod.base)
            stripped += 1
    print(f"[merge] removed {stripped} LoRA wrappers", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out), safe_serialization=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.save_pretrained(str(out))

    sizes = {f.name: round(f.stat().st_size / 1e9, 2) for f in out.glob("*.safetensors")}
    print(json.dumps({"merged": str(out), "dtype": args.dtype, "rank": rank,
                      "alpha": alpha, "mlp": has_mlp,
                      "weights_gb": sizes, "license": "same as the base model"}, indent=1))
    print("\nnext (needs llama.cpp, several minutes of CPU):")
    print(f"  python llama.cpp/convert_hf_to_gguf.py {out} --outfile model-f16.gguf")
    print("  llama-quantize model-f16.gguf model-q4_k_m.gguf Q4_K_M")
    print("  open wasm/index.html and pick model-q4_k_m.gguf")
    return 0
