"""`streamft doctor` — environment report and checkpoint resume audit.

    streamft doctor
    streamft doctor --checkpoint checkpoints/run
    streamft doctor --checkpoint checkpoints/run --model models/base
    streamft doctor --checkpoint checkpoints/lm_run --data data/wt2_train.pt

Without arguments this prints the Python/CUDA/bitsandbytes report. With
`--checkpoint DIR` it audits the save directory that `--resume DIR` will read:
the embedded adapter/optimizer/history, the deployment artifacts, and (when
`--data` or `--dataset` is given) the recorded data fingerprint. Errors exit
non-zero; warnings do not, because resume still uses the embedded state.
"""
from __future__ import annotations

import argparse
import importlib
import json
import platform
import sys


def _environment() -> int:
    from . import __version__

    print(f"streamft {__version__} | python {sys.version.split()[0]} | "
          f"{platform.platform()}")
    for pkg in ("torch", "transformers", "bitsandbytes", "safetensors",
                "datasets", "peft"):
        try:
            m = importlib.import_module(pkg)
            print(f"  {pkg:14s} {getattr(m, '__version__', '?')}")
        except Exception:
            print(f"  {pkg:14s} MISSING")
    try:
        import torch

        print("cuda:", torch.cuda.is_available(), "|", torch.version.cuda)
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            free, total = torch.cuda.mem_get_info(0)
            print(f"gpu: {p.name} | {total/1e9:.1f} GB total, {free/1e9:.1f} GB free")
            print(f"capability: {torch.cuda.get_device_capability(0)} | "
                  f"sdpa: {hasattr(torch.nn.functional, 'scaled_dot_product_attention')}")
    except Exception as e:
        print("torch check failed:", e)
    print("\ntip: streamft fit --model <dir|hf-id> --gpu <GB> --seq <tokens>")
    print("     streamft doctor --checkpoint <save-dir>   # is this resume-ready?")
    return 0


def _print_report(report: dict) -> None:
    print(f"checkpoint: {report['path']}")
    if report.get("base_model"):
        print(f"  base model: {report['base_model']}")
    if report.get("step") is not None:
        print(f"  state: step {report['step']} | mode {report.get('mode') or '?'} | "
              f"format {report.get('format') or '?'}")
    elif report.get("warm_start"):
        print("  state: adapter-only warm start (no trainer_state.pt)")
    for item in report.get("files", []):
        sha = (f" sha256 {item['sha256'][:16]}..." if item.get("sha256") else "")
        print(f"  file: {item['name']} {item['bytes'] / 1e6:.3f} MB{sha}")
    for check in report.get("checks", []):
        if check["status"] != "ok":
            print(f"  {check['status']}: {check['name']}: {check['detail']}")
    counts = {"ok": 0, "warn": 0, "error": 0}
    for check in report.get("checks", []):
        counts[check["status"]] = counts.get(check["status"], 0) + 1
    print(f"  checks: {counts.get('ok', 0)} ok, {counts.get('warn', 0)} warning(s), "
          f"{counts.get('error', 0)} error(s)")
    if report["errors"]:
        print("  verdict: NOT resume-ready (fix the errors above)")
    elif report.get("warm_start"):
        print("  verdict: warm start only (adapter loads; optimizer/history do not)")
    else:
        print("  verdict: resume-ready")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="streamft doctor")
    ap.add_argument("--checkpoint", metavar="DIR",
                    help="audit a --save directory before --resume")
    ap.add_argument("--model", metavar="DIR|HF-ID", default=None,
                    help="base model to validate the adapter geometry against")
    data = ap.add_mutually_exclusive_group()
    data.add_argument("--data", metavar="SHARD",
                      help="LM token shard to compare with the checkpoint fingerprint")
    data.add_argument("--dataset", metavar="JSONL",
                      help="local SFT JSONL to compare with the checkpoint fingerprint")
    ap.add_argument("--seq", type=int, default=None,
                    help="current --seq to validate against an LM checkpoint")
    ap.add_argument("--no-hash", action="store_true",
                    help="skip SHA-256 of the checkpoint files")
    ap.add_argument("--json", action="store_true", help="print the report as JSON")
    args = ap.parse_args(argv)

    if args.checkpoint:
        from .checkpoint import inspect_checkpoint

        report = inspect_checkpoint(
            args.checkpoint, data_path=args.data, dataset=args.dataset,
            seq=args.seq, check_hashes=not args.no_hash,
            base_model=args.model)
        if args.json:
            print(json.dumps(report, indent=2, default=str))
        else:
            _print_report(report)
        return 0 if report["ok"] else 1

    if args.data or args.dataset or args.seq is not None:
        ap.error("--data/--dataset/--seq require --checkpoint DIR")
    return _environment()


if __name__ == "__main__":
    raise SystemExit(main())
