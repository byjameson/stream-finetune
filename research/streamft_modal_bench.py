"""Run the Streamft streaming-QLoRA benchmark on a rented Modal GPU.

The point is to measure a model that is larger than the 6 GB laptop reference:
prepare an NF4 checkpoint, then train a few LoRA steps with the streaming
trainer and report peak VRAM / step time from Streamft's own logs.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import modal

app = modal.App("streamft-bench")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install("torch", "transformers", "safetensors", "tokenizers",
                 "accelerate", "datasets", "huggingface-hub", "numpy",
                 "psutil", "bitsandbytes")
    .add_local_dir("streamft", "/root/streamft_pkg/streamft")
)


def _run(cmd: list[str]) -> int:
    env = {**os.environ, "PYTHONPATH": "/root/streamft_pkg",
           "PYTHONIOENCODING": "utf-8"}
    print("$", " ".join(cmd), flush=True)
    result = subprocess.run(cmd, env=env)
    return result.returncode


@app.function(image=image, gpu="A10G", timeout=7200)
def run_7b() -> dict:
    model = "Qwen/Qwen2.5-7B-Instruct"
    quant = "/root/checkpoints/qwen7b_nf4"
    prep = _run([sys.executable, "-m", "streamft.cli", "--prepare",
                 "--model", model, "--save-quant", quant])
    if prep != 0:
        return {"stage": "prepare", "returncode": prep}
    train = _run([sys.executable, "-m", "streamft.cli",
                  "--model-dir", quant, "--sft",
                  "--dataset", "databricks/databricks-dolly-15k",
                  "--train_size", "8", "--eval_size", "2",
                  "--seq", "512", "--steps", "5",
                  "--tag", "streamft_a10g_7b", "--verbose"])
    return {"model": model, "prepare": prep, "train": train}


@app.function(image=image, gpu="A100-40GB", timeout=7200)
def run_14b() -> dict:
    model = "Qwen/Qwen2.5-14B-Instruct"
    quant = "/root/checkpoints/qwen14b_nf4"
    prep = _run([sys.executable, "-m", "streamft.cli", "--prepare",
                 "--model", model, "--save-quant", quant])
    if prep != 0:
        return {"stage": "prepare", "returncode": prep}
    train = _run([sys.executable, "-m", "streamft.cli",
                  "--model-dir", quant, "--sft",
                  "--dataset", "databricks/databricks-dolly-15k",
                  "--train_size", "8", "--eval_size", "2",
                  "--seq", "512", "--steps", "5",
                  "--tag", "streamft_a100_14b", "--verbose"])
    return {"model": model, "prepare": prep, "train": train}


@app.local_entrypoint()
def main(which: str = "7b"):
    if which == "14b":
        print(json.dumps(run_14b.remote(), indent=2))
    else:
        print(json.dumps(run_7b.remote(), indent=2))
