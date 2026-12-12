"""Console entry point: `streamft <command>`.

  streamft fit      will this model fit? (memory arithmetic + measured speed when known)
  streamft prepare  turn a bf16 model into a pre-quantized NF4 checkpoint
  streamft train    the streaming trainer (all exp54 flags)
  streamft data     build the token shards (LM path only; SFT needs none)
  streamft cpu      SFT a small model on the CPU (no GPU; model must fit RAM)
  streamft synth    generate training pairs locally with a small model
  streamft eval     run a small local prompt set (repetition/refusal/keywords)
  streamft merge    fold a saved adapter into the base model (for serving / GGUF)
  streamft adapter  pack a saved adapter to 8/4-bit (shared-base deployment)
  streamft verify   check a trigger/token fingerprint in an adapter
  streamft verify-server  HTTP /verify endpoint for a fingerprint
  streamft serve    host a merged model on the LAN (chat page + /v1/chat/completions)
  streamft spiking  train, inspect, generate from, or serve a small spiking LM
  streamft doctor   environment report; --checkpoint DIR audits a save for resume
"""
from __future__ import annotations

import sys

USAGE = """streamft - fine-tune models that do not fit

  streamft fit --model <dir|hf-id> [--gpu 6] [--seq 512]
  streamft prepare --model <dir> --save-quant checkpoints/<name>
  streamft train --model-dir checkpoints/<name> --sft --steps 30 [--seq 1024]
  streamft train --model-dir checkpoints/<name> --sft --steps 2000 --save checkpoints/run --save-every 50
  streamft train --model-dir checkpoints/<name> --sft --steps 2000 --resume checkpoints/run
  streamft train --model-dir checkpoints/<name> --data data/wt2_train.pt --steps 2000 \\
    --save checkpoints/lm_run --save-every 100
  streamft train --model-dir checkpoints/<name> --data data/wt2_train.pt --steps 2000 \\
    --resume checkpoints/lm_run
  streamft data --model <dir|hf-id> --out data
  streamft cpu --model <small-model> --steps 20
  streamft synth --model <small-model> --n 50 --out data/synth.jsonl
  streamft eval --model <model> [--prompts mine.jsonl]
  streamft merge --model <base> --adapter <dir> --out merged/<name>
  streamft adapter --adapter <pt> --bits 4 --out <pt>
  streamft verify --model <base> --adapter <pt> --token <token> --trigger <prompt>
  streamft verify-server --model <base> --adapter <pt> --token <token> --port 8010
  streamft serve --model merged/<name> --port 8000
  streamft spiking train --data data/ts_train.pt --out checkpoints/spiking_4m
  streamft spiking ingest --model checkpoints/spiking_4m --text new.txt \
    --old-data data/ts_train.pt --old-valid data/ts_valid.pt --out checkpoints/ingest
  streamft spiking ingest-watch --inbox data/inbox --model checkpoints/spiking_4m \
    --old-data data/ts_train.pt --old-valid data/ts_valid.pt --out checkpoints/watch
  streamft spiking knowledge --db data/knowledge.db add --text "..." --trust official
  streamft spiking grow --model checkpoints/spiking_4m --out checkpoints/spiking_wide --dim 1152
  streamft spiking eval --model checkpoints/spiking_4m --data data/ts_valid.pt
  streamft spiking serve --model checkpoints/spiking_4m --port 8011
  streamft doctor
  streamft doctor --checkpoint checkpoints/run
  streamft doctor --checkpoint checkpoints/lm_run --data data/wt2_train.pt

Docs: https://github.com/byjameson/stream-finetune
"""


def main() -> int:
    argv = sys.argv[1:]
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(USAGE)
        return 0
    if argv[0] in ("-V", "--version", "version"):
        from streamft import __version__
        print(f"streamft {__version__}")
        return 0

    cmd, rest = argv[0], argv[1:]

    if cmd == "fit":
        from streamft.fit import main as fit_main

        return fit_main(rest)

    if cmd == "cpu":
        from streamft.easy import cpu_main
        return cpu_main(rest)

    if cmd == "serve":
        from streamft.serve import main as serve_main
        return serve_main(rest)

    if cmd == "merge":
        from streamft.merge import main as merge_main
        return merge_main(rest)

    if cmd == "adapter":
        from streamft.adapter import main as adapter_main
        return adapter_main(rest)

    if cmd == "verify":
        from streamft.verify import main as verify_main
        return verify_main(rest)

    if cmd == "verify-server":
        from streamft.verify_server import main as verify_server_main
        return verify_server_main(rest)

    if cmd == "eval":
        from streamft.evals import main as eval_main
        return eval_main(rest)

    if cmd == "synth":
        from streamft.easy import synth_main
        return synth_main(rest)

    if cmd == "data":
        from streamft.data import main as data_main

        return data_main(rest)

    if cmd == "doctor":
        from streamft.doctor import main as doctor_main

        return doctor_main(rest)

    if cmd == "spiking":
        from streamft.spiking_cli import main as spiking_main

        return spiking_main(rest)

    if cmd == "prepare":
        from streamft import cli

        sys.argv = ["streamft", "--prepare"] + rest
        return cli.main()

    if cmd == "train":
        from streamft import cli

        sys.argv = ["streamft"] + rest
        return cli.main()

    print(f"unknown command: {cmd}\n")
    print(USAGE)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
