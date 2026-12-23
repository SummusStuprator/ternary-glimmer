"""Compare an exported student against the teacher on held-out text.

    python -m tg.evaluate --config configs/pilot.yaml --student exports/pilot

Reports mean KL(teacher || student), top-1 agreement and both perplexities,
and checks the config's gate. Single GPU or CPU; both models must fit.
"""

from __future__ import annotations

import argparse
import json

import torch

from .model import load_pretrained
from .train import evaluate, gate, load_tokenizer
from .utils import Dist, get, load_config


@torch.no_grad()
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--student", required=True)
    ap.add_argument("--batches", type=int, default=None)
    ap.add_argument("--override", action="append", default=[])
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.override)
    dist = Dist()
    dev = dist.device
    trust = bool(get(cfg, "model.trust_remote_code", False))
    teacher = load_pretrained(get(cfg, "model.teacher"), torch.bfloat16, trust).to(dev).eval()
    student = load_pretrained(args.student, torch.bfloat16, trust).to(dev).eval()
    tok = load_tokenizer(cfg)
    if args.batches is not None:
        cfg.setdefault("eval", {})["batches"] = args.batches
    res = evaluate(student, teacher, cfg, tok, dist)
    res["gate_pass"] = gate(res, cfg)
    if dist.main:
        print(json.dumps(res, indent=2))
    dist.close()


if __name__ == "__main__":
    from .utils import exit_now
    main()
    exit_now(0)
