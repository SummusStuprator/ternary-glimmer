"""Write the held-out evaluation text used by kld_gate.py.

    python scripts/make_eval_text.py --config configs/pilot.yaml --out eval.txt

Samples the same held-out pool as training-time evaluation. Character
quotas, text separators and llama.cpp scoring differ from PyTorch packing.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from tg.data import _rows, row_to_text
from tg.train import load_tokenizer
from tg.utils import get, load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--override", action="append", default=[], help="dotted.key=value")
    ap.add_argument("--hf-only", action="store_true", help="build a baseline before generating local shards")
    ap.add_argument("--chars", type=int, default=2_000_000, help="stop after this many characters")
    args = ap.parse_args()
    cfg = load_config(args.config, args.override)
    tok = load_tokenizer(cfg)

    sources = [s for s in get(cfg, "data.sources") if s.get("eval_only") or s.get("holdout_mod")]
    if args.hf_only:
        sources = [s for s in sources if s.get("type", "hf") == "hf"]
    if not sources or args.chars < len(sources):
        raise SystemExit("need held-out sources and a positive character quota per source")
    per_source = args.chars // len(sources)
    with open(args.out + ".tmp", "w", encoding="utf-8", newline="\n") as f:
        for src in sources:
            n = 0
            for row in _rows(src, 0, 1, int(get(cfg, "seed", 0)), holdout=True):
                text, _ = row_to_text(row, tok, src, skip_special_tokens=True)
                if not text or not text.strip():
                    continue
                f.write(text.strip() + "\n\n")
                n += len(text)
                if n >= per_source:
                    break
            if not n:
                raise SystemExit(f"no usable evaluation text from {src.get('path')}")
            print(f"{src.get('path')}: {n} chars")
    os.replace(args.out + ".tmp", args.out)


if __name__ == "__main__":
    main()
