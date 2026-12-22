"""Measure a GGUF against a reference GGUF with llama-perplexity's KL mode.

Phase 0 uses this to put the existing 2-bit GGUFs on the same yardstick as
our checkpoints, on our own held-out text:

    python scripts/kld_gate.py --llama-perplexity path/to/llama-perplexity \
        --text eval.txt --base Muse-Q8_0.gguf \
        --candidate Muse-IQ2_XXS.gguf --candidate Ternary-Glimmer-TQ2_0.gguf

The reference logits are computed once and cached next to the text file.
Extra flags after `--` go to llama-perplexity (e.g. -ngl 20 -t 8).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
from pathlib import Path

NUMBER = r"\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)(?=\s|%|$)"
PATTERNS = {
    "ppl": r"Mean PPL\(Q\)\s*:" + NUMBER,
    "ppl_base": r"Mean PPL\(base\)\s*:" + NUMBER,
    "kl": r"Mean\s+KLD:" + NUMBER,
    "kl_p99": r"99\.0%\s+KLD:" + NUMBER,
    "top1_pct": r"Same top p:" + NUMBER,
}


def run(cmd) -> str:
    print("+", " ".join(cmd), flush=True)
    p = subprocess.run(cmd, check=False, capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = p.stdout + p.stderr
    if p.returncode:
        print(out[-4000:])
        raise SystemExit(p.returncode)
    return out


def reference_path(text: str, base: str, options: list[str], version: str = "") -> str:
    """Invalidate the logits cache when the text, model, flags or build change."""
    stat = os.stat(base)
    key = [os.path.abspath(base), stat.st_size, stat.st_mtime_ns, options, version]
    digest = hashlib.sha256(json.dumps(key).encode())
    digest.update(Path(text).read_bytes())
    return f"{os.path.splitext(text)[0]}.{os.path.basename(base)}.{digest.hexdigest()[:16]}.kld"


def parse_metrics(output: str) -> dict:
    result = {k: float(m.group(1)) for k, pat in PATTERNS.items() if (m := re.search(pat, output))}
    missing = PATTERNS.keys() - result.keys()
    if missing:
        raise ValueError(f"incomplete llama-perplexity output, missing {sorted(missing)}. "
                         f"Use enough text for at least 100 scored tokens.\n{output[-1500:]}")
    if not all(math.isfinite(v) for v in result.values()) or not 0 <= result["top1_pct"] <= 100:
        raise ValueError(f"invalid llama-perplexity metrics: {result}")
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llama-perplexity", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--candidate", action="append", required=True)
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--out", default="kld_results.json")
    ap.add_argument("extra", nargs="*")
    args = ap.parse_args()

    common = ["-c", str(args.ctx), *args.extra]
    version = run([args.llama_perplexity, "--version"]).strip()
    ref = reference_path(args.text, args.base, common, version)
    cached = os.path.exists(ref)
    pending = ref + ".tmp"
    if not cached:
        run([args.llama_perplexity, "-m", args.base, "-f", args.text, "--kl-divergence-base", pending, *common])

    results = {}
    for cand in args.candidate:
        if os.path.basename(cand) in results:
            raise SystemExit(f"duplicate candidate filename: {cand}")
        out = run([args.llama_perplexity, "-m", cand, "--kl-divergence-base", ref if cached else pending,
                   "--kl-divergence", *common])
        r = parse_metrics(out)
        if not cached:
            os.replace(pending, ref)
            cached = True
        r["size_gib"] = round(os.path.getsize(cand) / 2**30, 2)
        results[os.path.basename(cand)] = r
        print(json.dumps({os.path.basename(cand): r}), flush=True)
    with open(args.out, "w") as f:
        json.dump({"base": os.path.basename(args.base), "text": args.text, "ctx": args.ctx,
                   "llama_version": version, "options": common,
                   "text_sha256": hashlib.sha256(Path(args.text).read_bytes()).hexdigest(),
                   "results": results}, f, indent=2)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
