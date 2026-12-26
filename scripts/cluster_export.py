"""Turn the single-machine pipeline's student state into a Hugging Face checkpoint.

    python scripts/cluster_export.py --teacher /tmp/teacher --state STATE/e2e --out exports/cluster

Writes `<out>/final/trained-*.safetensors` and `trained_index.json` (ternary weights as bf16
codes * bf16 scales, trained norms and any trained full-precision linears), the same files the
Modal trainer's save_final produces, then merges them into the teacher with `tg.export`: the
result loads with plain transformers and converts with scripts/to_gguf.py. `--state` is stage B's
output directory, or stage A's when stage B was skipped.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tg.stream import (
    LINEARS,
    NORMS,
    TeacherWeights,
    check_gather,
    dequant,
    unpack_codes,
)


def write_final(teacher: str, state: str, run: str, *, frozen=()) -> dict:
    from safetensors.torch import save_file
    snapshot = check_gather(state)
    if snapshot and not os.path.isfile(os.path.join(state, "final_norm.pt")):
        raise SystemExit("stage C final_norm.pt is missing")
    weights = TeacherWeights(teacher)
    n_layers = sum(1 for k in weights.where if k.startswith(weights.prefix + "layers.")
                   and k.endswith(".input_layernorm.weight"))
    final = os.path.join(run, "final")
    os.makedirs(final, exist_ok=True)
    index, ternary, zeros, total = {}, [], 0, 0
    for i in range(n_layers):
        path = os.path.join(state, f"layer_{i:03d}.pt")
        if not os.path.isfile(path):
            raise SystemExit(f"{path} is missing: finish stage A (and B) first")
        st = torch.load(path, weights_only=True)
        shard, pre = {}, f"{weights.prefix}layers.{i}."
        for name in LINEARS:
            if f"{name}.codes" in st:
                codes = unpack_codes(st[f"{name}.codes"], torch.int8)
                zeros += int((codes == 0).sum())
                total += codes.numel()
                shard[pre + name + ".weight"] = dequant(codes, st[f"{name}.scales"]).contiguous()
                ternary.append(pre + name + ".weight")
            elif f"{name}.weight" in st:
                shard[pre + name + ".weight"] = st[f"{name}.weight"].to(torch.bfloat16).contiguous()
            elif name not in frozen:
                raise SystemExit(f"{path} lacks {name}. Specify --frozen {name} only for an intentionally omitted teacher linear")
        for name in NORMS:
            shard[pre + name + ".weight"] = st[f"{name}.weight"].to(torch.bfloat16).contiguous()
        fname = f"trained-{i:05d}.safetensors"
        save_file(shard, os.path.join(final, fname))
        index.update(dict.fromkeys(shard, fname))
    norm_path = os.path.join(state, "final_norm.pt")
    if os.path.isfile(norm_path):
        fname = "trained-final.safetensors"
        key = weights.prefix + "norm.weight"
        save_file({key: torch.load(norm_path, weights_only=True)["weight"].to(torch.bfloat16)},
                  os.path.join(final, fname))
        index[key] = fname
    meta = {"weight_map": index, "ternary": ternary, "quant_mode": "lsq", "rotate_vo": False,
            "zero_fraction": zeros / max(total, 1), "ternary_params": total, "step": None}
    with open(os.path.join(final, "trained_index.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    return meta


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--teacher", required=True, help="teacher checkpoint directory")
    ap.add_argument("--state", required=True, help="student state directory (stage B output, or stage A)")
    ap.add_argument("--out", required=True, help="Hugging Face output directory")
    ap.add_argument("--run", default=None, help="where final/ is written (default: <out>-run)")
    ap.add_argument("--frozen", action="append", choices=LINEARS, default=[],
                    help="allow this linear to come from the teacher when absent (repeatable)")
    args = ap.parse_args(argv)
    run = args.run or args.out.rstrip("/\\") + "-run"
    meta = write_final(args.teacher, args.state, run, frozen=args.frozen)
    print(f"{len(meta['ternary'])} ternary tensors, zero fraction {meta['zero_fraction']:.3f}", flush=True)
    from tg import export
    export.main(["--base", args.teacher, "--run", run, "--out", args.out])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
