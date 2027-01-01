"""Turn the cluster pipeline's student state into a Hugging Face checkpoint.

    python scripts/cluster_export.py --teacher /tmp/teacher --state STATE/e2e --out exports/cluster

With --stream, write one complete HF directory without a second copy of the decoder or a full
model in RAM. The two-pass path first writes trained shards and an index under <run>/final,
then merges them into the teacher with tg.export. Both paths use the student directory from
scripts/cluster_job.sh or a complete stage output and produce a model for scripts/to_gguf.py.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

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


def write_final(teacher: str, state: str, run: str, *, frozen=(), direct=False) -> dict:
    from safetensors.torch import save_file
    snapshot = check_gather(state)
    if snapshot and not os.path.isfile(os.path.join(state, "final_norm.pt")):
        raise SystemExit("stage C final_norm.pt is missing")
    weights = TeacherWeights(teacher)
    n_layers = sum(1 for k in weights.where if k.startswith(weights.prefix + "layers.")
                   and k.endswith(".input_layernorm.weight"))
    if not n_layers:
        raise SystemExit("teacher has no decoder layers")
    if direct:
        final = run
        os.makedirs(final, exist_ok=False)
        (Path(final) / "ternary_info.json.tmp").write_text('{"export_in_progress": true}')
    else:
        final = os.path.join(run, "final")
        os.makedirs(final, exist_ok=True)
    total_bytes = 0

    def save(shard, fname):
        nonlocal total_bytes
        if direct:
            for name, value in shard.items():
                if name not in weights.where or weights.get(name).shape != value.shape:
                    raise SystemExit(f"tensor missing or shape differs from teacher: {name}")
                if not torch.isfinite(value).all():
                    raise SystemExit(f"nonfinite tensor: {name}")
                total_bytes += value.nbytes
        save_file(shard, os.path.join(final, fname), metadata={"format": "pt"})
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
                if codes.max().item() > 1:
                    raise SystemExit(f"invalid packed ternary code in {path} {name}")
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
        save(shard, fname)
        index.update(dict.fromkeys(shard, fname))
    norm_path = os.path.join(state, "final_norm.pt")
    if os.path.isfile(norm_path):
        fname = "trained-final.safetensors"
        key = weights.prefix + "norm.weight"
        save({key: torch.load(norm_path, weights_only=True)["weight"].to(torch.bfloat16)}, fname)
        index[key] = fname
    meta = {"weight_map": index, "ternary": ternary, "quant_mode": "lsq", "rotate_vo": False,
            "zero_fraction": zeros / max(total, 1), "ternary_params": total, "step": snapshot["step"] if snapshot else None}
    if direct:
        # Keep the teacher's embeddings, output head, vision tower and buffers. Never
        # materialize the decoder twice. Only copy known processor/tokenizer sidecars.
        if not total:
            raise SystemExit("no ternary tensors")
        rest = sorted(weights.where.keys() - index.keys())
        for i, key in enumerate(rest):
            value = weights.get(key)
            if value.is_floating_point():
                value = value.to(torch.bfloat16)
            fname = f"base-{i:05d}.safetensors"
            save({key: value.contiguous()}, fname)
            index[key] = fname
        if index.keys() != weights.where.keys():
            raise SystemExit("unexpected output tensor inventory")
        for pattern in ("config.json", "generation_config.json", "tokenizer*.json", "tokenizer.model",
                        "vocab.*", "merges.txt", "added_tokens.json", "special_tokens_map.json",
                        "*processor_config.json", "chat_template*.jinja", "chat_template.json"):
            for path in Path(teacher).glob(pattern):
                if path.is_file():
                    shutil.copyfile(path, Path(final) / path.name)
        if not (Path(final) / "config.json").is_file():
            raise SystemExit("missing teacher config")
        with open(os.path.join(final, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
            json.dump({"metadata": {"total_size": total_bytes}, "weight_map": index}, f, indent=1)
        info = {k:v for k,v in meta.items() if k not in ("weight_map", "ternary")}
        info["ternary_tensors"] = len(ternary)
        pending = Path(final) / "ternary_info.json.tmp"
        pending.write_text(json.dumps(info, indent=2, allow_nan=False), encoding="utf-8")
        pending.replace(Path(final) / "ternary_info.json")
        return meta
    with open(os.path.join(final, "trained_index.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    return meta


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--stream", action="store_true", help="write HF shards directly to a fresh directory")
    ap.add_argument("--teacher", required=True, help="teacher checkpoint directory")
    ap.add_argument("--state", required=True, help="complete student state directory")
    ap.add_argument("--out", required=True, help="Hugging Face output directory")
    ap.add_argument("--run", default=None, help="where final/ is written (default: <out>-run)")
    ap.add_argument("--frozen", action="append", choices=LINEARS, default=[],
                    help="allow this linear to come from the teacher when absent (repeatable)")
    args = ap.parse_args(argv)
    if args.stream:
        if args.run:
            ap.error("--stream writes directly to --out and does not use --run")
        meta = write_final(args.teacher, args.state, args.out, frozen=args.frozen, direct=True)
        print(f"wrote {len(meta['weight_map'])} tensors, {len(meta['ternary'])} ternary", flush=True)
        return 0
    run = args.run or args.out.rstrip("/\\") + "-run"
    meta = write_final(args.teacher, args.state, run, frozen=args.frozen)
    print(f"{len(meta['ternary'])} ternary tensors, zero fraction {meta['zero_fraction']:.3f}", flush=True)
    from tg import export
    export.main(["--base", args.teacher, "--run", run, "--out", args.out])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
