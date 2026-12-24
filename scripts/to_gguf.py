"""Convert an exported checkpoint to ternary GGUF files with llama.cpp.

    python scripts/to_gguf.py --llama-cpp path/to/llama.cpp --model runs/pilot/export --out runs/pilot/gguf

Writes a BF16 GGUF, then one file per ternary type. Backends that run each
type in llama.cpp b13548:

  TQ1_0  1.69 bpw, blocks of 256   CUDA, Vulkan, Metal, CPU
  TQ2_0  2.06 bpw, blocks of 256   CUDA, Vulkan, Metal, CPU
  Q2_0   2.25 bpw, blocks of 64    CUDA, Vulkan, Metal, CPU

CUDA kernels for TQ1_0 and TQ2_0 landed on 18 December 2026 and Metal TQ1_0 on
20 December 2026; older builds need Q2_0. All three store a code per weight and
one fp16 scale per block. Every exported weight is s x {-1, 0, 1} with a bf16
scale s per row or per 256 inputs (quant.group_size), which lines up with the
blocks of all three types. Exact storage requires s to be representable in fp16. The script
decodes every ternary tensor with llama.cpp's gguf-py and compares it with
the BF16 file (skip with --no-verify), then removes the intermediate BF16 file
unless --keep-bf16 is set. Token embeddings and the output layer
use Q6_K. If the model has a vision tower, an mmproj file is written too.

Decoder matrices that training kept in full precision (quant.exclude) are
stored as --kept-type (Q8_0). llama-quantize ignores per-tensor types in its
--pure mode, so such models get an explicit type for every decoder matrix.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys
from pathlib import Path


def find_bin(root: str, name: str) -> str:
    for pat in (f"build/bin/{name}", f"build/bin/Release/{name}.exe", f"build/bin/{name}.exe", name):
        hits = glob.glob(os.path.join(root, pat))
        if hits:
            return hits[0]
    raise SystemExit(f"{name} not found under {root}; build llama.cpp first")


def run(cmd):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def export_info(model: str, run_dir: str | None = None) -> dict:
    """Reject interrupted HF exports and stale exports from a resumed run."""
    manifest = Path(model) / "ternary_info.json"
    if manifest.with_suffix(".json.tmp").exists():
        raise SystemExit("HF export is incomplete. Finish tg.export before converting")
    info = json.loads(manifest.read_text(encoding="utf-8")) if manifest.is_file() else {}
    if run_dir:
        checkpoint = Path(run_dir) / "ckpt" / "meta.json"
        step = json.loads(checkpoint.read_text(encoding="utf-8"))["step"]
        if info.get("step") != step:
            raise SystemExit(f"HF export is stale or unversioned. Run tg.export for step {step}")
    return info


def is_matrix(x) -> bool:
    """A decoder weight matrix of a GGUF file (the tensors that are ternary)."""
    return x.name.startswith("blk.") and x.name.endswith(".weight") and len(x.shape) >= 2 and x.shape[1] > 1


def kept_matrices(llama_cpp: str, reference: str) -> list[str]:
    """Decoder matrices of the BF16 GGUF that are not ternary. Every 256-weight
    block of a ternary matrix (its whole row if rows are shorter or do not tile)
    holds only 0 and +-s for its own scale s."""
    sys.path.insert(0, os.path.join(llama_cpp, "gguf-py"))
    import numpy as np
    from gguf import GGUFReader
    from gguf.quants import dequantize

    kept = []
    for x in GGUFReader(reference).tensors:
        if is_matrix(x):
            w = np.abs(dequantize(x.data, x.tensor_type))
            row = w.shape[-1]
            w = w.reshape(-1, 256 if row % 256 == 0 else row)
            if not np.all((w == 0) | (w == w.max(axis=1, keepdims=True))):
                kept.append(x.name)
    return kept


def quantize_command(quantize: str, bf16: str, out: str, kind: str, *, embed_type: str, output_type: str,
                     matrices: list[str] = (), kept: dict[str, str] | None = None,
                     type_file: str | None = None) -> list[str]:
    """llama-quantize arguments. All-ternary models use --pure, so no tensor
    gets llama.cpp's mixture rules. With kept matrices, --pure would ignore
    per-tensor types, so every decoder matrix is given its type explicitly."""
    tables = ["--token-embedding-type", embed_type, "--output-tensor-type", output_type]
    if not kept:
        return [quantize, "--pure", *tables, bf16, out, kind]
    with open(type_file, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(f"^{re.escape(name)}$={kept.get(name, kind).lower()}\n" for name in matrices)
    return [quantize, "--tensor-type-file", type_file, *tables, bf16, out, kind]


def verify(llama_cpp: str, reference: str, outputs: dict[str, str], *,
           expected_count: int | None = None, expected_params: int | None = None,
           embed_type: str = "q6_K", output_type: str = "q6_K", kept: dict[str, str] | None = None) -> None:
    """Require every reference decoder matrix in every output, including its
    type: ternary matrices decode to exactly the BF16 weights, matrices kept
    in full precision (name -> type) have their type."""
    sys.path.insert(0, os.path.join(llama_cpp, "gguf-py"))
    import numpy as np
    from gguf import GGMLQuantizationType, GGUFReader
    from gguf.quants import dequantize

    kept = {k: v.upper() for k, v in (kept or {}).items()}
    # Derive the inventory from the BF16 model, never from what llama-quantize
    # happened to encode. It can fall back to another type on a per-tensor basis.
    refs = {x.name: x for x in GGUFReader(reference).tensors}
    matrices = [x for x in refs.values() if is_matrix(x) and x.name not in kept]
    if kept.keys() - refs.keys():
        raise SystemExit(f"GGUF check failed: kept matrices not in the model: {sorted(kept.keys() - refs.keys())}")
    if not matrices or not outputs:
        raise SystemExit("GGUF check failed: no decoder matrices or no outputs")
    if expected_count is not None and len(matrices) != expected_count:
        raise SystemExit(f"GGUF check failed: {len(matrices)} decoder matrices, expected {expected_count}")
    if expected_params is not None and sum(x.n_elements for x in matrices) != expected_params:
        raise SystemExit("GGUF check failed: decoder parameter count differs from the HF export")
    files = {t: {x.name: x for x in GGUFReader(path).tensors} for t, path in outputs.items()}
    counts = dict.fromkeys(outputs, 0)
    bad = []
    for t, tensors in files.items():
        for name in sorted(refs.keys() - tensors.keys()):
            bad.append(f"{t} missing {name}")
        for name, kind in (("token_embd.weight", embed_type), ("output.weight", output_type)):
            if name in refs and name in tensors and tensors[name].tensor_type.name != kind.upper():
                bad.append(f"{t} {name}: expected {kind}, got {tensors[name].tensor_type.name}")
        for name, kind in kept.items():
            if name in tensors and tensors[name].tensor_type.name != kind:
                bad.append(f"{t} {name}: kept matrix expected {kind}, got {tensors[name].tensor_type.name}")
    for ref in matrices:
        # llama-quantize writes 4-D dims, so compare as 2-D (rows, columns).
        want = dequantize(ref.data, ref.tensor_type)
        want = want.reshape(-1, want.shape[-1])
        for t, tensors in files.items():
            cand = tensors.get(ref.name)
            if cand is None:
                continue  # already reported missing
            if cand.tensor_type != GGMLQuantizationType[t]:
                bad.append(f"{t} {ref.name}: got {cand.tensor_type.name}")
                continue
            got = dequantize(cand.data, cand.tensor_type)
            got = got.reshape(-1, got.shape[-1])
            if got.shape != want.shape:
                bad.append(f"{t} {ref.name}: shape {got.shape}, BF16 {want.shape}")
            elif not np.array_equal(got, want):
                bad.append(f"{t} {ref.name}: max difference {np.abs(got - want).max():.3g}")
            else:
                counts[t] += 1
    if bad:
        raise SystemExit("GGUF check failed:\n  " + "\n  ".join(bad))
    for t, n in counts.items():
        extra = f", {len(kept)} kept matrices are {sorted(set(kept.values()))}" if kept else ""
        print(f"{outputs[t]}: all {n} ternary tensors match the BF16 weights exactly{extra}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llama-cpp", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--run", help="require the HF export to match this training run's latest checkpoint")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="Ternary-Glimmer")
    ap.add_argument("--types", default="TQ1_0,TQ2_0,Q2_0")
    ap.add_argument("--embed-type", default="q6_K")
    ap.add_argument("--output-type", default="q6_K")
    ap.add_argument("--kept-type", default="q8_0", help="decoder matrices kept in full precision")
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--no-mmproj", action="store_true", help="text model only")
    ap.add_argument("--keep-bf16", action="store_true", help="keep the intermediate BF16 GGUF")
    args = ap.parse_args()

    types = [x.strip().upper() for x in args.types.split(",") if x.strip()]
    if not types or set(types) - {"TQ1_0", "TQ2_0", "Q2_0"} or len(types) != len(set(types)):
        ap.error("--types must list one or more distinct types from TQ1_0, TQ2_0, Q2_0")
    info = export_info(args.model, args.run)
    os.makedirs(args.out, exist_ok=True)
    convert = os.path.join(args.llama_cpp, "convert_hf_to_gguf.py")
    quantize = find_bin(args.llama_cpp, "llama-quantize")
    bf16 = os.path.join(args.out, f"{args.name}-BF16.gguf")
    with open(os.path.join(args.model, "config.json"), encoding="utf-8") as f:
        config = json.load(f)
    # A resumed run can replace its HF export without changing its directory.
    run([sys.executable, convert, args.model, "--outtype", "bf16", "--outfile", bf16])
    if config.get("vision_config") and not args.no_mmproj:
        mmproj = os.path.join(args.out, f"mmproj-{args.name}-F16.gguf")
        run([sys.executable, convert, args.model, "--mmproj", "--outtype", "f16", "--outfile", mmproj])
    # Exports that kept some decoder linears in full precision say so through
    # their ternary count; only then is the (slow) scan for them needed.
    sys.path.insert(0, os.path.join(args.llama_cpp, "gguf-py"))
    from gguf import GGUFReader
    matrices = [x.name for x in GGUFReader(bf16).tensors if is_matrix(x)]
    expected = info.get("ternary_tensors")
    kept = {}
    if expected is not None and expected < len(matrices):
        kept = dict.fromkeys(kept_matrices(args.llama_cpp, bf16), args.kept_type)
        if len(matrices) - len(kept) != expected:
            raise SystemExit(f"{len(matrices)} decoder matrices, {len(kept)} not ternary, "
                             f"but the export has {expected} ternary tensors")
        print(f"{len(kept)} decoder matrices were kept in full precision; storing them as {args.kept_type}",
              flush=True)
    outputs = {}
    for t in types:
        out = os.path.join(args.out, f"{args.name}-{t}.gguf")
        type_file = os.path.join(args.out, f"{args.name}-{t}.tensor-types.txt")
        run(quantize_command(quantize, bf16, out, t, embed_type=args.embed_type, output_type=args.output_type,
                             matrices=matrices, kept=kept, type_file=type_file))
        if os.path.exists(type_file):
            os.remove(type_file)
        print(f"{out}: {os.path.getsize(out) / 1e9:.2f} GB", flush=True)
        outputs[t] = out
    if not args.no_verify:
        verify(args.llama_cpp, bf16, outputs, expected_count=expected,
               expected_params=info.get("ternary_params"), embed_type=args.embed_type, output_type=args.output_type,
               kept=kept)
    if outputs and not args.keep_bf16 and os.path.exists(bf16):
        os.remove(bf16)
        print(f"removed intermediate {bf16}", flush=True)


if __name__ == "__main__":
    main()
