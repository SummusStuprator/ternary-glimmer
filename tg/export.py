"""Merge trained ternary tensors into a standard Hugging Face checkpoint.

    python -m tg.export --base <teacher id or path> --run runs/pilot --out exports/pilot

The result loads with plain transformers (no custom modules): every ternary
weight is stored as bf16 values in {-s, 0, +s} with one scale per row or per
256 inputs, so
llama.cpp's Q2_0, TQ2_0 and TQ1_0 quantizers store it exactly (see
scripts/to_gguf.py). Embeddings, LM head and vision tower come from the base.
"""

from __future__ import annotations

import argparse
import json
import os

import torch


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="original model id or path")
    ap.add_argument("--run", required=True, help="run directory containing final/")
    ap.add_argument("--out", required=True)
    ap.add_argument("--trust-remote-code", action="store_true")
    args = ap.parse_args(argv)

    from safetensors.torch import load_file
    from transformers import AutoProcessor, AutoTokenizer

    from .model import load_pretrained

    final = os.path.join(args.run, "final")
    with open(os.path.join(final, "trained_index.json")) as f:
        index = json.load(f)
    checkpoint = os.path.join(args.run, "ckpt", "meta.json")
    if "step" in index and os.path.exists(checkpoint):
        with open(checkpoint) as f:
            if json.load(f)["step"] != index["step"]:
                raise SystemExit("final tensors are stale. Resume training before exporting")
    if any(k.endswith("sub_norm.weight") for k in index["weight_map"]):
        raise SystemExit("this run used sub_norm, which has no slot in the base architecture; "
                         "export it with a custom modeling file instead")

    ternary = set(index["ternary"])
    if not ternary or len(ternary) != len(index["ternary"]) or not ternary.issubset(index["weight_map"]):
        raise SystemExit("invalid or incomplete trained ternary tensor list")
    model = load_pretrained(args.base, torch.bfloat16, args.trust_remote_code)
    own = model.state_dict()
    missing = [k for k in index["weight_map"] if k not in own]
    if missing:
        raise SystemExit(f"{len(missing)} trained keys not found in base model, e.g. {missing[:3]}")
    if sum(own[k].numel() for k in ternary) != index["ternary_params"]:
        raise SystemExit("ternary parameter count does not match trained_index.json")

    for fname in sorted(set(index["weight_map"].values())):
        tensors = load_file(os.path.join(final, fname))
        expected = {k for k, shard in index["weight_map"].items() if shard == fname}
        if set(tensors) != expected:
            raise SystemExit(f"{fname} does not match trained_index.json")
        with torch.no_grad():
            for k, v in tensors.items():
                if own[k].shape != v.shape:
                    raise SystemExit(f"shape mismatch for {k}: {tuple(own[k].shape)} vs {tuple(v.shape)}")
                own[k].copy_(v.to(own[k].dtype))
        print(f"merged {fname} ({len(tensors)} tensors)")

    os.makedirs(args.out, exist_ok=True)
    # A failed overwrite must not leave the old manifest certifying a mix of shards.
    manifest = os.path.join(args.out, "ternary_info.json")
    pending = manifest + ".tmp"
    with open(pending, "w") as f:
        json.dump({"export_in_progress": True}, f)
    model.save_pretrained(args.out, max_shard_size="5GB")
    multimodal = getattr(model.config, "vision_config", None) is not None
    loader = AutoProcessor if multimodal else AutoTokenizer
    try:
        processor = loader.from_pretrained(args.base, trust_remote_code=args.trust_remote_code)
    except (OSError, ValueError, TypeError):
        # Local synthetic checkpoints used in tests may have no tokenizer.
        if multimodal or not os.path.isdir(args.base) or os.path.isfile(os.path.join(args.base, "tokenizer_config.json")):
            raise
        print("local model has no tokenizer, exporting weights only")
    else:
        processor.save_pretrained(args.out)
    meta = {k: index[k] for k in ("quant_mode", "rotate_vo", "zero_fraction", "ternary_params")}
    meta["ternary_tensors"] = len(index["ternary"])
    meta["step"] = index.get("step")
    meta["base"] = args.base
    with open(pending, "w") as f:
        json.dump(meta, f, indent=2)
    os.replace(pending, manifest)
    print(f"exported to {args.out}: {meta}")


if __name__ == "__main__":
    main()
