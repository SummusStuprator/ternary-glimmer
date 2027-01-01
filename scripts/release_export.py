"""Prepare or execute a verified, single-candidate release in a fresh scratch directory."""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from scripts.to_gguf import find_bin


def plan(teacher, state, out, llama, report, stage, types):
    if out.exists():
        raise ValueError("use a new output directory")
    if len(set(types)) != len(types) or not types or set(types) - {"TQ1_0", "TQ2_0", "Q2_0"}:
        raise ValueError("invalid or duplicate GGUF type")
    if not (llama / "convert_hf_to_gguf.py").is_file() or not (llama / "gguf-py" / "gguf").is_dir():
        raise ValueError("need a llama.cpp checkout with converter and gguf-py")
    for tool in ("llama-quantize", "llama-perplexity", "llama-server"):
        find_bin(str(llama), tool)
    config = json.loads((teacher / "config.json").read_text(encoding="utf-8"))
    layers = (config.get("text_config") or config)["num_hidden_layers"]
    if layers != 52 or not (teacher / "tokenizer.json").is_file():
        raise ValueError("expected Glimmer 30B (52 layers) and tokenizer.json")
    if config.get("vision_config"):
        processor = {}
        for file, nested in (
            ("preprocessor_config.json", "media_proc_cfg"),
            ("processor_config.json", "image_processor"),
        ):
            if (teacher / file).is_file():
                cfg = json.loads((teacher / file).read_text(encoding="utf-8"))
                processor.update(cfg)
                processor.update(cfg.get(nested, {}))
        if not processor.get("image_mean") or not processor.get("image_std"):
            raise ValueError(
                "the vision projector needs the original processor config with image_mean and image_std"
            )
    index = teacher / "model.safetensors.index.json"
    files = set(json.loads(index.read_text())["weight_map"].values()) if index.is_file() else {"model.safetensors"}
    if not files or any(Path(f).name != f or not (teacher / f).is_file() for f in files):
        raise ValueError("incomplete or invalid teacher")
    expected = {f"layer_{i:03d}.pt" for i in range(layers)}
    if {p.name for p in state.glob("layer_*.pt")} != expected or not (state / "final_norm.pt").is_file():
        raise ValueError("incomplete student inventory")
    if any((state / f).stat().st_size == 0 for f in expected | {"final_norm.pt"}):
        raise ValueError("empty layer or final norm")
    if stage == "C":
        meta = json.loads((state / "pipeline_meta.json").read_text())
        if not meta.get("gathered") or meta.get("writing") or meta["step"] != report["parent_step"]:
            raise ValueError("incomplete or incorrect C snapshot")
        if meta["stream_key"] != report["parent_stream"]:
            raise ValueError("wrong C run")
    elif not report["trained_positions"] >= report["budget"] > 0 or (state / "pipeline_meta.json").exists():
        raise ValueError("unfinished or incorrect D state")
    if report["schema"] != 1 or report["stage"] != stage:
        raise ValueError("wrong release report")
    # HF copy and intermediate BF16 GGUF coexist. The teacher and student are already on disk.
    space = 2 * sum((teacher / f).stat().st_size for f in files) + (14 * len(types) + 10) * 2**30
    free = shutil.disk_usage(out.parent).free
    if free < space:
        raise ValueError(f"scratch needs {space / 2**30:.1f} GiB free, found {free / 2**30:.1f}")
    from tg.e2eqp import release_digest

    if release_digest(state, layers) != report["files_sha256"]:
        raise ValueError("student differs from the evaluated files")
    return [
        [
            sys.executable,
            str(HERE / "cluster_export.py"),
            "--stream",
            "--teacher",
            str(teacher),
            "--state",
            str(state),
            "--out",
            str(out / "hf"),
        ],
        [
            sys.executable,
            str(HERE / "to_gguf.py"),
            "--model",
            str(out / "hf"),
            "--llama-cpp",
            str(llama),
            "--name",
            "Glimmer-" + stage,
            "--out",
            str(out / "gguf"),
            "--types",
            ",".join(types),
        ],
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("teacher", "state", "out", "llama-cpp", "report"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--stage", choices=("C", "D"), required=True)
    parser.add_argument("--types", default="TQ1_0")
    parser.add_argument("--execute", action="store_true", help="perform conversion after all checks")
    args = parser.parse_args()
    try:
        report = json.loads(args.report.read_text(encoding="utf-8"))
        commands = plan(
            args.teacher, args.state, args.out, args.llama_cpp, report, args.stage, args.types.split(",")
        )
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(commands, indent=2), flush=True)
    if not args.execute:
        return
    args.out.mkdir()
    for command in commands:
        subprocess.run(command, check=True)
    artifacts = {}
    for path in sorted((args.out / "gguf").glob("*.gguf")):
        digest = hashlib.sha256()
        with path.open("rb") as f:
            while chunk := f.read(4 << 20):
                digest.update(chunk)
        artifacts[path.name] = {"bytes": path.stat().st_size, "sha256": digest.hexdigest()}
    if not all(f"Glimmer-{args.stage}-{t}.gguf" in artifacts for t in args.types.split(",")):
        raise SystemExit("missing GGUF candidate")
    # CLI arguments can contain private filesystem paths. Keep them out of the release receipt.
    receipt = {"report": report, "artifacts": artifacts, "types": args.types.split(",")}
    (args.out / "verified.json").write_text(json.dumps(receipt, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
