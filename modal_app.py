"""Run the pipeline on Modal.

    modal run modal_app.py --stage download
    modal run --detach modal_app.py --stage generate --config configs/pilot.yaml
    modal run --detach modal_app.py --stage generate-agentic --config configs/phase2.yaml
    modal run --detach modal_app.py --stage train --config configs/pilot.yaml
    modal run modal_app.py --stage export --run pilot
    modal run modal_app.py --stage gguf --run pilot

Needs a Modal secret named `huggingface` with HF_TOKEN set. Runs, exports and
the Hugging Face cache live on two persistent volumes.
"""

from __future__ import annotations

import os
import re
import subprocess

import modal

APP = "ternary-glimmer"
RUNS = "/runs"
HF = "/hf"

runs_vol = modal.Volume.from_name("tg-runs", create_if_missing=True)
hf_vol = modal.Volume.from_name("tg-hf-cache", create_if_missing=True)
secrets = [modal.Secret.from_name("huggingface")]
env = {"HF_HOME": HF, "HF_HUB_ENABLE_HF_TRANSFER": "1", "TOKENIZERS_PARALLELISM": "false",
       "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "build-essential", "cmake")
    .pip_install("torch==2.16.0", "torchvision>=0.21", "transformers==5.27.1", "datasets>=3.0",
                 "safetensors", "pyyaml", "hf_transfer", "requests", "protobuf",
                 "sentencepiece", "accelerate", "numpy")
    .env(env)
    .add_local_python_source("tg")
    .add_local_dir("configs", "/root/configs")
    .add_local_dir("scripts", "/root/scripts")
)

gen_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm==0.35.0", "datasets>=3.0", "hf_transfer", "pyyaml")
    .env(env)
    .add_local_dir("scripts", "/root/scripts")
)

app = modal.App(APP, image=image)
vols = {RUNS: runs_vol, HF: hf_vol}


_KEY_EQ = re.compile(r"\s*[A-Za-z_][A-Za-z0-9_.-]*\s*=")


def _split_overrides(spec: str) -> list[str]:
    """Split comma-separated key=value overrides without breaking lists or comma values."""
    items, start, depth, quote = [], 0, 0, ""
    i = 0
    while i < len(spec):
        ch = spec[i]
        if quote:
            if ch == "\\" and i + 1 < len(spec):
                i += 1
            elif ch == quote:
                quote = ""
        elif ch in ("'", '"'):
            quote = ch
        elif ch in "[({":
            depth += 1
        elif ch in "])}":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0 and _KEY_EQ.match(spec, i + 1):
            part = spec[start:i].strip()
            if part:
                items.append(part)
            start = i + 1
        i += 1
    tail = spec[start:].strip()
    if tail:
        items.append(tail)
    return items


def _cfg(path: str) -> dict:
    from tg.utils import load_config
    return load_config(path)


def _forwarded_keys(cfg: dict) -> list[str]:
    """Quantizer/attention overrides forwarded from the config file to the
    remote train run, ahead of user overrides so those still win."""
    out = []
    for key in ("quant.group_size", "quant.ste_window", "quant.fused", "train.attention"):
        section, _, name = key.partition(".")
        value = (cfg.get(section) or {}).get(name)
        if value is not None:
            out.append(f"{key}={value}")
    return out


@app.function(volumes=vols, secrets=secrets, timeout=6 * 3600, cpu=8, memory=32768)
def download(model_id: str):
    from huggingface_hub import snapshot_download
    path = snapshot_download(model_id)
    hf_vol.commit()
    print(f"cached {model_id} at {path}")


@app.function(image=gen_image, volumes=vols, secrets=secrets, timeout=24 * 3600, gpu="H100:8", memory=393216)
def generate(model_id: str, gen: dict, gpus: int):
    per_shard = float(gen.get("tokens", 1e8)) / gpus
    max_hours = gen.get("max_hours", 22)
    procs = []
    for i in range(gpus):
        cmd = ["python", "/root/scripts/generate_selfdata.py", "--model", model_id,
               "--prompts", gen.get("prompts", "mlabonne/open-perfectblend"),
               "--out-dir", gen.get("out_dir", f"{RUNS}/data/selfgen"),
               "--shard", str(i), "--num-shards", str(gpus), "--tokens", str(per_shard),
               "--free-ratio", str(gen.get("free_ratio", 0.15)), "--max-new", str(gen.get("max_new", 4096))]
        if max_hours:
            cmd += ["--max-hours", str(max_hours)]
        for key in ("source", "name", "prompts_split", "passes", "strength_key", "strengths", "temperature",
                    "top_p", "top_k", "max_model_len", "min_room", "exclude_repos", "decontaminate",
                    "max_per_task", "cut_budgets"):
            if gen.get(key) is not None:
                cmd += [f"--{key.replace('_', '-')}", str(gen[key])]
        if gen.get("resolved_only"):
            cmd.append("--resolved-only")
        procs.append(subprocess.Popen(cmd, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(i)}))
    try:
        codes = [p.wait() for p in procs]
    finally:
        runs_vol.commit()
    if any(codes):
        raise SystemExit(f"generation shards failed: {codes}")


@app.function(volumes=vols, secrets=secrets, timeout=24 * 3600, gpu="H100:8", memory=393216)
def train(config: str, overrides: list[str], gpus: int):
    cmd = ["torchrun", "--standalone", f"--nproc_per_node={gpus}", "-m", "tg.train",
           "--config", f"/root/{config}"]
    for o in overrides:
        cmd += ["--override", o]
    # Leave time for the last checkpoint and volume commit before the
    # 24-hour Modal timeout. Longer phases resume on the next invocation.
    cmd += ["--override", "budget.max_session_hours=22"]
    print(" ".join(cmd), flush=True)
    try:
        subprocess.run(cmd, check=True, cwd="/root")
    finally:
        runs_vol.commit()


@app.function(volumes=vols, secrets=secrets, timeout=6 * 3600, cpu=16, memory=196608)
def export(base: str, run: str):
    out = f"{RUNS}/{run}/export"
    subprocess.run(["python", "-m", "tg.export", "--base", base, "--run", f"{RUNS}/{run}", "--out", out],
                   check=True, cwd="/root")
    runs_vol.commit()


@app.function(volumes=vols, timeout=6 * 3600, cpu=16, memory=131072)
def gguf(run: str, llama_ref: str = "b13548"):
    src = "/opt/llama.cpp"
    if not os.path.exists(src):
        subprocess.run(["git", "clone", "--depth", "1", "--branch", llama_ref,
                        "https://github.com/ggml-org/llama.cpp", src], check=True)
        subprocess.run(["cmake", "-B", "build", "-DGGML_NATIVE=OFF", "-DLLAMA_OPENSSL=OFF"], check=True, cwd=src)
        subprocess.run(["cmake", "--build", "build", "-j", "16", "--target", "llama-quantize"], check=True, cwd=src)
        # Use the checkout's bundled gguf-py. Its legacy requirements pin
        # Transformers 4.x, which cannot load the Muse tokenizer.
    subprocess.run(["python", "/root/scripts/to_gguf.py", "--llama-cpp", src, "--model", f"{RUNS}/{run}/export",
                    "--run", f"{RUNS}/{run}", "--out", f"{RUNS}/{run}/gguf"], check=True)
    runs_vol.commit()


@app.local_entrypoint()
def main(stage: str = "train", config: str = "configs/pilot.yaml", run: str = "", override: str = ""):
    cfg = _cfg(config)
    teacher = cfg["model"]["teacher"]
    if stage == "download":
        download.remote(teacher)
    elif stage in ("generate", "generate-agentic"):
        gen = dict(cfg.get(stage.replace("-", "_"), {}))
        if not gen:
            raise SystemExit(f"{config} has no {stage.replace('-', '_')} section")
        for o in _split_overrides(override):  # e.g. tokens=3e7
            k, _, v = o.partition("=")
            gen[k.strip()] = v.strip()
        hw = cfg.get("hardware", {})
        n = int(hw.get("gpus", 8))
        fn = generate.with_options(gpu=f"{hw.get('gpu', 'H100')}:{n}")
        fn.remote(teacher, gen, n)
    elif stage == "train":
        hw = cfg.get("hardware", {})
        n = int(hw.get("gpus", 8))
        fn = train.with_options(gpu=f"{hw.get('gpu', 'H100')}:{n}")
        overrides = _forwarded_keys(cfg) + _split_overrides(override)
        fn.remote(config.replace("\\", "/"), overrides, n)
    elif stage == "export":
        export.remote(cfg["model"].get("student") or teacher, run or cfg.get("run_name"))
    elif stage == "gguf":
        gguf.remote(run or cfg.get("run_name"))
    else:
        raise SystemExit(f"unknown stage {stage}")
