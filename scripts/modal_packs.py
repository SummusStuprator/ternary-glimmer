"""Build the prompt packs on a Modal CPU container and download them.

    modal run --detach scripts/modal_packs.py              # full build into ./packs
    modal run scripts/modal_packs.py --scale 0.01 --out packs-smoke
    modal run scripts/modal_packs.py --only wildchat,aya --scale 0.1
    modal run scripts/modal_packs.py --fetch --tag <tag>    # download a finished build

The builder streams every source from Hugging Face inside the container (no
dataset ever touches this machine), writes the packs to a Modal volume and
then copies them to `--out` here. A full build takes several hours: with
`--detach` it keeps running if this machine sleeps or loses the connection
(then fetch it later), and every finished source is cached on the volume, so a
repeated build redoes only what is missing. The builder runs on non-preemptible
capacity (three times the CPU and memory price): a preempted container restarts
every unfinished source from the beginning, and the largest sources stream for
hours, so a preemptible build could restart for ever. All registry sources
are public; to read a gated one, create a Modal secret holding HF_TOKEN and
put its name in the `TG_HF_SECRET` environment variable before `modal run`.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

import modal

APP = "ternary-glimmer-packs"
PACKS = "/packs"
HF = "/hf"
HF_SECRET = os.environ.get("TG_HF_SECRET", "")

packs_vol = modal.Volume.from_name("tg-packs", create_if_missing=True)
hf_vol = modal.Volume.from_name("tg-hf-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("datasets>=3.0,<5", "pyyaml", "hf_transfer", "pillow")
    .env({"HF_HOME": HF, "HF_HUB_ENABLE_HF_TRANSFER": "1", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir("scripts", "/root/scripts", copy=True)
    .add_local_dir("configs", "/root/configs", copy=True)
)

app = modal.App(APP, image=image)


# Modal bills the greater of the request and the use, so request little and allow a lot: the
# builder is mostly waiting on the network, with bursts of image decoding.
@app.function(volumes={PACKS: packs_vol, HF: hf_vol}, timeout=12 * 3600, cpu=(2.0, 16.0),
              memory=(16384, 98304), nonpreemptible=True,
              secrets=[modal.Secret.from_name(HF_SECRET)] if HF_SECRET else [])
def build(tag: str, registry: str, only: str, scale: float, seed: int, workers: int) -> list[str]:
    """Run the builder into /packs/<tag> (emptied first); return the files written."""
    out = f"{PACKS}/{tag}"
    shutil.rmtree(out, ignore_errors=True)
    cmd = [sys.executable, "/root/scripts/build_packs.py", "--registry", registry, "--out", out,
           "--scale", str(scale), "--seed", str(seed), "--workers", str(workers),
           "--cache", f"{PACKS}/.cache"]
    if only:
        cmd += ["--only", only]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    with open(f"{out}/DONE", "w") as f:  # a fetch takes only finished builds
        f.write("ok\n")
    packs_vol.commit()
    return _files(out)


def _files(root: str) -> list[str]:
    return sorted(os.path.relpath(os.path.join(d, f), root).replace(os.sep, "/")
                  for d, _, files in os.walk(root) for f in files if f != "DONE")


@app.local_entrypoint()
def main(registry: str = "configs/packs.yaml", only: str = "", scale: float = 1.0,
         seed: int = 1234, workers: int = 12, out: str = "packs", tag: str = "", fetch: bool = False):
    tag = tag or f"scale-{scale:g}-seed-{seed}" + (f"-{only.replace(',', '+')}" if only else "")
    if fetch:
        try:
            entries = packs_vol.listdir(tag, recursive=True)
        except modal.exception.NotFoundError:
            entries = []
        listing = {e.path.removeprefix(f"{tag}/") for e in entries
                   if e.type == modal.volume.FileEntryType.FILE}
        if "DONE" not in listing:
            raise SystemExit(f"no finished build under tag {tag!r} on the volume")
        files = sorted(listing - {"DONE"})
    else:
        if only:
            workers = min(workers, len([x for x in only.split(",") if x.strip()]))
        # spawn, not remote: the call then outlives this client (sleep, lost connection)
        call = build.spawn(tag, "/root/configs/" + os.path.basename(registry), only, scale, seed, workers)
        print(f"build {call.object_id} running; if this client stops, fetch it later with "
              f"--fetch --tag {tag}", flush=True)
        files = call.get()
    os.makedirs(out, exist_ok=True)
    for i, rel in enumerate(files):
        dest = os.path.join(out, rel)
        os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
        with open(dest + ".part", "wb") as f:
            f.writelines(packs_vol.read_file(f"{tag}/{rel}"))
        os.replace(dest + ".part", dest)
        if (i + 1) % 500 == 0:
            print(f"downloaded {i + 1}/{len(files)} files", flush=True)
    print(f"{len(files)} files in {out} (volume tg-packs, folder {tag})", flush=True)
