"""Earlier stages' results inside a Krater job.

A job form's "Inputs from this project" entry job:<id>/checkpoints/ copies that job's checkpoint files
to KRATER_INPUT_DIR/jobs/<id>/checkpoints/ before the command starts. scripts/cluster_job.sh keeps its
state in KRATER_CHECKPOINT_DIR/state, so stage A's layers arrive as .../checkpoints/state/layer_*.pt,
stage B's as .../checkpoints/state/e2e/, stage D's as .../checkpoints/state/polish/ and the long-text
rows built by the first job as .../checkpoints/long/. Stage C on one machine leaves
.../checkpoints/state/pipeline/; on a cluster every machine leaves .../checkpoints/step-<n>/ with its
own layers, and only machine 1 holds the whole model, once gathered (find_pipeline puts a stopped
run's model together from all machines' folders instead).

    python -m tg.krater /krater/inputs     # prints what it finds, as JSON
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import shutil
import sys

KINDS = ("latent", "e2e", "polish", "long")  # stage A's folder, B's, D's, the long-text rows
PROGRESS = ("stream_key", "step", "tokens", "epoch", "cursor", "chunk_done", "files", "long_epoch_base")
RESUME_KEYS = (*PROGRESS, "end_tokens", "decay_from", "decay_top", "last_eval_tokens", "best_eval")
LAYER = re.compile(r"layer_(\d{3})\.pt")


def log(msg: str) -> None:
    print(f"[tg.krater] {msg}", file=sys.stderr)


def read_meta(folder: str) -> dict | None:
    try:
        with open(os.path.join(folder, "pipeline_meta.json"), encoding="utf-8") as f:
            meta = json.load(f)
        int(meta["step"])
        return meta
    except (OSError, ValueError, KeyError, TypeError):
        return None


def gathered_step(folder: str) -> int | None:
    """The step of a finished, gathered stage C folder (DONE written, whole model, not mid-write)."""
    meta = read_meta(folder)
    if not (meta and os.path.isfile(os.path.join(folder, "DONE")) and os.path.isfile(os.path.join(folder, "final_norm.pt"))):
        return None
    return int(meta["step"]) if meta.get("gathered") and not meta.get("writing") else None


def finished_step(folder: str) -> int | None:
    """The step of a finished stage C step folder (step-<n> with DONE, not mid-write), gathered or not."""
    name = os.path.basename(os.path.normpath(folder))
    meta = read_meta(folder)
    if not (meta and re.fullmatch(r"step-[1-9]\d*|step-0", name) and os.path.isfile(os.path.join(folder, "DONE"))):
        return None
    return int(meta["step"]) if not meta.get("writing") and int(meta["step"]) == int(name[5:]) else None


def same_files(pattern: str) -> str:
    """A hash of the files' names and bytes, to tell copies of one folder from different ones."""
    h = hashlib.sha256()
    for path in sorted(glob.glob(pattern)):
        h.update(os.path.basename(path).encode() + b"\0")
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 24), b""):
                h.update(block)
    return h.hexdigest()


def find_inputs(root: str, skip=()) -> dict[str, str]:
    """{kind: folder} for each of KINDS that one input job holds; kinds in skip are not looked for.
    A kind found in two jobs is an error: which one is meant can only be said by the job's settings
    (STAGE_A_DIR, STAGE_B_DIR, POLISH_DIR, LONG_DIR in scripts/cluster_job.sh). Stage C: find_pipeline."""
    found: dict[str, list[str]] = {k: [] for k in KINDS if k not in skip}
    for ck in sorted(glob.glob(os.path.join(glob.escape(root), "jobs", "*", "checkpoints"))):
        state = os.path.join(ck, "state")
        if "latent" in found and os.path.isfile(os.path.join(state, "layer_000.pt")):
            found["latent"].append(state)
        if "e2e" in found and os.path.isfile(os.path.join(state, "e2e", "layer_000.pt")):
            found["e2e"].append(os.path.join(state, "e2e"))
        polish = os.path.join(state, "polish")
        if "polish" in found and all(os.path.isfile(os.path.join(polish, f)) for f in ("layer_000.pt", "final_norm.pt")):
            found["polish"].append(polish)
        first_long = os.path.join(ck, "long", "long-00.jsonl")
        if "long" in found and os.path.isfile(first_long) and os.path.getsize(first_long) > 0:
            found["long"].append(os.path.dirname(first_long))
    out = {}
    for kind, folders in found.items():
        if kind == "long" and len({same_files(os.path.join(f, "long-*.jsonl")) for f in folders}) == 1:
            folders = folders[:1]  # the same rows, built once and passed on
        if len(folders) > 1:
            raise SystemExit(f"several inputs hold {kind}: {', '.join(folders)}; name one in the job's settings")
        if folders:
            out[kind] = folders[0]
    return out


def stage_c_folders(root: str) -> list[tuple[str, dict]]:
    """Every finished stage C folder among the inputs: the cluster machines' step folders and a
    one-machine run's state/pipeline (which has no DONE: its meta says whether it was mid-write)."""
    out = []
    for ck in sorted(glob.glob(os.path.join(glob.escape(root), "jobs", "*", "checkpoints"))):
        for folder in sorted(glob.glob(os.path.join(glob.escape(ck), "step-*"))):
            if finished_step(folder) is not None:
                out.append((folder, read_meta(folder)))
        one = os.path.join(ck, "state", "pipeline")
        meta = read_meta(one)
        if meta and not meta.get("writing"):
            out.append((one, meta))
    return out


def kept_step(root: str, step: int, expected: int, *, keep: bool = True) -> tuple[dict, dict[str, str]]:
    """Resolve an explicit pre-decay step from earlier jobs without duplicating tensors (keep=False:
    any whole step, KEEP or not)."""
    if not root or step < 1:
        raise SystemExit("continuation needs inputs and a positive pipeline.carry_step")
    wanted = {f"layer_{i:03d}.pt" for i in range(expected)} | {"final_norm.pt"}
    owners, gathered, progress = {}, {}, None
    marker = None
    pattern = os.path.join(glob.escape(root), "jobs", "*", "checkpoints", f"step-{step}")
    for folder in sorted(glob.glob(pattern)):
        marked = os.path.isfile(os.path.join(folder, "KEEP"))
        if marker is not None and marked != marker:
            raise SystemExit("continuation shards disagree on KEEP")
        marker = marked
        if finished_step(folder) != step or (keep and not marked):
            raise SystemExit(f"continuation requires {'KEEP and ' if keep else ''}DONE in {folder}")
        meta = read_meta(folder)
        if not meta or not meta.get("stream_key") or not meta.get("files") or not meta.get("tokens"):
            raise SystemExit(f"missing progress for continuation in {folder}")
        # A partial copy must never turn an in-decay restart into a plateau restart.
        if progress is not None and any(meta.get(k) != progress.get(k) for k in RESUME_KEYS):
            raise SystemExit("continuation inputs have different progress or file lists")
        progress = meta
        # A gather strips remote latents. Prefer each owner's own data.
        index = gathered if meta.get("gathered") else owners
        for name in sorted(os.listdir(folder)):
            if not (LAYER.fullmatch(name) or name == "final_norm.pt"):
                continue
            if name in index or name not in wanted or not os.path.getsize(os.path.join(folder, name)):
                raise SystemExit(f"duplicate, extra or empty continuation file: {name}")
            index[name] = folder
    sources = {**gathered, **owners}
    if progress is None or sources.keys() != wanted:
        raise SystemExit(f"missing continuation files at step {step}: {sorted(wanted - sources.keys())[:5]}")
    return progress, sources


def newest_step(root: str, expected: int) -> tuple[int, dict, dict[str, str], bool]:
    """The newest step whose saved folders among the inputs make one whole model, KEEP or not, for a
    run moved to a new cluster (another machine count): (step, progress, sources, kept before a decay).
    A step that a lost machine left unfinished or missing is passed over for the one before it."""
    pattern = os.path.join(glob.escape(root), "jobs", "*", "checkpoints", "step-*")
    steps = sorted({int(m.group(1)) for f in glob.glob(pattern)
                    if (m := re.fullmatch(r"step-([1-9][0-9]*)", os.path.basename(f)))}, reverse=True)
    why = "no step folders"
    for step in steps:
        try:
            progress, sources = kept_step(root, step, expected, keep=False)
        except SystemExit as e:
            why = f"step-{step}: {e}"
            continue
        # kept_step checked that every folder has the same marker.
        kept = os.path.isfile(os.path.join(sources["final_norm.pt"], "KEEP"))
        return step, progress, sources, kept
    raise SystemExit(f"no whole saved stage C step among the continuation inputs ({why})")


def find_pipeline(root: str, dest: str, expected: int | None = None) -> tuple[str | None, bool]:
    """Stage C's newest whole model among the inputs, and whether any stage C folder is there at all.

    Folders of one step of one run (the same progress in their metadata) are taken together: when
    they hold every layer from layer_000 on once and the final norm (and `expected` layers if
    given), they are the model at that step. A single folder holding all of it is returned as it
    is; otherwise the files are linked (or copied) into dest/step-<n>, so a run stopped before it
    gathered, on machines that are gone, still yields its last step. Two runs among the inputs are
    an error: PIPELINE_DIR has to say which."""
    folders = stage_c_folders(root)
    groups: dict[str, list[tuple[str, dict]]] = {}
    manifests = {}
    for folder, meta in folders:
        # A glob in stream_key can resolve to different generation jobs. Rank 0
        # publishes its ordered list on every machine. Never join different lists.
        key = (meta.get("stream_key"), meta["step"])
        if manifests.setdefault(key, meta.get("files")) != meta.get("files"):
            raise SystemExit("stage C folders disagree on the generated files for one step; select one run")
        groups.setdefault(json.dumps([meta.get(k) for k in PROGRESS], sort_keys=True), []).append((folder, meta))
    whole = []
    for members in groups.values():
        files: dict[str, str] = {}
        for folder, _ in members:
            for name in sorted(os.listdir(folder)):
                if (LAYER.fullmatch(name) or name == "final_norm.pt") and name not in files:
                    files[name] = os.path.join(folder, name)
        layers = sorted(int(LAYER.fullmatch(n).group(1)) for n in files if LAYER.fullmatch(n))
        if "final_norm.pt" in files and layers and layers == list(range(len(layers))) and (
                expected is None or len(layers) == expected):
            whole.append((int(members[0][1]["step"]), members, files))
        else:
            missing = sorted(set(range((layers[-1] + 1) if layers else 0)) - set(layers))
            log(f"stage C step {members[0][1]['step']} in {', '.join(f for f, _ in members)} is incomplete"
                f" ({len(layers)} layers{', missing ' + str(missing[:8]) if missing else ''}"
                f"{'' if 'final_norm.pt' in files else ', no final norm'})")
    if not whole:
        return None, bool(folders)
    runs = {m[0][1].get("stream_key") for _, m, _ in whole}
    if len(runs) > 1:
        raise SystemExit("the inputs hold stage C of different runs; set PIPELINE_DIR to the one to use")
    step, members, files = max(whole, key=lambda w: w[0])
    newer = sorted({int(m[0][1]["step"]) for m in groups.values()} - {w[0] for w in whole})
    if newer and newer[-1] > step:
        log(f"stage C steps {newer} are newer but incomplete here; using step {step}")
    for folder, meta in members:
        if meta.get("gathered") is True and not meta.get("writing") and all(
                os.path.isfile(os.path.join(folder, name)) for name in files):
            log(f"stage C step {step} from {folder}")
            return folder, True
    owners = {}
    for folder, _ in members:
        for name in files:
            if os.path.isfile(os.path.join(folder, name)) and owners.setdefault(name, folder) != folder:
                raise SystemExit(f"ambiguous stage C step {step}: multiple partial folders supply {name}")
    out = os.path.join(dest, f"step-{step}")
    if os.path.isdir(out):
        shutil.rmtree(out)
    os.makedirs(out)
    for name, src in files.items():
        try:
            os.symlink(os.path.abspath(src), os.path.join(out, name))
        except OSError:
            shutil.copy2(src, os.path.join(out, name))
    meta = {**members[0][1], "writing": False, "gathered": True, "assembled_from": [f for f, _ in members]}
    with open(os.path.join(out, "pipeline_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f)
    with open(os.path.join(out, "DONE"), "w", encoding="utf-8"):
        pass
    log(f"stage C step {step} put together from {len(members)} folders in {out}")
    return out, True


if __name__ == "__main__":
    print(json.dumps(find_inputs(sys.argv[1] if len(sys.argv) > 1 else os.environ["KRATER_INPUT_DIR"]), indent=1))
