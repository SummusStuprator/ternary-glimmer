"""Earlier stages' results inside a Krater job.

A job form's "Inputs from this project" entry job:<id>/checkpoints/ copies that job's checkpoint files
to KRATER_INPUT_DIR/jobs/<id>/checkpoints/ before the command starts. scripts/cluster_job.sh keeps its
state in KRATER_CHECKPOINT_DIR/state, so stage A's layers arrive as .../checkpoints/state/layer_*.pt,
stage B's as .../checkpoints/state/e2e/, stage C's (on a cluster) as .../checkpoints/step-<n>/,
of which only rank 0's machine holds the gathered model, and stage D's as .../checkpoints/state/polish/.

    python -m tg.krater /krater/inputs     # prints what it finds, as JSON
"""
from __future__ import annotations

import glob
import json
import os
import sys

KINDS = ("latent", "e2e", "pipeline", "polish")  # stage A's folder, B's, C's gathered step, D's


def gathered_step(folder: str) -> int | None:
    """The step of a finished, gathered stage C folder (DONE written, whole model, not mid-write)."""
    meta_path = os.path.join(folder, "pipeline_meta.json")
    if not (os.path.isfile(os.path.join(folder, "DONE")) and os.path.isfile(meta_path)
            and os.path.isfile(os.path.join(folder, "final_norm.pt"))):
        return None
    try:
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        return int(meta["step"]) if meta.get("gathered") and not meta.get("writing") else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def find_inputs(root: str, skip=()) -> dict[str, str]:
    """{kind: folder} for each of KINDS that one input job holds; kinds in skip are not looked for.
    A kind found in two jobs is an error: which one is meant can only be said by the job's settings
    (STAGE_A_DIR, STAGE_B_DIR, PIPELINE_DIR, POLISH_DIR in scripts/cluster_job.sh)."""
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
        if "pipeline" in found:
            steps = {}
            for name in os.listdir(ck):
                num = name[5:] if name.startswith("step-") else ""
                if num.isdigit() and (s := gathered_step(os.path.join(ck, name))) is not None:
                    steps[s] = os.path.join(ck, name)
            if steps:
                found["pipeline"].append(steps[max(steps)])
    out = {}
    for kind, folders in found.items():
        if len(folders) > 1:
            raise SystemExit(f"several inputs hold {kind}: {', '.join(folders)}; name one in the job's settings")
        if folders:
            out[kind] = folders[0]
    return out


if __name__ == "__main__":
    print(json.dumps(find_inputs(sys.argv[1] if len(sys.argv) > 1 else os.environ["KRATER_INPUT_DIR"]), indent=1))
