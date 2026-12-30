#!/usr/bin/env bash
# One stage of the training pipeline (tg.blockap, tg.e2eqp, tg.pipeline) as a Krater job.
#
#   STAGE=blockap ROWS_DIR=/data/selfgen scripts/cluster_job.sh
#   STAGE=e2eqp | STAGE=eval | STAGE=pipeline | STAGE=pipeline-eval | STAGE=polish | STAGE=export
#
# The teacher is downloaded into MODEL_DIR (safetensors, config and tokenizer only, resumable; in
# KRATER_SHARED_DIR/teacher when the machine's shared project folder holds at least 65 GB
# (KRATER_SHARED_GB), else /tmp/teacher). A Krater job that names the teacher in its Model field
# (unsloth/Muse-Glimmer-1.5-30B) gets it in KRATER_MODEL_DIR, maybe read-only, and nothing is downloaded.
# State lives in KRATER_CHECKPOINT_DIR/state (uploaded by Krater while the job runs, so a moved job
# resumes); STAGE=export copies the compact student (packed codes, scales, norms) and its evaluation to
# KRATER_OUTPUT_DIR/student. scripts/cluster_export.py turns that into a Hugging Face checkpoint on a
# machine with room for one. Generated rows come from ROWS_DIR, or from the Hugging Face dataset
# ROWS_REPO (downloaded into ROWS_DIR); in a Krater job without either, from an uploaded rows/ input,
# else from the generation jobs added as inputs (job:<id>/outputs/). ROWS_GLOB overrides all three. Long-text rows (tg.longtext: code repositories and books in
# the teacher's chat template, for long-context training) are built once into LONG_DIR, next to the
# state, so every stage and every resume reads the same ones; LONG_TEXT=0 trains without them.
# LONG_DOCS_PER_REPO (default 100: the smaller repositories whole, about 200M tokens of code) is how many stretches
# each repository gives; the held-out ones are those of a five-stretch build whatever the number. The
# PG-19 books pinned in tg/pg19_books.py (about 110M tokens) are added as well.
# STAGE_ARGS go to the stage's module, e.g. STAGE_ARGS="--layers 4 --set blockap.lr_weights=1e-4" for a
# short learning-rate trial in its own state folder. Each stage exits 0 when it is finished or was
# stopped cleanly.
#
# Stage B (and eval) can run on several machines at once: set NNODES, NODE_RANK (0 to NNODES-1),
# MASTER_ADDR (node 0's address) and MASTER_PORT on each, or let the cluster start one process per GPU
# with RANK, LOCAL_RANK, WORLD_SIZE, MASTER_ADDR and MASTER_PORT set. Only the scales and norms are
# averaged between machines (about 0.5 GB per step, seconds on 1GbE against steps of minutes). Every
# machine needs stage A's layers in its own STATE_DIR and the same rows at the same paths; the
# checkpoint is written by rank 0 and handed to ranks that lack it on resume. NCCL_SOCKET_IFNAME picks
# the network interface where a machine has several (stage C's gloo group follows it). Stage A
# belongs on one machine: its steps take about a second, and each would wait for gigabytes of
# gradients.
#
# Stage C (STAGE=pipeline) trains everything at once with the layers spread over every GPU of every
# machine (NNODES machines, ranks in machine order, as torchrun numbers them). It starts from stage B's
# output, or stage A's, in each machine's STATE_DIR; only rank 0's machine reads rows. If exact_checkpoints is enabled,
# each rank keeps its exact checkpoint (fp32 weights and AdamW moments, about 5.5 GB per layer, far more than the
# project's checkpoint store holds) in PIPE_CKPT_DIR: inside a Krater job /tmp/pipeline-ckpt, on the
# job's own disk (set Disk on the job form to hold two of them for the machine's layers); outside one
# STATE_DIR/pipeline-ckpt. The compact result (about 0.6 GB per layer with its int8 latents) goes to
# STATE_DIR/pipeline, from which a moved job continues with a fresh optimizer if its exact checkpoints
# are gone. At the end rank 0's machine also gathers every layer's codes and scales (about 0.12 GB per
# layer); after a stop, STAGE=pipeline-gather does that from the newest checkpoints.
#
# On a Krater cluster (KRATER_NODE_COUNT set) NNODES and NODE_RANK come from KRATER_NODE_COUNT and
# KRATER_NODE_RANK. Stage C's compact result is written on every machine as
# KRATER_CHECKPOINT_DIR/step-<step>/ with an empty DONE last (the newest two are kept), and a restarted
# cluster resumes from step-$KRATER_RESUME_STEP, or exactly from /tmp/pipeline-ckpt when enabled and every machine
# still has it. END_BY=2027-01-09T12:00:00Z makes stage C start its learning-rate decay in time to have
# the finished model saved by then, from its measured speed (pipeline.end_by, end_reserve_minutes). Stage A's and stage B's results come from KRATER_INPUT_DIR: add those jobs on the job
# form under Inputs from this project as job:<id>/checkpoints/ (or set STAGE_A_DIR and STAGE_B_DIR).
# Stage B and eval take stage A's layers from such an input when their own state has none.
# STAGE=polish and STAGE=export find stage C's gathered result the same way, from machine 1's
# job:<id>/checkpoints/ (or PIPELINE_DIR), and STAGE=export prefers stage D's (POLISH_DIR). STAGE=netprobe
# (same NNODES settings, a minute, no downloads) measures every hop's bandwidth the way stage C uses it
# and prices each wire setting on the slowest machine's link; run it before choosing pipeline.wire.
# STAGE=polish (stage D, on the machine that gathered stage C's result, or on several that each hold a copy
# of STATE_DIR/pipeline) tunes stage C's scales, norms and k_proj/v_proj once more at
# long context, codes frozen, into STATE_DIR/polish; with STAGE_ARGS=--eval-only before it, it evaluates
# stage C's result the same way, and STAGE=export takes the polished student unless EXPORT_FROM says otherwise.
set -euo pipefail

STAGE="${STAGE:?set STAGE to blockap, e2eqp, eval, pipeline, pipeline-eval, pipeline-gather, polish, netprobe or export}"
TG_DIR="${TG_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
if [ -z "${PYTHON:-}" ] && [ -x /opt/venv/bin/python ]; then PYTHON=/opt/venv/bin/python; fi
PYTHON="${PYTHON:-python3}"
CONFIG="${CONFIG:-$TG_DIR/configs/cluster.yaml}"
# the job's Model field: Krater has fetched the teacher already, maybe into a read-only folder
teacher_given=0
if [ -z "${MODEL_DIR:-}" ] && [ -n "${KRATER_MODEL_DIR:-}" ]; then
    MODEL_DIR="$KRATER_MODEL_DIR"
    teacher_given=1
fi
# a project folder kept between jobs saves downloading the 60 GB teacher for every stage, where it fits:
# Krater stops a job that fills it
shared_gb="${KRATER_SHARED_GB:-0}"
shared_gb="${shared_gb%%.*}"
if [ -z "${MODEL_DIR:-}" ] && [ -n "${KRATER_SHARED_DIR:-}" ] && [[ "$shared_gb" =~ ^[0-9]+$ ]] \
        && [ "$shared_gb" -ge 65 ]; then
    MODEL_DIR="$KRATER_SHARED_DIR/teacher"
fi
MODEL_DIR="${MODEL_DIR:-/tmp/teacher}"
TEACHER_REPO="${TEACHER_REPO:-unsloth/Muse-Glimmer-1.5-30B}"
NGPU="${NGPU:-$( (nvidia-smi -L 2>/dev/null || true) | wc -l)}"
[ "$NGPU" -ge 1 ] || NGPU=1
if [ -n "${KRATER_CHECKPOINT_DIR:-}" ]; then
    STATE_DIR="${STATE_DIR:-$KRATER_CHECKPOINT_DIR/state}"
    OUTPUT_DIR="${OUTPUT_DIR:-${KRATER_OUTPUT_DIR:?KRATER_CHECKPOINT_DIR is set but KRATER_OUTPUT_DIR is not}}"
fi
STATE_DIR="${STATE_DIR:?set STATE_DIR (or run inside a Krater job)}"
OUTPUT_DIR="${OUTPUT_DIR:-$STATE_DIR/output}"
rows_given="${ROWS_DIR:-}"
ROWS_DIR="${ROWS_DIR:-/tmp/rows}"
# the generated rows: every jsonl below ROWS_DIR; in a Krater job given neither ROWS_DIR nor ROWS_REPO,
# an uploaded rows/ input, else the generation jobs given as inputs (job:<id>/outputs/)
if [ -z "${ROWS_GLOB:-}" ]; then
    ROWS_GLOB="$ROWS_DIR/**/*.jsonl"
    if [ -z "$rows_given" ] && [ -z "${ROWS_REPO:-}" ] && [ -n "${KRATER_INPUT_DIR:-}" ]; then
        if [ -d "$KRATER_INPUT_DIR/rows" ]; then
            ROWS_GLOB="$KRATER_INPUT_DIR/rows/**/*.jsonl"
        else
            ROWS_GLOB="$KRATER_INPUT_DIR/jobs/*/outputs/**/*.jsonl"
        fi
    fi
fi
long_given="${LONG_DIR:-}"
LONG_DIR="${LONG_DIR:-$(dirname "$STATE_DIR")/long}"
LONG_TEXT="${LONG_TEXT:-1}"
if [ -n "${KRATER_CHECKPOINT_DIR:-}" ]; then
    PIPE_CKPT_DIR="${PIPE_CKPT_DIR:-/tmp/pipeline-ckpt}"
fi
PIPE_CKPT_DIR="${PIPE_CKPT_DIR:-$STATE_DIR/pipeline-ckpt}"
# a Krater cluster: this machine's number and the machine count (MASTER_ADDR and MASTER_PORT are set)
if [ -n "${KRATER_NODE_COUNT:-}" ]; then
    NNODES="${NNODES:-$KRATER_NODE_COUNT}"
    NODE_RANK="${NODE_RANK:-${KRATER_NODE_RANK:?KRATER_NODE_COUNT is set but KRATER_NODE_RANK is not}}"
fi
# there stage C writes step folders that Krater copies between machines and resumes from
step_root=""
case "$STAGE" in
    pipeline|pipeline-eval|pipeline-gather)
        if [ -n "${KRATER_NODE_COUNT:-}" ] && [ -n "${KRATER_CHECKPOINT_DIR:-}" ]; then
            step_root="$KRATER_CHECKPOINT_DIR"
        fi ;;
esac
log() { echo "[cluster_job $STAGE] $*"; }
mkdir -p "$STATE_DIR" "$OUTPUT_DIR" "$ROWS_DIR"
export PYTHONPATH="$TG_DIR${PYTHONPATH:+:$PYTHONPATH}"
# stage B allocates many differently sized blocks; this keeps fragmentation from costing a GB or two
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# when the cluster starts one process per GPU, each runs this script: the processes of a machine set
# up one at a time, and the later ones find the downloads and the long text done
if command -v flock >/dev/null 2>&1; then
    exec 9>"${SETUP_LOCK:-/tmp/tg-setup-$(id -u).lock}"
    flock 9
fi

if [ "$STAGE" != export ] && [ "$STAGE" != netprobe ]; then
    if [ "$teacher_given" = 1 ]; then
        log "teacher from the job's model in $MODEL_DIR"
        [ -f "$MODEL_DIR/config.json" ] || { log "$MODEL_DIR holds no config.json: name the teacher in Model"; exit 2; }
    else
        log "teacher $TEACHER_REPO -> $MODEL_DIR"
        "$PYTHON" - "$TEACHER_REPO" "$MODEL_DIR" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], local_dir=sys.argv[2],
                  allow_patterns=["*.safetensors", "*.json", "*.jinja", "tokenizer*", "*.model", "*.txt"])
PY
    fi
    # the pipeline's rank 0 reads every row and sends each step's to the others: other machines skip them
    rows_here=1
    case "$STAGE" in
        pipeline|pipeline-eval|pipeline-gather) [ "${RANK:-${NODE_RANK:-0}}" = 0 ] || rows_here=0 ;;
    esac
    if [ -n "${ROWS_REPO:-}" ] && [ "$rows_here" = 1 ]; then
        log "rows $ROWS_REPO -> $ROWS_DIR"
        "$PYTHON" - "$ROWS_REPO" "$ROWS_DIR" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], repo_type="dataset", local_dir=sys.argv[2], allow_patterns=["*.jsonl"])
PY
    fi
    # the long-text rows are built once, by the first job, and later jobs take them from its checkpoints:
    # a machine that built them again could skip a source that failed to download and train on
    # other documents at the same cursor
    if [ "$LONG_TEXT" != 0 ] && [ -z "$long_given" ] && [ -d "${KRATER_INPUT_DIR:-/nonexistent}/jobs" ]; then
        found_long=$("$PYTHON" - "$KRATER_INPUT_DIR" <<'PY' | tr -d '\r'
import sys
from tg.krater import find_inputs
print(find_inputs(sys.argv[1], skip={"latent", "e2e", "polish"}).get("long", ""))
PY
        )
        if [ -n "$found_long" ]; then
            LONG_DIR="$found_long"
            long_given=1
            log "long text from $LONG_DIR"
        fi
    fi
    if [ "$LONG_TEXT" != 0 ] && [ "$rows_here" = 1 ] && [ -z "$long_given" ]; then
        log "long text -> $LONG_DIR"
        "$PYTHON" -m tg.longtext --model "$MODEL_DIR" --out "$LONG_DIR" --docs-per-repo "${LONG_DOCS_PER_REPO:-100}" \
                $([ "${LONG_ALLOW_MISSING:-0}" != 0 ] && echo --allow-missing) || {
            log "long text failed; run again, set LONG_ALLOW_MISSING=1 (one machine), or LONG_TEXT=0 on every node"; exit 2;
        }
    fi
fi

# a long-text folder that was named or found must hold the rows: never train without them silently
if [ "$LONG_TEXT" != 0 ] && [ -n "$long_given" ] && [ ! -s "$LONG_DIR/long-00.jsonl" ]; then
    log "no long-00.jsonl in $LONG_DIR (set LONG_TEXT=0 to train without long text)"; exit 2
fi
run_cfg="$STATE_DIR/cluster-run.yaml"  # per state folder, so trials side by side never share one
long_rows=""
[ "$LONG_TEXT" != 0 ] && [ -s "$LONG_DIR/long-00.jsonl" ] && long_rows="$LONG_DIR/long-*.jsonl"
"$PYTHON" - "$CONFIG" "$run_cfg" "$MODEL_DIR" "$STATE_DIR" "$ROWS_GLOB" "$long_rows" "$PIPE_CKPT_DIR" \
        "$STAGE" "$step_root" <<'PY'
import os
import sys
import yaml
src, dst, teacher, state, rows, long_rows, ckpt, job_stage, step_root = sys.argv[1:]
with open(src, encoding="utf-8") as f:
    cfg = yaml.safe_load(f)
cfg.setdefault("paths", {}).update(teacher=teacher, state=state)
for stage in ("blockap", "e2eqp"):
    cfg.setdefault(stage, {})["data"] = rows
    if long_rows:
        cfg[stage]["long_data"] = long_rows
cfg.setdefault("pipeline", {})["data"] = rows
if long_rows:
    cfg["pipeline"]["long_data"] = long_rows
cfg["pipeline"]["ckpt_dir"] = ckpt
if os.environ.get("END_BY"):
    cfg["pipeline"]["end_by"] = os.environ["END_BY"]  # stage C: start the decay so it ends by then
if step_root:
    resume = os.environ.get("KRATER_RESUME_STEP", "")
    cfg["pipeline"].update(step_root=step_root, resume_step=int(resume) if resume else None)
# earlier stages' results: named in the job's settings, else found among the job's inputs (only the
# ones this stage uses, so an unrelated input cannot make the choice ambiguous)
given = {kind: os.environ[var] for kind, var in (("latent", "STAGE_A_DIR"), ("e2e", "STAGE_B_DIR"),
                                                 ("pipeline", "PIPELINE_DIR"), ("polish", "POLISH_DIR"))
         if os.environ.get(var)}
step_name = os.path.basename(os.path.normpath(given.get("pipeline", "")))
if step_name.startswith("step-"):
    from tg.krater import finished_step
    if finished_step(given["pipeline"]) is None:
        raise SystemExit(f"PIPELINE_DIR={given['pipeline']} is a step folder without DONE, or still being written")
inputs = os.environ.get("KRATER_INPUT_DIR", "")
if not os.path.isdir(os.path.join(inputs or "/nonexistent", "jobs")):
    inputs = ""
explicit = job_stage == "export" and os.environ.get("EXPORT_FROM")
uses = {"e2eqp": {"latent"}, "eval": {"latent", "e2e"}, "pipeline": {"latent", "e2e"},
        "pipeline-eval": {"latent", "e2e"}, "pipeline-gather": {"latent", "e2e"}, "polish": {"pipeline"},
        "export": set() if explicit else {"polish", "pipeline", "e2e", "latent"}}.get(job_stage, set())
if inputs:
    from tg.krater import KINDS, find_inputs, find_pipeline
    given.update(find_inputs(inputs, skip=set(given) | (set(KINDS) - uses)))
    if "pipeline" in uses and "pipeline" not in given:
        expected = os.environ.get("EXPECTED_LAYERS")
        if not expected and os.path.isfile(os.path.join(teacher, "config.json")):
            import json
            with open(os.path.join(teacher, "config.json"), encoding="utf-8") as f:
                tc = json.load(f)
            expected = (tc.get("text_config") or tc).get("num_hidden_layers")
        found, any_c = find_pipeline(inputs, os.path.join(os.path.dirname(ckpt), "pipeline-assembled"),
                                     int(expected) if expected else None)
        if found:
            given["pipeline"] = found
        elif any_c and (job_stage == "polish" or not (
                "polish" in given or os.path.isfile(os.path.join(state, "polish", "final_norm.pt")))):
            raise SystemExit("stage C's inputs hold no whole model at any step (see above); add every machine's "
                             "checkpoints of that job, or set PIPELINE_DIR")
own_a = os.path.isfile(os.path.join(state, "layer_000.pt"))
own_b = os.path.isfile(os.path.join(state, "e2e", "layer_000.pt"))
if job_stage in ("pipeline", "pipeline-eval", "pipeline-gather"):
    if "latent" in given:
        cfg["pipeline"]["latent"] = given["latent"]
    if "e2e" in given:
        cfg["paths"]["e2e"] = given["e2e"]
if job_stage in ("e2eqp", "eval") and not own_a and "latent" in given:
    # stage A's layers from another job; stage B still writes into this job's own state folder
    cfg["paths"].update(state=given["latent"], e2e=os.path.join(state, "e2e"))
if job_stage == "eval" and not own_b and "e2e" in given:
    cfg["paths"]["e2e"] = given["e2e"]  # stage B's result from another job; evaluating does not write there
if job_stage in ("polish", "export") and "pipeline" in given:
    cfg["paths"]["pipeline"] = given["pipeline"]
cfg["inputs"] = given  # for the export below
for kind in sorted(given):
    print(f"[cluster_job {job_stage}] {kind} from {given[kind]}", file=sys.stderr)
tmp = f"{dst}.{os.getpid()}.tmp"
with open(tmp, "w", encoding="utf-8") as f:
    yaml.safe_dump(cfg, f)
os.replace(tmp, dst)
PY
if command -v flock >/dev/null 2>&1; then
    flock -u 9
    exec 9>&-
fi

# stage C also moves whole files over a gloo group, which picks its interface on its own
if [ -n "${NCCL_SOCKET_IFNAME:-}" ] && [ -z "${GLOO_SOCKET_IFNAME:-}" ]; then
    # Gloo needs a real device name. An NCCL exclusion or prefix is not one.
    nic="${NCCL_SOCKET_IFNAME#=}"
    if [[ "$nic" =~ ^[[:alnum:]_.:-]+$ ]] && [ -d "/sys/class/net/$nic" ]; then
        export GLOO_SOCKET_IFNAME="$nic"
    fi
fi

# torchrun defaults OMP_NUM_THREADS=1 when unset, which starves CPU AdamW on multi-billion-param
# pipeline stages; use up to 6 threads per GPU while leaving headroom for Gloo/OS threads.
if [ -z "${OMP_NUM_THREADS:-}" ]; then
    ncpu=$(nproc 2>/dev/null || echo 4)
    omp=$((ncpu / NGPU))
    [ "$omp" -gt 6 ] && omp=6
    [ "$omp" -lt 1 ] && omp=1
    export OMP_NUM_THREADS="$omp"
fi

# torchrun passes a SIGTERM on to the ranks but kills them 30 seconds later by default; the ranks
# need most of the cluster's grace (3.5 minutes) to finish the step under way and save
export TORCH_ELASTIC_SHUTDOWN_TIMEOUT="${TORCH_ELASTIC_SHUTDOWN_TIMEOUT:-200}"

# one process per GPU: the cluster's own (RANK, LOCAL_RANK and WORLD_SIZE set), or torchrun's
launch() {
    if [ -n "${RANK:-}" ] && [ -n "${LOCAL_RANK:-}" ] && [ -n "${WORLD_SIZE:-}" ]; then
        exec "$PYTHON" -m "$@"
    fi
    if [ "${NNODES:-1}" -gt 1 ]; then
        [ "$STAGE" = blockap ] && log "stage A on $NNODES machines: every step waits for the layer's gradients"
        exec "$PYTHON" -m torch.distributed.run --nnodes="$NNODES" --node_rank="${NODE_RANK:?set NODE_RANK}" \
            --master_addr="${MASTER_ADDR:?set MASTER_ADDR to node 0}" --master_port="${MASTER_PORT:-29500}" \
            --nproc_per_node="$NGPU" -m "$@"
    fi
    exec "$PYTHON" -m torch.distributed.run --standalone --nproc_per_node="$NGPU" -m "$@"
}

case "$STAGE" in
    blockap) launch tg.blockap --config "$run_cfg" ${STAGE_ARGS:-} ;;
    e2eqp) launch tg.e2eqp --config "$run_cfg" ${STAGE_ARGS:-} ;;
    eval) launch tg.e2eqp --config "$run_cfg" --eval-only ${STAGE_ARGS:-} ;;
    pipeline) launch tg.pipeline --config "$run_cfg" ${STAGE_ARGS:-} ;;
    pipeline-eval) launch tg.pipeline --config "$run_cfg" --eval-only ${STAGE_ARGS:-} ;;
    pipeline-gather) launch tg.pipeline --config "$run_cfg" --gather ${STAGE_ARGS:-} ;;
    # stage D: stage C's scales, norms and k_proj/v_proj at long context, codes frozen (config: polish:);
    # STAGE_ARGS=--eval-only before it measures stage C's result on the same evaluation
    polish) launch tg.e2eqp --config "$run_cfg" --polish ${STAGE_ARGS:-} ;;
    netprobe) launch tg.netprobe ${STAGE_ARGS:-} ;;
    export)
        # EXPORT_FROM=<folder> exports that folder as it is (stage A's is STATE_DIR itself, with no final
        # norm: the teacher's applies); otherwise the latest stage that finished: D (polish), C (its folder
        # holds the whole model only once gathered, with the last rank's final norm), B, A
        if [ -n "${EXPORT_FROM:-}" ]; then
            src="$EXPORT_FROM"
            [ -f "$src/layer_000.pt" ] || { log "EXPORT_FROM=$src holds no layer_000.pt"; exit 2; }
        else
            # this job's own folders first, then the earlier jobs given as inputs
            mapfile -t given < <("$PYTHON" - "$run_cfg" <<'PY' | tr -d '\r'
import sys
import yaml
with open(sys.argv[1], encoding="utf-8") as f:
    inputs = yaml.safe_load(f).get("inputs") or {}
for kind in ("polish", "pipeline", "e2e", "latent"):
    print(inputs.get(kind) or "")
PY
            )
            pipe_src="${given[1]:-$STATE_DIR/pipeline}"
            src=""
            for cand in "$STATE_DIR/polish" "${given[0]}" "$STATE_DIR/pipeline" "${given[1]}"; do
                if [ -n "$cand" ] && [ -f "$cand/final_norm.pt" ]; then src="$cand"; break; fi
            done
            for cand in "$STATE_DIR/e2e" "${given[2]}" "$STATE_DIR" "${given[3]}"; do
                if [ -z "$src" ] && [ -n "$cand" ] && [ -f "$cand/layer_000.pt" ]; then src="$cand"; fi
            done
            src="${src:-$STATE_DIR}"
            # stage A's folder has no final norm: the teacher's applies
            [ -n "${given[3]}" ] && [ "$src" = "${given[3]}" ] && EXPORT_STAGE_A=1
        fi
        # A previous export's final norm, metrics or extra layers must never enter a new export.
        dst="$OUTPUT_DIR/student"
        [ ! -e "$dst" ] || { log "$dst already exists; choose a fresh OUTPUT_DIR"; exit 2; }
        expected="${EXPECTED_LAYERS:-52}"
        [[ "$expected" =~ ^[1-9][0-9]*$ ]] || { log "invalid EXPECTED_LAYERS"; exit 2; }
        for ((i=0; i<expected; i++)); do
            printf -v layer 'layer_%03d.pt' "$i"
            [ -s "$src/$layer" ] || { log "missing or empty $src/$layer"; exit 2; }
        done
        layers=("$src"/layer_*.pt)
        [ "${#layers[@]}" -eq "$expected" ] || { log "unexpected layer count in $src"; exit 2; }
        if [ ! "$src" -ef "$STATE_DIR" ] && [ ! -s "$src/final_norm.pt" ] && [ "${EXPORT_STAGE_A:-0}" != 1 ]; then
            log "missing final norm in $src (set EXPORT_STAGE_A=1 for a separate A folder)"; exit 2
        fi
        # A previous gather may still supply a norm and remote layers after a local save.
        score="$src/eval.json"
        if [ -e "$src/pipeline_meta.json" ] || [ "$src" -ef "$STATE_DIR/pipeline" ] || [ "$src" -ef "${pipe_src:-/nonexistent}" ]; then
            current=$("$PYTHON" - "$src" <<'PY'
import json
import os
import sys
from tg.stream import check_gather
src = sys.argv[1]
meta = check_gather(src, required=True)
path = os.path.join(src, "eval.json")
if os.path.isfile(path):
    with open(path, encoding="utf-8") as f:
        print(int(json.load(f).get("pipeline_step") == meta["step"]))
PY
            ) || exit 2
            [ "$current" = 1 ] || score=""
        fi
        tmp=$(mktemp -d "$OUTPUT_DIR/.student-XXXXXXXX")
        log "copying the student from $src"
        for f in "$src"/layer_*.pt "$src"/final_norm.pt "$score" "$src"/pipeline_meta.json "$STATE_DIR"/layer_*.json "$run_cfg"; do
            [ -f "$f" ] && cp "$f" "$tmp/"
        done
        mv -T "$tmp" "$dst"
        log "done: $(ls "$OUTPUT_DIR/student" | wc -l) files in $OUTPUT_DIR/student" ;;
    *) log "unknown STAGE $STAGE"; exit 2 ;;
esac
