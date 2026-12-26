#!/usr/bin/env bash
# One stage of the training pipeline (tg.blockap, tg.e2eqp, tg.pipeline) as a Krater job.
#
#   STAGE=blockap ROWS_DIR=/data/selfgen scripts/cluster_job.sh
#   STAGE=e2eqp | STAGE=eval | STAGE=pipeline | STAGE=pipeline-eval | STAGE=polish | STAGE=export
#
# The teacher is downloaded into MODEL_DIR (safetensors, config and tokenizer only, resumable; in
# KRATER_SHARED_DIR/teacher when the machine has a shared project folder, else /tmp/teacher).
# State lives in KRATER_CHECKPOINT_DIR/state (uploaded by Krater while the job runs, so a moved job
# resumes); STAGE=export copies the compact student (packed codes, scales, norms) and its evaluation to
# KRATER_OUTPUT_DIR/student. scripts/cluster_export.py turns that into a Hugging Face checkpoint on a
# machine with room for one. Generated rows come from ROWS_DIR, or from the Hugging Face dataset
# ROWS_REPO (downloaded into ROWS_DIR). Long-text rows (tg.longtext: code repositories and books in
# the teacher's chat template, for long-context training) are built once into LONG_DIR, next to the
# state, so every stage and every resume reads the same ones; LONG_TEXT=0 trains without them.
# LONG_DOCS_PER_REPO (default 20) is how many stretches each repository gives; the held-out ones are
# those of a five-stretch build whatever the number.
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
# output, or stage A's, in each machine's STATE_DIR; only rank 0's machine reads rows. Each rank keeps
# its exact checkpoint (fp32 weights and AdamW moments, about 5.5 GB per layer, far more than the
# project's checkpoint store holds) in PIPE_CKPT_DIR: inside a Krater job KRATER_SHARED_DIR/pipeline-ckpt,
# which survives between jobs on the same machine, else /tmp/pipeline-ckpt; outside one
# STATE_DIR/pipeline-ckpt. The compact result (about 0.6 GB per layer with its int8 latents) goes to
# STATE_DIR/pipeline, from which a moved job continues with a fresh optimizer if its exact checkpoints
# are gone. At the end rank 0's machine also gathers every layer's codes and scales (about 0.12 GB per
# layer); after a stop, STAGE=pipeline-gather does that from the newest checkpoints. STAGE=netprobe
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
# a project folder kept between jobs saves downloading the 60 GB teacher for every stage
MODEL_DIR="${MODEL_DIR:-${KRATER_SHARED_DIR:+$KRATER_SHARED_DIR/teacher}}"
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
ROWS_DIR="${ROWS_DIR:-/tmp/rows}"
LONG_DIR="${LONG_DIR:-$(dirname "$STATE_DIR")/long}"
LONG_TEXT="${LONG_TEXT:-1}"
if [ -n "${KRATER_CHECKPOINT_DIR:-}" ]; then
    PIPE_CKPT_DIR="${PIPE_CKPT_DIR:-${KRATER_SHARED_DIR:-/tmp}/pipeline-ckpt}"
fi
PIPE_CKPT_DIR="${PIPE_CKPT_DIR:-$STATE_DIR/pipeline-ckpt}"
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
    log "teacher $TEACHER_REPO -> $MODEL_DIR"
    "$PYTHON" - "$TEACHER_REPO" "$MODEL_DIR" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], local_dir=sys.argv[2],
                  allow_patterns=["*.safetensors", "*.json", "*.jinja", "tokenizer*", "*.model", "*.txt"])
PY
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
    if [ "$LONG_TEXT" != 0 ] && [ "$rows_here" = 1 ]; then
        log "long text -> $LONG_DIR"
        "$PYTHON" -m tg.longtext --model "$MODEL_DIR" --out "$LONG_DIR" --docs-per-repo "${LONG_DOCS_PER_REPO:-20}" || {
            log "long text failed; fix the input or explicitly set LONG_TEXT=0 on every node"; exit 2;
        }
    fi
fi

run_cfg="$STATE_DIR/cluster-run.yaml"  # per state folder, so trials side by side never share one
long_rows=""
[ "$LONG_TEXT" != 0 ] && [ -s "$LONG_DIR/long-00.jsonl" ] && long_rows="$LONG_DIR/long-*.jsonl"
"$PYTHON" - "$CONFIG" "$run_cfg" "$MODEL_DIR" "$STATE_DIR" "$ROWS_DIR" "$long_rows" "$PIPE_CKPT_DIR" <<'PY'
import os
import sys
import yaml
src, dst, teacher, state, rows, long_rows, ckpt = sys.argv[1:]
with open(src, encoding="utf-8") as f:
    cfg = yaml.safe_load(f)
cfg.setdefault("paths", {}).update(teacher=teacher, state=state)
for stage in ("blockap", "e2eqp"):
    cfg.setdefault(stage, {})["data"] = f"{rows}/**/*.jsonl"  # every jsonl below ROWS_DIR
    if long_rows:
        cfg[stage]["long_data"] = long_rows
cfg.setdefault("pipeline", {})["data"] = f"{rows}/**/*.jsonl"
if long_rows:
    cfg["pipeline"]["long_data"] = long_rows
cfg["pipeline"]["ckpt_dir"] = ckpt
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
            src="$STATE_DIR/polish"
            [ -f "$src/final_norm.pt" ] || src="$STATE_DIR/pipeline"
            [ -f "$src/final_norm.pt" ] || src="$STATE_DIR/e2e"
            [ -f "$src/layer_000.pt" ] || src="$STATE_DIR"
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
        if [ -e "$src/pipeline_meta.json" ] || [ "$src" -ef "$STATE_DIR/pipeline" ]; then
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
