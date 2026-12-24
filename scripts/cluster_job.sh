#!/usr/bin/env bash
# One stage of the single-machine training pipeline (tg.blockap, tg.e2eqp) as a Krater job.
#
#   STAGE=blockap ROWS_DIR=/data/selfgen scripts/cluster_job.sh
#   STAGE=e2eqp | STAGE=eval | STAGE=export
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
# STAGE_ARGS go to the stage's module, e.g. STAGE_ARGS="--layers 4 --set blockap.lr_weights=1e-4" for a
# short learning-rate trial in its own state folder. Each stage exits 0 when it is finished or was
# stopped cleanly.
set -euo pipefail

STAGE="${STAGE:?set STAGE to blockap, e2eqp, eval or export}"
TG_DIR="${TG_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
if [ -z "${PYTHON:-}" ] && [ -x /opt/venv/bin/python ]; then PYTHON=/opt/venv/bin/python; fi
PYTHON="${PYTHON:-python3}"
CONFIG="${CONFIG:-$TG_DIR/configs/cluster.yaml}"
# a project folder kept between jobs saves downloading the 60 GB teacher for every stage
MODEL_DIR="${MODEL_DIR:-${KRATER_SHARED_DIR:+$KRATER_SHARED_DIR/teacher}}"
MODEL_DIR="${MODEL_DIR:-/tmp/teacher}"
TEACHER_REPO="${TEACHER_REPO:-unsloth/Muse-Glimmer-1.5-30B}"
NGPU="${NGPU:-$(nvidia-smi -L 2>/dev/null | wc -l || echo 1)}"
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
log() { echo "[cluster_job $STAGE] $*"; }
mkdir -p "$STATE_DIR" "$OUTPUT_DIR" "$ROWS_DIR"
export PYTHONPATH="$TG_DIR${PYTHONPATH:+:$PYTHONPATH}"
# stage B allocates many differently sized blocks; this keeps fragmentation from costing a GB or two
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

if [ "$STAGE" != export ]; then
    log "teacher $TEACHER_REPO -> $MODEL_DIR"
    "$PYTHON" - "$TEACHER_REPO" "$MODEL_DIR" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], local_dir=sys.argv[2],
                  allow_patterns=["*.safetensors", "*.json", "*.jinja", "tokenizer*", "*.model", "*.txt"])
PY
    if [ -n "${ROWS_REPO:-}" ]; then
        log "rows $ROWS_REPO -> $ROWS_DIR"
        "$PYTHON" - "$ROWS_REPO" "$ROWS_DIR" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], repo_type="dataset", local_dir=sys.argv[2], allow_patterns=["*.jsonl"])
PY
    fi
    if [ "$LONG_TEXT" != 0 ]; then
        log "long text -> $LONG_DIR"
        "$PYTHON" -m tg.longtext --model "$MODEL_DIR" --out "$LONG_DIR" || log "long text not built; training without it"
    fi
fi

run_cfg="$STATE_DIR/../cluster-run.yaml"
long_rows=""
[ "$LONG_TEXT" != 0 ] && [ -f "$LONG_DIR/long-00.jsonl" ] && long_rows="$LONG_DIR/long-*.jsonl"
"$PYTHON" - "$CONFIG" "$run_cfg" "$MODEL_DIR" "$STATE_DIR" "$ROWS_DIR" "$long_rows" <<'PY'
import sys
import yaml
src, dst, teacher, state, rows, long_rows = sys.argv[1:]
with open(src, encoding="utf-8") as f:
    cfg = yaml.safe_load(f)
cfg.setdefault("paths", {}).update(teacher=teacher, state=state)
for stage in ("blockap", "e2eqp"):
    cfg.setdefault(stage, {})["data"] = f"{rows}/**/*.jsonl"  # every jsonl below ROWS_DIR
    if long_rows:
        cfg[stage]["long_data"] = long_rows
with open(dst, "w", encoding="utf-8") as f:
    yaml.safe_dump(cfg, f)
PY

case "$STAGE" in
    blockap) exec "$PYTHON" -m torch.distributed.run --standalone --nproc_per_node="$NGPU" -m tg.blockap --config "$run_cfg" ${STAGE_ARGS:-} ;;
    e2eqp) exec "$PYTHON" -m torch.distributed.run --standalone --nproc_per_node="$NGPU" -m tg.e2eqp --config "$run_cfg" ${STAGE_ARGS:-} ;;
    eval) exec "$PYTHON" -m torch.distributed.run --standalone --nproc_per_node="$NGPU" -m tg.e2eqp --config "$run_cfg" --eval-only ${STAGE_ARGS:-} ;;
    export)
        src="$STATE_DIR/e2e"
        [ -f "$src/layer_000.pt" ] || src="$STATE_DIR"
        mkdir -p "$OUTPUT_DIR/student"
        log "copying the student from $src"
        for f in "$src"/layer_*.pt "$src"/final_norm.pt "$src"/eval.json "$STATE_DIR"/layer_*.json "$run_cfg"; do
            [ -f "$f" ] && cp "$f" "$OUTPUT_DIR/student/"
        done
        log "done: $(ls "$OUTPUT_DIR/student" | wc -l) files in $OUTPUT_DIR/student" ;;
    *) log "unknown STAGE $STAGE"; exit 2 ;;
esac
