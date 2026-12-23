#!/usr/bin/env bash
# One generation shard on one machine: check the driver, fetch the Q8_0 teacher once,
# start llama-server on the machine's GPUs and run scripts/generate_selfdata.py against it.
#
#   SHARD=3 NUM_SHARDS=15 OUT_DIR=/shared/data/selfgen CACHE_DIR=/local/tg \
#       scripts/gen_node.sh --config configs/pilot.yaml [more generate_selfdata.py flags]
#
# Running it again after a failure resumes the shard. Settings (environment variables):
#   SHARD, NUM_SHARDS   this machine's shard and the shard count (or RANK, WORLD_SIZE, or the
#                       --shard and --num-shards flags)
#   OUT_DIR             where the shard files go; shared storage lets another machine resume a shard
#   CACHE_DIR           local disk for the model, the Hugging Face cache and logs
#   SHARED_DIR          optional shared storage: the model is downloaded there once, then copied locally
#   GGUF_PATH           a model file already on this machine; nothing is downloaded. A file already at
#                       CACHE_DIR/models/GGUF_FILE is used the same way
#   PARALLEL            sequences generated at once (default 64)
#   CTX_TOTAL           KV cache tokens shared by all sequences (default 196608): about 13 KB each in the
#                       13 full-attention layers, plus about 82 MB per sequence for the 39 sliding-window layers
#   SLOT_CTX            longest sequence, prompt plus answer (default 32768)
#   SPLIT_MODE          how llama-server splits the model over the cards: layer (default) or tensor;
#                       row does not work with this model
#   GGUF_REPO, GGUF_FILE, PORT, MIN_DRIVER, LLAMA_SERVER, PYTHON, LLAMA_ARGS
#
# In a Krater job (KRATER_CHECKPOINT_DIR is set) OUT_DIR and CACHE_DIR need not be set. The shard
# is written on the job's disk, and its new rows are copied to KRATER_CHECKPOINT_DIR every
# SYNC_MINUTES (default 5) and when the job is stopped, as pieces that never change again
# (scripts/krater_sync.py). A moved job rebuilds the shard from them. When the run ends normally
# (the target is reached, or --max-hours ends it), the whole file is copied to KRATER_OUTPUT_DIR.
# The model is kept in KRATER_SHARED_DIR when the machine has one, so it is downloaded once per
# machine; without it, every job downloads the model again.
set -euo pipefail

SHARD="${SHARD:-${RANK:-}}"
NUM_SHARDS="${NUM_SHARDS:-${WORLD_SIZE:-}}"
# --shard and --num-shards may also come with the generator's flags; this script passes them on itself
args=()
while [ $# -gt 0 ]; do
    case "$1" in
        --shard) SHARD="${2:?--shard needs a value}"; shift 2 ;;
        --shard=*) SHARD="${1#*=}"; shift ;;
        --num-shards) NUM_SHARDS="${2:?--num-shards needs a value}"; shift 2 ;;
        --num-shards=*) NUM_SHARDS="${1#*=}"; shift ;;
        *) args+=("$1"); shift ;;
    esac
done
set -- ${args[@]+"${args[@]}"}
: "${SHARD:?set SHARD (or RANK, or --shard) to the shard index of this machine}"
: "${NUM_SHARDS:?set NUM_SHARDS (or WORLD_SIZE, or --num-shards) to the number of shards}"
KRATER="${KRATER_CHECKPOINT_DIR:+1}"
if [ -n "$KRATER" ]; then
    : "${KRATER_OUTPUT_DIR:?KRATER_CHECKPOINT_DIR is set but KRATER_OUTPUT_DIR is not}"
    # beside Krater's own folders (on the job's disk, not uploaded), unless the machine keeps a shared folder
    job_dir="$(dirname "$KRATER_CHECKPOINT_DIR")"
    OUT_DIR="${OUT_DIR:-$job_dir/selfgen-work}"
    CACHE_DIR="${CACHE_DIR:-${KRATER_SHARED_DIR:-$job_dir}/ternary-glimmer}"
fi
: "${OUT_DIR:?set OUT_DIR to the directory the shard files are written to}"
CACHE_DIR="${CACHE_DIR:-$HOME/.cache/ternary-glimmer}"
SYNC_MINUTES="${SYNC_MINUTES:-5}"
SYNC_SECONDS="${SYNC_SECONDS:-$((SYNC_MINUTES * 60))}"  # seconds only for tests
SHARED_DIR="${SHARED_DIR:-}"
GGUF_REPO="${GGUF_REPO:-ggml-org/Muse-Glimmer-1.5-30B-GGUF}"
GGUF_FILE="${GGUF_FILE:-Muse-Glimmer-1.5-30B-Q8_0.gguf}"
PARALLEL="${PARALLEL:-64}"
CTX_TOTAL="${CTX_TOTAL:-196608}"
SLOT_CTX="${SLOT_CTX:-32768}"
SPLIT_MODE="${SPLIT_MODE:-layer}"
PORT="${PORT:-8080}"
MIN_DRIVER="${MIN_DRIVER:-570}"  # CUDA 12.8
if [ -z "${LLAMA_SERVER:-}" ] && ! command -v llama-server >/dev/null && [ -x /opt/llama/llama-server ]; then
    LLAMA_SERVER=/opt/llama/llama-server
fi
LLAMA_SERVER="${LLAMA_SERVER:-llama-server}"
if [ -z "${PYTHON:-}" ] && [ -x /opt/venv/bin/python ]; then PYTHON=/opt/venv/bin/python; fi
PYTHON="${PYTHON:-python3}"
LLAMA_ARGS="${LLAMA_ARGS:-}"
TG_DIR="${TG_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

log() { echo "[gen_node shard $SHARD] $*"; }

# The server is local; keep a cluster-wide http_proxy away from it.
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}" no_proxy="127.0.0.1,localhost${no_proxy:+,$no_proxy}"

if command -v nvidia-smi >/dev/null; then
    driver="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n 1 || true)"
    if [ -z "$driver" ]; then
        log "no NVIDIA driver visible (with Apptainer, run with --nv)"
        exit 2
    fi
    if [ "${driver%%.*}" -lt "$MIN_DRIVER" ]; then
        log "driver $driver is older than $MIN_DRIVER, which CUDA 12.8 needs"
        exit 2
    fi
    log "driver $driver"
    nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader | sed 's/^/    /'
else
    log "nvidia-smi is not in this container; llama-server will report the GPUs it finds"
fi

if [ -n "$SHARED_DIR" ]; then
    export HF_HOME="${HF_HOME:-$SHARED_DIR/hf}"
else
    export HF_HOME="${HF_HOME:-$CACHE_DIR/hf}"
fi
mkdir -p "$CACHE_DIR/models" "$CACHE_DIR/logs" "$OUT_DIR"

fetch() {  # download the GGUF into $1 unless it is already there
    "$PYTHON" - "$GGUF_REPO" "$GGUF_FILE" "$1" <<'PY'
import sys
from huggingface_hub import hf_hub_download
hf_hub_download(sys.argv[1], sys.argv[2], local_dir=sys.argv[3])
PY
}

gguf="${GGUF_PATH:-$CACHE_DIR/models/$GGUF_FILE}"
if [ -f "$gguf" ]; then
    log "using the model at $gguf"
elif [ -n "${GGUF_PATH:-}" ]; then
    log "GGUF_PATH=$GGUF_PATH does not exist"
    exit 2
elif [ -n "$SHARED_DIR" ]; then
    mkdir -p "$SHARED_DIR/models"
    log "fetching $GGUF_FILE to shared storage (one machine downloads, the others wait)"
    ( flock 9; fetch "$SHARED_DIR/models" ) 9>"$SHARED_DIR/models/.download.lock"
    log "copying the model to local disk"
    cp "$SHARED_DIR/models/$GGUF_FILE" "$gguf.part"
    mv "$gguf.part" "$gguf"
else
    log "fetching $GGUF_FILE to local disk"
    # two jobs on one machine can share CACHE_DIR; the second waits for the first download
    ( flock 9; fetch "$CACHE_DIR/models" ) 9>"$CACHE_DIR/models/.download.lock"
fi

shard_sync() { "$PYTHON" "$TG_DIR/scripts/krater_sync.py" "$1" "$KRATER_CHECKPOINT_DIR" "$OUT_DIR" "$SHARD" "${@:2}"; }
if [ -n "$KRATER" ]; then
    log "restoring shard $SHARD from $KRATER_CHECKPOINT_DIR"
    shard_sync restore
fi

server_log="$CACHE_DIR/logs/llama-server-$(printf %02d "$SHARD").log"
log "starting llama-server: $PARALLEL sequences at once, $CTX_TOTAL KV tokens, split mode $SPLIT_MODE; log in $server_log"
# shellcheck disable=SC2086  # LLAMA_ARGS holds extra flags
"$LLAMA_SERVER" -m "$gguf" --host 127.0.0.1 --port "$PORT" -ngl all -sm "$SPLIT_MODE" -fa on \
    -np "$PARALLEL" -c "$CTX_TOTAL" -kvu --kv-unified-per-slot "$SLOT_CTX" --no-webui \
    $LLAMA_ARGS >"$server_log" 2>&1 &
server=$!
gen=""
syncer=""
stop_syncer() {  # a save in progress finishes first, so two saves never write the same piece
    if [ -n "$syncer" ]; then
        kill "$syncer" 2>/dev/null || true
        wait "$syncer" 2>/dev/null || true
        syncer=""
    fi
}
cleanup() {
    stop_syncer
    [ -n "$gen" ] && kill "$gen" 2>/dev/null || true
    kill "$server" 2>/dev/null || true
    wait 2>/dev/null || true
    if [ -n "$KRATER" ]; then  # keep what the stopped run wrote
        shard_sync save || true
    fi
}
trap cleanup EXIT
trap 'exit 143' TERM INT

if [ -n "$KRATER" ]; then
    # the loop ends its own sleep when stopped, so no process of the job outlives this script
    ( nap=""; trap - EXIT; trap '[ -n "$nap" ] && kill "$nap" 2>/dev/null; exit 0' TERM INT
      while :; do
          sleep "$SYNC_SECONDS" & nap=$!
          wait "$nap"; nap=""
          shard_sync save || true
      done ) &
    syncer=$!
fi

"$PYTHON" "$TG_DIR/scripts/generate_selfdata.py" --backend llama-server --server-url "http://127.0.0.1:$PORT" \
    --shard "$SHARD" --num-shards "$NUM_SHARDS" --out-dir "$OUT_DIR" "$@" &
gen=$!

set +e
wait -n "$server" "$gen"
code=$?
set -e
if kill -0 "$gen" 2>/dev/null; then
    log "llama-server stopped (exit $code); the end of its log:"
    tail -n 40 "$server_log"
    exit 1
fi
gen=""
grep -E "EOG token|n_ctx_slot" "$server_log" | sed 's/^/    llama-server: /' || true
if [ -n "$KRATER" ] && [ "$code" -eq 0 ]; then
    # the target was reached, or --max-hours ended the run: either way this job is done
    stop_syncer
    shard_sync finish "$KRATER_OUTPUT_DIR"
fi
exit "$code"
