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
# A job that names the model in its Model field
# (ggml-org/Muse-Glimmer-1.5-30B-GGUF:Muse-Glimmer-1.5-30B-Q8_0.gguf,mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf)
# finds both files in KRATER_MODEL_DIR, which may be read-only; nothing is downloaded then. Otherwise
# the model is kept in KRATER_SHARED_DIR when the machine has one, so it is downloaded once per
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
case "$SHARD$NUM_SHARDS" in *[!0-9]*) echo "SHARD and NUM_SHARDS must be whole numbers" >&2; exit 2 ;; esac
SHARD=$((10#$SHARD)) NUM_SHARDS=$((10#$NUM_SHARDS))  # "08" is eight, not a bad octal number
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
PROFILE="${PROFILE:-short}"  # short: many slots for chat/code/agent packs; long: few big slots
case "$PROFILE" in
    short) PARALLEL="${PARALLEL:-64}"; SLOT_CTX="${SLOT_CTX:-32768}" ;;
    long) PARALLEL="${PARALLEL:-4}"; SLOT_CTX="${SLOT_CTX:-131072}" ;;
    *) echo "PROFILE must be short or long, not $PROFILE" >&2; exit 2 ;;
esac
# The KV pool is shared by all slots; 512K tokens fit two 24 GB GPUs next to the Q8_0 weights.
# If the server cannot start with it, the run retries once with CTX_FALLBACK.
CTX_TOTAL="${CTX_TOTAL:-524288}"
CTX_FALLBACK="${CTX_FALLBACK:-196608}"
CACHE_RAM_MIB="${CACHE_RAM_MIB:-32768}"  # host RAM for llama-server's prompt cache
MMPROJ_PATH="${MMPROJ_PATH:-}"  # vision projector GGUF: enables image jobs
MMPROJ_FILE="${MMPROJ_FILE:-}"  # or a projector file in GGUF_REPO to fetch
PACKS_DIR="${PACKS_DIR:-}"  # prompt packs (e.g. /opt/tg/packs): pack mode
export LLAMA_MEDIA_MARKER="${LLAMA_MEDIA_MARKER:-<__media__>}"  # fixed, so rendered prompts can use it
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

fetch() {  # download a GGUF ($2, default the model) into $1 unless it is already there
    "$PYTHON" - "$GGUF_REPO" "${2:-$GGUF_FILE}" "$1" <<'PY'
import sys
from huggingface_hub import hf_hub_download
hf_hub_download(sys.argv[1], sys.argv[2], local_dir=sys.argv[3])
PY
}

# the job's Model field: the GGUF (and the projector, below) are already on the machine
if [ -z "${GGUF_PATH:-}" ] && [ -n "${KRATER_MODEL_DIR:-}" ]; then
    GGUF_PATH="$KRATER_MODEL_DIR/$GGUF_FILE"
    if [ ! -f "$GGUF_PATH" ]; then  # another file of the model: the only GGUF there that is not a projector
        found=()
        for f in "$KRATER_MODEL_DIR"/*.gguf; do
            case "$(basename "$f")" in mmproj*) ;; *) [ -f "$f" ] && found+=("$f") ;; esac
        done
        [ "${#found[@]}" -eq 1 ] || { log "KRATER_MODEL_DIR=$KRATER_MODEL_DIR holds no single model GGUF (set GGUF_FILE)"; exit 2; }
        GGUF_PATH="${found[0]}"
    fi
fi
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

# Pack mode on the short profile serves the image jobs, so it fetches the projector by default
# (a shard without one skips its share of them for good). MMPROJ_FILE=none turns it off.
mmproj_default=""
if [ -z "$MMPROJ_PATH" ] && [ -z "$MMPROJ_FILE" ] && [ -n "$PACKS_DIR" ] && [ "$PROFILE" = short ]; then
    MMPROJ_FILE="mmproj-${GGUF_FILE%-*.gguf}-Q8_0.gguf"  # Muse-...-30B-Q8_0.gguf -> mmproj-Muse-...-30B-Q8_0.gguf
    mmproj_default=1
fi
if [ "$MMPROJ_FILE" = none ]; then MMPROJ_FILE=""; fi
if [ -z "$MMPROJ_PATH" ] && [ -n "$MMPROJ_FILE" ] && [ -n "${KRATER_MODEL_DIR:-}" ]; then
    projectors=()
    for f in "$KRATER_MODEL_DIR"/mmproj*.gguf; do [ -f "$f" ] && projectors+=("$f"); done
    if [ -f "$KRATER_MODEL_DIR/$MMPROJ_FILE" ]; then
        MMPROJ_PATH="$KRATER_MODEL_DIR/$MMPROJ_FILE"
    elif [ -n "$mmproj_default" ] && [ "${#projectors[@]}" -eq 1 ]; then
        MMPROJ_PATH="${projectors[0]}"  # the model's one projector under another name
        log "using the projector $MMPROJ_PATH"
    elif [ -n "$mmproj_default" ] && [ "${#projectors[@]}" -gt 1 ]; then
        log "KRATER_MODEL_DIR holds several projectors and none named $MMPROJ_FILE; set MMPROJ_FILE"; exit 2
    else
        log "the job's model has no $MMPROJ_FILE (add it to Model); fetching it"
    fi
fi
if [ -z "$MMPROJ_PATH" ] && [ -n "$MMPROJ_FILE" ]; then
    MMPROJ_PATH="$CACHE_DIR/models/$MMPROJ_FILE"
    if [ ! -f "$MMPROJ_PATH" ]; then
        log "fetching the vision projector $MMPROJ_FILE"
        ( flock 9; fetch "$CACHE_DIR/models" "$MMPROJ_FILE" ) 9>"$CACHE_DIR/models/.download.lock"
    fi
fi
server_extra=()
if [ -n "$MMPROJ_PATH" ]; then
    [ -f "$MMPROJ_PATH" ] || { log "MMPROJ_PATH=$MMPROJ_PATH does not exist"; exit 2; }
    server_extra+=(--mmproj "$MMPROJ_PATH" --image-max-tokens 4096)
fi
# the generator sizes prompts and answer caps to the server's slot; without this it would
# use the config's max_model_len (8192 unless set) and skip every longer prompt
gen_extra=(--max-model-len "$SLOT_CTX")
if [ -n "$PACKS_DIR" ]; then
    [ -d "$PACKS_DIR" ] || { log "PACKS_DIR=$PACKS_DIR does not exist"; exit 2; }
    # each profile takes its own length band of every source; the long machines are a
    # separate set of shards (SHARD/NUM_SHARDS count within the profile) with their own files
    gen_extra+=(--packs "$PACKS_DIR" --band "$PROFILE")
    if [ "$PROFILE" = long ]; then gen_extra+=(--name selfgen-long); fi
fi
# string prompts (image jobs) can hit deep regex recursion in the server's tokenizer
ulimit -s 65536 2>/dev/null || true
shard_sync() { "$PYTHON" "$TG_DIR/scripts/krater_sync.py" "$1" "$KRATER_CHECKPOINT_DIR" "$OUT_DIR" "$SHARD" "${@:2}"; }
if [ -n "$KRATER" ]; then
    log "restoring shard $SHARD from $KRATER_CHECKPOINT_DIR"
    shard_sync restore
fi

server_log="$CACHE_DIR/logs/llama-server-$(printf %02d "$SHARD").log"
start_server() {
    log "starting llama-server ($PROFILE profile): $PARALLEL sequences at once, $CTX_TOTAL KV tokens," \
        "split mode $SPLIT_MODE; log in $server_log"
    # shellcheck disable=SC2086  # LLAMA_ARGS holds extra flags
    "$LLAMA_SERVER" -m "$gguf" --host 127.0.0.1 --port "$PORT" -ngl all -sm "$SPLIT_MODE" -fa on \
        -np "$PARALLEL" -c "$CTX_TOTAL" -kvu --kv-unified-per-slot "$SLOT_CTX" --no-webui \
        --metrics -cram "$CACHE_RAM_MIB" ${server_extra[@]+"${server_extra[@]}"} \
        $LLAMA_ARGS >"$server_log" 2>&1 &
    server=$!
}
start_server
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
    --shard "$SHARD" --num-shards "$NUM_SHARDS" --out-dir "$OUT_DIR" ${gen_extra[@]+"${gen_extra[@]}"} "$@" &
gen=$!

while :; do
    set +e
    wait -n "$server" "$gen"
    code=$?
    set -e
    if ! kill -0 "$gen" 2>/dev/null; then
        break
    fi
    # the server ended first: if it never came up with the big pool, retry once with the smaller one
    if [ "$CTX_TOTAL" -gt "$CTX_FALLBACK" ] && ! grep -q "server is listening" "$server_log"; then
        log "llama-server did not start with $CTX_TOTAL KV tokens (exit $code); the end of its log:"
        tail -n 20 "$server_log"
        CTX_TOTAL="$CTX_FALLBACK"
        mv "$server_log" "$server_log.failed"
        start_server
        continue
    fi
    log "llama-server stopped (exit $code); the end of its log:"
    tail -n 40 "$server_log"
    exit 1
done
gen=""
grep -E "EOG token|n_ctx_slot" "$server_log" | sed 's/^/    llama-server: /' || true
if [ -n "$KRATER" ] && [ "$code" -eq 0 ]; then
    # the target was reached, or --max-hours ended the run: either way this job is done
    stop_syncer
    shard_sync finish "$KRATER_OUTPUT_DIR"
fi
exit "$code"
