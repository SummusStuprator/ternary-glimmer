# Generating on GPU machines without vLLM

This container runs the teacher as the Q8_0 GGUF in llama.cpp's `llama-server`, so a machine with two 24 GB cards (2× RTX 3090) can generate the distillation data. The rows are the same as with the vLLM path:
- Prompts go in as token ids rendered by the Hugging Face chat template, and answers come back as token ids.
- The samplers and stop tokens come from the teacher's `generation_config.json`. Every other llama.cpp sampler (min-p, top-k 40, repetition penalties) is switched off.
- Training still distills from the BF16 teacher. Only the text is written by the 8-bit model.

The model is `Muse-Glimmer-1.5-30B-Q8_0.gguf` from [ggml-org/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/ggml-org/Muse-Glimmer-1.5-30B-GGUF), converted from the current official weights. It is about 30 GB, which leaves roughly 15 GB of the two cards for the KV cache. Muse Glimmer has 13 full-attention layers, which need about 13 KB per cached token, and 39 sliding-window layers (2,048 tokens), which need about 82 MB per sequence however long it is. So 64 sequences at once take about 5 GB before any context, and 128 take about 10 GB.

## Build

From the repository root, with Apptainer 1.2 or later:

```bash
apptainer build generate.sif apptainer/generate.def
```

The image has CUDA 12.8 (driver 570 or newer) and llama.cpp b13548 built for sm_86. Three build options change these: `--build-arg CUDA_ARCH=89` for other cards, `--build-arg LLAMA_CPP=<tag>` for another llama.cpp release, and `--build-arg JOBS=8` to compile with fewer parallel jobs when the build machine is short of memory.

## Run one shard per machine

```bash
apptainer run --nv \
    --env SHARD=0,NUM_SHARDS=15,OUT_DIR=/data/selfgen,CACHE_DIR=/scratch/tg \
    -B /data -B /scratch \
    generate.sif --config configs/pilot.yaml
```

The launcher (`scripts/gen_node.sh`) does the following:
1. Checks the driver version.
2. Downloads the GGUF.
3. Starts `llama-server` on both cards.
4. Runs shard `SHARD` of `NUM_SHARDS`, with that config section's settings and its token target split over the shards.

Anything after the image name goes to `scripts/generate_selfdata.py`. For example, `--section generate_agentic` selects the agent steps of a phase 2 or 3 config, and `--max-hours` sets a time limit.

| Variable | Default | Meaning |
|---|---|---|
| `SHARD`, `NUM_SHARDS` | `RANK`, `WORLD_SIZE` | this machine's shard and the number of shards (or `--shard` and `--num-shards` after the image name) |
| `OUT_DIR` | required | where `selfgen-NN.jsonl` is written |
| `CACHE_DIR` | `~/.cache/ternary-glimmer` | local disk: model, Hugging Face cache, server logs |
| `SHARED_DIR` | unset | shared storage: the model is downloaded there once, then copied to `CACHE_DIR` |
| `GGUF_PATH` | unset | a model file already on the machine; nothing is downloaded |
| `PARALLEL` | 64 | sequences generated at once |
| `CTX_TOTAL` | 196608 | KV cache tokens shared by all sequences |
| `SLOT_CTX` | 32768 | longest sequence (prompt plus answer) |
| `SPLIT_MODE` | `layer` | how the model is split over the cards: `layer` (the cards take turns) or `tensor` (both work on every layer; experimental in llama.cpp). `row` does not work with this model |
| `LLAMA_ARGS` | empty | extra `llama-server` flags |

## On Krater

Submit one job per shard, each with both GPUs of a machine, and give the shard in the command:

```bash
/opt/tg/scripts/gen_node.sh --shard 3 --num-shards 15 --config /opt/tg/configs/pilot.yaml
```

Krater runs the command, not the image's run script, so the config path is the full one inside the image. In a Krater job (`KRATER_CHECKPOINT_DIR` is set) the launcher needs no other settings:

- The shard is written on the machine's own disk. Every `SYNC_MINUTES` (5 by default), and when Krater stops the job, the rows added since the last save go to `KRATER_CHECKPOINT_DIR` as a new file, `selfgen-03.jsonl.piece-00000`, `-00001` and so on. A piece holds whole rows only and never changes again, so Krater's uploads every 10 minutes send only what is new instead of the whole shard each time.
- A job that Krater moves to another machine gets its pieces back, rebuilds the shard from them and continues where the last saved piece ends. Rows written after the last save are generated again.
- When the run ends normally, the whole file goes to `KRATER_OUTPUT_DIR`, and Krater uploads it. Nothing has to be collected from the machines. That happens when the shard reaches its target, and also when `--max-hours` ends the run: Krater then counts the job as finished and does not resume it, so the partial shard is that job's result.
- A new job for the same shard starts from zero, because each job has its own checkpoints. Keep only one job's output per shard: a timing run's shard repeats the first rows of the real one.
- The model and the Hugging Face cache go in `KRATER_SHARED_DIR` when the machine keeps a shared folder for the project, so each machine downloads the model once. That needs about 35 GB of shared space. Without it, every job downloads the 30 GB model again and keeps it on its own disk, so ask for about 40 GB of disk per job.

## Downloading the model once

The model is 30 GB, so it should come from the internet only once.

With shared storage, set `SHARED_DIR`. One machine downloads the model there while the others wait, and then each copies it to its own disk.

Without shared storage, download it on one machine:

```bash
apptainer exec generate.sif python -c "from huggingface_hub import hf_hub_download; \
    hf_hub_download('ggml-org/Muse-Glimmer-1.5-30B-GGUF', 'Muse-Glimmer-1.5-30B-Q8_0.gguf', local_dir='/scratch/tg/models')"
```

Then copy `Muse-Glimmer-1.5-30B-Q8_0.gguf` over the LAN into `CACHE_DIR/models/` on the other machines, for example with `rsync`. Copying in a chain or a tree (machines that already have it pass it on) finishes sooner than copying everything from one machine. A run that finds the file at `CACHE_DIR/models/Muse-Glimmer-1.5-30B-Q8_0.gguf` uses it and downloads nothing. `GGUF_PATH` points to a file elsewhere.

Each machine still fetches the tokenizer (28 MB) and streams the prompt dataset itself.

## Timing run

Run one machine for a quarter of an hour:

```bash
apptainer run --nv --env SHARD=0,NUM_SHARDS=15,OUT_DIR=/data/selfgen,CACHE_DIR=/scratch/tg \
    -B /data -B /scratch generate.sif --config configs/pilot.yaml --max-hours 0.25
```

Every minute it prints a line like this one:

```
shard 0: 1.2M / 3.0M tokens | 1,150 generated + 310 prompt tok/s over the last 5 min, 1,090 + 300 since start | 26 min left
```

The generated tokens per second is the number to multiply by the machine count. At the time limit the run stops taking new prompts and finishes the answers already in progress, which can take a few minutes. Whatever it wrote stays in the shard, and the next run of the same shard continues from there. On a machine with two RTX 3090s, the defaults (`SPLIT_MODE=layer`, `PARALLEL=64`) gave about 530 generated tokens per second. `PARALLEL=128` was no faster, and `SPLIT_MODE=row` does not work with this model.

`PARALLEL` and `CTX_TOTAL` trade speed against memory. `llama-server` pauses and later recomputes a sequence when the shared KV cache is full, so more parallel sequences than the cache can hold costs time, not correctness. If the server fails to start, the launcher prints the end of its log. That usually means `CTX_TOTAL` is too large for the free memory.

## Machines dropping out

Every shard keeps a lock file (`selfgen-NN.jsonl.lock`) that its run touches every minute and checks before each write, so two runs that see the same `OUT_DIR` never write the same shard.
- If a machine drops out, start its shard again where its shard file is: on the same machine, or on any machine that sees the same shared `OUT_DIR`.
- Without shared storage, a shard started on a different machine begins from zero, and its rows would overlap the partial file left on the old machine. Copy `selfgen-NN.jsonl` into the new machine's `OUT_DIR` first; the run then continues from where it stopped.
- A lock from a process that no longer exists on the same machine is taken over at once.
- A lock from another machine is taken over after 15 minutes without an update (`--lock-stale` in seconds).
- A half-written last line is dropped on resume.
- A complete last row with no final newline is kept, and the newline is added.

Without shared storage, each machine's shard stays in its own `OUT_DIR`. Copy all the `selfgen-*.jsonl` files to one place for training.

## Without the container

The launcher only needs `llama-server` (llama.cpp b13548 or later, built with CUDA) and Python with `apptainer/requirements.txt`:

```bash
SHARD=0 NUM_SHARDS=1 OUT_DIR=./runs/data/selfgen LLAMA_SERVER=/path/to/llama-server \
    bash scripts/gen_node.sh --config configs/pilot.yaml
```
