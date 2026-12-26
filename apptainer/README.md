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

The image has CUDA 12.8 (driver 570 or newer) and llama.cpp b13548 built for sm_86. Whatever `scripts/build_packs.py` wrote to `packs/` is copied to `/opt/tg/packs`, so build the packs first (see "Prompt packs" below). Three build options change these: `--build-arg CUDA_ARCH=89` for other cards, `--build-arg LLAMA_CPP=<tag>` for another llama.cpp release, and `--build-arg JOBS=8` to compile with fewer parallel jobs when the build machine is short of memory.

Krater builds its images from a definition file's text alone, with no build arguments and no files from the build machine. `apptainer/krater-generate.def` and `apptainer/krater-train.def` are these two images in that form. Their values are written in, they take the code from the public repository at one commit, and they leave out the packs, which a job gets as an input (`PACKS_DIR=$KRATER_INPUT_DIR/packs`). After a change to the code, push it and put the new commit in the `git fetch` line of both files.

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

## Prompt packs

Instead of one prompt dataset, the generator can work through the prompt packs: about a hundred open datasets (chat and documents in about 40 languages, code, math, science, instruction following, safety, tool calls, agent runs from several harnesses, long documents, charts and scanned pages) turned into jobs by `scripts/build_packs.py`. Each source keeps its own licence, listed in the `MANIFEST.json` and `ATTRIBUTION.md` written next to the packs. Only the prompts are used: the teacher writes every answer, reasoning included, and recorded answers serve only to filter. Build them once, on Modal (streaming, nothing is stored locally but the packs) or on any machine with `datasets`:

```bash
modal run --detach scripts/modal_packs.py --tag full   # up to 1.16M jobs into ./packs
modal run scripts/modal_packs.py --fetch --tag full     # if this machine slept or lost the connection
python scripts/build_packs.py --registry configs/packs.yaml --out packs --workers 12 --cache .packs-cache
```

The build takes several hours. Each finished source is cached (on the Modal volume, or in `--cache`), so a build that was interrupted or preempted resumes where it stopped.

`PACKS_DIR=/opt/tg/packs` turns on pack mode. Every source is weighted by its number of jobs, so the registry quotas set the proportions (`--mix source:weight,...` after the image name overrides this). Jobs differ widely in length, so there are two machine profiles. `PROFILE=short` (the default) serves 64 sequences of up to 32K tokens and takes every job of up to 55,000 characters; `PROFILE=long` serves 4 sequences of up to 128K tokens and takes the longer ones (long documents, late agent steps). The two profiles split every source between them, so run a few machines with `PROFILE=long` and number their shards separately (`SHARD` and `NUM_SHARDS` count within the profile); their files are called `selfgen-long-NN.jsonl`.

A pack run uses the config section `generate_packs`. Its token target is larger than the packs, so every shard runs until its share of the jobs is used up (or until `--max-hours`):

```bash
apptainer run --nv \
    --env PACKS_DIR=/opt/tg/packs,PROFILE=short,SHARD=0,NUM_SHARDS=12,OUT_DIR=/data/selfgen,CACHE_DIR=/scratch/tg \
    -B /data -B /scratch \
    generate.sif --config configs/pilot.yaml --section generate_packs
```

The chart, document, math and table jobs carry an image. They need the teacher's vision projector, `MMPROJ_FILE=mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` from the same repository. It takes about 2 GB of the cards' memory, which comes out of the KV cache. In pack mode the short profile fetches it by default, because a shard without the projector skips its share of the image jobs and no other shard does them; `MMPROJ_FILE=none` turns it off.

| Variable | Default | Meaning |
|---|---|---|
| `SHARD`, `NUM_SHARDS` | `RANK`, `WORLD_SIZE` | this machine's shard and the number of shards (or `--shard` and `--num-shards` after the image name) |
| `OUT_DIR` | required | where `selfgen-NN.jsonl` is written |
| `CACHE_DIR` | `~/.cache/ternary-glimmer` | local disk: model, Hugging Face cache, server logs |
| `SHARED_DIR` | unset | shared storage: the model is downloaded there once, then copied to `CACHE_DIR` |
| `GGUF_PATH` | unset | a model file already on the machine; nothing is downloaded |
| `PROFILE` | `short` | `short`: 64 sequences of up to 32K tokens; `long`: 4 of up to 128K (see "Prompt packs") |
| `PARALLEL` | by profile | sequences generated at once |
| `SLOT_CTX` | by profile | longest sequence (prompt plus answer) |
| `CTX_TOTAL` | 524288 | KV cache tokens shared by all sequences; if the server does not start, it is retried once with `CTX_FALLBACK` (196608) |
| `CACHE_RAM_MIB` | 32768 | host memory for the server's prompt cache, so agent steps of one run reuse their shared history (the generator sends a run's cuts one after another for this) |
| `PACKS_DIR` | unset | prompt packs, e.g. `/opt/tg/packs`: pack mode |
| `MMPROJ_FILE`, `MMPROJ_PATH` | the Q8_0 projector in short pack mode, else unset | the vision projector, fetched from the GGUF repository or already on the machine: image jobs (`none` for no projector) |
| `SPLIT_MODE` | `layer` | how the model is split over the cards: `layer` (the cards take turns) or `tensor` (both work on every layer; experimental in llama.cpp). `row` does not work with this model |
| `LLAMA_ARGS` | empty | extra `llama-server` flags |

## On Krater

Submit one job per shard, each with both GPUs of a machine, and give the shard in the command:

```bash
/opt/tg/scripts/gen_node.sh --shard 3 --num-shards 15 --config /opt/tg/configs/pilot.yaml
```

Krater runs the command, not the image's run script, so the config path is the full one inside the image. For a pack run, put the settings in front of the command with `env`, which works whether or not the command goes through a shell:

```bash
env PACKS_DIR=/opt/tg/packs PROFILE=long /opt/tg/scripts/gen_node.sh --shard 0 --num-shards 3 \
    --config /opt/tg/configs/pilot.yaml --section generate_packs
```

In a Krater job (`KRATER_CHECKPOINT_DIR` is set) the launcher needs no other settings:

- The shard is written on the machine's own disk. Every `SYNC_MINUTES` (5 by default), and when Krater stops the job, the rows added since the last save go to `KRATER_CHECKPOINT_DIR` as a new file, `selfgen-03.jsonl.piece-00000`, `-00001` and so on. A piece holds whole rows only and never changes again, so Krater's uploads every 10 minutes send only what is new instead of the whole shard each time.
- A job that Krater moves to another machine gets its pieces back, rebuilds the shard from them and continues where the last saved piece ends. Rows written after the last save are generated again.
- When the run ends normally, the whole file goes to `KRATER_OUTPUT_DIR`, and Krater uploads it. Nothing has to be collected from the machines. That happens when the shard reaches its target, and also when `--max-hours` ends the run: Krater then counts the job as finished and does not resume it, so the partial shard is that job's result.
- A new job for the same shard starts from zero, because each job has its own checkpoints. Keep only one job's output per shard: a timing run's shard repeats the first rows of the real one.
- When the job names the model in its Model field (`ggml-org/Muse-Glimmer-1.5-30B-GGUF:Muse-Glimmer-1.5-30B-Q8_0.gguf,mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf`), Krater puts both files in `KRATER_MODEL_DIR`, and the launcher uses them there and downloads nothing.
- Otherwise the model and the Hugging Face cache go in `KRATER_SHARED_DIR` when the machine keeps a shared folder for the project, so each machine downloads the model once. That needs about 35 GB of shared space. Without it, every job downloads the 30 GB model again and keeps it on its own disk, so ask for about 40 GB of disk per job.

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

The generated tokens per second is the number to multiply by the machine count. At the time limit the run stops taking new prompts and finishes the answers already in progress, for at most 15 minutes. Leave that much room before the job's own end. Whatever it wrote stays in the shard, and the next run of the same shard continues from there. On a machine with two RTX 3090s, the defaults (`SPLIT_MODE=layer`, `PARALLEL=64`) gave about 530 generated tokens per second. `PARALLEL=128` was no faster, and `SPLIT_MODE=row` does not work with this model.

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

## Training container

`apptainer/train.def` builds the container for the two-GPU training pipeline (`tg.blockap`, then `tg.e2eqp`, described in the main README). Each stage is one job on one machine:

```bash
apptainer build train.sif apptainer/train.def
apptainer run --nv --env STAGE=blockap,ROWS_DIR=/data/selfgen -B /data train.sif
```

On Krater the command is `/opt/tg/scripts/cluster_job.sh` with `STAGE` set to `blockap`, `e2eqp`, `eval` or `export`, in that order. The teacher (about 60 GB of safetensors) is downloaded into `MODEL_DIR` (`/tmp/teacher`), so ask for about 80 GB of disk. The state lives in `KRATER_CHECKPOINT_DIR/state`: about 0.13 GB per finished layer, 7 GB for the whole student (twice that once stage B has written its copy), and a job that is moved continues at the next unfinished layer. `STAGE=export` copies the student to `KRATER_OUTPUT_DIR/student`, and `scripts/cluster_export.py` turns it into a Hugging Face checkpoint on any machine with room for one. Stage A keeps about 80 GB of hidden states in pinned host memory, so it wants the whole machine; stage B keeps up to 45 GB there while it trains on its 32K-token long-text rows.

The first stage also builds the long-text rows (`tg.longtext`) into `KRATER_CHECKPOINT_DIR/long`: it fetches 18 source archives from GitHub and ten books from Project Gutenberg, tokenizes them with the teacher's tokenizer in a few minutes and keeps about 100 MB of rows (21M tokens), which every later stage and resume reuses. A source that cannot be fetched is skipped and noted in `long/MANIFEST.json`; with `LONG_TEXT=0` the stages train without long text.

The two stages need few rows: stage A uses 3M tokens and stage B 8M, a few hours of output from the whole cluster. So the first student need not wait for the generation to finish. Once the rows written so far can reach a training job (through `ROWS_DIR` or `ROWS_REPO`), run stage A and then stage B on one machine while the others keep generating. Stage B's evaluation (KL and top-1 agreement for each kind) then arrives about a day after the start, and shows where the remaining time is best spent: more rows, a longer stage B, or variants such as which projections stay in full precision.

## Without the container

The launcher only needs `llama-server` (llama.cpp b13548 or later, built with CUDA) and Python with `apptainer/requirements.txt`:

```bash
SHARD=0 NUM_SHARDS=1 OUT_DIR=./runs/data/selfgen LLAMA_SERVER=/path/to/llama-server \
    bash scripts/gen_node.sh --config configs/pilot.yaml
```
