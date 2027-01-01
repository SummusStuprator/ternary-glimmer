# Running Ternary Glimmer on two-GPU machines

Use [the main README](../README.md) for the model, token budget, checkpoints and evaluation. Training needs generated JSONL shards, the BF16 teacher and a separate long-text corpus. If you already have the shards, start here. Otherwise see [prompt packs](#prompt-packs).

## Training container

For a local run without a container, follow the [two-GPU example](../README.md#quick-start). For Apptainer, build from the repository root. The state directory must be writable and persistent. This example starts Stage A on one machine with two 24 GB GPUs.

```bash
apptainer build train.sif apptainer/train.def
apptainer run --nv -B /data \
    --env STAGE=blockap,STATE_DIR=/data/state,ROWS_DIR=/data/selfgen,LONG_DIR=/data/long \
    --env 'STAGE_ARGS=--set blockap.calib_tokens=1500000 --set blockap.epochs=5' train.sif
```

For Krater, use a training definition pinned to a reviewed commit. The distributed launch command is `/opt/tg/scripts/cluster_job.sh` with the environment set **separately for each stage**. The checked-in Krater definitions fetch pinned source. Rebuilding an unchanged definition will still use that revision. Verify feature support before using continuation flags.

1. Select the BF16 teacher `unsloth/Muse-Glimmer-1.5-30B` in the Model field. Otherwise the launcher downloads about 60 GB into `MODEL_DIR`. Budget local space for model staging, inputs, scratch and output.
2. Attach generation outputs as `job:<id>/outputs/` or put the JSONL under the input directory’s `rows/` subdirectory. A specific `ROWS_GLOB` overrides discovery. Keep one complete output per shard. Preserve the same file paths on resume.
3. Reuse the original `long/` directory and manifest. When absent, the launcher builds rows from code repositories and books. Fetch failures can change the corpus. `LONG_TEXT=0` is suitable only for a separate experiment without long text.
4. Provide every worker with the same rendezvous address `MASTER_ADDR` and port. Krater supplies `KRATER_NODE_COUNT` and `KRATER_NODE_RANK`. Outside Krater set `NNODES`, `NODE_RANK` and a persistent `STATE_DIR` on each host. Set `NGPU=2` when needed. Use `STAGE=netprobe` to check the links.

### Running the stages

The settings below select one stage at a time. After setting the variables for a stage, invoke `bash scripts/cluster_job.sh` from the repository root on each participating host, or use `/opt/tg/scripts/cluster_job.sh` inside the training image. When running locally, set `PYTHON` to the interpreter in your training environment. The script starts one process per GPU unless your scheduler has already done so.

For a new experiment, save the git revision, teacher revision, generated shard list, long-text manifest, `cluster-run.yaml`, exact `STAGE_ARGS` and rank layout. The launcher writes the YAML **before** the trainer applies the command-line overrides. Archive it per stage. When switching jobs, start a fresh shell or clear stage-specific values such as `END_BY`, `STAGE_ARGS` and `EXPORT_FROM`.

### Launch settings

These are shell environment examples for the reference machine counts. Set them in the shell that starts the launcher on each node. A and B have exceeded 125 GiB of host RAM with the larger YAML defaults.

**A, one machine.** Keep `checkpoints/state/` including the latent weights, and keep the long corpus even if a different job built it.

```bash
export STAGE=blockap
export STAGE_ARGS='--set blockap.calib_tokens=1500000 --set blockap.epochs=5'
```

**B, four machines.** Attach A’s state and data to every node. The same 16K limits apply when evaluating B with `STAGE=eval`.

```bash
export STAGE=e2eqp OMP_NUM_THREADS=6
export STAGE_ARGS='--set e2eqp.grad_accum=1 --set e2eqp.long_max_len=16384 --set e2eqp.gen_max_len=16384 --set e2eqp.chunk_tokens=131072'
```

**C, twelve machines.** Attach A’s latent layers and B’s complete `state/e2e/` on all hosts for a fresh start. Rank 0 reads the rows. Choose a future ISO 8601 UTC deadline and a stable run ID before launching. The layer list below is specific to 24 ranks. Use a distinct host label per machine even when containers have identical hostnames.

```bash
: "${END_BY:?set a future UTC deadline}" "${RUN_ID:?set a stable run ID}"
export STAGE=pipeline OMP_NUM_THREADS=6 END_BY
layers='[2,2,2,2,2,2,2,2,2,2,2,2,2,3,2,3,2,3,2,3,2,3,2,1]'
host="node-${KRATER_NODE_RANK:-${NODE_RANK:?set the node rank}}"
export STAGE_ARGS="--set run_id=$RUN_ID --set pipeline.host=$host --set pipeline.layers=$layers --set pipeline.keep_graphs=2 --set pipeline.micro_min=24 --set pipeline.micro_max=48 --set pipeline.export_every_minutes=60"
```

For the optional lower-rate test on this source version, append the following to the Stage C settings before starting the job. The profile assumes a cluster step root and space for one more compact checkpoint. Keep the same settings for the control and append `--set pipeline.lr_weights=5e-5` last. Older images without these evaluation and retention options require a separate validation of their capabilities.

```bash
export STAGE_ARGS="$STAGE_ARGS $(cat configs/stage-c-recovery.args)"
```

For a new cluster continuing C, use a fresh checkpoint directory and the [continuation procedure](../README.md#checkpoints-and-continuation). Limit inputs to the chosen step from each prior node when local staging space is tight. Do not mix smoke-test and training checkpoints. Validate one save, a restart and a gather before a long allocation.

**D, four-machine comparison.** Supply the same gathered C result and the same generated and long rows on every host. Set `C_STEP` to the selected checkpoint step. Run the [baseline and timing jobs](../RELEASE.md#three-jobs) first. Use fresh output directories for each job and check that the container includes the release evaluator.

```bash
export STAGE=polish OMP_NUM_THREADS=6
export STAGE_ARGS="--release-eval $C_STEP --set polish.tokens=16000000 --set polish.chunk_tokens=131072 --set polish.grad_accum=1 --set e2eqp.require_budget=true"
```

**Export.** On one machine set `STAGE=export`, choose a fresh output directory, unset `STAGE_ARGS` and supply the chosen checkpoint. The launcher prefers D, C, B, then A when present. To override selection, set `EXPORT_FROM` to the exact student directory. Follow [export and evaluation](../README.md#export-and-evaluation) for the HF merge and GGUF conversion.

## Generating without vLLM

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

Krater builds its images from a definition file's text alone, with no build arguments and no files from the build machine. `apptainer/krater-generate.def` and `apptainer/krater-train.def` are these two images in that form. Their values are written in, they take the code from the public repository at one commit, and they leave out the packs, which a job gets as an input (`PACKS_DIR=$KRATER_INPUT_DIR/packs`). Check the pinned commit in the relevant definition before building.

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

Instead of one prompt dataset, the generator can work through the prompt packs: about a hundred open datasets (chat and documents in about 40 languages, code, math, science, instruction following, safety, tool calls, agent runs from several harnesses, long documents, charts and scanned pages) turned into jobs by `scripts/build_packs.py`. Each source keeps its own licence, listed in the `MANIFEST.json` and `ATTRIBUTION.md` written next to the packs. Only the prompts are used: the teacher writes every answer, reasoning included, and recorded answers serve only to filter. Build them once on a machine with the project dependencies installed.

```bash
python scripts/build_packs.py --registry configs/packs.yaml --out packs --workers 12 --cache .packs-cache
```

The build takes several hours. Each finished source is cached (in `--cache`), so a build that was interrupted or preempted resumes where it stopped.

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

Krater runs the command, not the image's run script, so the config path is the full one inside the image. For a pack run, put the settings in front of the command with `env` in a shell that expands the input path:

```bash
env PACKS_DIR="$KRATER_INPUT_DIR/packs" PROFILE=long /opt/tg/scripts/gen_node.sh --shard 0 --num-shards 3 \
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

Each machine still needs the tokenizer and either its prompt packs or access to the configured prompt dataset.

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

## Without the container

The launcher only needs `llama-server` (llama.cpp b13548 or later, built with CUDA) and Python with `apptainer/requirements.txt`:

```bash
SHARD=0 NUM_SHARDS=1 OUT_DIR=./runs/data/selfgen LLAMA_SERVER=/path/to/llama-server \
    bash scripts/gen_node.sh --config configs/pilot.yaml
```
