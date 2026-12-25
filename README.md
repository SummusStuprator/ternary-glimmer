# Ternary Glimmer

This is an experiment in training a **ternary (1.58-bit)** text decoder for [Muse Glimmer 1.5](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B) via quantization-aware distillation. The goal is to be able to run text inference on an 8 GB GPU. We'll see how well it trains and what the quality and memory usage are.

## How it works

1. **Student = copy of the teacher:** Each linear layer in the text decoder is replaced by a `TernaryLinear`. The weights for the full-precision latent are stored, but only {-s, 0, +s} (for some scale s) are used in the forward pass, with one scale for every 256 consecutive inputs of an output row. That is the block size of llama.cpp's ternary formats, so the extra scales cost nothing at export (`quant.group_size: null` gives one scale per row). The scales are either fixed according to the BitNet b1.58 rule (`absmean`), or learned (`lsq`, as in ParetoQ), starting from a least-squares fit to the original weights. Gradients are passed back through the straight-through estimator, with ParetoQ's wider window (`quant.ste_window`) on the learned-scale path. The ternary matmul recomputes its weights in the backward pass instead of keeping a quantized copy per layer. `quant.exclude` keeps chosen linears in full precision; a pattern can name a layer index or a layer kind, e.g. `global.self_attn.k_proj` for the keys of the 13 global layers.
2. **Distillation from the unquantized model:** The loss we use is KL(teacher || student) over the full 202K tokens in the distribution, calculated in chunks as we go along. The LM head itself runs chunk by chunk inside the loss, so full logits are never built: at 202K vocabulary they would take 3.3 GB for teacher and student at 4K tokens and 26 GB at 32K. We also optionally add next-token CE loss, a BitDistill-style hidden-state loss, and an attention loss on the 13 global layers (cosine distance of their normalised queries, keys and gated outputs to the teacher's), since those layers carry all context beyond the 2K window.
3. The biggest portion of documents sampled for training come from **teacher-generated training data** (see the Data section).
4. **Direct export to llama.cpp:** Each block of 256 weights is s × {-1, 0, 1}, so llama.cpp's TQ1_0, TQ2_0 and Q2_0 formats store the trained weights exactly, with one ternary code per weight and an fp16 block scale that holds the bf16 group scale without rounding. `scripts/to_gguf.py` checks this: every decoder matrix must be present, have the requested type and decode to exactly the BF16 conversion. Linears kept in full precision are stored as Q8_0. The embedding and output tables are quantized with loss, and `scripts/kld_gate.py` measures their effect against a reference GGUF.

The embeddings, as well as the LM head and the vision tower, remain at their initial precision.

### Notes specific to Muse Glimmer 1.5

- The [attention implementation in transformers](https://github.com/huggingface/transformers/blob/main/src/transformers/models/muse_glimmer/modeling_muse_glimmer.py) for Muse Glimmer applies a sigmoid gate elementwise to the output before the output projection. This gate breaks the V/O rotation identity, so for Muse you should keep `quant.rotate_vo: false`.
- Global-attention layers use no RoPE (`layer_rope_theta: 0`) and the final
  logits are scaled by `output_multiplier` and soft-capped at 20. The
  chunked LM head in the loss applies the same scaling and cap, and training
  refuses to start unless it reproduces the model's own logits.
- With the 3:1 sliding/global attention, the amount of long-context memory needed is kept small. This is particularly relevant now that the weights are down to around 6 GB.
- The model's native context is 1,048,576 tokens (`max_position_embeddings`), and the student keeps it: nothing in the conversion is tied to a length, and the training below includes whole sequences up to 64K tokens and checks agreement with the teacher by position up to 128K.
- The 1.5 chat template includes a `reasoning_effort` parameter (low, medium, high, or xhigh) and defaults to xhigh. The generator picks one per prompt.
- `generation_config.json` samples at temperature 1, top-p 0.95 and top-k 64, stopping on `<|end_of_text|>` or `<|eot|>`. `<|eom|>` closes the reasoning block without ending the turn.

## Plan, budget and gates

The reported `gate_pass` is with respect to the unquantized teacher. You may want to take a look at the results before moving on to the next phase. It's up to you to decide when to proceed; the launcher doesn't force you to. The GPU-hour numbers are just our best guess as to how many you might need.

| Phase | What | Tokens | GPU-hours (H100) | Gate to continue |
|---|---|---|---|---|
| 0 | Baseline: measure existing 2-bit GGUFs on our eval text | 0 | 0 (local) | numbers recorded |
| 1 | Pilot (`configs/pilot.yaml`) | 50M | 12 | KL <= 0.27, top-1 >= 79.7% |
| 2 | Main run (`configs/phase2.yaml`) | 2B | 360 | KL <= 0.10, top-1 >= 90% |
| 3 | Scale-up (`configs/phase3.yaml`) | 10B total | ~1,400 more | KL <= 0.06, top-1 >= 93% |

These are the targets. To compare, take IQ2_XXS and the last GGUF on the same saved text, with the same base GGUF, same context, same llama.cpp version. PyTorch is scoring packed sequences against the teacher, while llama.cpp is scoring the last half of each context against the quantized reference. The numbers will not be the same.

The timer described above is only a soft limit, and any of the steps/evaluations/checkpoints/exports in progress can cause it to be exceeded. Generation, provisioning and downtime do not count towards the training budget. On Modal, both generation and training will pause after around 22 hours to allow time for a checkpoint and volume commit before the [24-hour timeout](https://modal.com/docs/guide/timeouts). You can then reinvoke the same stage and config to resume. The model and optimizer states will be resumed, and the stream will restart with a new seed. Phase 3 of this example shares the same run directory as Phase 2, and raises the cumulative training budget to 1,760 GPU-hours. It also smoothly re-warms the learning rate over its warmup window when extending the schedule. And it trains on 8,192-token sequences with half the accumulation steps, so that each step still sees the same number of tokens. A resumed run could, in theory, change the sequence length, micro-batch and accumulation, but only in that way.

The 52 blocks that make up the decoder have a total of 25,163,726,848 linear weights (including the attention gates). The estimated sizes in decimal GB of the text weights (excluding metadata, norms and the separate vision projector) are as follows:

| File | Ternary weights | Embeddings + head (Q6_K) | Total |
|---|---|---|---|
| TQ1_0 | ~5.31 GB | ~2.21 GB | ~7.51 GB |
| TQ2_0 | ~6.49 GB | ~2.21 GB | ~8.69 GB |
| Q2_0 | ~7.08 GB | ~2.21 GB | ~9.28 GB |

If we keep the token embeddings in system RAM, we'll have around 6.41 GB (TQ1_0), 7.59 GB (TQ2_0) or 8.18 GB (Q2_0) of weights left. We also need to account for KV cache, other runtime buffers, and vision inference. With a 32K context, the KV cache will take around 0.5 GB - only the 13 global layers keep all positions, and they each have 2 KV heads.

**Long context.** Each position costs 13,312 bytes of f16 cache in the global layers (13 layers, keys and values, 2 heads of 128); the sliding layers add a fixed 82 MB. At 256K tokens that is 3.5 GB in f16, 1.85 GB with `-ctk q8_0 -ctv q8_0` and 0.98 GB with `q4_0`; at the full 1M it is 14 GB, 7.4 GB and 3.9 GB. On an 8 GB card with TQ1_0, the 32K estimate above (6,742 MiB) grows to about 7,200 MiB at 128K with a q8_0 cache. Longer contexts fit if the cache goes to system RAM with `-nkvo` (`--no-kv-offload`): the weights stay on the GPU, and an 8 GB card with about 8 GB of free RAM holds all 1M positions with a q8_0 cache. Attention over the cache then runs from system memory, which is much slower the longer the context gets, above all when a long prompt is read at once; it suits an agent session whose context grows turn by turn, since the server keeps the cache between turns and reads only what is new. With TQ1_0, a 16 GB card holds 1M with a q8_0 cache (about 14.5 GB in all), a 24 GB card even with f16 (about 21 GB). For example:

```bash
llama-server -m Ternary-Glimmer-TQ1_0.gguf -ngl all -fa on -c 131072 -ctk q8_0 -ctv q8_0 -ub 128    # 8 GB card
llama-server -m Ternary-Glimmer-TQ1_0.gguf -ngl all -fa on -c 1048576 -ctk q8_0 -ctv q8_0 -nkvo     # 8 GB card, cache in RAM
llama-server -m Ternary-Glimmer-TQ1_0.gguf -ngl all -fa on -c 1048576 -ctk q8_0 -ctv q8_0           # 16 GB card
```

A q8_0 cache is close to lossless; q4_0 costs more and is worth measuring on your own long inputs first. `-nkvo` moves the whole cache; keeping recent positions on the GPU and only older ones in RAM would need a change to llama.cpp and is left for later.

llama.cpp b13548 includes CUDA, Vulkan, Metal and CPU support for these three formats. TQ1_0 is the target for 8 GB cards. `llama-fit-params -m Ternary-Glimmer-TQ1_0.gguf -ngl all -fa on -c 32768 -ub 128 -fitp on` estimates the model, KV and compute buffers for your build and card. With the full model's tensor shapes at 32K context, `-ub 128` brings the estimate from 7,113 MiB down to 6,742 MiB, which fits an 8 GB card.

## Quick start

```bash
pip install -r requirements.txt
pytest                      # unit tests + a tiny end-to-end train/export on CPU
```

In Modal, create a secret called `huggingface` containing `HF_TOKEN`. Both generation and training will, for each request, use eight H100s, and you'll be charged separately for each. When one is done, wait for it and look at its logs, then proceed with the other.

```bash
modal run modal_app.py --stage download                                 # cache the base model
modal run --detach modal_app.py --stage generate --config configs/pilot.yaml
modal run --detach modal_app.py --stage train --config configs/pilot.yaml
modal run modal_app.py --stage export --config configs/pilot.yaml       # merged HF checkpoint
modal run modal_app.py --stage gguf --config configs/pilot.yaml         # TQ1_0 / TQ2_0 / Q2_0 GGUFs
```

To train locally, you can place the generated `selfgen-*.jsonl` files in `./runs/data/selfgen/`. The standalone generator requires vLLM 0.35+. Here are the commands to generate the pilot data and then train on eight GPUs.

```bash
python scripts/generate_selfdata.py --model unsloth/Muse-Glimmer-1.5-30B \
    --out-dir ./runs/data/selfgen --tokens 4.5e7
torchrun --standalone --nproc_per_node 8 -m tg.train --config configs/pilot.yaml \
    --override save.root=./runs --override 'data.sources.0.path=./runs/data/selfgen/selfgen-*.jsonl'
python -m tg.export --base unsloth/Muse-Glimmer-1.5-30B --run runs/pilot --out exports/pilot
python scripts/to_gguf.py --llama-cpp path/to/llama.cpp --model exports/pilot \
    --run runs/pilot --out runs/pilot/gguf
```

The last command needs a built `llama-quantize` in the llama.cpp checkout. Passing `--run` checks that the HF export matches the latest training step. Re-export after extending a run or upgrading from an export with no recorded step. The Modal GGUF stage checks this automatically.

For Phase 0, you can run it prior to generation with `--hf-only`. You'll want to keep the resulting file for all of your GGUF comparisons. At this vocabulary size, the reference cache will grow by around 200 MB per 1,000 input tokens. Make sure you have the free disk space before increasing the sample size.

```bash
python scripts/make_eval_text.py --config configs/pilot.yaml --out eval.txt --hf-only --chars 100000
python scripts/kld_gate.py --llama-perplexity path/to/llama-perplexity --text eval.txt \
    --base Muse-Glimmer-1.5-30B-Q8_0.gguf --candidate path/to/candidate.gguf -- -ngl 8
```

To generate the data on machines without vLLM, for example several with two RTX 3090s each, there's a container that runs the teacher as a Q8_0 GGUF in llama.cpp. It writes the same rows. See [apptainer/README.md](apptainer/README.md).

## Training on machines with two 24 GB GPUs

The Modal trainer needs the whole model sharded across eight 80 GB GPUs. When the hardware is a set of separate machines with two 24 GB cards and about 125 GB of RAM each, with no fast link between them, `tg.blockap` and `tg.e2eqp` train the same student on one such machine in two stages. Neither stage ever holds more than one teacher layer in GPU memory: `tg/stream.py` reads the teacher's safetensors one layer at a time and runs each layer of the real model code through `torch.func.functional_call`, and a test checks that the streamed teacher reproduces the model's own logits.

**Stage A, block-wise reconstruction (Block-AP).** Each decoder layer is converted to ternary on its own and trained to reproduce the teacher's output for that layer, on about 3M tokens of the generated rows, read from all shard files in turn and stratified by kind (only a few times the needed tokens are read, so a folder holding the whole generation is fine). The hidden states of the teacher and of the already-converted student layers below are kept in pinned host memory, so each layer trains on the input the student will actually give it, against the teacher's own output (the asymmetric target of GPTAQ-style calibration). The loss is the squared error relative to the size of the teacher's residual update, plus a small cosine term. The calibration rows are chosen once and saved in the state folder (`calib.pt`), so shards that arrive while the stage runs never change a resumed run. Every finished layer is saved atomically with the hashes of its config and calibration data, so a stopped job resumes at the next layer, and a test checks that a resumed run is bit-identical to an uninterrupted one. Measured at full layer width on two 24 GB A10G cards, stage A used 15 GB per card and trained at about 13,000 tokens per second, which makes about ten minutes per layer at the default 3M tokens and two epochs, and a night for all 52 layers.

**Stage B, end-to-end tuning of scales and norms (E2E-QP).** The ternary codes are now frozen and packed into 2 bits (about 6.3 GB for the whole model, kept on the GPU). What trains is every group scale and every norm, against KL(teacher || student) over the full vocabulary, which corrects the errors that the layer-wise stage accumulates across depth. The teacher runs layer-major over a chunk of rows at a time and keeps only its final hidden states, so each teacher layer is read once per chunk rather than once per step; the student runs with activation checkpointing and dequantizes each layer inside the checkpoint. Each optimizer step accumulates four micro-batches (about 32K tokens on two cards), which keeps the steps steady across a mix this varied. Generated rows stay whole up to 32K tokens (`gen_max_len`, in both stages), so long agent runs and long-document tasks keep their context; a row longer than a micro-batch is trained like the long text below, and a row longer than 32K keeps its first token and its end, where the teacher's own answer is. The list of shard files is fixed when the stage starts and shared by all ranks; files that arrive later are read once those are used up, and a resumed run skips the micro-batches of its chunk that it already trained on. One row in 200, chosen by a hash of the row, is held out (stage A skips it too), and the evaluation takes the kinds in turn, so it reports KL and top-1 agreement for each kind. Its state is saved every 20 minutes and on SIGTERM. With the codes and activations of all 52 layers accounted for, it peaked at 18 GB per card on the same A10Gs; at an estimated 150 to 250 tokens per second, the default 8M tokens take about half a day.

```bash
torchrun --standalone --nproc_per_node 2 -m tg.blockap --config configs/cluster.yaml
torchrun --standalone --nproc_per_node 2 -m tg.e2eqp --config configs/cluster.yaml
python -m tg.e2eqp --config configs/cluster.yaml --eval-only      # held-out KL and top-1 per kind
python scripts/cluster_export.py --teacher /path/to/teacher --state STATE/e2e --out exports/cluster
```

**Long sequences.** On CUDA the stack runs attention with FlashAttention's variable-length kernel (`stack.attention: auto`), which needs no attention mask, so its memory grows linearly with the length. A batch of 16K tokens or more runs each layer in pieces: the attention block, then the feed-forward block 8K tokens at a time, each recomputed in the backward pass, and stage A computes its loss in pieces too. Stage A takes a fifth of its calibration tokens as whole long-text sequences of 16K, 32K and 64K tokens, each its own step; stage B takes a quarter of its tokens as long-text rows of 32K tokens, keeping each layer's input in pinned host memory instead of on the GPU, and weighs every token of a step alike, so a long row counts by its length. Each chunk deals its long rows evenly to the cards, and they take the same places in every card's shuffled order (each ends its optimizer step), so neither card waits on the other or drops work the teacher has done, and a resumed run repeats nothing. Its evaluation adds KL and top-1 agreement by position (0-4K, 4K-32K, 32K-128K) on held-out long text, forward only. Measured at the teacher's layer sizes on one 24 GB card, stage A at 64K peaked at 20.8 GB and stage B with 32K rows, including the codes of all 52 layers, at 19.7 GB. The long text is built by `tg.longtext` when the job starts (see Data) and kept next to the state, so every stage and every resume reads the same rows; `LONG_TEXT=0` trains without it.

Both stages take `--set KEY=VALUE` overrides, and `cluster_job.sh` passes `STAGE_ARGS` to them, so a short trial needs no config edit, for example a learning-rate trial on the first four layers in its own state folder (`STAGE_ARGS="--layers 4 --set blockap.lr_weights=1e-4"`), or a check of whether the queries of the global layers, which decide what is read from far back, should stay in full precision: compare layer 3's `loss_after` with and without `--set quant.exclude=[k_proj,v_proj,global.self_attn.q_proj]` (+0.3 GB at Q8_0). Stage A's `loss_before` and `loss_after` are the mean over four batches spread across its lengths, measured on the first rank.

Two stage A choices are worth a trial on the first four layers before the full run, each in its own state folder: the starting codes, `blockap.init: fitted` (codes rounded from the teacher's weights with least-squares scales) or `gptq` (GPTQ with act-order on the layer's own inputs, which corrects each column's rounding error in the columns not yet rounded, at a few seconds per layer), and the learning rate, since a layer gets only about 300 steps (`--set blockap.lr_weights=1e-4 --set blockap.lr_scales=1e-4 --set blockap.lr_norms=1e-4`). Four short jobs on one machine compare them by `loss_after` on layers 0-3, about three GPU-hours in all. After stage B, `STAGE=eval STAGE_ARGS="--probe groups"` measures, for each kind of projection in the global and the local layers, how much KL the student loses by keeping it ternary, per GB that Q8_0 would cost instead (`--probe layers` does the same per layer), and writes `probe_groups.json`; it shows where a few hundred MB of full precision would help most.

Three stage B options are off by default: `e2eqp.bf16_sync` averages the gradients in bf16, which halves the traffic between machines but rounds them; `e2eqp.answer_weight` weighs the positions that predict the teacher's final answer more, and `e2eqp.train_kv` also tunes the full-precision keys and values (2.8 GB more on the GPU, so with 16K long rows).

`scripts/cluster_job.sh` wraps each stage for a batch job (`STAGE=blockap|e2eqp|eval|export`), downloads the teacher once and keeps the state in the job's checkpoint folder, and `apptainer/train.def` builds the container for it. Stage B can also run on several machines at once, as one data-parallel job: with `NNODES`, `NODE_RANK`, `MASTER_ADDR` and `MASTER_PORT` set on each machine (or with one process per GPU started by the cluster), only the gradients of the scales and norms travel between them, about 0.5 GB per step, which costs a few seconds on 1GbE against steps of two to four minutes. Fifteen machines then do in an hour what one does in half a day. Raising `e2eqp.tokens` with the machine count (to about 100M on fifteen) keeps the number of steps about the same, each with fifteen times the tokens; the learning-rate schedule follows the tokens. Each machine needs stage A's layers in its own state folder and the same rows at the same paths; rank 0 writes the checkpoint, and on resume the newest one is handed to every rank that lacks it. Stage A stays on one machine, since each of its one-second steps would wait for gigabytes of gradients. `scripts/cluster_export.py` writes the same `final/` tensors as the Modal trainer and merges them into a Hugging Face checkpoint, which `scripts/to_gguf.py` converts as usual. Both stages train on the text rows; rows with images need the vision tower and are left to `tg.train`. Stage B is a short correction, not a replacement for full distillation: where more GPU memory is available, the student it produces is a good starting point for `tg.train`.

In phases 2 and 3 we also want to read the data of the agents. So generate it beforehand:

```bash
modal run --detach modal_app.py --stage generate --config configs/phase2.yaml
modal run --detach modal_app.py --stage generate-agentic --config configs/phase2.yaml
```

For local training, repeat `--override` for each change, as in `--override quant.mode=lsq --override train.lr=1e-5`. For the Modal training stage, use one argument such as `--override 'quant.mode=lsq,train.lr=1e-5'`. When resuming, keep the same number of processes and tokens per optimizer step. New checkpoints record both. Older checkpoints can only check the per-process batch layout.

## Layout

```
tg/quant.py      TernaryLinear, STE, absmean / LSQ scales, export
tg/rotate.py     exact per-head Hadamard rotation of V/O
tg/model.py      loading (text-only or multimodal), conversion, FSDP wrapping
tg/data.py       streaming mixture, chat templating, packing, held-out split
tg/losses.py     chunked KL / CE / hidden-state losses and agreement metrics
tg/train.py      training loop: budget guard, eval gates, resumable checkpoints
tg/export.py     merge trained tensors into a standard HF checkpoint
tg/evaluate.py   student vs teacher on held-out text
tg/attention.py  variable-length FlashAttention for packed and long sequences
tg/stream.py     one teacher layer at a time from safetensors, packed ternary codes, long-sequence layers
tg/longtext.py   long-text rows from code repositories and books, built where training runs
tg/blockap.py    stage A of the two-GPU pipeline: layer-wise reconstruction
tg/e2eqp.py      stage B of the two-GPU pipeline: end-to-end tuning of scales and norms
scripts/         teacher sampling, prompt packs, GGUF conversion and check, llama.cpp KL gate,
                 eval text, two-GPU job script and export, long-context retrieval probe
apptainer/       containers for generating with llama-server and training on 24 GB cards
configs/         base settings, one file per phase, the pack registry and the two-GPU pipeline
modal_app.py     cloud launcher
```

## Data

The pilot run uses 85% of the documents generated by the teacher and 15% from FineWeb-Edu. In phases 2 and 3, 2% of the documents from the chat samples are moved to the agent steps (which are, as described below, roughly ten times as long), so that they comprise around 15% of the training tokens. Of course, this depends on the length of the documents. The generator model is asked to answer [Open Perfect Blend](https://huggingface.co/datasets/mlabonne/open-perfectblend) questions, using the 1.5 chat template. The four levels of reasoning effort are used equally, and the sampling and stop tokens are taken from `generation_config.json`. Around 15% of the time, rather than starting from a prompt, we start with a single random token. The 1.42M prompts can be cycled through up to four times, with new samples and efforts each time.

Generation targets count generated tokens only, not prompts, and a shard stops after the answer that crosses its target. The phase configs give cumulative targets, so running the generate stage again with `configs/phase2.yaml` or `configs/phase3.yaml` adds to the existing shards, as long as the shard count, prompt sources and seed stay the same. Training counts all packed tokens and rounds the target down to whole optimizer steps, with a minimum of one step. Warmup, evaluation and checkpoint intervals are also given in tokens (`warmup_tokens`, `every_tokens`), so they stay in place when the number of GPUs or the batch shape changes; a value given in steps still takes precedence.

Agent steps cover long runs of tool calls, file contents and test output,
where ternary models lose the most. The
`generate-agentic` stage takes recorded agent runs from
[SWE-rebench OpenHands](https://huggingface.co/datasets/nebius/SWE-rebench-openhands-trajectories)
(CC-BY-4.0, 67K runs written by Qwen3-Coder-480B, an Apache-2.0 model) and
[Hermes function calling](https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1),
converts their tool calls to Muse's native format, cuts each run before an
assistant turn and has the teacher write that turn, with its reasoning and
tool call, at a random reasoning effort. Earlier steps and the real tool
outputs stay as recorded, so no sandbox is needed. The cut point is chosen
so that the prompt falls into a length band: up to 6.5K tokens, which leaves
room for a typical answer in an 8K row, or 6.5K to 14K tokens for a later
16K-token stage (training sources can select a band with `min_tokens` and
`max_tokens`). A run that has no cut in the band drawn for it uses the
other. In practice the OpenHands system prompt and tool list alone take
about 7.5K tokens, so SWE-rebench cuts land between 7.5K and 14K tokens and
the short function-calling conversations fill the short band. Without the
bands, a random cut of these runs has a median prompt of 30K tokens. Each
pass draws new cut points. Failed runs are kept, since the teacher writes the new
turn; histories that repeat the same tool call three times in a row are
dropped. Runs on
the twelve SWE-bench repositories are left out, and so is any task whose
problem statement (the first user message) shares a 13-word sequence with
a SWE-bench test problem. Later turns are not checked. All steps of all
runs of one task share an id and stay on one side of the held-out split.

On machines with two 24 GB cards the generator works through prompt packs instead ([apptainer/README.md](apptainer/README.md#prompt-packs)). `configs/packs.yaml` lists about a hundred openly licensed datasets, which `scripts/build_packs.py` turns into up to 1.16M jobs: real user chats in many languages, documents in about 40 languages, code and competitive programming, math, science, instruction following, safety and over-refusal prompts, tool calls, agent runs from SWE-agent, OpenHands, mini-SWE-agent, Terminus and others, long documents for citation and transduction tasks, and charts, tables, scanned documents and math figures that the teacher answers through its own vision tower. Some jobs give the teacher only a domain and a language and let it write the question itself, others give it a persona or a document to write a task about. In all of them the teacher writes every answer, reasoning included. Answers recorded by other models are never targets: a short reference answer (a number, a choice, a constraint) is kept only for filtering, and the earlier steps of a recorded agent run are context, on which the student learns the teacher's predictions rather than the recorded text. Recorded tool calls and results are rebuilt into the template's native format (Hermes-style calls written as text included), and lines the template writes itself, such as the reasoning strength and the date, are removed from recorded system prompts, so the template writes them in its own form (a recorded run keeps the effort it was made at; other jobs draw one). Efforts lean toward xhigh, the template's default: every kind gets a fifth or more of it, and code, math, science, tool and agent jobs, for which the model card recommends high or xhigh, get mostly those two. Transduction jobs, whose answers run as long as their input, size their output limit from the reference answer. Every job is checked against GSM8K, MATH-500, HumanEval, MBPP, IFEval, AIME 2024 and the SWE-bench test issues for shared 13-word sequences (agent runs on their task statement). A sequence found in three or more eval items, such as a traceback line or an install command, identifies none of them and is not counted. Runs on the twelve SWE-bench repositories are dropped. The manifest written with the packs records every source's licence, revision and counts.

In a pack, the cuts of one recorded agent run share a long prompt. They are assigned to the same machine, kept next to each other in the shuffled order, given the same date and reasoning effort, and each is sent only after the cut before it is answered, so llama-server can reuse the shared prefix from a slot or from its prompt cache in RAM.

For long context, `tg.longtext` builds rows from code repositories and books when a training job starts, since both stages take their targets from the teacher's forward pass and these rows need no generated answer. They are 18 permissively licensed repositories at pinned tags (CPython, NumPy, pandas, Go, etcd, PostgreSQL, SQLite, curl, Lua, libuv, Julia, React, Nest, Guava, Newtonsoft.Json, Rails, regex and hyper), leaving out the repositories of SWE-bench, SWE-bench Multilingual and Multi-SWE-bench, and ten public-domain books from Project Gutenberg (nine novels and Goethe's Faust), two of them in Spanish and German, about 21M tokens in all. Each document is one user turn in the teacher's chat template, as an agent would see a large file listing or an attached book: a repository gives about five stretches of its source files in directory order, of about 150K tokens each, spread over the whole tree, and a book is given whole. Training reads the first 16K to 64K tokens of a row, the evaluation the first 128K. The last stretch of every repository and two of the books are held out, and four repositories (CPython, Go, PostgreSQL and Guava) also give a held-out document that fills the 1M context but for room for a question and its answer, from a part of the tree that training never sees, for checks at full context in llama.cpp. A KL measurement at that length is not practical there (llama.cpp would have to store the full-vocabulary log-probabilities of a million positions, hundreds of gigabytes), so those documents are for retrieval questions asked of the teacher and the student alike: `scripts/long_probe.py` places a made-up fact at several depths of a document cut to 128K, 256K or 1M tokens, asks for it at the end through llama-server, and reports the share of correct answers per length and depth.

Some public Muse samples, e.g. [DaoCloud's OPB-100K](https://huggingface.co/datasets/DaoCloud/Muse-Glimmer-OPB-100K), are taken from Muse Glimmer 1.0. Since the chat template, system prompt and reasoning controls of 1.0 differ from 1.5, they are not included.

Stable hashes reserve a small portion of each source for evaluation. Samples that share an id (and thus the same prompt) stay on the same side. The WikiText-103 test set is used for evaluation only. There is no cross-source deduplication, so related prompts can still appear in both splits. Training distills all positions, including prompt tokens. Documents are packed into rows with attention masked at document boundaries, as at inference. A generated document longer than a row gets one row that holds the start of the teacher's answer with the prompt right before it (at least a quarter of the row), and the rest of the document still trains in further pieces. Other documents longer than a row are cut into rows from their end. External datasets remain subject to their own licenses/terms.

## Release

All the checkpoints, GGUFs (TQ1_0, TQ2_0 and Q2_0), training logs and eval results will be uploaded to Hugging Face, under the license (Apache-2.0) and usage policy of the base model. The main release here is the faithful ternary conversion.

## License

Code: MIT (see `LICENSE`). Model weights follow the base model's license.
