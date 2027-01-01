# Ternary Glimmer

Can a ternary decoder preserve the reasoning, tool use and long-context behavior of [Muse Glimmer 1.5](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B) while fitting text inference on an 8 GB GPU? We study how much of the error introduced by rounding weights to three values can be recovered by layer reconstruction, full-vocabulary distillation and a final pass on longer documents.

The training setup shapes the method. A pair of 24 GB GPUs can fit one teacher layer at a time for calibration and a packed student for scale tuning. For end-to-end weight updates we distribute the 52 layers across machines connected by ordinary Ethernet. This lets us compare a two-GPU baseline against a larger distributed experiment using the same teacher, data format and evaluation code.

Training is in progress. The [generated dataset](https://huggingface.co/datasets/SummusStuprator/muse-glimmer-1.5-distill-905m) is public. Final task scores, retrieval accuracy and peak memory of the exported student remain to be measured.

Compute support from **Patchwork Labs / Project Ganymede**.

[Recipe](#the-recipe) · [Quick start](#quick-start) · [Training guide](apptainer/README.md) · [Data](#data) · [Export and evaluation](#export-and-evaluation) · [Memory estimates](#memory-estimates)

## How it works

1. **Quantize the decoder.** In each output row, 256 consecutive weights share a learned scale `s`. A forward pass uses `−s`, zero or `+s`. Each code carries at most log₂(3) ≈ 1.585 bits of information. The actual storage also depends on block packing, scales and the tensors left dense. We fit the initial scales by least squares and use a straight-through estimator to update latent weights. The cluster recipe keeps the key and value projections dense and freezes the embedding and output tables. It trains the text decoder only.
2. **Distill the teacher’s distribution.** A Q8_0 teacher generates examples. The original BF16 teacher then scores the same token sequences, including prompt positions. Stages B–D minimize KL(teacher ‖ student) over the full 202,048-token vocabulary. The loss applies the LM head to chunks of positions. Materializing both sets of BF16 logits at once would cost about 3.3 GB at 4K positions or 26.5 GB at 32K.
3. **Separate training error from conversion error.** The trained ternary blocks map directly to llama.cpp’s TQ1_0, TQ2_0 and Q2_0 formats. [The converter](scripts/to_gguf.py) checks the decoder tensor types and verifies the ternary matrices against their BF16 values. Quantizing the dense K/V projections to Q8_0 and the embedding and output tables to Q6_K adds another source of error. Measure it on a fixed evaluation set.

### Notes specific to Muse Glimmer 1.5

- The [attention implementation in transformers](https://github.com/huggingface/transformers/blob/main/src/transformers/models/muse_glimmer/modeling_muse_glimmer.py) for Muse Glimmer applies a sigmoid gate elementwise to the output before the output projection. This gate breaks the V/O rotation identity, so for Muse you should keep `quant.rotate_vo: false`.
- The 13 global layers have no RoPE. The other 39 use 2,048-token sliding attention. The chunked head must reproduce the teacher’s output multiplier and logit soft cap of 20.
- The model configuration allows 1,048,576 positions. A uses calibration sequences up to 64K, and the long-text evaluation checks positions up to 128K. Test retrieval at longer lengths separately.
- The 1.5 chat template includes a `reasoning_effort` parameter (low, medium, high, or xhigh) and defaults to xhigh. The generator picks one per prompt.
- `generation_config.json` samples at temperature 1, top-p 0.95 and top-k 64, stopping on `<|end_of_text|>` or `<|eot|>`. `<|eom|>` closes the reasoning block without ending the turn.

## The recipe

Each stage addresses a different source of error. The table gives the reference run settings for machines with two RTX 3090s and about 125 GiB RAM each. The long-text percentages are token targets.

| Stage | What changes | Reference run on these machines |
|---|---|---|
| A · [Block-AP](tg/blockap.py) | Fit each layer to the teacher's output, using the preceding student layers as input | One machine, 1.5M calibration tokens reused for five epochs, 30% long text |
| B · [E2E-QP](tg/e2eqp.py) | Freeze the ternary codes and tune scales and norms end to end | Four machines, 8M tokens, 16K generated and long rows, 131,072-token chunks, one accumulation step |
| C · [Pipeline](tg/pipeline.py) | Update the latent weights, scales, norms and dense K/V projections across all 52 layers | Twelve machines, 24 pipeline ranks, 4,096 tokens per micro-batch, 24–48 micro-batches per step, 20% long text |
| D · [Long-context polish](tg/e2eqp.py) | Freeze codes again and tune scales, norms and K/V against longer sequences | First candidate from C, 16M positions, 16K windows, 75% long text |

The **run overrides** for A and B reduce the base configuration of 3M calibration tokens and four epochs for A and 32K row limits for B. Those larger settings exhausted host memory on these nodes. Check the [launch settings](apptainer/README.md#training-container) before starting a job, and monitor pinned host memory as well as VRAM.

Stage C uses warmup, a stable learning rate and a final decay (`pipeline.schedule: wsd`). The reference settings warm up over 20M positions and reserve up to 400M for decay to 10% of the peak rate. With `END_BY`, the scheduler estimates how much work will fit from observed throughput and reserves at least 45 minutes for saving, gathering and evaluation. The large value of `pipeline.tokens` in the YAML lets the deadline govern this run.

For a fixed-budget experiment, leave `END_BY` unset and choose `pipeline.tokens`, `pipeline.warmup_tokens` and `pipeline.decay_tokens` together. Keep the sum of warmup and decay below the budget if you want a stable middle phase. Record actual positions and optimizer steps alongside elapsed time. Packing and automatic micro-batch counts change how many tokens each step sees.

### Testing a lower latent learning rate

The cluster config evaluates the starting weights and repeats the held-out check every 10 million positions. Each periodic score appears in the coordinator log. Only the final gather writes `eval.json`. Checkpoints carry the evaluation cursor across restarts. A pre-update evaluation starts a new interval. With startup scoring disabled, an older checkpoint with no cursor triggers one catch-up measurement if already overdue.

The [recovery experiment](configs/stage-c-recovery.args) tests a latent weight learning rate of `1.5e-5`. The control uses `5e-5`. Both retain the same scale, norm and dense rates. Start from the same immutable parent and keep the data, partition, update count and schedule identical. The lower rate is experimental. Compare KL and top-1 agreement on the same panel and use a separate set of tasks before selecting an export.

For isolated short trials, use `--probe-steps N` on both arms with fresh scratch directories and no deadline. This counts additional updates from the parent, scores the baseline and endpoint and disables trainer checkpoint writes and pruning. Use a fixed micro-batch count. Check that the logged panel digest and every completed step's planned batch digest match. A prefetched batch without a completed step does not count. A compact parent starts both arms with fresh optimizer state and the same learning-rate ramp.

### Checkpoints and continuation

The reference Krater run disables exact optimizer checkpoints. The following step folders and retention rules apply when the launcher sets `pipeline.step_root`. Outside Krater the launcher normally updates `STATE_DIR/pipeline` in place. C exports compact shards approximately **hourly** at step boundaries and on a clean stop. Each machine writes `step-N/DONE` last. The local pruning policy retains the two newest ordinary steps and protects the pre-decay step with `KEEP`. Each distributed set with int8 latents takes roughly 31–32 GB in total. Budget room for the incoming set, a protected set, the final gather and other jobs, and check remote storage separately.

- With a cluster step root, `pipeline.keep_best_eval=true` exports a new lowest periodic held-out KL when measured and exempts that step from local rotation. Read `best_eval.step`, `kl`, `top1`, and `panel` in the latest `pipeline_meta.json`. The starting model and final gather are separate references. This uses up to one additional compact set. It never sets the pre-decay `KEEP` marker. Check that every host has uploaded its shards before relying on remote recovery. The default exporter still selects the latest whole step. To evaluate the best step specifically, attach only that step from each host.
- On a cluster restart, the launcher reads `KRATER_RESUME_STEP`. Compact recovery restores the row cursor and model with fresh optimizer state and a short learning-rate ramp. Exact recovery requires separately enabled full checkpoints on every rank.
- For a new cluster, attach the same step from **every original machine**, the identical ordered generation files and long corpus. Preserve the run ID, data paths, seed, quantization and stream settings. A gathered export alone normally lacks the remote latent weights.
- On the current source, `--set pipeline.carry_step=latest` chooses the newest complete compatible shard set among the attached step folders and preserves an ordinary step's decay state. Use `--set pipeline.carry_step=N` with a genuine pre-decay `KEEP` to extend the plateau. Never manufacture a marker on an in-decay step. Older pinned images may support only the numbered form.
- At completion, rank 0 gathers a compact model. After interruption, use `STAGE=pipeline-gather` on a resumable cluster or assemble a complete set through [tg.krater](tg/krater.py) before D or export.

## Memory estimates

The 52 blocks that make up the decoder have a total of 25,163,726,848 linear weights (including the attention gates). Of these, 24,986,517,504 are ternary and 177,209,344 are dense K/V weights. The two untied 202,048 × 6,656 tables each take 1.103 GB in Q6_K. The estimated sizes of the text weights (excluding metadata, norms and the separate vision projector) are as follows:

| Ternary format | Decoder incl. Q8_0 K/V | Total text weights | GPU weights if embeddings stay in RAM |
|---|---:|---:|---:|
| TQ1_0 | 5.459 GB | 7.665 GB / 7.14 GiB | 6.11 GiB |
| TQ2_0 | 6.630 GB | 8.836 GB / 8.23 GiB | 7.20 GiB |
| Q2_0 | 7.216 GB | 9.422 GB / 8.78 GiB | 7.75 GiB |

These estimates use 54, 66 or 72 bytes per 256 ternary weights, 34 per 32 Q8_0 weights and 210 per 256 Q6_K weights. They exclude norms, metadata, runtime buffers, vision, driver overhead and the KV cache. Confirm actual placement in the loader log, and measure memory under prompt processing and generation before spending spare VRAM.

**Long context.** Each position costs 13,312 bytes of f16 cache in the global layers (13 layers, keys and values, 2 heads of 128); the sliding layers add a fixed 82 MB. For one sequence of length L, an ideal sliding cache stores `512 × (13 × L + 39 × min(L, 2048))` values: at 256K tokens that is 3.33 GiB in f16, 1.77 GiB with `-ctk q8_0 -ctv q8_0`; at the full 1M it is 13.08 and 6.95 GiB. Allocation depends on the backend, context padding and slot count.

Start with a short context and one request. Measure the GPU and host peaks during both prompt processing and generation. Increase context gradually, then repeat with CPU cache offload (`-nkvo`) if necessary. At 1M the Q8_0 cache alone needs about 6.95 GiB of host memory when offloaded, in addition to any CPU-resident weights, scratch buffers and the rest of the system.

```bash
llama-server -m Ternary-Glimmer-TQ1_0.gguf -ngl all -fa on -c 8192 -ctk q8_0 -ctv q8_0 -ub 128
# Alternative placement for the same context
llama-server -m Ternary-Glimmer-TQ1_0.gguf -ngl all -fa on -c 8192 -ctk q8_0 -ctv q8_0 -ub 128 -nkvo
```

Compare cache formats on your own retrieval and tool-use examples. Cache quantization can change predictions, and CPU offload can reduce throughput substantially.

llama.cpp b13548 includes CUDA, Vulkan, Metal and CPU support for these three formats. TQ1_0 is the target for 8 GB cards. `llama-fit-params -m Ternary-Glimmer-TQ1_0.gguf -ngl all -fa on -c 32768 -ub 128 -fitp on` estimates the model, KV and compute buffers for your build and card.

## Quick start

### Check the method on CPU

From the repository root in a fresh Python environment, run the small-model tests. They exercise split consistency, data coverage, a checkpoint with a mismatched parent and the transition from a gathered C model to D. They use synthetic inputs and do not download the 30B teacher.

```bash
python -m pip install -r requirements.txt
python -m pytest -q tests/test_recipe.py tests/test_pipeline.py::test_polish_continues_from_the_gathered_result
```

### Train a baseline on two 24 GB GPUs

Use Linux with a compatible CUDA build of PyTorch or the [training container](apptainer/README.md#training-container). Start with the generated JSONL shards described under [Data](#data). The launcher downloads the teacher and builds the separate book and code corpus on first use. Put the teacher cache and state on persistent storage. The teacher alone takes about 60 GB.

```bash
export NGPU=2 ROWS_DIR=/data/selfgen MODEL_DIR=/data/teacher STATE_DIR=/data/run-ab/state
export PYTHON=python
python -m scripts.audit_cluster_rows --rows '/data/selfgen/**/*.jsonl' --micro 16384 --target 8000000 --share 0.25

STAGE=blockap STAGE_ARGS='--set blockap.calib_tokens=1500000 --set blockap.epochs=5' \
    bash scripts/cluster_job.sh

b_args='--set e2eqp.grad_accum=4 --set e2eqp.long_max_len=16384 --set e2eqp.gen_max_len=16384 --set e2eqp.chunk_tokens=131072'
STAGE=e2eqp STAGE_ARGS="$b_args" bash scripts/cluster_job.sh
STAGE=eval STAGE_ARGS="$b_args" bash scripts/cluster_job.sh
```

The audit uses B’s generated-row limit and 25% long-text target to estimate how much data survives truncation. Here `--micro` sets the audit window. The trainer still packs short examples into 4,096-token micro-batches. For C use `--micro 4096 --share 0.20` with your own `--target`. B needs enough usable rows to finish its 8M-position budget. If the loader runs out, add new immutable shards and resume. Keep long-text files out of `ROWS_DIR`.

With two GPUs, four accumulation rounds of 4,096 short-row positions per GPU give roughly 32K positions per update. The four-machine reference uses eight GPUs and one round. Long rows and packing change the exact count. Keep the world size and effective settings fixed when resuming B.

The resulting `$STATE_DIR/e2e` is a useful baseline in its own right. For an A-only comparison, run the same evaluation command after A and before the first B update, and save those metrics separately. To stop at B, use the [export steps](#export-and-evaluation) with `EXPORT_FROM="$STATE_DIR/e2e"`. To continue, retain A’s latent layers as well as B’s output and follow the [multi-host launch guide](apptainer/README.md#launch-settings).

## Training on machines with two 24 GB GPUs

Stages A and B stream the teacher one layer at a time. [tg/stream.py](tg/stream.py) reads safetensors and runs each layer with `torch.func.functional_call`. A test checks the streamed teacher against the model’s own logits. The trials below include eight-layer slices, small models and individual GPU measurements. Compare values within the same trial. Full-model quality must be measured independently.

### Stage A · Block-wise reconstruction

Each decoder layer is converted to ternary on its own and trained to reproduce the teacher's output for that layer, on a calibration mix of 1.5M tokens reused over five epochs. Generated examples are read from all shard files in turn and stratified by kind (only a few times the needed tokens are read, so a folder holding the whole generation is fine). The hidden states of the teacher and of the already-converted student layers below are kept in pinned host memory, so each layer trains on the input the student will actually give it, against the teacher's own output (the asymmetric target of GPTAQ-style calibration). The loss is the squared error relative to the size of the teacher's residual update, plus a small cosine term.

While a layer trains, the weights whose code is zero also pass a quarter of their latent value through to the output (`blockap.deadzone: 0.25`, down to nothing by 60% of the layer's steps, after a dead-zone idea from small-model trials), so the gradient sees what they would add if they left zero; on eight real layers it lowered the held-out KL slightly but at every point measured (0.2555 against 0.2560 after stage A, 0.2367 against 0.2371 after B, 0.1953 against 0.1960 after 8M tokens of stage C).

The calibration rows are chosen once and saved in the state folder (`calib.pt`), so shards that arrive while the stage runs never change a resumed run. Every finished layer is saved atomically with the hashes of its config and calibration data, so a stopped job resumes at the next layer, and a test checks that a resumed run is bit-identical to an uninterrupted one.

**Earlier calibration experiments.** Measured at full layer width on two 24 GB A10G cards, stage A used 15 GB per card and trained at about 13,000 tokens per second, which makes about ten minutes per layer at 3M tokens, two epochs and micro-batches of 8192 tokens. The earlier four-epoch trial used micro-batches of 4096 tokens, four times the optimizer steps on the same calibration set, in 2.3 times the time (eight real layers on an H100: 16 minutes instead of 7), so about a day for all 52 layers: on those eight layers the held-out KL after stages A and B fell from 0.2372 to 0.2042 (top-1 agreement 0.495 to 0.525) with the dead zone above, while four epochs alone gave 0.2107 and the smaller micro-batches alone 0.2197, so the two-epoch setting was well short of converged. The gain survives stage C: after 8M tokens of it, the student from the longer stage A reached 0.1766 (top-1 0.576) against 0.1906 (0.566).

### Stage B · End-to-end scale and norm tuning

The ternary codes are now frozen and packed into 2 bits (about 6.3 GB for the whole model, kept on the GPU). What trains is every group scale and every norm, against KL(teacher || student) over the full vocabulary, which corrects the errors that the layer-wise stage accumulates across depth. The teacher runs layer-major over a chunk of rows at a time and keeps only its final hidden states, so each teacher layer is read once per chunk rather than once per step; the student runs with activation checkpointing and dequantizes each layer inside the checkpoint.

The reference run uses eight GPUs with `grad_accum=1`, 131,072-token chunks and a 16K limit for both generated and long-text rows. A’s generated rows can reach 32K. Each overlength generated example keeps its first token and the end containing the teacher answer.

The list of shard files is fixed when the stage starts and shared by all ranks; files that arrive later are read once those are used up, and a resumed run skips the micro-batches of its chunk that it already trained on. About one generated prompt family in 200 is held out (stage A skips it too), and the evaluation takes the kinds in turn, so it reports KL and top-1 agreement for each kind. Its state is saved every 20 minutes and on SIGTERM. In a separate two-card benchmark, with the codes and activations of all 52 layers accounted for, it peaked at 18 GB per card on two 24 GB A10Gs; at an estimated 150 to 250 tokens per second, the default 8M tokens take about half a day.

### Stage C · Pipeline distillation

Stage A fits one layer at a time against the teacher’s output. B fixes the codes while training scales and norms jointly. C lets the codes change again, so the final loss can correct errors throughout the decoder. Stage C does that end-to-end training on many small machines by spreading the layers over every GPU of every machine (pipeline parallelism): each GPU holds a few consecutive layers twice, the teacher's in bf16 and the student's trainable fp32 copy, and hidden states pass from GPU to GPU, the student's and the teacher's going forward and the student's gradient coming back. The last GPU holds the output head and computes KL(teacher || student) over the full vocabulary; the cosine losses between hidden states (`pipeline.hidden_layers`) are computed on the GPU that holds the layer. Before compression, the main traffic on the 1GbE links consists of three hidden states per micro-batch and hop, about 160 MB for 4K tokens.

The pipeline alternates one forward and one backward pass (1F1B). Early ranks have many micro-batches in flight. They save layer inputs and recompute each forward pass during backward. The last ranks can retain their graphs when no more than `pipeline.keep_graphs` micro-batches are active. `pipeline.stash_host` moves saved inputs to host memory. The reference recipe caches ternary weights once per optimizer step and applies the straight-through estimator to the accumulated gradient.

Each direction between neighboring GPUs has a separate process group. Receives are posted one micro-batch ahead. Gloo transfers the messages via pinned host memory. This avoids a deadlock seen when a GPU waited for an outstanding receive while its neighbor was also blocked on device synchronization. Set `GLOO_SOCKET_IFNAME` to choose the network interface. On a two-A10G test the Gloo path took about 2% longer per step, while each GPU’s own compute finished about 3% faster.

AdamW keeps fp32 master weights and moments in host memory (`pipeline.optimizer: cpu`, about 5.5 GB of RAM per layer), so a GPU holds only bf16 teacher layers and fp32 student weights and gradients, about 5.5 GB per layer, which fits two or three layers on a 24 GB card. With `pipeline.host_weights` the fp32 latent weights stay in host memory as well, as the optimizer's own copies, and the GPU keeps per layer only the teacher (0.9 GB), the step's ternary weights (0.9 GB) and their gathered gradient (1.8 GB), so four layers fit; each step copies the weights to the GPU twice and the gradient back once, and the corresponding small-model test checks numerical equivalence.

The reference run starts from stage B’s output, placing every weight where stage A's int8 latent left it inside its ternary bucket but at least `pipeline.init_margin` of a scale from the bucket's edges (see below), or, without latents, at the teacher's weight moved just inside the bucket of its trained code. The [checkpoint policy](#checkpoints-and-continuation) trades exact optimizer recovery for compact hourly exports.

**Communication precision.** Between machines the teacher's hidden state travels as int6 of its difference from the student's, one scale per 128 values (`pipeline.wire: int6`), and the gradient as int6 too (`wire_grad`), which takes each machine's outbound traffic per micro-batch of 4K tokens from 164 to 97 MB (111 MB with int8). On eight real layers with every boundary coded, int6 for both ended a run of 8M tokens at a held-out KL of 0.2195 against 0.2190 with the exact wire and 0.2191 with int8, while int4 for both cost 0.9%.

The student's own state cannot take such a code (as int8 or FP8 of itself it moved the output by a KL of 1e-3 to 2e-3), but most of its bf16 bits are predictable: `pipeline.wire_state: e5m7` sends each value's sign and mantissa as a byte and its exponent as five bits below the largest exponent of its block of 128, which keeps every value within 2^30 of its block's largest exactly. On two 2K-token web texts through all 52 real layers with twelve hops it changed no value at all, and it brings the traffic to 87 MB; `e4m7` (12 bits) zeroed about 3 values in 10,000 and moved the output by a KL of 3.6e-5, a twelfth of what bf16 arithmetic itself does.

On the real teacher with twelve such hops, its output distribution moved by a KL of 5.5e-4 with a student 10% or 30% away from it, which is what any perturbation of the bf16 computation does (bf16 against fp32 arithmetic gives 4.4e-4), and the int8 gradient of a real KL loss kept a cosine of 0.99997 with the exact one; FP8 (`fp8`) takes the same bytes with four times the error, and `exact` sends bf16.

On SIGTERM the ranks drain work in flight and can discard an incomplete step. A compact restart recovers the saved cursor with a fresh optimizer. Exact replay requires full optimizer checkpoints and matching rank layouts. Besides the generated rows, a share of the tokens (`pipeline.long_share`, 20%) is long text, books and code cut to one micro-batch, the same rows stages A and B mix in, since in small-model trials a mix of generated answers alone lost more on text unlike them. The tests check that the gradients of a step, gathered from every rank, equal a plain single-process computation of the same loss, for one, two and three ranks, every layer split and recompute setting.

#### Adapting the pipeline to your machines

Start with `STAGE=netprobe` using the same node order and rendezvous settings as training. Compare the slowest link in both directions. Each rank holds consecutive layers. The first also handles embeddings, while the last computes the full-vocabulary loss. A rank with more in-flight activations can run out of memory even if its layer count matches a neighbor’s.

The [reference partition](apptainer/README.md#launch-settings) assigns 52 layers across 24 ranks. For a different topology omit `pipeline.layers` to use the automatic partitioner, then measure peak memory and step time on every rank. Alternatively provide one integer per rank, summing to 52. Only the last rank may hold zero layers. A balanced estimate of compute time does not guarantee a memory fit.

Keep the synchronous pipeline as the comparison point. Record tokens/s, optimizer updates, held-out KL by kind, peak memory and the fraction of codes that change. Compare runs at matched training positions and wall time to see whether a throughput gain also improves the model.

**Stage C's result.** Every save writes each rank's layers to its own machine's disk, and a finished run then gathers all of them onto rank 0's machine. After a stop the gathered copies there are older than the local layers, so the folder is marked as not gathered until `STAGE=pipeline-gather` (`--gather`) has run again; the export, `scripts/cluster_export.py` and stage D refuse it until then, and `eval.json` is exported only when it scored that same step. Each export goes to a new `OUTPUT_DIR/student` that must not exist yet.

**Krater inputs.** Attach A’s layers, B’s completed state and the original long corpus for a fresh C run. Without `ROWS_DIR` or `ROWS_REPO`, the launcher looks for a `rows/` input and then for generation outputs under `jobs/*/outputs/`. Use the same paths on resume. For C recovery, see [Checkpoints and continuation](#checkpoints-and-continuation). For D and export, supply the coordinator’s finished gather or all shards of a single complete step. Keep the original distributed shards for continued training.

**Stage C's first steps and its codes.** The step log counts the codes that changed at each update (`flips`) and splits the gradient's norm by kind of parameter (ternary latents, scales, norms, and the full-precision `k_proj` and `v_proj`). On eight real layers it showed what the first steps did to a strong start: stage A's int8 latents (`blockap.save_latent: int8`) leave about 1% of the weights exactly on a threshold, stage C placed them only a thousandth of a scale inside their bucket, and AdamW moves every weight by about the learning rate at each step whatever its gradient, so 0.35 to 0.62% of all codes flipped at the first update and about 0.2% at every update after. The batch KL went from 0.22 to between 1 and 3 and stayed there for dozens of steps.

`pipeline.init_margin` starts every latent that far inside its code's bucket, which leaves the codes, and so the starting model, as they were. After 8M tokens the held-out KL was 0.2105 (top-1 0.541) without a margin, 0.1960 (0.556) with 0.05 of a scale and 0.1906 (0.565) with 0.15, the largest single gain of stage C's trials. A weight then needs about margin x scale / learning rate steps to reach a threshold, some 40 at 5e-5 and 100 at 2e-5, which cost the short trial at the lower rate (0.2115) and is a small part of a cluster run.

`pipeline.hysteresis: h` keeps a weight's code until it is more than h of a scale past the threshold (the checkpoints and exports keep the codes held, so a run resumes exactly); it steadied the codes further and led until 6M tokens, but ended behind the margin alone (0.1976 and 0.2029 with margins of 0.05 and 0.15), so it is off.

**Stage C's steps, batch and replicas.** In an earlier 30-GPU sizing example on 1GbE, one pipeline was held back by the network rather than by the GPUs: a micro-batch of 4K tokens takes about 0.74 s on each link between machines with the int6 codes (0.86 s with int8) and about 0.57 s of compute for two layers, and every step also waits while the pipeline fills and drains (P - 1 micro-batch times). How many micro-batches a step should hold is a question of the training itself, so the run measures it: with `pipeline.noise_scale` every rank records the size of its gathered gradient after each micro-batch, and since after i micro-batches E|S_i|^2 / i = i |G|^2 + tr(cov), a straight line through a step's values gives the gradient noise scale B = tr(cov) / |G|^2 (McCandlish et al. 2018), logged in micro-batches and tokens. Below B more tokens per step still save steps; far above it they are wasted. On eight real layers it was a few micro-batches, and a step of 32 micro-batches did much worse than one of 8 at the same tokens, so compare optimizer step counts as well as tokens.

`micro_batches: auto` therefore chooses each step's count: a step of B micro-batches costs about S_min (1 + B_noise / B) steps to the same loss, each taking (M + q) micro-batch times, where q covers the filling and draining and the time between steps, so it takes M = sqrt(B_noise q / R) for R replicas, between `micro_min` and `micro_max`; q is measured, the choice is kept in the checkpoint, and a resumed run takes the same counts.

`pipeline.replicas: 2` runs two pipelines of half the GPUs each (about four layers per GPU, still fitting 24 GB with `host_weights`), each taking half of every step's micro-batches; both use their GPUs fully, but their gradients have to be exchanged before every update (about 3.7 GB per machine and step in `replica_wire: fp8`, half a minute on 1GbE), so they pay off only while the noise scale is large.

The exchange uses FP8 (e4m3, one fp32 scale per 128 values) rather than int8: AdamW divides each value by its own running size, so the small values that int8 rounds to zero would lose their updates, and in a simulation of 200 AdamW steps on heavy-tailed gradients int8 moved the weights 27 to 38% away from the exact sum (with or without stochastic rounding), FP8 0.4% and bf16 0.03%. Every replica decodes the same bytes and adds them in the same order, so the replicas stay identical bit for bit; a SIGTERM drops the step on every replica, and checkpoints carry the replica in their names.

`python -m tg.netprobe` under the same torchrun settings (`STAGE=netprobe`, a minute, no downloads) measures every hop with both directions loaded at once, marks the ones between machines, and prices each wire setting on the slowest machine's link.

**Steps without a flush (`pipeline.overlap`).** With `overlap` the pipeline never drains between steps (PipeDream-2BW): the first rank starts the next step's micro-batches while the last ones of the step before are still on their way back, every step runs on the weights made by the update of two steps before, and each gradient is applied one step late. Each rank keeps two versions of its ternary weights and other parameters on the GPU, and the fp32 latents and scales from before each update in host memory, for the gradient of the step that ran on them; a thread of its own exchanges the replicas' gradients, takes the gradient norm and runs AdamW while the GPUs go on, and rank 0 reads the next steps' rows on another. The pipeline drains only to evaluate, save, export or stop, a checkpoint keeps the gradient not yet applied, and `micro_batches: auto` takes the fewest micro-batches that keep every GPU busy. The tests check that the result equals `pipeline.delay_update` (the same arithmetic on a flushed pipeline) bit for bit, with and without replicas, recomputation, hysteresis, prediction and a last stage that holds only the head, and that a SIGTERM and a resume end exactly where an uninterrupted run does.

The late gradient is what costs. On eight real layers it made the batch KL climb from 0.22 to 0.37 within nine steps with no code flipping. Lowering one kind of parameter's rate at a time to 5e-6 (the step log shows the gradient norm by kind) pointed at `k_proj` and `v_proj` (KL 0.257 at step 9 instead of 0.371) and then the scales (0.323); the norms' rate changed nothing.

With `lr_dense` and `lr_scales` at 5e-6, which cost nothing without the delay (0.1906 after 8M tokens either way), and `pipeline.predict`, which runs each step on every parameter extrapolated one update ahead (2 X_t - X_t-1, after PipeMare and SpecTrain), the first 35 steps matched the synchronous run. Once codes began to flip the gap opened again, and the run ended at 0.2035 against 0.1906, about where the synchronous run is with 60% of the tokens. Without prediction the late gradient cost 12% over steps 36 to 70, and 11% when only the continuous parameters were predicted; neither hysteresis nor a lower rate for the latents closed the gap, while in small-model trials the same setting came within 0.7%.

Streaming saves the drain, P - 1 micro-batch times a step, but needs at least P micro-batches a step, and by the cost model of `micro_batches: auto` that gain is about what the late gradient costs here, so `overlap` is off. `--set pipeline.overlap=true --set pipeline.predict=true --set pipeline.lr_dense=5e-6 --set pipeline.lr_scales=5e-6` turns it on for a model or cluster where the gap is smaller.

### Stage D · Long-context polish

Stage C trains on rows of 4K tokens. Stage D then runs stage B's trainer once more from stage C's result, with the codes frozen and the `polish:` settings over stage B's: three quarters long text at up to 16K tokens, and `k_proj` and `v_proj` trained along with the scales and norms (`train_kv`). These set how the global layers' attention spreads over a long context, which a 4K window says little about. In small-model trials it took 6% of stage C's tokens, at 8K, and lowered the KL at positions 4K to 8K by 6.1% and on out-of-domain text by 3.6%, with the in-domain KL unchanged (scales and norms alone: 3.7% and 2.0%).

Time a disposable 1M-position trial before the 16M-position comparison. Consider a separate 50M candidate from the same Stage C parent if the first trial improves long-context fidelity without hurting short tasks. See the [release checks](RELEASE.md) for runtime sizing and paired evaluation.

Stage D writes to `STATE/polish` and keeps its own checkpoint there, so it never touches stage C's folder. `STAGE=polish STAGE_ARGS=--eval-only` before it evaluates stage C's result the same way, including the KL by position up to 128K, and `STAGE=export` takes the polished student unless `EXPORT_FROM` names another folder. Each machine running it needs stage C's gathered folder, so it runs on rank 0's machine or on copies.

### Long sequences and ablations

On CUDA the stack runs attention with FlashAttention's variable-length kernel (`stack.attention: auto`), which needs no attention mask, so its memory grows linearly with the length. A batch of 16K tokens or more runs each layer in pieces: the attention block, then the feed-forward block 8K tokens at a time, each recomputed in the backward pass, and stage A computes its loss in pieces too.

Stage A takes three tenths of its calibration tokens as whole long-text sequences of 16K, 32K and 64K tokens, each its own step (`blockap.long_share`: in small-model trials, giving a quarter of the calibration set to general prose instead of generated chat cut the out-of-domain perplexity ratio by 39% and the KL at 8K tokens by 36%, for 5% more KL on held-out chat); the reference B run takes a quarter of its tokens as long-text windows up to 16K, keeping each layer's input in pinned host memory instead of on the GPU, and weighs every token of a step alike, so a long row counts by its length. Each chunk deals its long rows evenly to the cards, and they take the same places in every card's shuffled order (each ends its optimizer step), so neither card waits on the other or drops work the teacher has done, and a resumed run repeats nothing.

Its evaluation adds KL and top-1 agreement by position (0-4K, 4K-32K, 32K-128K) on held-out long text, forward only. In a separate memory benchmark measured at the teacher's layer sizes on one 24 GB card, stage A at 64K peaked at 20.8 GB and stage B with 32K rows, including the codes of all 52 layers, at 19.7 GB. The long text is built by `tg.longtext` when the job starts (see Data) and kept next to the state, so every stage and every resume reads the same rows; `LONG_TEXT=0` trains without it.

The cluster trainers take `--set KEY=VALUE` overrides, and `cluster_job.sh` passes `STAGE_ARGS` to them, so a short trial needs no config edit, for example a learning-rate trial on the first four layers in its own state folder (`STAGE_ARGS="--layers 4 --set blockap.lr_weights=1e-4"`), or a check of whether the queries of the global layers, which decide what is read from far back, should stay in full precision: compare layer 3's `loss_after` with and without `--set quant.exclude=[k_proj,v_proj,global.self_attn.q_proj]` (+0.3 GB at Q8_0). Stage A's `loss_before` and `loss_after` are the mean over four batches spread across its lengths, measured on the first rank.

For a controlled A ablation, start each run in a separate `STATE_DIR` with `--layers 4`, the same calibration rows and the same seed. Compare `--set blockap.init=fitted` (round the teacher weights with least-squares scales) with `--set blockap.init=gptq` (use layer inputs to estimate how to compensate for rounding each column). Inspect `loss_before` and `loss_after` at each layer. Then repeat with a different learning rate while holding initialization fixed. Evaluate the full student before treating a local reconstruction gain as a downstream improvement.

Three stage B options are off by default: `e2eqp.bf16_sync` averages the gradients in bf16, which halves the traffic between machines but rounds them; `e2eqp.answer_weight` weighs the positions that predict the teacher's final answer more, and `e2eqp.train_kv` also tunes the full-precision keys and values (2.8 GB more on the GPU, so with 16K long rows).

## Export and evaluation

See [Stage D and release checks](RELEASE.md) for paired evaluations, a disposable throughput trial, direct HF export and functional tests.

Before polishing, run `STAGE=polish STAGE_ARGS=--eval-only` on a clean evaluation state with the gathered C checkpoint. Save per-kind KL, top-1 agreement and long-text position buckets, and score D on the same held-out inputs. `--probe groups` and `--probe layers` substitute teacher BF16 tensors to screen for sensitive projections; measure any proposed mixed-precision export separately.

For example, to export the two-GPU baseline, keep the environment from [Quick start](#quick-start) and choose a fresh output directory. Set `EXPORT_FROM` to the gathered C directory or the finished D directory to compare another stage. Use separate output paths to keep the results apart.

```bash
STAGE=export EXPORT_FROM="$STATE_DIR/e2e" OUTPUT_DIR=/data/output bash scripts/cluster_job.sh
```

Merge the compact student with the original teacher, then convert the merged model. Run from the repository root on a machine with a built llama.cpp checkout and enough space for the intermediate and final files.

```bash
python scripts/cluster_export.py --teacher /data/teacher --state /data/output/student --out exports/cluster
python scripts/to_gguf.py --llama-cpp /opt/llama.cpp --model exports/cluster --out exports/gguf --types TQ1_0
```

The converter checks the decoder tensor types and verifies the ternary matrices against the trained BF16 values. Q8_0 K/V and Q6_K embedding and output tables introduce separate quantization error. Use the same evaluation text, reference GGUF, llama.cpp build and context for every candidate.

To build a fixed evaluation file before generation, use `--hf-only` with the earlier pilot config. This example scores a candidate against a Q8_0 reference. You'll want to keep the resulting file for all of your GGUF comparisons. At this vocabulary size, the reference cache will grow by around 200 MB per 1,000 input tokens. Make sure you have the free disk space before increasing the sample size.

```bash
python scripts/make_eval_text.py --config configs/pilot.yaml --out eval.txt --hf-only --chars 100000
python scripts/kld_gate.py --llama-perplexity path/to/llama-perplexity --text eval.txt \
    --base Muse-Glimmer-1.5-30B-Q8_0.gguf --candidate path/to/candidate.gguf -- -ngl 8
```

For a paired retrieval test, run each model behind `llama-server` with the same context and sampling settings. Use a distinct output file for each model. The documents below come from the long-text build in the two-GPU example.

```bash
python -m scripts.long_probe --server http://127.0.0.1:8080 --docs /data/run-ab/long/eval \
    --lengths 32768,131072 --depths 0.1,0.5,0.9 --out student-retrieval.jsonl
```

Token agreement is the fraction of teacher argmax predictions matched. A 78% score does not tell you how many problems the student solves. Compare the teacher and student on held-out coding tests, math, instruction following, tool calls and [retrieval at several depths](scripts/long_probe.py), and report task scores, throughput, peak VRAM and host memory alongside KL.

## Layout

```
tg/quant.py      TernaryLinear, STE, absmean / LSQ scales, export
tg/rotate.py     exact per-head Hadamard rotation of V/O
tg/model.py      loading (text-only or multimodal), conversion, FSDP wrapping
tg/data.py       streaming mixture, chat templating, packing, held-out split
tg/losses.py     chunked KL / CE / hidden-state losses and agreement metrics
tg/train.py      single-machine training loop: budget guard, eval gates, resumable checkpoints
tg/export.py     merge trained tensors into a standard HF checkpoint
tg/evaluate.py   student vs teacher on held-out text
tg/attention.py  variable-length FlashAttention for packed and long sequences
tg/stream.py     one teacher layer at a time from safetensors, packed ternary codes, long-sequence layers
tg/longtext.py   long-text rows from code repositories and books, built where training runs
tg/blockap.py    stage A of the two-GPU pipeline: layer-wise reconstruction
tg/e2eqp.py      stage B of the two-GPU pipeline: end-to-end tuning of scales and norms
tg/pipeline.py   stage C: end-to-end training pipelined over every GPU of every machine
tg/krater.py     input discovery and checkpoint assembly on a Krater cluster
tg/netprobe.py   link measurement between the machines
scripts/         teacher sampling, prompt packs, GGUF conversion and check, llama.cpp KL gate,
                 eval text, cluster job script and export, long-context retrieval probe
apptainer/       containers for generating with llama-server and training on 24 GB cards
configs/         base settings, one file per phase of the earlier experiment, the pack registry
                 and the cluster pipeline
```

## Data

The cluster recipe trains on teacher responses generated from **prompt packs**. A [905M-token release of the generated dataset](https://huggingface.co/datasets/SummusStuprator/muse-glimmer-1.5-distill-905m) is public — 220,755 rows, about 905.1M tokens under the release's counting rules, as Parquet. The cluster loader takes generated **JSONL** shards containing token IDs and split identifiers, so keep the original shards for reproducible continuation. Vision jobs without text `input_ids` are skipped by the text pipeline.

### Preparing generated rows

For a fresh experiment, [build packs and generate shards](apptainer/README.md#prompt-packs) or prepare your own text examples. Each line is a JSON object. The following illustrates the fields with placeholder IDs. Use the actual teacher tokenizer for training.

```json
{"pack_id":"demo:42","kind":"chat","input_ids":[10,20,30,40,50],"new_tokens":2}
```

- `input_ids` contains the complete prompt followed by the sampled continuation. Keep template and stop tokens. `new_tokens` counts only the continuation. The default objective scores prompt and answer positions.
- Supply a stable family identifier. [The split function](tg/blockap.py) checks `primary_id`, then `pack_id`, then `id`, and strips a trailing cut suffix. Rows without an identifier fall back to a checksum of the line. Use distinct `sample` numbers for repeated answers to one pack job.
- The public `text` and `sharealike_exams` configurations contain decoded `prompt` and `completion` strings. For a new run, encode them separately with the matching tokenizer and `add_special_tokens=False`, concatenate the IDs and set `new_tokens` from the encoded completion. The prompt already includes the chat template. Compare the resulting lengths against the published token counts and inspect mismatches. Re-encoding can change token boundaries. Use the original JSONL files to resume an existing cursor. `ROWS_REPO` fetches JSONL only.
- Keep the two text configurations’ attribution and license requirements separate. The `multimodal_text` configuration contains image references and completions. It cannot reconstruct the original visual inputs by itself.

### What the teacher generates

The generator works through prompt packs ([apptainer/README.md](apptainer/README.md#prompt-packs)). `configs/packs.yaml` lists about a hundred openly licensed datasets, which `scripts/build_packs.py` turns into up to 1.1M jobs: real user chats in many languages, documents in about 40 languages, code and competitive programming, math, science, instruction following, safety and over-refusal prompts, tool calls, agent runs from OpenHands, mini-SWE-agent, Terminus and others, long documents for citation and transduction tasks, and charts, tables, scanned documents and math figures that the teacher answers through its own vision tower. Some jobs give the teacher only a domain and a language and let it write the question itself, others give it a persona or a document to write a task about.

The teacher writes the new answer, including its reasoning. Answers recorded by other models are never targets: a short reference answer (a number, a choice, a constraint) is kept only for filtering, and the earlier steps of a recorded agent run are context, on which the student learns the teacher's predictions rather than the recorded text. Since those steps stay in the prompt, agent datasets whose runs were written in whole or in part by models that attach conditions to training on their outputs (SWE-smith, AgentTrove) are left out, and so is Hermes function calling, whose card does not name the model that wrote it.

Recorded tool calls and results are rebuilt into the template's native format (Hermes-style calls written as text included), and lines the template writes itself, such as the reasoning strength and the date, are removed from recorded system prompts, so the template writes them in its own form (a recorded run keeps the effort it was made at; other jobs draw one). Efforts lean toward xhigh, the template's default: every kind gets a fifth or more of it, and code, math, science, tool and agent jobs, for which the model card recommends high or xhigh, get mostly those two. Transduction jobs, whose answers run as long as their input, size their output limit from the reference answer.

Every job is checked against GSM8K, MATH-500, HumanEval, MBPP, IFEval, AIME 2024 and the SWE-bench test issues for shared 13-word sequences (agent runs on their task statement). A sequence found in three or more eval items, such as a traceback line or an install command, identifies none of them and is not counted. Runs on the twelve SWE-bench repositories are dropped. The manifest written with the packs records every source's licence, revision and counts. This screening cannot rule out every duplicate or leak.

In a pack, the cuts of one recorded agent run share a long prompt. They are assigned to the same machine, kept next to each other in the shuffled order, given the same date and reasoning effort, and each is sent only after the cut before it is answered, so llama-server can reuse the shared prefix from a slot or from its prompt cache in RAM.

### Long documents and held-out retrieval

For long context, `tg.longtext` builds rows from code repositories and books when a training job starts, since both stages take their targets from the teacher's forward pass and these rows need no generated answer. They are 29 permissively licensed repositories at pinned tags (CPython, NumPy, pandas, Go, etcd, PostgreSQL, SQLite, curl, Lua, libuv, Julia, React, Nest, Guava, Newtonsoft.Json, Rails, regex, hyper, LLVM, V8, Rust, the .NET runtime, Godot, Kubernetes, PyTorch, Swift, Erlang/OTP, Elixir and Zig), leaving out the repositories of SWE-bench, SWE-bench Multilingual and Multi-SWE-bench; ten public-domain books from Project Gutenberg (nine novels and Goethe's Faust), two of them in Spanish and German; and 790 public-domain books from the train split of PG-19 (`tg/pg19_books.py`, each checked against its MD5), which leave out other editions of those ten and every book of NarrativeQA, matched by id and by title. The reference build yielded about 324M training tokens. Check your manifest for the actual source counts.

Each document is one user turn in the teacher's chat template, as an agent would see a large file listing or an attached book: a repository gives up to a hundred stretches of its source files in directory order (`LONG_DOCS_PER_REPO`), of about 150K tokens each, spread over the tree, and a book is given whole.

Stage C reads them as 4K windows, every window of every document once per shuffled round, and the rounds carry on across passes over the generated rows, so the whole set is seen before any window comes again. A takes calibration prefixes of 16K to 64K. B and D rotate through windows of up to 16K in the reference recipe. Long-text evaluation scores prefixes up to 128K.

The last stretch of a five-stretch build of every repository (the same files whatever the number), two of the ten books and the last PG-19 book are held out, and four repositories (CPython, Go, PostgreSQL and Guava) also give a held-out document that fills the 1M context but for room for a question and its answer, from a part of the tree that training never sees, for checks at full context in llama.cpp.

A KL measurement at that length is not practical there (llama.cpp would have to store the full-vocabulary log-probabilities of a million positions, hundreds of gigabytes), so those documents are for retrieval questions asked of the teacher and the student alike: `scripts/long_probe.py` places a made-up fact at several depths of a document cut to 128K, 256K or 1M tokens, asks for it at the end through llama-server, and reports the share of correct answers per length and depth. Check the generated manifest for skipped sources and actual counts, and keep this corpus outside the generated rows directory.

Some public Muse samples, e.g. [DaoCloud's OPB-100K](https://huggingface.co/datasets/DaoCloud/Muse-Glimmer-OPB-100K), are taken from Muse Glimmer 1.0. Since the chat template, system prompt and reasoning controls of 1.0 differ from 1.5, they are not included.

### Measuring data coverage

About one in 200 generated prompt families is reserved for evaluation. This split cannot detect every cross-source duplicate. The long corpus has its own document holdouts. Keep it separate from the generated shards.

Stage C takes the first token and the last 4,095 tokens of each overlength generated row. The omitted middle is never recovered on later passes. A long tool trace may lose its original task or even all ordinary prompt text. The book and code stream instead visits different windows. Inspect `cropped_to_bos_and_answer`, `kept_answer_tokens`, `duplicate_windows` and `windows_in_both_splits` in the audit before interpreting the mix.

Estimate generated-data passes by dividing planned training positions times `(1 − long_share)` by the usable generated positions after cropping and holdout. Use the same audit with different row limits to measure how much context a longer stage can recover. External datasets remain subject to their own terms.

## Earlier eight-GPU experiment

Before the cluster recipe, the project ran a single-machine FSDP experiment with [tg.train](tg/train.py), Open Perfect Blend, FineWeb-Edu and optional agent steps. Its [pilot](configs/pilot.yaml), [phase 2](configs/phase2.yaml) and [phase 3](configs/phase3.yaml) schedules remain in `configs/` for reference; their token targets, gates and H100 budget estimates apply only to that experiment, and the cloud launchers that once ran it have been retired.

The earlier trainer reports `gate_pass` against the BF16 teacher. For the cluster recipe, evaluate each stage on the same held-out inputs and choose whether to continue based on those measurements.

To generate data and train locally, place the generated `selfgen-*.jsonl` files in `./runs/data/selfgen/`. The standalone generator requires vLLM 0.35+. The commands below run the earlier experiment's pilot config on one eight-GPU machine; for the cluster recipe, see [Quick start](#quick-start) and the [training guide](apptainer/README.md).

```bash
python scripts/generate_selfdata.py --model unsloth/Muse-Glimmer-1.5-30B \
    --out-dir ./runs/data/selfgen --tokens 4.5e7
torchrun --standalone --nproc_per_node 8 -m tg.train --config configs/pilot.yaml \
    --override save.root=./runs --override 'data.sources.0.path=./runs/data/selfgen/selfgen-*.jsonl'
python -m tg.export --base unsloth/Muse-Glimmer-1.5-30B --run runs/pilot --out exports/pilot
python scripts/to_gguf.py --llama-cpp path/to/llama.cpp --model exports/pilot \
    --run runs/pilot --out runs/pilot/gguf
```

The last command needs a built `llama-quantize` in the llama.cpp checkout. Passing `--run` checks that the HF export matches the latest training step. Re-export after extending a run or upgrading from an export with no recorded step.

For local training, repeat `--override` for each change, as in `--override quant.mode=lsq --override train.lr=1e-5`. When resuming, keep the same number of processes and tokens per optimizer step. New checkpoints record both. Older checkpoints can only check the per-process batch layout.

### Earlier data mixture

The earlier single-machine experiment generated its data from [Open Perfect Blend](https://huggingface.co/datasets/mlabonne/open-perfectblend) questions instead, using the 1.5 chat template. Its pilot run used 85% of the documents generated by the teacher and 15% from FineWeb-Edu, and the later phases moved 2% of the chat documents to the agent steps (roughly ten times as long), so that they comprised around 15% of the training tokens — of course this depends on the length of the documents. The four levels of reasoning effort were used equally, and the sampling and stop tokens taken from `generation_config.json`. Around 15% of the time, rather than starting from a prompt, it started with a single random token. The 1.42M prompts can be cycled through up to four times, with new samples and efforts each time.

Generation targets count generated tokens only, not prompts, and a shard stops after the answer that crosses its target. The phase configs give cumulative targets, so running the generate stage again with a later phase config adds to the existing shards, as long as the shard count, prompt sources and seed stay the same. Training counts all packed tokens and rounds the target down to whole optimizer steps, with a minimum of one step. Warmup, evaluation and checkpoint intervals are also given in tokens (`warmup_tokens`, `every_tokens`), so they stay in place when the number of GPUs or the batch shape changes; a value given in steps still takes precedence.

Agent steps cover long runs of tool calls, file contents and test output,
where ternary models lose the most. The
`generate_agentic` config section takes recorded agent runs from
[SWE-rebench OpenHands](https://huggingface.co/datasets/nebius/SWE-rebench-openhands-trajectories)
(CC-BY-4.0, 67K runs written by Qwen3-Coder-480B, an Apache-2.0 model),
converts their tool calls to Muse's native format, cuts each run before an
assistant turn and has the teacher write that turn, with its reasoning and
tool call, at a random reasoning effort. Earlier steps and the real tool
outputs stay as recorded, so no sandbox is needed. The cut point is chosen
so that the prompt falls into a length band: up to 6.5K tokens, which leaves
room for a typical answer in an 8K row, or 6.5K to 14K tokens for a later
16K-token stage (training sources can select a band with `min_tokens` and
`max_tokens`). A run that has no cut in the band drawn for it uses the
other. In practice the OpenHands system prompt and tool list alone take
about 7.5K tokens, so SWE-rebench cuts land between 7.5K and 14K tokens. Hermes
function calling, which used to fill the short band, is left out, since its
dataset card does not name the model that wrote its conversations. Without the
bands, a random cut of these runs has a median prompt of 30K tokens. Each
pass draws new cut points. Failed runs are kept, since the teacher writes the new
turn; histories that repeat the same tool call three times in a row are
dropped. Runs on
the twelve SWE-bench repositories are left out, and so is any task whose
problem statement (the first user message) shares a 13-word sequence with
a SWE-bench test problem. Later turns are not checked. All steps of all
runs of one task share an id and stay on one side of the held-out split.

To compare GGUFs from any run, take IQ2_XXS and the last GGUF on the same saved text, with the same base GGUF, same context, same llama.cpp version. PyTorch is scoring packed sequences against the teacher, while llama.cpp is scoring the last half of each context against the quantized reference. The numbers will not be the same.

## Release

The generated dataset is published on [Hugging Face](https://huggingface.co/datasets/SummusStuprator/muse-glimmer-1.5-distill-905m). Model checkpoints, GGUFs and evaluation results are planned separately. Refer to the base model card for its license and usage policy. The main release here is the faithful ternary conversion.

## License

Code: MIT (see `LICENSE`). Model weights follow the base model's license; consult the original model and dataset cards and the packs' attribution files for the terms covering weights, prompts and generated data.
