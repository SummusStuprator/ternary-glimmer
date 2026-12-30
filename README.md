# Ternary Glimmer

Can a 30B text decoder run well on an 8 GB graphics card? This project trains a ternary student of [Muse Glimmer 1.5](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B) and measures what survives conversion to llama.cpp. **Training is in progress.** Quality, long-context retrieval and peak memory on the target GPU still need to be measured on the exported model.

Compute support from **Patchwork Labs / Project Ganymede**.

[Training guide](apptainer/README.md) · [Cluster configuration](configs/cluster.yaml) · [905M-token dataset](https://huggingface.co/datasets/SummusStuprator/muse-glimmer-1.5-distill-905m) · [Export and evaluation](#export-and-evaluation)

## Training on pairs of 24 GB GPUs

Each machine has two RTX 3090s and about 125 GiB of host RAM. The generator samples from a Q8_0 GGUF using llama.cpp. Training runs the original BF16 teacher on the same tokens, including the prompts. This gives the student a full distribution over the vocabulary at each scored position.

| Stage | What changes | Recipe for these machines |
|---|---|---|
| A · [Block-AP](tg/blockap.py) | Fit each layer to the teacher’s output using the preceding student layers as input | One machine, 1.5M calibration tokens reused for five epochs, 30% long text by target |
| B · [E2E-QP](tg/e2eqp.py) | Freeze the ternary codes and tune scales and norms end to end | Four machines, 8M tokens, 16K generated and long rows, 131,072-token chunks, one accumulation step |
| C · [Pipeline](tg/pipeline.py) | Update the latent weights, scales, norms and dense K/V projections across all 52 layers | 12 machines, 24 pipeline ranks, 4,096 tokens per microbatch, 24–48 microbatches per step, 20% long text by target |
| D · [Long-context polish](tg/e2eqp.py) | Freeze codes again and tune scales, norms and K/V against longer sequences | Planned comparison against C, 50M tokens, 16K rows, 75% long text by target |

These are **run overrides**. The base YAML still specifies 3M calibration tokens and four epochs for A, 32K row limits for B and 16M tokens for D. The larger A and B settings exhausted host memory on these nodes. Check the [launch settings](apptainer/README.md#training-container) before starting a job. Monitor pinned host memory as well as VRAM.

### How the student works

- Each quantized linear uses one learned scale per group of 256 inputs in an output row. The forward pass sees only `−scale`, zero or `+scale`. A straight-through estimator updates the latent weights during C. K/V stay dense. The embedding and language-model head stay frozen during training.
- A streams teacher layers from safetensors, saves the calibration sample and writes each fitted layer atomically. B streams the teacher over chunks of rows. The student recomputes activations in backward to bound GPU memory.
- C keeps consecutive teacher and student layers together on each rank. A 1F1B schedule interleaves forward and backward passes. Gloo moves activations and gradients via host memory. The reference recipe compresses cross-machine traffic to six bits, keeps AdamW state on the host and caches ternary weights per optimizer step.
- B through D minimize KL(teacher ‖ student). The last stage computes the LM head and loss in chunks over the full 202,048-token vocabulary. Muse’s output multiplier, soft cap and attention gates matter. The sigmoid gate prevents a general V/O rotation, so keep `rotate_vo` disabled.

### What 10B means

`pipeline.tokens=1.0e10` is the cumulative Stage C schedule ceiling. The schedule warms up over 20M tokens, holds the learning rate level, then decays over a nominal 400M tokens. A wall-clock deadline (`END_BY`) can start decay early. The scheduler uses observed throughput and reserves at least 45 minutes for finishing. Budget extra time for staging and interruptions.

At a sustained 1,300 tokens/s, ten uninterrupted days give **1.12B training positions**. Reaching 10B at that speed would take about 89 days. For each extension, count from the token cursor actually resumed. Replaying a discarded decay does not add those old steps to the new model.

### Checkpoints and continuation

The cluster configuration disables exact optimizer checkpoints. C exports compact shards approximately **hourly** at step boundaries and on a clean stop. Each machine writes `step-N/DONE` last. The local pruning policy retains the two newest ordinary steps and protects the pre-decay step with `KEEP`. Each distributed set with int8 latents takes roughly 31–32 GB in total. Budget room for the incoming set, a protected set, the final gather and other jobs. Check remote storage separately.

- On a cluster restart, the launcher reads `KRATER_RESUME_STEP`. Compact recovery restores the row cursor and model with fresh optimizer state and a short learning-rate ramp. Exact recovery requires separately enabled full checkpoints on every rank.
- For a new cluster, attach the same step from **every original machine**, the identical ordered generation files and long corpus. Preserve the run ID, data paths, seed, quantization and stream settings. A gathered export alone normally lacks the remote latent weights.
- On the current source, `--set pipeline.carry_step=latest` chooses the newest complete compatible shard set among the attached step folders and preserves an ordinary step’s decay state. Use `--set pipeline.carry_step=N` with a genuine pre-decay `KEEP` to extend the plateau. Never manufacture a marker on an in-decay step. Older pinned images may support only the numbered form.
- At completion, rank 0 gathers a compact model. After interruption, use `STAGE=pipeline-gather` on a resumable cluster or assemble a complete set through [tg.krater](tg/krater.py) before D or export.

## Data

The [public dataset](https://huggingface.co/datasets/SummusStuprator/muse-glimmer-1.5-distill-905m) contains 220,755 rows and about 905.1M tokens under the release’s counting rules. It is a Parquet release. The cluster loader takes generated **JSONL** shards containing token IDs and split identifiers. Keep the original shards for reproducible continuation. Vision jobs without text `input_ids` are skipped by the text pipeline.

[Prompt packs](configs/packs.yaml) cover multilingual chat, code, math, science, tool calls, agent trajectories, long documents and visual tasks. The generator uses the teacher’s chat template and reasoning effort settings. Recorded tool histories supply context. The teacher generates the new answer. The pack builder records source revisions, licenses and counts and screens for overlap with selected benchmarks. This cannot rule out every duplicate or leak.

[tg.longtext](tg/longtext.py) builds a separate corpus from 29 code repositories, ten Gutenberg books and [790 selected PG-19 books](tg/pg19_books.py). Check the generated manifest for skipped sources and actual counts. Keep this corpus outside the generated rows directory. Stage C rotates through shuffled 4K windows across generated-data passes. A, B and D use longer prefixes. Native 1M context support in the architecture does not establish accuracy at 1M.

Stable family hashes reserve about 1 in 200 generated prompt families for evaluation. Stage C crops overlength generated rows to the first token and the last 4,095 tokens. This can remove much of a tool history. **Count usable positions after cropping and holdout.** For example, 540M usable generated positions with an 80% target share would imply about 14.8 generated-data passes at 10B. Measure repetition, per-kind KL and downstream scores before committing to that many passes.

```bash
python -m scripts.audit_cluster_rows --rows '/data/rows/**/*.jsonl' --micro 4096 --target 10000000000 --share 0.20
```

## Export and evaluation

Before polishing, run `STAGE=polish STAGE_ARGS=--eval-only` on a clean evaluation state with the gathered C checkpoint. Save per-kind KL, top-1 agreement and long-text position buckets. Score D on the same held-out inputs. A generated category named `long` appears as `generated_long` when `long` holds positional metrics. `--probe groups` and `--probe layers` substitute teacher BF16 tensors to screen for sensitive projections. Measure any proposed mixed-precision export separately.

Use `STAGE=export` to collect the selected student into the output directory. Set `EXPORT_FROM` explicitly when comparing variants. To merge and convert on a machine with the teacher, a built llama.cpp checkout and room for both intermediate and final files, run from the repository root.

```bash
python -m scripts.cluster_export --teacher /data/teacher --state /data/output/student --out exports/cluster
python -m scripts.to_gguf --llama-cpp /opt/llama.cpp --model exports/cluster --out exports/gguf --types TQ1_0
```

The converter checks the decoder tensor types and verifies the ternary matrices against the trained BF16 values. Q8_0 K/V and Q6_K embedding and output tables introduce separate quantization error. Use the same evaluation text, reference GGUF, llama.cpp build and context for every candidate.

```bash
python -m scripts.kld_gate --llama-perplexity /opt/llama.cpp/build/bin/llama-perplexity \
    --text eval.txt --base reference.gguf --candidate candidate.gguf -- -ngl 8
```

Token agreement is the fraction of teacher argmax predictions matched. A 78% score does not tell you how many problems the student solves. Compare the teacher and student on held-out coding tests, math, instruction following, tool calls and [retrieval at several depths](scripts/long_probe.py). Report task scores, throughput, peak VRAM and host memory alongside KL.

### Can it fit in 8 GB?

The 52 blocks contain 25,163,726,848 linear weights, including the doubled query projection for the attention gate. Of these, 24,986,517,504 are ternary and 177,209,344 are dense K/V weights. The two untied 202,048 × 6,656 tables each take 1.103 GB in Q6_K.

| Ternary format | Decoder incl. Q8_0 K/V | Total text weights | GPU weights if embeddings stay in RAM |
|---|---:|---:|---:|
| TQ1_0 | 5.459 GB | 7.665 GB / 7.14 GiB | 6.11 GiB |
| TQ2_0 | 6.630 GB | 8.836 GB / 8.23 GiB | 7.20 GiB |
| Q2_0 | 7.216 GB | 9.422 GB / 8.78 GiB | 7.75 GiB |

These estimates use 54, 66 or 72 bytes per 256 ternary weights, 34 per 32 Q8_0 weights and 210 per 256 Q6_K weights. They exclude norms, metadata, runtime buffers, vision, driver overhead and the KV cache. Confirm actual placement in the loader log. Start with TQ1_0 and measure memory under prompt processing and generation before spending spare VRAM.

For one sequence of length L, an ideal sliding cache stores `512 × (13 × L + 39 × min(L, 2048))` values. At 256K that is 3.33 GiB in FP16 or 1.77 GiB in Q8_0. At 1,048,576 positions it is 13.08 or 6.95 GiB respectively. Allocation depends on the backend, context padding and slot count. CPU cache offload (`-nkvo`) trades VRAM for host memory and can materially reduce throughput. Test the actual context lengths you need.

## Development

```bash
python -m pip install -r requirements.txt
python -m pytest -q tests/test_recipe.py tests/test_long.py tests/test_krater.py tests/test_pipeline.py
```

The [container guide](apptainer/README.md) covers the GPU environment and launcher. Local unit tests use tiny models and synthetic rows. A real multi-host smoke run should exercise checkpoint, resume, gather and evaluation before a long launch.

| Source | Responsibility |
|---|---|
| [tg/blockap.py](tg/blockap.py), [tg/stream.py](tg/stream.py) | Layer reconstruction, teacher streaming, packing |
| [tg/e2eqp.py](tg/e2eqp.py), [tg/pipeline.py](tg/pipeline.py) | Stages B/D, distributed C, schedules and checkpoints |
| [tg/krater.py](tg/krater.py), [tg/netprobe.py](tg/netprobe.py) | Input discovery, checkpoint assembly and link measurements |
| [tg/longtext.py](tg/longtext.py), [tg/pg19_books.py](tg/pg19_books.py) | Long documents, held-out splits and book inventory |
| [scripts/](scripts/) | Prompt packs, generation, auditing, launch, conversion and scoring |

### Earlier eight-GPU recipe

The original FSDP experiment uses [tg.train](tg/train.py), Open Perfect Blend, FineWeb-Edu and optional agent steps. Its [pilot](configs/pilot.yaml), [phase 2](configs/phase2.yaml) and [phase 3](configs/phase3.yaml) schedules target 50M, 2B and 10B cumulative tokens respectively. Its gates and H100 budget estimates apply only to that experiment. The container generator also reads the `generate_packs` section via the pilot config. This does not select the FSDP training plan.

## License

The code is [MIT licensed](LICENSE). Consult the original model and dataset cards and the packs’ attribution files for the terms covering weights, prompts and generated data.
