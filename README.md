# Ternary Glimmer

An experimental recipe for training a **ternary (1.58-bit) text decoder**
for [Muse Glimmer 1.5](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B)
using quantization-aware distillation. The target is text inference on an
8 GB GPU. Full-scale training, quality and memory use still need measurement.

## How it works

1. **Student = copy of the teacher:** Every linear layer inside the text
   decoder becomes a `TernaryLinear`: full-precision latent weights, forward
   pass with weights in {-s, 0, +s} (one scale per output row), gradients via
   the straight-through estimator. Scales follow BitNet b1.58 (`absmean`) or
   are learned per row (`lsq`, as in ParetoQ).
2. **Distillation from the unquantized model:** The loss is KL(teacher ||
   student) on the full 202K-token distribution, computed in checkpointed
   chunks, plus optional next-token CE and a BitDistill-style hidden-state term.
3. **Teacher-generated training data** makes up the largest share of
   documents sampled during training (see Data).
4. **Direct export to llama.cpp:** Each row is s x {-1, 0, 1}, so llama.cpp's
   TQ1_0, TQ2_0 and Q2_0 formats store the trained weights exactly: a code
   per weight and an fp16 block scale, which holds the bf16 row scale without
   rounding. `scripts/to_gguf.py` checks every ternary tensor against the
   BF16 conversion. The embedding and output tables are quantized separately.
   Measure the final GGUF against a reference GGUF with `scripts/kld_gate.py`.

Embeddings, the LM head and the vision tower stay frozen at their original
precision.

### Notes specific to Muse Glimmer 1.5

- The [attention implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/muse_glimmer/modeling_muse_glimmer.py)
  applies an elementwise sigmoid gate before the output projection. That
  gate breaks the V/O rotation identity. Keep `quant.rotate_vo: false` for Muse.
- Global-attention layers use no RoPE (`layer_rope_theta: 0`) and the final
  logits are soft-capped at 20. Both are handled inside the model code, so
  teacher and student see identical behaviour.
- The 3:1 sliding/global attention pattern keeps long-context memory small,
  which matters once the weights are down to ~6 GB.
- The 1.5 chat template takes `reasoning_effort` (low, medium, high, xhigh)
  and defaults to xhigh. The generator draws it per prompt.
- `generation_config.json` samples at temperature 1, top-p 0.95 and top-k 64,
  and stops on `<|end_of_text|>` or `<|eot|>`. `<|eom|>` closes the
  reasoning block without ending the turn.

## Plan, budget and gates

The trainer reports `gate_pass` against the unquantized teacher. Review
the results before launching each phase. The launcher does not enforce
phase progression. GPU-hour figures are planning budgets for training.

| Phase | What | Tokens | GPU-hours (H100) | Gate to continue |
|---|---|---|---|---|
| 0 | Baseline: measure existing 2-bit GGUFs on our eval text | 0 | 0 (local) | numbers recorded |
| 1 | Pilot (`configs/pilot.yaml`) | 50M | 12 | KL <= 0.27, top-1 >= 79.7% |
| 2 | Main run (`configs/phase2.yaml`) | 2B | 360 | KL <= 0.10, top-1 >= 90% |
| 3 | Scale-up (`configs/phase3.yaml`) | 10B total | ~1,400 more | KL <= 0.06, top-1 >= 93% |

These are targets. Compare IQ2_XXS and the final GGUF on the same saved
text, with the same base GGUF, context and llama.cpp version. PyTorch
scores packed sequences against the teacher. llama.cpp scores the latter
half of each context against a quantized reference. The numbers can differ.

The timer is a soft limit checked between operations. An in-progress step,
evaluation, checkpoint or export can overrun it. Generation, provisioning
and downtime are outside the training budget. On Modal, generation and training
both pause after about 22 hours to leave time for a checkpoint and volume commit
before the [24-hour timeout](https://modal.com/docs/guide/timeouts). Reinvoke
the same stage and config to resume. Model and optimizer state resume, while the
stream restarts with a new seed. Phase 3 shares Phase 2's run directory, raises
its cumulative training budget to 1,760 GPU-hours and smoothly re-warms the
learning rate over its warmup window when extending the schedule. It also
trains on 8,192-token sequences with half the accumulation steps, so each
step sees the same number of tokens. A resumed run may change sequence
length, micro-batch and accumulation only in that way.

The 52 decoder blocks contain 25,163,726,848 linear weights, counting
the attention gates. Estimated text weight sizes in decimal GB exclude
metadata, norms and the separate vision projector.

| File | Ternary weights | Embeddings + head (Q6_K) | Total |
|---|---|---|---|
| TQ1_0 | ~5.31 GB | ~2.21 GB | ~7.51 GB |
| TQ2_0 | ~6.49 GB | ~2.21 GB | ~8.69 GB |
| Q2_0 | ~7.08 GB | ~2.21 GB | ~9.28 GB |

Keeping the token embeddings in system RAM leaves roughly 6.41 GB
(TQ1_0), 7.59 GB (TQ2_0) or 8.18 GB (Q2_0) of weights. KV cache, runtime
buffers and vision inference require additional memory. At 32K context
the KV cache takes about 0.5 GB: only the 13 global layers keep every
position, and each has two KV heads.

In llama.cpp b13548, TQ1_0, TQ2_0 and Q2_0 all run on the CUDA, Vulkan, Metal
and CPU backends. CUDA kernels for TQ1_0 and TQ2_0 landed on 18 December 2026
and Metal TQ1_0 on 20 December 2026, so older builds need Q2_0. TQ1_0 is the
file for 8 GB GPUs.

## Quick start

```bash
pip install -r requirements.txt
pytest                      # unit tests + a tiny end-to-end train/export on CPU
```

On Modal, set up a secret named `huggingface` with `HF_TOKEN`. Generation
and training each request eight H100s and incur separate charges. Wait for
each stage to complete and check its logs before starting the next one.

```bash
modal run modal_app.py --stage download                                 # cache the base model
modal run --detach modal_app.py --stage generate --config configs/pilot.yaml
modal run --detach modal_app.py --stage train --config configs/pilot.yaml
modal run modal_app.py --stage export --config configs/pilot.yaml       # merged HF checkpoint
modal run modal_app.py --stage gguf --config configs/pilot.yaml         # TQ1_0 / TQ2_0 / Q2_0 GGUFs
```

For a local training run, put generated `selfgen-*.jsonl` shards under
`./runs/data/selfgen/`. The standalone generator needs vLLM 0.35 or later.
These commands generate the pilot data and train on eight GPUs.

```bash
python scripts/generate_selfdata.py --model unsloth/Muse-Glimmer-1.5-30B \
    --out-dir ./runs/data/selfgen --tokens 4.5e7
torchrun --standalone --nproc_per_node 8 -m tg.train --config configs/pilot.yaml \
    --override save.root=./runs --override 'data.sources.0.path=./runs/data/selfgen/selfgen-*.jsonl'
python -m tg.export --base unsloth/Muse-Glimmer-1.5-30B --run runs/pilot --out exports/pilot
```

Phase 0 can run before generation using `--hf-only`. Keep the resulting
file for all GGUF comparisons. The reference cache can grow by about
200 MB per 1,000 input tokens at this vocabulary size. Check free disk
space before increasing the sample size.

```bash
python scripts/make_eval_text.py --config configs/pilot.yaml --out eval.txt --hf-only --chars 100000
python scripts/kld_gate.py --llama-perplexity path/to/llama-perplexity --text eval.txt \
    --base Muse-Glimmer-1.5-Q8_0.gguf --candidate Muse-Glimmer-1.5-IQ2_XXS.gguf -- -ngl 20
```

Phases 2 and 3 also read agent data. Generate it before training them:

```bash
modal run --detach modal_app.py --stage generate --config configs/phase2.yaml
modal run --detach modal_app.py --stage generate-agentic --config configs/phase2.yaml
```

Any config value can be overridden from the command line, e.g.
`--override quant.mode=lsq --override train.lr=1e-5`.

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
scripts/         teacher sampling, GGUF conversion and check, llama.cpp KL gate, eval text
configs/         base settings and one file per phase
modal_app.py     cloud launcher
```

## Data

The pilot samples documents with weights of 85% for the teacher's own
generations and 15% for FineWeb-Edu. Phases 2 and 3 move 2% of documents
from chat samples to agent steps (below), which are about ten times longer,
so they make up roughly 15% of training tokens. Token shares vary with
document length. The generator answers [Open Perfect Blend](https://huggingface.co/datasets/mlabonne/open-perfectblend)
prompts through the 1.5 chat template, with the reasoning effort drawn
evenly from its four levels and the sampling settings and stop tokens of
`generation_config.json`. About 15% of samples start from a single random
token instead of a prompt. The 1.42M prompts can be cycled up to four
times, each pass with new samples and efforts.

The token target counts generated tokens only. The phase configs carry
cumulative targets, so running the generate stage again with
`configs/phase2.yaml` or `configs/phase3.yaml` extends the same shards.
Keep the GPU count the same between runs.

Agent steps keep the student accurate where ternary models lose the
most: long runs of tool calls, file contents and test output. The
`generate-agentic` stage takes recorded agent runs from
[SWE-Gym](https://huggingface.co/datasets/SWE-Gym/OpenHands-Sampled-Trajectories),
[SWE-smith](https://huggingface.co/datasets/SWE-bench/SWE-smith-trajectories),
[Nebius SWE-agent](https://huggingface.co/datasets/nebius/SWE-agent-trajectories) and
[Hermes function calling](https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1),
converts their tool calls to Muse's native format, cuts each run before a
random assistant turn and has the teacher write that turn, with its
reasoning and tool call, at a random reasoning effort. Earlier steps and
the real tool outputs stay as recorded, so no sandbox is needed, and every
pass cuts each run at a new point. Prompts run up to 31K tokens. Runs on
the twelve SWE-bench repositories are left out, and so is any task that
shares a 13-word sequence with a SWE-bench test problem, so the model can
be evaluated on SWE-bench without contamination. All steps of all runs of
one task share an id and stay on one side of the held-out split.

Public Muse samples such as [DaoCloud's OPB-100K](https://huggingface.co/datasets/DaoCloud/Muse-Glimmer-OPB-100K)
come from Muse Glimmer 1.0, whose chat template, system prompt and
reasoning controls differ from 1.5, so they are left out.

Stable hashes reserve a fraction of each source for evaluation. Samples of
the same prompt share an id and stay on one side. WikiText-103 test is
evaluation-only. There is no cross-source deduplication, so related prompts
can still occur in both splits. Training distills all positions, prompt
tokens included. External datasets remain subject to their own terms.

## Release

All checkpoints, GGUFs (TQ1_0, TQ2_0 and Q2_0), training logs and eval results go to Hugging Face
under the base model's license (Apache-2.0) and its usage policy. The main
release is the faithful ternary conversion, with an abliterated version planned.

## License

Code: MIT (see `LICENSE`). Model weights follow the base model's license.
