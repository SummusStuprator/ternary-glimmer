# Stage D and release checks

Start with a completely gathered Stage C directory. Keep an independent copy. The training output
directory must be empty for the baseline and the timing run. Use separate state and output roots
for baseline, qualification and training. The cluster launcher supplies the state paths, teacher,
generated rows and long-text holdout. Set PIPELINE_DIR to the selected parent or mount just its
step directory in the expected job input tree. Set C_STEP to the same positive step number.

### Three jobs

Run the following on the selected machines, using identical C weights and data each time.
Use the same world size throughout a resumed D job. Four machines with two GPUs each use
one local microbatch per step. The first job writes release_eval.json to KRATER_OUTPUT_DIR
(or paths.polish). The second writes qualification.json without publishing a model. The third
writes a new D model and its own release_eval.json.

~~~bash
export STAGE=polish
common="--release-eval $C_STEP --set polish.grad_accum=1 --set polish.chunk_tokens=131072 --set e2eqp.require_budget=true"
STAGE_ARGS="$common --eval-only" bash scripts/cluster_job.sh
# On fresh state, time a disposable trial
STAGE_ARGS="$common --qualify --set polish.tokens=1000000 --set e2eqp.log_every=1" bash scripts/cluster_job.sh
# On another fresh state, train a complete candidate
STAGE_ARGS="$common --set polish.tokens=16000000" bash scripts/cluster_job.sh
~~~

To estimate a scheduler limit for four dual-GPU hosts, run
`python scripts/polish_runtime.py qualification.json --world 8 --tokens 16000000`.
At 400 aggregate positions per second this gives `1107m` (18 hours 27 minutes).
Use the same hardware and world size for qualification and training. The allowance in hours is
4 + 1.30 × positions / (3600 × rate). Include time for queueing, retries, transfer and final
conversion separately. A short job has a different LR curve. Start any longer candidate from
the same C parent with fresh optimizer state. Qualification measures training time and
rank-zero peak GPU allocation. Check the other machines for memory pressure as well.

### Compare C with D

~~~bash
python scripts/compare_release.py C/release_eval.json D/release_eval.json
~~~

Require matching parent step, stream, weight digest and ordered prompt fingerprints. The
short panel keeps BOS and the last tokens up to 4096. The 16384 panel also evaluates held-out
documents through 131072 separately. Its generated long-form category is called generated_long.
Check that all three document buckets have nonzero coverage. By default the gate holds a
candidate for a generated-panel KL increase above 1%, a top-1 drop above 0.3 percentage
points, a position-weighted KL gain below 2% past 4K or any far-bucket KL increase. Other
category regressions trigger review. Exit 0 means proceed to functional tests. Exit 1 means
hold or review. Exit 2 means invalid comparison. These thresholds are selection heuristics.
Eight documents cannot establish long-context reliability.

### Conversion

Use the exported student directory containing 52 layers and the final norm. C also needs
pipeline_meta.json. Keep the corresponding release report with it. The verified path recomputes
the hash of all layer files and the norm before conversion, checks scratch space, refuses an
existing destination, streams a new Hugging Face model layer by layer and invokes the
existing verified GGUF converter. A complete local teacher directory including processor_config.json and a built, Muse-compatible
llama.cpp checkout are required. The CPU rehearsal used b13548 (18e1bd7). Ensure the scratch parent exists. Run once without
--execute to check inputs, then add --execute to perform conversion.

~~~bash
python scripts/release_export.py --stage D --report D/release_eval.json --state D/student \
  --teacher /models/teacher --llama-cpp /opt/llama.cpp --out /scratch/release-D
~~~

Use the corresponding C report, path, stage and a different output directory for the fallback.
The default is TQ1_0. Keep verified.json and validate actual decoding. The verifier checks
lossless representation of ternary decoder tensors. Dense K/V and embedding quantization can
still affect quality. The original two-pass HF exporter remains available.

### Independent smoke tests

Use matched chat templates, context settings, cache types, reasoning budgets and decoding
settings. Serve one local model at a time. Repeat these commands with unique labels and
new output files for the teacher, C and D. Supply the same held-out text directory each time.
Allow context space for the reply. Each document should tokenize to more than 131072 tokens.

~~~bash
python scripts/behavior_eval.py --server http://127.0.0.1:8080 --label C --out C.jsonl
python scripts/long_probe.py --server http://127.0.0.1:8080 --docs /data/held-out \
  --lengths 8192,32768,65536,131072 --depths 0.1,0.5,0.9 --max-new 1024 --out C-long.jsonl
python scripts/compare_behavior.py C.jsonl D.jsonl
python scripts/compare_behavior.py --long C-long.jsonl D-long.jsonl
python scripts/kld_gate.py --llama-perplexity /opt/llama.cpp/build/bin/llama-perplexity \
  --text held-out.txt --base teacher-Q8_0.gguf --candidate Glimmer-C-TQ1_0.gguf \
  --candidate Glimmer-D-TQ1_0.gguf --out conversion-metrics.json
~~~

Inspect lost cases, stop reasons and responses. The 80-case suite tests restricted arithmetic
expressions, math, JSON formatting, multi-turn memory, reading and formatting. The JSON
tasks test argument formatting only. Check native function calls separately. The synthetic
retrieval task tests locating a fact. Neither suite is a broad capability benchmark.
Record the reference quantization and use the same reference for both candidates.
