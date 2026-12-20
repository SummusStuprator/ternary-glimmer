"""Generate distillation data from the teacher itself (one shard per GPU).

    CUDA_VISIBLE_DEVICES=0 python scripts/generate_selfdata.py \
        --model unsloth/Muse-Glimmer-1.5-30B --out-dir runs/data/selfgen \
        --shard 0 --num-shards 8 --tokens 225e6

Two kinds of samples are written as token ids (jsonl rows with `input_ids`),
so the training loader uses them exactly as the teacher produced them:

  chat  prompts from an open instruction mix, rendered with the teacher's own
        chat template at a randomly drawn reasoning effort and answered with
        the sampling settings and stop tokens of its generation_config.json
  free  unprompted text in the style of LLM-QAT: BOS plus one random token,
        then sampled freely

Prompt rows may carry a `tools` list in OpenAI function format, which the
chat template renders as tool definitions. The prompt set is cycled for up
to --passes passes, each with fresh samples and efforts. Chat rows carry a
`primary_id` hashed from the prompt, so the held-out split keeps every
sample of a prompt on the same side. Reruns append to the shard and resume
after the last prompt answered. Needs a vLLM release that supports the
teacher architecture (Muse Glimmer: 0.35 or later).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random

ROLE_MAP = {"human": "user", "user": "user", "system": "system"}


def _tools(row: dict) -> list | None:
    tools = row.get("tools")
    if isinstance(tools, str):
        try:
            tools = json.loads(tools)
        except json.JSONDecodeError:
            return None
    return tools if isinstance(tools, list) and tools else None


def prompts(dataset: str, split: str, shard: int, num_shards: int, passes: int = 1):
    """Yield (messages, tools): the system and first user turn of each row, `passes` times over."""
    from datasets import load_dataset
    ds = load_dataset(dataset, split=split, streaming=True)
    for _ in range(passes):
        found = False
        for i, row in enumerate(ds):
            if i % num_shards != shard:
                continue
            msgs = row.get("messages") or row.get("conversations") or []
            out = []
            for m in msgs:
                role = ROLE_MAP.get(str(m.get("role", m.get("from", ""))).lower())
                content = m.get("content", m.get("value"))
                if role is None or not isinstance(content, str):
                    break
                out.append({"role": role, "content": content})
                if role == "user":
                    break
            if out and out[-1]["role"] == "user":
                found = True
                yield out, _tools(row)
        if not found:
            return


def prompt_id(msgs) -> str:
    return hashlib.sha1(json.dumps(msgs, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


def sampling_defaults(model: str) -> dict:
    """Sampling settings and stop tokens from the model's generation_config.json."""
    path = os.path.join(model, "generation_config.json")
    if not os.path.isfile(path):
        from huggingface_hub import hf_hub_download
        try:
            path = hf_hub_download(model, "generation_config.json")
        except (OSError, ValueError):
            return {}
    with open(path, encoding="utf-8") as f:
        gc = json.load(f)
    out = {k: gc[k] for k in ("temperature", "top_p", "top_k") if gc.get(k) is not None}
    eos = gc.get("eos_token_id")
    if eos is not None:
        out["stop_token_ids"] = [eos] if isinstance(eos, int) else list(eos)
    return out


def parse_mix(spec: str) -> list[tuple[str, float]]:
    pairs = [x.split(":") for x in spec.split(",") if x]
    return [(k, float(v)) for k, v in pairs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", default="mlabonne/open-perfectblend")
    ap.add_argument("--prompts-split", default="train")
    ap.add_argument("--passes", type=int, default=4, help="how often the prompt set may be cycled")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--tokens", type=float, required=True, help="generated tokens to have in this shard")
    ap.add_argument("--free-ratio", type=float, default=0.15, help="share of unprompted samples")
    ap.add_argument("--max-new", type=int, default=4096)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=None, help="default: generation_config.json, else 1")
    ap.add_argument("--top-p", type=float, default=None, help="default: generation_config.json")
    ap.add_argument("--top-k", type=int, default=None, help="default: generation_config.json")
    ap.add_argument("--strength-key", default="reasoning_effort",
                    help="chat-template argument for reasoning effort; empty to leave it unset")
    ap.add_argument("--strengths", default="low:0.25,medium:0.25,high:0.25,xhigh:0.25")
    ap.add_argument("--template-kwargs", default="{}", help="extra chat-template arguments as JSON")
    args = ap.parse_args()
    if not 0 <= args.shard < args.num_shards or not 0 <= args.free_ratio <= 1 or args.passes < 1:
        ap.error("invalid shard, free ratio or pass count")
    if min(args.max_new, args.batch, int(args.tokens)) < 1 or args.max_model_len < 3:
        ap.error("positive batch, generation length and token target required")

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, f"selfgen-{args.shard:02d}.jsonl")
    written, answered = 0, 0
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                written += row["new_tokens"]
                if row["kind"] == "chat":
                    answered = row.get("prompt_index", answered) + 1
    target = int(args.tokens)
    if written >= target:
        print(f"{path}: already has {written} tokens")
        return

    tok = AutoTokenizer.from_pretrained(args.model)
    rng = random.Random(f"{args.seed}:{args.shard}:{written}")
    specials = set(tok.all_special_ids)
    strengths = parse_mix(args.strengths)
    base_kwargs = json.loads(args.template_kwargs)
    sample = {"temperature": 1.0, **sampling_defaults(args.model)}
    for key in ("temperature", "top_p", "top_k"):
        if getattr(args, key) is not None:
            sample[key] = getattr(args, key)
    stop_ids = list(sample.pop("stop_token_ids", []))
    print(f"shard {args.shard}: sampling {sample}, stop tokens {stop_ids}", flush=True)

    llm = LLM(model=args.model, max_model_len=args.max_model_len, seed=args.seed + args.shard,
              gpu_memory_utilization=0.92, enable_prefix_caching=True,
              limit_mm_per_prompt={"image": 0, "video": 0})

    stream = prompts(args.prompts, args.prompts_split, args.shard, args.num_shards, args.passes)
    for _ in range(answered):
        next(stream, None)
    stream = enumerate(stream, start=answered)

    with open(path, "a", encoding="utf-8") as out:
        while written < target:
            batch, meta = [], []
            exhausted = False
            for _ in range(args.batch):
                if rng.random() < args.free_ratio:
                    first = rng.randrange(tok.vocab_size)
                    while first in specials:
                        first = rng.randrange(tok.vocab_size)
                    ids = ([tok.bos_token_id] if tok.bos_token_id is not None else []) + [first]
                    batch.append(ids)
                    meta.append(("free", None, None, None))
                    continue
                prompt_index, item = next(stream, (None, None))
                if item is None:
                    exhausted = True
                    break
                msgs, tools = item
                strength = None
                tkw = dict(base_kwargs)
                if args.strength_key:
                    strength = rng.choices([s for s, _ in strengths], weights=[w for _, w in strengths])[0]
                    tkw[args.strength_key] = strength
                if tools:
                    tkw["tools"] = tools
                ids = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, **tkw)
                if hasattr(ids, "input_ids"):
                    ids = ids["input_ids"]
                if len(ids) >= args.max_model_len:
                    continue
                batch.append(list(ids))
                meta.append(("chat", strength, prompt_index, prompt_id(msgs)))
            if not batch:
                if exhausted:
                    raise SystemExit(f"prompts exhausted at {written} of {target} tokens in {path}")
                continue
            params = [SamplingParams(**sample, stop_token_ids=stop_ids,
                                     max_tokens=min(args.max_new, args.max_model_len - len(ids)))
                      for ids in batch]
            results = llm.generate([{"prompt_token_ids": ids} for ids in batch], params)
            for ids, (kind, strength, prompt_index, pid), res in zip(batch, meta, results, strict=True):
                done = res.outputs[0]
                new = list(done.token_ids)
                if not new:
                    raise RuntimeError("teacher returned an empty completion")
                stop = getattr(done, "stop_reason", None)
                if done.finish_reason == "stop" and isinstance(stop, int) and new[-1] != stop:
                    new.append(stop)  # keep the end-of-turn token in the training text
                row = {"input_ids": ids + new, "new_tokens": len(new), "kind": kind,
                       "finish": done.finish_reason}
                if strength:
                    row["strength"] = strength
                if kind == "chat":
                    row["prompt_index"] = prompt_index
                    row["primary_id"] = pid
                out.write(json.dumps(row) + "\n")
                written += len(new)
                if written >= target:
                    break
            out.flush()
            print(f"shard {args.shard}: {written / 1e6:.1f}M / {target / 1e6:.1f}M tokens", flush=True)
            if exhausted and written < target:
                raise SystemExit(f"prompts exhausted at {written} of {target} tokens in {path}")


if __name__ == "__main__":
    main()
