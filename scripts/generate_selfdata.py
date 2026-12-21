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
  agent (--source agent) one step of a recorded agent run: an open trajectory
        is cut before a random assistant turn, and the teacher writes that
        turn itself, its reasoning and tool call included. Earlier steps and
        the real tool outputs stay as recorded, so no sandbox is needed

Prompt rows may carry a `tools` list in OpenAI function format, which the
chat template renders as tool definitions. The prompt set is cycled for up
to --passes passes, each with fresh samples and efforts. Chat rows carry a
`primary_id` hashed from the prompt, so the held-out split keeps every
sample of a prompt on the same side; agent rows use the task id, so every
step of every run of a task shares one side. Agent runs on the repositories
of SWE-bench, and tasks whose text overlaps --decontaminate sets, are left
out. Reruns append to the shard and resume after the last prompt answered. Needs a vLLM release that supports the
teacher architecture (Muse Glimmer: 0.35 or later).
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import random
import re
import time

ROLE_MAP = {"human": "user", "user": "user", "system": "system"}
AGENT_ROLES = {"system": "system", "developer": "system", "human": "user", "user": "user",
               "gpt": "assistant", "ai": "assistant", "assistant": "assistant", "model": "assistant",
               "tool": "tool", "function": "tool", "observation": "tool", "ipython": "tool"}
# The repositories of the SWE-bench test sets (full, Lite and Verified).
SWE_BENCH_REPOS = ("astropy__astropy", "django__django", "matplotlib__matplotlib", "mwaskom__seaborn",
                   "pallets__flask", "psf__requests", "pydata__xarray", "pylint-dev__pylint",
                   "pytest-dev__pytest", "scikit-learn__scikit-learn", "sphinx-doc__sphinx", "sympy__sympy")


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


def _text(content) -> str:
    """Plain text of a message body: a string, a list of parts or a printed list of parts."""
    if isinstance(content, str) and content.startswith("[{") and content.endswith("}]"):
        try:
            content = ast.literal_eval(content)
        except (ValueError, SyntaxError):
            return content
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return content if isinstance(content, str) else ""


def _mapping(value):
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            try:
                value = ast.literal_eval(value)
            except (ValueError, SyntaxError):
                return None
    return value if isinstance(value, dict) else None


def _agent_tools(row: dict) -> list | None:
    tools = row.get("tools")
    if isinstance(tools, str):
        try:
            tools = json.loads(tools)
        except json.JSONDecodeError:
            return None
    out = []
    for tool in tools if isinstance(tools, list) else []:
        fn = _mapping(tool.get("function", tool)) if isinstance(tool, dict) else None
        if not fn or not fn.get("name"):
            continue
        fn = dict(fn)
        if not isinstance(fn.get("parameters"), dict):
            fn["parameters"] = {"type": "object", "properties": {}}
        out.append({"type": "function", "function": fn})
    return out or None


TOOL_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
TOOL_RESPONSE = re.compile(r"<tool_response>\s*(.*?)\s*</tool_response>", re.S)


def normalize_trajectory(row: dict) -> list[dict] | None:
    """Messages of a recorded agent run in the OpenAI format the chat template
    renders natively, or None if the row cannot be rendered faithfully."""
    raw = row.get("messages") or row.get("conversations") or row.get("trajectory")
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return None
    if not isinstance(raw, list):
        return None
    msgs, last_calls = [], []
    for m in raw:
        if not isinstance(m, dict):
            return None
        role = AGENT_ROLES.get(str(m.get("role", m.get("from", ""))).lower())
        content = _text(m.get("content", m.get("value", m.get("text"))))
        if role is None:
            return None
        if role == "system" and not content:
            continue
        msg = {"role": role, "content": content}
        if role == "assistant":
            calls = []
            for c in m.get("tool_calls") or []:
                fn = (c or {}).get("function") or {}
                args = _mapping(fn.get("arguments") or {})
                if args is None or not fn.get("name"):
                    return None
                calls.append({"id": c.get("id") or f"call_{len(msgs)}_{len(calls)}", "type": "function",
                              "function": {"name": fn["name"], "arguments": args}})
            if not calls:  # Hermes-style calls written into the text
                for blob in TOOL_CALL.findall(content):
                    call = _mapping(blob)
                    if not call or not call.get("name") or _mapping(call.get("arguments") or {}) is None:
                        return None
                    calls.append({"id": f"call_{len(msgs)}_{len(calls)}", "type": "function",
                                  "function": {"name": call["name"],
                                               "arguments": _mapping(call.get("arguments") or {})}})
                if calls:
                    msg["content"] = TOOL_CALL.sub("", content).strip()
            if calls:
                msg["tool_calls"] = calls
            last_calls = calls
        elif role == "tool":
            ids = m.get("tool_call_ids") or [m.get("tool_call_id")]
            wrapped = TOOL_RESPONSE.findall(content)
            if wrapped:  # Hermes: one tool message per <tool_response>, in call order
                for j, body in enumerate(wrapped):
                    call = last_calls[j] if j < len(last_calls) else None
                    name = (_mapping(body) or {}).get("name") or (call and call["function"]["name"])
                    if not name:
                        return None
                    out = {"role": "tool", "content": body, "name": name}
                    if call:
                        out["tool_call_id"] = call["id"]
                    msgs.append(out)
                continue
            name = m.get("name")
            if not name:
                match = [c for c in last_calls if c["id"] in ids] or last_calls[-1:]
                name = match[0]["function"]["name"] if match else None
            if not name:
                return None
            msg["name"] = name
            if ids[0]:
                msg["tool_call_id"] = ids[0]
        msgs.append(msg)
    return msgs


def ngrams(text: str, n: int = 13) -> set[int]:
    words = re.findall(r"\w+", text.lower())
    return {hash(tuple(words[i:i + n])) for i in range(len(words) - n + 1)}


def load_banned(spec: str) -> set[int]:
    """13-gram fingerprints of evaluation texts, from `dataset|config|split|field,...`."""
    banned: set[int] = set()
    if not spec:
        return banned
    from datasets import load_dataset
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        name, config, split, field = (item.split("|") + ["", "", ""])[:4]
        for row in load_dataset(name, config or None, split=split or "test", streaming=True):
            banned |= ngrams(str(row.get(field or "text", "")))
    return banned


def cut_trajectory(row: dict, rng: random.Random, exclude=(), banned=frozenset()):
    """(messages before a random assistant turn, tools, task key), or None."""
    task = str(row.get("instance_id") or "")
    if task and any(task.startswith(r + sep) for r in exclude for sep in "-."):
        return None
    msgs = normalize_trajectory(row)
    if not msgs:
        return None
    first = next((m["content"] for m in msgs if m["role"] == "user"), None)
    if first is None or (banned and ngrams(first) & banned):
        return None
    points = [k for k, m in enumerate(msgs) if m["role"] == "assistant" and k
              and msgs[k - 1]["role"] in ("user", "tool")]
    points = [k for k in points if any(m["role"] == "user" for m in msgs[:k])]
    if not points:
        return None
    return msgs[:rng.choice(points)], _agent_tools(row), task or first


def trajectories(specs: str, shard: int, num_shards: int, passes: int = 1, seed: int = 0,
                 exclude=(), banned=frozenset()):
    """Yield (messages, tools, task key) from comma-separated `dataset|config|split`
    sources, taken in turn, with a fresh cut point on every pass."""
    from datasets import load_dataset
    sets = []
    for item in specs.split(","):
        item = item.strip()
        if not item:
            continue
        name, config, split = (item.split("|") + ["", ""])[:3]
        sets.append((name, load_dataset(name, config or None, split=split or "train", streaming=True)))
    for p in range(passes):
        found = False
        active = [(name, enumerate(ds)) for name, ds in sets]
        while active:
            still = []
            for name, rows in active:
                got = next(rows, None)
                if got is None:
                    continue
                still.append((name, rows))
                i, row = got
                if i % num_shards != shard:
                    continue
                item = cut_trajectory(row, random.Random(f"{seed}:{name}:{p}:{i}"), exclude, banned)
                if item:
                    found = True
                    yield item
            active = still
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


def _resume_shard(path: str) -> tuple[int, int]:
    """Return (written_tokens, next_prompt_index), dropping a partial trailing line if present."""
    written, answered = 0, 0
    if not os.path.exists(path):
        return written, answered
    good_end = 0
    with open(path, "r+b") as f:
        while True:
            pos = f.tell()
            raw = f.readline()
            if not raw:
                break
            if not raw.strip():
                good_end = f.tell()
                continue
            try:
                row = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                if f.read().strip():
                    raise
                f.truncate(good_end)
                print(f"{path}: dropped truncated final line at byte {pos}", flush=True)
                break
            written += row["new_tokens"]
            if row.get("prompt_index") is not None:
                answered = row["prompt_index"] + 1
            good_end = f.tell()
    return written, answered


def main():
    start_time = time.monotonic()
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--source", choices=("chat", "agent"), default="chat")
    ap.add_argument("--prompts", default="mlabonne/open-perfectblend",
                    help="agent: comma-separated dataset|config|split trajectory sets")
    ap.add_argument("--prompts-split", default="train")
    ap.add_argument("--passes", type=int, default=4, help="how often the prompt set may be cycled")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--name", default="selfgen", help="shard file prefix")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--tokens", type=float, required=True, help="generated tokens to have in this shard")
    ap.add_argument("--free-ratio", type=float, default=0.15, help="share of unprompted samples")
    ap.add_argument("--max-new", type=int, default=4096)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--min-room", type=int, default=1, help="skip prompts with less room to answer")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=None, help="default: generation_config.json, else 1")
    ap.add_argument("--top-p", type=float, default=None, help="default: generation_config.json")
    ap.add_argument("--top-k", type=int, default=None, help="default: generation_config.json")
    ap.add_argument("--strength-key", default="reasoning_effort",
                    help="chat-template argument for reasoning effort; empty to leave it unset")
    ap.add_argument("--strengths", default="low:0.25,medium:0.25,high:0.25,xhigh:0.25")
    ap.add_argument("--template-kwargs", default="{}", help="extra chat-template arguments as JSON")
    ap.add_argument("--exclude-repos", default=",".join(SWE_BENCH_REPOS),
                    help="agent: owner__repo prefixes of task ids to leave out")
    ap.add_argument("--decontaminate", default="",
                    help="agent: dataset|config|split|field sets whose 13-grams must not appear in a task")
    ap.add_argument("--max-hours", type=float, default=None,
                    help="soft wall-clock limit in hours so a rerun can resume cleanly")
    args = ap.parse_args()
    if not 0 <= args.shard < args.num_shards or not 0 <= args.free_ratio <= 1 or args.passes < 1:
        ap.error("invalid shard, free ratio or pass count")
    if min(args.max_new, args.batch, int(args.tokens), args.min_room) < 1 or args.max_model_len <= args.min_room:
        ap.error("positive batch, generation length and token target required")
    if args.max_hours is not None and args.max_hours <= 0:
        ap.error("max_hours must be positive")

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, f"{args.name}-{args.shard:02d}.jsonl")
    written, answered = _resume_shard(path)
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

    if args.source == "agent":
        exclude = tuple(r.strip() for r in args.exclude_repos.split(",") if r.strip())
        stream = trajectories(args.prompts, args.shard, args.num_shards, args.passes, args.seed,
                              exclude, load_banned(args.decontaminate))
    else:
        stream = prompts(args.prompts, args.prompts_split, args.shard, args.num_shards, args.passes)
    skipped, empty = 0, 0
    for _ in range(answered):
        next(stream, None)
    stream = enumerate(stream, start=answered)

    with open(path, "a", encoding="utf-8") as out:
        while written < target:
            if args.max_hours is not None and (time.monotonic() - start_time) / 3600 >= args.max_hours:
                print(f"shard {args.shard}: time limit reached at {written / 1e6:.1f}M / {target / 1e6:.1f}M tokens; "
                      "rerun to resume", flush=True)
                return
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
                msgs, tools, *key = item
                strength = None
                tkw = dict(base_kwargs)
                if args.strength_key:
                    strength = rng.choices([s for s, _ in strengths], weights=[w for _, w in strengths])[0]
                    tkw[args.strength_key] = strength
                if tools:
                    tkw["tools"] = tools
                try:
                    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, **tkw)
                except Exception:  # a recorded run the template cannot render
                    if args.source != "agent":
                        raise
                    skipped += 1
                    continue
                if hasattr(ids, "input_ids"):
                    ids = ids["input_ids"]
                if len(ids) > args.max_model_len - args.min_room:
                    continue
                batch.append(list(ids))
                meta.append((args.source, strength, prompt_index, prompt_id(key[0] if key else msgs)))
            if not batch:
                if exhausted:
                    raise SystemExit(f"prompts exhausted at {written} of {target} tokens in {path}")
                continue
            params = [SamplingParams(**sample, stop_token_ids=stop_ids,
                                     max_tokens=min(args.max_new, args.max_model_len - len(ids)))
                      for ids in batch]
            results = llm.generate([{"prompt_token_ids": ids} for ids in batch], params)
            wrote_in_batch = 0
            for ids, (kind, strength, prompt_index, pid), res in zip(batch, meta, results, strict=True):
                done = res.outputs[0]
                new = list(done.token_ids)
                if not new:
                    empty += 1
                    continue
                stop = getattr(done, "stop_reason", None)
                if done.finish_reason == "stop" and isinstance(stop, int) and new[-1] != stop:
                    new.append(stop)  # keep the end-of-turn token in the training text
                row = {"input_ids": ids + new, "new_tokens": len(new), "kind": kind,
                       "finish": done.finish_reason}
                if strength:
                    row["strength"] = strength
                if kind != "free":
                    row["prompt_index"] = prompt_index
                    row["primary_id"] = pid
                out.write(json.dumps(row) + "\n")
                written += len(new)
                wrote_in_batch += 1
                if written >= target:
                    break
            if not wrote_in_batch:
                raise RuntimeError("teacher returned only empty completions")
            out.flush()
            notes = []
            if skipped:
                notes.append(f"{skipped} runs unrenderable")
            if empty:
                notes.append(f"{empty} empty")
            suffix = ", " + ", ".join(notes) if notes else ""
            print(f"shard {args.shard}: {written / 1e6:.1f}M / {target / 1e6:.1f}M tokens{suffix}", flush=True)
            if exhausted and written < target:
                raise SystemExit(f"prompts exhausted at {written} of {target} tokens in {path}")


if __name__ == "__main__":
    main()
