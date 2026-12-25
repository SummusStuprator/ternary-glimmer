"""Generate distillation data from the teacher itself (one shard per GPU).

    CUDA_VISIBLE_DEVICES=0 python scripts/generate_selfdata.py \
        --model unsloth/Muse-Glimmer-1.5-30B --out-dir runs/data/selfgen \
        --shard 0 --num-shards 8 --tokens 225e6

Three kinds of samples are written as token ids (jsonl rows with `input_ids`),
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
of SWE-bench, and tasks whose problem statement (first user message)
overlaps --decontaminate sets, are left out. Reruns append to the shard and resume after the last prompt answered;
a lock file next to the shard keeps two runs from writing it at once.

Two backends produce the same rows:

  vllm          (default) the BF16 teacher on one GPU per shard. Needs a vLLM
                release that supports Muse Glimmer (0.35 or later)
  llama-server  a running llama.cpp server, e.g. the Q8_0 GGUF on two 24 GB cards
                (see apptainer/README.md). Prompts go in and answers come back as
                token ids, with the same samplers and stop tokens as the vLLM path

With --packs the prompts come from prompt-pack files (packs/<source>.jsonl.gz,
built by scripts/build_packs.py) instead of a Hugging Face dataset: every node
reads all pack files but keeps only the jobs whose crc32(id) lands on its
shard (for agent-run cuts, the id of their run), the sources are interleaved
by weight in a deterministic shuffled order, and each job gets the date, the
reasoning effort and the output cap of its kind before it is answered (job
types: single, chain, agentcut, self, persona, doctask, image). Cuts of one
agent run share their date and effort and go out one after another, so the
server can reuse their common prefix.

    python scripts/generate_selfdata.py --config configs/pilot.yaml \
        --backend llama-server --out-dir /data/selfgen --shard 3 --num-shards 15

With --config the settings of a config section (generate, or generate_agentic
with --section) and its teacher are the defaults, and its token target is split
over --num-shards. Progress lines report generated and prompt tokens per second
and the time left; --max-hours 0.25 makes a short timing run that a later run resumes.
"""

from __future__ import annotations

import argparse
import ast
import atexit
import base64
import binascii
import collections
import concurrent.futures
import datetime
import gzip
import hashlib
import itertools
import json
import math
import os
import queue
import random
import re
import socket
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
from functools import partial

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
    """Yield (messages, tools): the system and first user turn of each row, `passes` times over.

    When the dataset has at least as many data files as shards, each shard
    reads whole files by index instead of streaming everything and dropping
    rows modulo the shard count; otherwise rows are assigned modulo as before."""
    from datasets import load_dataset
    ds = load_dataset(dataset, split=split, streaming=True)
    if num_shards and _has_files(ds, num_shards):
        ds = ds.shard(num_shards, shard, contiguous=True)
        row_filter = lambda i: True
    else:
        row_filter = lambda i: i % num_shards == shard
    for _ in range(passes):
        found = False
        for i, row in enumerate(ds):
            if not row_filter(i):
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


def _has_files(ds, num_shards: int) -> bool:
    """True when the dataset has at least one data file per shard, so whole
    files can be assigned instead of streaming every row on every node."""
    try:
        n = ds.n_shards
    except (AttributeError, TypeError, ValueError):
        return False
    return isinstance(n, int) and n >= num_shards > 1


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



def template_messages(msgs: list) -> list | None:
    """`msgs` as the chat template takes them. The template renders tool-call
    arguments only from a mapping (its sandbox has no JSON parser), while packs
    keep the OpenAI format's JSON strings: a copy with every call's arguments
    parsed, or None when one of them is not a JSON object."""
    out = []
    for m in msgs:
        calls = m.get("tool_calls") if isinstance(m, dict) else None
        if calls:
            fixed = []
            for call in calls:
                fn = (call or {}).get("function") or {}
                args = fn.get("arguments")
                if args is None or (isinstance(args, str) and not args.strip()):
                    args = {}
                if not isinstance(args, dict):
                    try:
                        args = _mapping(args)
                    except (RecursionError, MemoryError):
                        args = None
                if args is None:
                    return None
                fixed.append({**call, "function": {**fn, "arguments": args}})
            m = {**m, "tool_calls": fixed}
        out.append(m)
    return out

TOOLS_XML = re.compile(r"<tools>\s*(.*?)\s*</tools>", re.DOTALL | re.IGNORECASE)
TOOL_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
TOOL_CALL_SCHEMA = re.compile(
    r"(?:For each function call[^\n]*\n?)?<tool_call>\s*.*?\s*</tool_call>",
    re.DOTALL | re.IGNORECASE,
)
TOOL_RESPONSE = re.compile(r"<tool_response>\s*(.*?)\s*</tool_response>", re.DOTALL)
LEGACY_XML_BOILERPLATE = (
    re.compile(r"You are a function calling AI model\.?", re.IGNORECASE),
    re.compile(r"You are provided with function signatures within\s*<tools>\s*</tools>\s*XML tags\.?", re.IGNORECASE),
    re.compile(r"You may call one or more functions to assist with the user query\.?", re.IGNORECASE),
    re.compile(r"Don't make assumptions about what values to plug into functions\.?", re.IGNORECASE),
    re.compile(r"After calling & executing the functions, you will be provided with function results within"
               r"\s*(?:<tool_response>\s*</tool_response>)?\s*XML tags\.?", re.IGNORECASE),
    re.compile(r"Here are the available tools:", re.IGNORECASE),
    # the call format: a pydantic schema, the tags and an example (all three, tags removed or not)
    re.compile(r"For each function call return a JSON object, with the following pydantic model json schema"
               r" for each:\s*(?:\{'title': 'FunctionCall'[^\n]*)?", re.IGNORECASE),
    re.compile(r"Each function call should be enclosed within\s*(?:<tool_call>\s*</tool_call>)?\s*XML tags\.?"
               r"(?:\s*Example:\s*(?:<tool_call>.*?</tool_call>)?)?", re.IGNORECASE | re.DOTALL),
)
LEGACY_XML_MARKERS = ("<tools>", "<tool_call>", "pydantic model json schema", "function call should be enclosed within")

# Standard tool schemas for SWE-smith trajectories, which store tool calls without a top-level tools column.
SWE_SMITH_TOOLS = {
    "bash": {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a shell command in the repository environment.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string", "description": "The bash command to execute."}},
                "required": ["command"],
            },
        },
    },
    "str_replace_editor": {
        "type": "function",
        "function": {
            "name": "str_replace_editor",
            "description": "View, create, or edit files in the repository.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "enum": ["view", "create", "str_replace", "insert", "undo_edit"]},
                    "path": {"type": "string"},
                    "file_text": {"type": "string"},
                    "old_str": {"type": "string"},
                    "new_str": {"type": "string"},
                    "insert_line": {"type": "integer"},
                    "view_range": {"type": "array", "items": {"type": "integer"}},
                },
                "required": ["command", "path"],
            },
        },
    },
    "submit": {
        "type": "function",
        "function": {
            "name": "submit",
            "description": "Submit the completed patch and finish the task.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
}


def _strip_legacy_tool_prompt(text: str) -> str:
    """Remove Hermes-style XML tool wrapper instructions so they do not conflict with native tools."""
    if not any(m in text.lower() for m in LEGACY_XML_MARKERS):
        return text
    cleaned = text
    for pat in LEGACY_XML_BOILERPLATE:
        cleaned = pat.sub("", cleaned)
    cleaned = TOOLS_XML.sub("", cleaned)
    cleaned = TOOL_CALL_SCHEMA.sub("", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned


def _extract_xml_tools(row: dict) -> list | None:
    raw = row.get("messages") or row.get("conversations") or row.get("trajectory")
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return None
    if not isinstance(raw, list):
        return None
    for m in raw:
        if not isinstance(m, dict):
            continue
        role = AGENT_ROLES.get(str(m.get("role", m.get("from", ""))).lower())
        if role != "system":
            continue
        text = _text(next((m[k] for k in ("content", "value", "text", "system_prompt") if m.get(k) is not None), None))
        for hit in TOOLS_XML.finditer(text):
            body = hit.group(1).strip()
            if not body:
                continue
            try:
                parsed = json.loads(body)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, list) and parsed:
                return parsed
    return None


def _agent_tools(row: dict, msgs: list[dict] | None = None) -> list | None:
    tools = row.get("tools")
    if isinstance(tools, str):
        try:
            tools = json.loads(tools)
        except json.JSONDecodeError:
            tools = None
    if not (isinstance(tools, list) and tools):
        tools = _extract_xml_tools(row)
    out = []
    for tool in tools if isinstance(tools, list) else []:
        fn = _mapping(tool.get("function", tool)) if isinstance(tool, dict) else None
        if not fn or not fn.get("name"):
            continue
        fn = dict(fn)
        if not isinstance(fn.get("parameters"), dict):
            fn["parameters"] = {"type": "object", "properties": {}}
        out.append({"type": "function", "function": fn})
    if out:
        return out
    if msgs:
        called = {c["function"]["name"] for m in msgs if m["role"] == "assistant"
                  for c in m.get("tool_calls") or []}
        if called and called <= set(SWE_SMITH_TOOLS):
            return [dict(v) for v in SWE_SMITH_TOOLS.values()]
    return None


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
        raw_content = next((m[k] for k in ("content", "value", "text", "system_prompt")
                            if m.get(k) is not None), None)
        content = _text(raw_content)
        if role is None:
            return None
        if role == "system":
            content = _strip_legacy_tool_prompt(content)
            if not content:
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
        field = field or "text"
        found = False
        for row in load_dataset(name, config or None, split=split or "test", streaming=True):
            if field not in row:
                raise ValueError(f"{name}: missing decontamination field {field!r}")
            grams = ngrams(str(row[field] or ""))
            found = found or bool(grams)
            banned.update(grams)
        if not found:
            raise ValueError(f"{name}: no 13-grams in decontamination field {field!r}")
    return banned


def _is_looping_history(msgs: list[dict]) -> bool:
    """True when an agent history is stuck: the same tool call with the same
    arguments three times in a row. Repeated observations alone are normal
    (empty command output, the same failing test) and are not a stall."""
    calls = [(c["function"]["name"], json.dumps(c["function"]["arguments"], sort_keys=True))
             for m in msgs if m["role"] == "assistant" for c in m.get("tool_calls") or []]
    streak = 1
    for i in range(1, len(calls)):
        streak = streak + 1 if calls[i] == calls[i - 1] else 1
        if streak >= 3:
            return True
    return False


def _is_unresolved(row: dict) -> bool:
    for key in ("resolved", "target"):
        val = row.get(key)
        if val is None:
            continue
        if isinstance(val, str):
            if val.strip().lower() in ("false", "0", "no"):
                return True
        elif not bool(val):
            return True
    return False


def parse_budgets(spec: str | None) -> list[tuple[int, int, float]]:
    """Parse bands of prompt tokens for cut points, such as
    "0:6656:0.7,6656:14336:0.3", into [(min, max, weight)]. The weight says
    how often each band is wanted."""
    out = []
    for part in (x.strip() for x in (spec or "").split(",")):
        if not part:
            continue
        try:
            lo, hi, w = part.split(":")
            lo, hi, w = int(lo), int(hi), float(w)
        except ValueError:
            raise ValueError(f"cut budget {part!r} is not min:max:weight") from None
        if not (0 <= lo < hi) or not w > 0:
            raise ValueError(f"cut budget {part!r} needs 0 <= min < max and a positive weight")
        out.append((lo, hi, w))
    return out


def _pick_point(points: list[int], msgs: list[dict], tools, rng: random.Random,
                budgets: list[tuple[int, int, float]], measure) -> int | None:
    """A cut point whose rendered prompt falls into a length band.

    The band is drawn by weight; if the run has no cut point in it, the other
    bands are tried, longest first, so short runs still give a short cut and
    a long system prompt still gives a long one. Prompt length grows with the
    cut point, so a search that doubles its step from the first cut and then
    bisects needs a few renders per run, all of them of short prefixes (agent
    runs are often several times longer than the longest band)."""
    if not budgets or measure is None:
        return rng.choice(points)
    sizes: dict[int, float] = {}

    def size(j: int) -> float:
        if j not in sizes:
            n = measure(msgs[:points[j]], tools)
            sizes[j] = math.inf if n is None else n
        return sizes[j]

    def first_above(limit: int) -> int:
        """Index of the first cut point with a prompt longer than limit, or len(points)."""
        if size(0) > limit:
            return 0
        good, bad, step = 0, len(points), 1  # size(good) <= limit; bad is past the end or too long
        while good + step < bad:
            if size(good + step) > limit:
                bad = good + step
                break
            good, step = good + step, step * 2
        while bad - good > 1:
            mid = (good + bad) // 2
            if size(mid) > limit:
                bad = mid
            else:
                good = mid
        return bad

    chosen = rng.choices(range(len(budgets)), weights=[w for *_, w in budgets])[0]
    rest = sorted((i for i in range(len(budgets)) if i != chosen), key=lambda i: -budgets[i][1])
    for i in (chosen, *rest):
        a, b = first_above(budgets[i][0]), first_above(budgets[i][1])
        if a < b:
            return points[rng.randrange(a, b)]
    return None


def cut_trajectory(row: dict, rng: random.Random, exclude=(), banned=frozenset(), *,
                   resolved_only: bool = False, budgets=(), measure=None):
    """(messages before an assistant turn, tools, task key), or None.

    Without budgets the turn is random. With budgets and a `measure(messages,
    tools)` that returns the rendered prompt length, the turn is chosen so the
    prompt falls into one of the length bands (see _pick_point)."""
    if resolved_only and _is_unresolved(row):
        return None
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
    tools = _agent_tools(row, msgs)
    point = _pick_point(points, msgs, tools, rng, list(budgets), measure)
    if point is None:
        return None
    prefix = msgs[:point]
    if _is_looping_history(prefix):
        return None
    declared = {t["function"]["name"] for t in (tools or [])}
    called = {c["function"]["name"] for m in prefix if m["role"] == "assistant"
              for c in m.get("tool_calls") or []}
    if called - declared:
        return None
    return prefix, tools, task or first


def trajectories(specs: str, shard: int, num_shards: int, passes: int = 1, seed: int = 0,
                 exclude=(), banned=frozenset(), *, resolved_only: bool = False,
                 max_per_task: int = 0, budgets=(), measure=None):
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
        seen_task: collections.Counter = collections.Counter()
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
                item = cut_trajectory(row, random.Random(f"{seed}:{name}:{p}:{i}"), exclude, banned,
                                      resolved_only=resolved_only, budgets=budgets, measure=measure)
                if item:
                    if max_per_task > 0:
                        key = (name, item[2])
                        if seen_task[key] >= max_per_task:
                            continue
                        seen_task[key] += 1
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


# ---------------------------------------------------------------- pack jobs

# Effort distributions per kind (low, medium, high, xhigh) and per-effort
# output caps. A job's own `effort` and `max_new` fields win. xhigh is the
# template's default, so it is what most users of the student get: every kind
# has a fifth or more of it, and code, math, science, tool and agent jobs, for
# which the model card recommends high or xhigh, have mostly those two.
EFFORTS = ("low", "medium", "high", "xhigh")
DEFAULT_EFFORTS_BY_KIND = {
    "chat": ".25/.30/.25/.20", "self": ".25/.30/.25/.20", "persona": ".25/.30/.25/.20",
    "translate": ".25/.30/.25/.20", "code": ".10/.20/.35/.35", "math": ".05/.20/.35/.40",
    "science": ".05/.20/.35/.40", "tool": ".10/.25/.35/.30", "agent": ".10/.25/.35/.30",
    "long": ".25/.30/.25/.20", "longwrite": ".35/.35/.15/.15", "if": ".25/.30/.25/.20",
    "safety": ".25/.30/.25/.20", "image": ".25/.30/.25/.20",
}
DEFAULT_MAX_NEW_BY_EFFORT = {"low": 4096, "medium": 8192, "high": 16384, "xhigh": 24576}
JOB_TYPES = ("single", "chain", "agentcut", "self", "persona", "doctask", "image")

# Dates spread over the window the teacher is expected to know about, starting
# the month after its knowledge cutoff.
DATE_FIRST = datetime.date(2026, 3, 1)
DATE_DAYS = (datetime.date(2027, 12, 31) - DATE_FIRST).days + 1


def sample_date(job_id: str) -> str:
    """The current_date of a job, drawn deterministically from its id: uniform
    over the date window rendered YYYY-MM-DD, and "" for 5% of jobs (the chat
    template then drops the current-date line)."""
    rng = random.Random(f"date:{job_id}")
    if rng.random() < 0.05:
        return ""
    return (DATE_FIRST + datetime.timedelta(days=rng.randrange(DATE_DAYS))).isoformat()


def parse_efforts(spec: str) -> tuple[float, float, float, float]:
    """A kind's low/medium/high/xhigh weights, e.g. ".25/.30/.25/.20"."""
    try:
        weights = tuple(float(x) for x in spec.split("/"))
    except ValueError:
        raise ValueError(f"effort weights {spec!r} must be four numbers") from None
    if len(weights) != len(EFFORTS) or min(weights) < 0 or sum(weights) <= 0:
        raise ValueError(f"effort weights {spec!r} must be four nonnegative numbers, one of them positive")
    return weights


def efforts_by_kind(spec) -> dict[str, tuple]:
    """Effort weights per kind from a config mapping (or a JSON string of one),
    with the defaults for kinds it does not name. Values may themselves be a
    slash string."""
    if isinstance(spec, str):
        try:
            spec = json.loads(spec)
        except json.JSONDecodeError:
            raise ValueError(f"effort weights must be a JSON object of kind weights, got {spec!r}") from None
    out = {kind: parse_efforts(spec_str) for kind, spec_str in DEFAULT_EFFORTS_BY_KIND.items()}
    for kind, weights in (spec or {}).items():
        out[kind] = weights if isinstance(weights, tuple) else parse_efforts(str(weights))
    return out


def draw_effort(weights_per_kind: dict, kind: str, rng: random.Random) -> str:
    weights = weights_per_kind.get(kind) or weights_per_kind.get("chat")
    return rng.choices(EFFORTS, weights=weights)[0]


def caps_of(args) -> dict[str, int]:
    """Per-effort output caps: the config mapping `generate.max_new_by_effort`
    or the built-in defaults; a job's own max_new wins at request time."""
    raw = getattr(args, "max_new_by_effort", None) or DEFAULT_MAX_NEW_BY_EFFORT
    return {eff: int(v) for eff, v in raw.items()}


def caps_of_json(args) -> dict[str, int]:
    """caps_of with the JSON flag folded in: CLI/config values win over the
    defaults."""
    raw = getattr(args, "max_new_by_effort", None)
    if isinstance(raw, str):
        try:
            raw = json.loads(raw or "{}")
        except json.JSONDecodeError:
            raise SystemExit("--max-new-by-effort must be a JSON object of positive integers") from None
    raw = raw or {}
    if not isinstance(raw, dict) or not all(isinstance(v, int) and v > 0 for v in raw.values()):
        raise SystemExit("--max-new-by-effort must be a JSON object of positive integers")
    return {**DEFAULT_MAX_NEW_BY_EFFORT, **{str(k): int(v) for k, v in raw.items()}}


CUT_SUFFIX = re.compile(r":cut\d*$")


def run_key(job_id) -> str:
    """The agent run a job comes from: an agentcut id without its ":cutN" (cuts of one recorded
    run share a long prompt prefix); any other id as it is."""
    return CUT_SUFFIX.sub("", job_id) if isinstance(job_id, str) else ""


def mine(job_id, shard: int, num_shards: int) -> bool:
    """Whether a pack job belongs to this shard: crc32 of its run key % num_shards, so every cut
    of one agent run lands on the same shard, where llama-server can reuse the shared prefix."""
    return isinstance(job_id, str) and bool(job_id) and \
        binascii.crc32(run_key(job_id).encode("utf-8")) % max(num_shards, 1) == shard


class PackSource:
    """One pack source (its jsonl[.gz] files) read in a deterministic
    per-shard shuffled order, shuffling within a bounded buffer so memory
    stays small no matter how large the pack is.

    Every node reads all pack files but yields only the jobs whose crc32(id)
    (of the run, for agent-run cuts) lands on its shard. `alive` turns False when the source runs out, so the
    mixture can drop it. The shuffle of each window depends only on the file
    contents, the shard and the seed, so a rebuilt stream reads the same jobs
    in the same order."""

    def __init__(self, name: str, files: list[str], shard: int, num_shards: int, seed: str,
                 buffer_jobs: int = 50000):
        self.name, self.files = name, files
        self.shard, self.num_shards, self.rng_seed = shard, num_shards, seed
        self.buffer = max(1, buffer_jobs)
        self.alive = bool(files)
        self.handed = 0  # jobs handed out so far, for deterministic window seeds
        self._window: list[dict] = []
        self._at = 0  # index of the next job to hand out in _window
        self._stream_gen = None  # one pass over the files, shared by all windows

    def _stream(self):
        """All this shard's jobs, in pack file order. A file that cannot be
        read stops the run (a half-present pack would skip work silently);
        a line that is not valid JSON is skipped."""
        for path in self.files:
            opener = gzip.open if path.endswith(".gz") else open
            try:
                with opener(path, "rt", encoding="utf-8", errors="replace") as fp:
                    for line in fp:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            job = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(job, dict) and mine(job.get("id"), self.shard, self.num_shards):
                            yield job
            except (OSError, EOFError, gzip.BadGzipFile, UnicodeDecodeError, ValueError) as e:
                raise SystemExit(f"pack source {self.name}: cannot read {path}: {e}") from None

    def _next_window(self) -> bool:
        """Fill _window with the next `buffer` jobs of the pack, shuffled."""
        if self._stream_gen is None:
            self._stream_gen = self._stream()
        batch = list(itertools.islice(self._stream_gen, self.buffer))
        if not batch:
            self.alive = False
            return False
        # shuffled by agent run: cuts of one run stay together, in pack order, and run_pack_mode
        # sends each after the one before it is answered (llama-server then reuses the prefix)
        runs: dict[str, list[dict]] = {}
        for job in batch:
            runs.setdefault(run_key(job.get("id")), []).append(job)
        groups = list(runs.values())
        random.Random(f"{self.rng_seed}:{self.shard}:{self.handed // self.buffer}").shuffle(groups)
        self._window, self._at = [job for group in groups for job in group], 0
        return True

    def next_job(self) -> dict | None:
        if self._at >= len(self._window) and not self._next_window():
            return None
        job = self._window[self._at]
        self._at += 1
        self.handed += 1
        return job


def pack_files(packs_dir: str, source: str) -> list[str]:
    """A source's pack files, e.g. packs/wildchat.jsonl.gz, in sorted order."""
    found = []
    for name in (f"{source}.jsonl.gz", f"{source}.jsonl"):
        path = os.path.join(packs_dir, name)
        if os.path.isfile(path):
            found.append(path)
    for name in sorted(os.listdir(packs_dir)) if os.path.isdir(packs_dir) else []:
        if re.fullmatch(rf"{re.escape(source)}\.\d+\.(jsonl\.gz|jsonl)", name):
            found.append(os.path.join(packs_dir, name))
    if not found:
        raise SystemExit(f"no pack files for source {source!r} in {packs_dir}")
    return sorted(set(found))


def parse_pack_mix(spec: str) -> list[tuple[str, float]]:
    """generate.mix as "source:weight,source:weight"; every weight needed."""
    out = []
    for part in (x.strip() for x in spec.split(",")):
        if not part:
            continue
        name, sep, weight = part.rpartition(":")
        try:
            out.append((name or part, float(weight) if sep else 1.0))
        except ValueError:
            raise ValueError(f"pack mix {part!r} is not source:weight") from None
    if not out:
        raise ValueError("pack mix is empty")
    return out


def auto_pack_mix(packs_dir: str) -> list[tuple[str, float]]:
    """The mix from the packs' MANIFEST.json: each source weighted by its
    `weight`, or by the jobs it kept, so every source runs dry at about the
    same time and the registry quotas set the proportions."""
    path = os.path.join(packs_dir, "MANIFEST.json")
    if not os.path.isfile(path):
        raise SystemExit(f"--mix auto needs {path}; give --mix source:weight,... instead")
    with open(path, encoding="utf-8") as f:
        manifest = json.load(f)
    out = []
    for src in manifest.get("sources") or []:
        weight = src.get("weight") if src.get("weight") is not None else src.get("kept") or 0
        if weight > 0 and not src.get("error"):
            out.append((src["name"], float(weight)))
    if not out:
        raise SystemExit(f"no usable sources in {path}")
    return out


def pack_mix_stream(sources: list[PackSource], weights: list[float], rng: random.Random):
    """Interleave pack sources by weight, deterministically on each shard.

    A source that runs out drops out of the mix; when all are exhausted the
    stream ends (the shard then finishes cleanly). Draws are made per job with
    the reserved-weights shortcut: when only one source is left, it is dripped
    without further RNG calls until it, too, runs dry."""
    alive = list(zip(sources, weights, strict=True))

    def take_one():
        while alive:
            src, _w = alive[rng.choices(range(len(alive)), weights=[w for _, w in alive])[0]]
            job = src.next_job()
            if job is not None:
                return job
            alive[:] = [(s, w) for s, w in alive if s is not src]
        return None

    while True:
        job = take_one()
        if job is None:
            return
        yield job


def finished_ids(path: str) -> set[tuple[str, int]]:
    """The (pack id, sample) pairs a shard has already written, so a resumed
    run skips finished jobs and finished samples of multi-sample jobs. Rows
    without pack_id (the Hugging Face mode) are ignored."""
    done = set()
    if not os.path.exists(path):
        return done
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            pid = row.get("pack_id")
            if isinstance(pid, str) and pid:
                done.add((pid, int(row.get("sample") or 1)))
    return done


def row_meta(job: dict, date: str, effort: str, sample: int | None, prompt_index: int | None,
             **extra) -> dict:
    """The generated-row fields a pack job adds to its row (section 1.2).
    `date` may be "" and `lang` None; both are kept, all other missing
    values (e.g. tools-only rows without a licence field) are dropped."""
    row = {"source": job.get("source"), "licence": job.get("licence"), "kind": job.get("kind"),
           "lang": job.get("lang"), "pack_id": job.get("id"), "effort": effort, "date": date,
           "job": job.get("job") or "single", "prompt_index": prompt_index,
           "primary_id": job.get("id") or prompt_id(job.get("messages") or "")}
    if sample is not None and sample != 1:
        row["sample"] = sample
    row.update(extra)
    return {k: v for k, v in row.items() if v is not None or k in ("lang", "date")}


# ------------------------------------------------------- pack job execution

SELF_MAX_TRIES = 8      # rejected self samples before the job is dropped
SELF_WINDOW = 20000     # accepted self prompts kept for near-duplicate checks
# openings of a reply about the request rather than the message it asked for
SELF_PREFACES = ("sure,", "sure!", "sure.", "of course", "certainly", "here is a message",
                 "here's a message", "here is one", "here's one", "i cannot", "i can't", "i'm sorry",
                 "as an ai")
# The fixed media marker llama-server replaces with each image (LLAMA_MEDIA_MARKER when set).
MEDIA_MARKER = os.environ.get("LLAMA_MEDIA_MARKER", "<__media__>")
IMAGE_RE = re.compile(r"<\|patch\|>")
ATEM_CALLS = re.compile(r"<atem:function_calls>\s*(.*?)\s*</atem:function_calls>", re.DOTALL)
ATEM_INVOKE = re.compile(r'<atem:invoke name="([^"]*)"\s*>\s*(.*?)\s*</atem:invoke>', re.DOTALL)
ATEM_PARAM = re.compile(r'<atem:parameter name="([^"]*)"\s*>\s*(.*?)\s*</atem:parameter>', re.DOTALL)


class Ask:
    """One teacher request. `ids` is a token-id prompt; `text` a string prompt
    (self sampling, image jobs) with optional `images` (base64) and `stop_strs`."""

    def __init__(self, ids=None, text=None, images=(), max_new=4096, sampling=None,
                 stop_strs=(), seed=0, tag=""):
        self.ids, self.text, self.images = ids, text, list(images)
        self.max_new, self.sampling = max_new, dict(sampling or {})
        self.stop_strs, self.seed, self.tag = list(stop_strs), seed, tag


class Row:
    """A finished row: prompt `ids` (None for image rows, which carry `prompt`
    and `answer` text instead), pack metadata, the generated `new` tokens."""

    def __init__(self, ids, meta, new, finish="stop", answer=None, prompt=None):
        self.ids, self.meta, self.new, self.finish = ids, meta, list(new), finish
        self.answer, self.prompt = answer, prompt


class Ctx:
    """Rendered-prompt context shared by all jobs of one shard."""

    def __init__(self, args, tok, notes, weights, caps, sample, stop_ids):
        self.args, self.tok, self.notes = args, tok, notes
        self.weights, self.caps, self.sample = weights, caps, sample
        self.stop_ids = stop_ids
        self.rng = random.Random(f"{args.seed}:{args.shard}:pack")
        self.self_prompts: collections.deque = collections.deque()
        self.self_grams: collections.Counter = collections.Counter()

    def render(self, msgs, tools=None, effort=None, date=None, tokenize=True):
        tkw = dict(json.loads(self.args.template_kwargs))
        if date is not None:
            tkw["current_date"] = date
        if effort is not None and self.args.strength_key:
            tkw[self.args.strength_key] = effort
        if tools:
            tkw["tools"] = tools
        msgs = template_messages(msgs)
        if msgs is None:
            self.notes["jobs with tool arguments that are not JSON objects"] += 1
            return None
        try:
            out = self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=tokenize, **tkw)
        except Exception:  # noqa: BLE001 - the pack row cannot be rendered
            return None
        if tokenize and not isinstance(out, str) and hasattr(out, "input_ids"):
            out = out["input_ids"]
        return out

    def room(self) -> int:
        return self.args.max_model_len - 1024  # every pack prompt must leave room to answer

    def cap(self, job, effort, prompt_len=None):
        """The job's own cap wins; otherwise the per-effort cap, and never more
        than the slot leaves below the prompt."""
        cap = int(job.get("max_new") or self.caps.get(effort) or self.args.max_new)
        if prompt_len is not None:
            cap = min(cap, self.args.max_model_len - prompt_len)
        return max(1, cap)

    def effort(self, job, sample_no=1):
        """The job's own effort, or one drawn from its kind's weights with an
        RNG keyed by the job, so a resumed run gives every job the same effort."""
        if job.get("effort") not in (None, ""):
            return job["effort"]
        # by run key: cuts of one agent run share the effort (and the date, see flow_of), so their
        # prompts share the system header and llama-server can reuse the whole common prefix
        rng = random.Random(f"{self.args.seed}:effort:{run_key(job.get('id'))}:{sample_no}")
        return draw_effort(self.weights, job.get("kind") or "chat", rng)

    def seed_of(self, job_id, sample_no, stage):
        return binascii.crc32(f"{self.args.seed}:{job_id}:{sample_no}:{stage}".encode()) % 2 ** 31

    def remember(self, text: str):
        grams = ngrams_w8(text)
        self.self_prompts.append(grams)
        self.self_grams.update(grams)
        while len(self.self_prompts) > SELF_WINDOW:
            self.self_grams.subtract(self.self_prompts.popleft())

    def near_duplicate(self, text: str) -> bool:
        grams = ngrams_w8(text)
        if not grams:
            return False
        hits = sum(1 for g in grams if self.self_grams[g] > 0)
        return hits / len(grams) > 0.5

    def images(self, job):
        """Base64 payloads of a job's images, or None when one is missing."""
        out = []
        for sha in job.get("images") or ():
            hits = sorted(glob_images(self.args.packs, sha))
            if not hits:
                self.notes["images missing"] += 1
                return None
            with open(hits[0], "rb") as f:
                out.append(base64.b64encode(f.read()).decode("ascii"))
        return out


def ngrams_w8(text: str) -> set:
    words = re.findall(r"\w+", text.lower())
    return {hash(tuple(words[i:i + 8])) for i in range(len(words) - 7)}


def glob_images(packs_dir: str, sha: str) -> list[str]:
    import glob
    return glob.glob(os.path.join(packs_dir, "images", f"{sha}.*"))


def split_answer(text: str):
    """(reasoning, content, tool_calls) or None when the answer text is
    structural. The generated text holds the reasoning block and one or more
    `to=...<|message|>` recipient blocks; those tokens are re-rendered by
    the template itself when the turn moves into the history, so only the
    plain content and the parsed tool calls survive."""
    # a raw answer keeps the stop token it ended on: <|eot|>, or <|end_of_text|> (the
    # tokenizer's eos, a stop token too); either ends the turn
    text = re.sub(r"(?:\s*<\|(?:eot|end_of_text)\|>)+\s*$", "", text.replace("<|start|>assistant", "")).strip()
    if not text:
        return None
    reasoning = None
    m = re.search(r"to=self<\|message\|>(.*?)(?:<\|eom\|>|<\|end_of_text\|>|$)", text, re.DOTALL)
    if m:
        reasoning = m.group(1).strip()
        text = text[m.end():].strip()
    blocks = list(re.finditer(r"to=([^\r\n<|]*?)<\|message\|>(.*?)(?:<\|eom\|>|<\|eot\|>|<\|end_of_text\|>|$)",
                              text, re.DOTALL))
    if not blocks:
        if "<|" in text:
            return None  # structure the template cannot have produced
        return reasoning, text, None  # plain answer with no recipient header
    calls, content = [], []
    pos = 0
    for block in blocks:
        if text[pos:block.start()].strip():
            return None  # text the recipient structure does not account for
        pos = block.end()
        body = block.group(2).strip()
        hit = ATEM_CALLS.search(body)
        if hit:
            parsed = parse_tool_calls(hit.group(1))
            if parsed is None:
                return None
            calls += parsed
            body = (body[:hit.start()] + body[hit.end():]).strip()
        if body:
            content.append(body)
        elif not hit and block.group(1).strip() not in ("user", "commentary", "tool", "self", ""):
            return None  # an empty message to a tool; a call is addressed to its tool by name
    if text[pos:].strip():
        return None
    if not content and not calls:
        return None
    return reasoning, "\n\n".join(content), calls or None


def parse_tool_calls(block: str):
    """OpenAI tool_calls from the template's <atem:function_calls> text."""
    out = []
    for i, invoke in enumerate(ATEM_INVOKE.finditer(block)):
        arguments = {}
        for param in ATEM_PARAM.finditer(invoke.group(2)):
            raw = param.group(2)
            try:
                arguments[param.group(1)] = json.loads(raw)
            except json.JSONDecodeError:
                arguments[param.group(1)] = raw
        if not invoke.group(1):
            return None
        out.append({"id": f"call_{i}", "type": "function",
                    "function": {"name": invoke.group(1), "arguments": arguments}})
    return out or None


class LiveJob:
    """A pack job being advanced by a backend: its flow generator yields Ask
    objects and returns the final Row on StopIteration. With `notes`, a flow
    that raises ends its job only: the error is counted there (and printed
    the first few times), so one malformed job or teacher answer cannot stop
    a shard, and a resumed shard does not stop again at the same job."""

    def __init__(self, flow, notes=None):
        self.flow, self.ask, self.row, self.notes, self.job_id = flow, None, None, notes, None
        self.run = None  # the agent run of an agentcut job (run_pack_mode)
        self._advance(None)

    def _advance(self, response):
        try:
            self.ask = self.flow.send(response)
        except StopIteration as e:
            self.ask = None
            self.row = e.value
        except Exception as e:  # counted; run_pack_mode stops if most jobs fail
            if self.notes is None:
                raise
            self.ask, self.row = None, None
            key = f"jobs failed ({type(e).__name__})"
            self.notes[key] += 1
            if self.notes[key] <= 3:
                traceback.print_exc(file=sys.stderr)

    def deliver(self, tokens, text, finish):
        """Feed one answer in; returns the next Ask, or None when the job
        ended (take .row)."""
        self._advance((tokens, text, finish))
        return self.ask


def single_flow(job, ctx, date, effort, sample_no):
    """single (and agentcut): answer the given conversation once."""
    msgs, tools = job["messages"], job.get("tools")
    ids = ctx.render(msgs, tools, effort=effort, date=date)
    if ids is None:
        ctx.notes["jobs unrenderable"] += 1
        return None
    if len(ids) > ctx.room():
        ctx.notes["prompts skipped as overlong"] += 1
        return None
    tokens, _text, finish = yield Ask(ids=ids, max_new=ctx.cap(job, effort, len(ids)),
                                     seed=ctx.seed_of(job["id"], sample_no, 0))
    if not tokens:
        ctx.notes["empty answers"] += 1
        return None
    ids = list(ids)
    return Row(ids, row_meta(job, date, effort, sample_no, None), tokens, finish)


def chain_flow(job, ctx, date, effort, sample_no):
    """chain: answer each user turn in order, appending the answers with their
    reasoning stripped exactly as the template renders history."""
    msgs = job.get("messages") or []
    system = [m for m in msgs if m["role"] in ("system", "developer")]
    # the first user turn is stored with the messages (as in the job's single-turn twin)
    turns = [m["content"] for m in msgs if m["role"] == "user"] + list(job.get("turns") or [])
    if not turns:
        ctx.notes["chain jobs without turns"] += 1
        return None
    tools, history, last = job.get("tools"), [], None
    for turn in turns:
        conv = [*system, *history, {"role": "user", "content": turn}]
        ids = ctx.render(conv, tools, effort=effort, date=date)
        if ids is None or len(ids) > ctx.room():
            ctx.notes["chain conversations unrenderable" if last is None else "chains cut at the context"] += 1
            break
        tokens, _text, finish = yield Ask(ids=ids, max_new=ctx.cap(job, effort, len(ids)),
                                          seed=ctx.seed_of(job["id"], sample_no, len(history)))
        if not tokens:
            ctx.notes["empty answers"] += 1
            break
        last = (list(ids), tokens, finish)
        answer = history_answer(_text)
        if finish == "length" or (not answer["content"] and not answer.get("tool_calls")):
            break  # a cut or structural answer cannot go into the history; it is still a row
        history += [conv[-1], answer]
    if last is None:
        return None
    # the row is the last prompt that was answered plus that answer
    return Row(last[0], row_meta(job, date, effort, sample_no, None), last[1], last[2])


def answer_text(ctx, tokens) -> str:
    """The teacher's answer as text, with its stop tokens removed."""
    while tokens and tokens[-1] in ctx.stop_ids:
        tokens = tokens[:-1]
    return ctx.tok.decode(tokens).strip()


def history_answer(text: str) -> dict:
    """An assistant history message built from a raw answer: its reasoning is
    kept as `reasoning_content` and its tool calls as `tool_calls`, exactly as
    the template renders history. `content` is empty for a structural answer
    (nothing the template could re-render)."""
    parts = split_answer(text)
    if parts is None:
        return {"role": "assistant", "content": ""}
    reasoning, content, calls = parts
    msg = {"role": "assistant", "content": content or ""}
    if reasoning:
        msg["reasoning_content"] = reasoning
    if calls:
        msg["tool_calls"] = calls
    return msg


def answer_text_from_tokens(tok, tokens) -> str:
    """Raw decode of a server answer (stop tokens stay: the flow decides)."""
    return tok.decode(tokens) if tokens else ""


def _self_requests() -> list[str]:
    """The self-instruct requests: a config list (`generate.self_prompts`, one
    per line, or TG_SELF_PROMPTS as JSON) when set, else the built-in one."""
    requests = getattr(_self_instruction, "list", None)
    if requests is None:
        loaded = json.loads(os.environ.get("TG_SELF_PROMPTS", "null"))
        if isinstance(loaded, list) and loaded:
            requests = [str(r) for r in loaded]
        elif isinstance(getattr(_self_instruction, "file", None), str):
            with open(_self_instruction.file, encoding="utf-8") as f:
                requests = [line.strip() for line in f if line.strip()]
            if not requests:
                raise SystemExit(f"no self-instruct requests in {_self_instruction.file}")
        else:
            requests = [SELF_REQUEST]
        _self_instruction.list = requests
    return requests


def _self_instruction(rng) -> str:
    """One request for a user message, with a domain and a language drawn into
    its {domain} and {lang} fields."""
    lang = rng.choices([name for name, _ in SELF_LANGS], weights=[w for _, w in SELF_LANGS])[0]
    domain = rng.choice(SELF_DOMAINS)
    return rng.choice(_self_requests()).replace("{domain}", domain).replace("{lang}", lang)


# The built-in self-instruct request, filled with a domain and a language so the
# teacher's own user messages cover many fields and languages. With the real
# teacher it gives realistic messages that end on their own (a question, a
# request with its background, data or text pasted in), in a few hundred tokens.
SELF_REQUEST = ("Write one message that a real person might send to an AI assistant for help with "
                "{domain}. Write it in {lang}, the way people really write: it can be a quick question, "
                "a detailed request with context, or something pasted in to work on. Return only the "
                "message, nothing else.")
SELF_DOMAINS = (
    "everyday cooking and nutrition", "travel planning", "home repair and maintenance",
    "personal finance and budgeting", "gardening", "pets and animal care", "health and fitness",
    "mental wellbeing and habits", "parenting", "relationships and etiquette",
    "writing emails, letters and messages", "creative writing and storytelling", "poetry",
    "grammar, style and editing", "learning languages", "translation between languages",
    "school mathematics", "university mathematics", "statistics and data analysis", "physics",
    "chemistry", "biology and medicine", "earth science and climate", "astronomy",
    "history", "geography and cultures", "philosophy and ethics", "law and everyday legal questions",
    "economics and business", "marketing and sales", "careers, job applications and interviews",
    "Python programming", "web development", "systems programming in C, C++ or Rust",
    "databases and SQL", "shell scripting and Linux administration", "debugging code",
    "machine learning", "computer hardware and troubleshooting", "spreadsheets and office software",
    "music and instruments", "film, books and games", "sports", "puzzles, riddles and logic",
    "product comparisons and shopping decisions", "DIY crafts and making things",
)
SELF_LANGS = (
    ("English", 30), ("Chinese", 6), ("Spanish", 5), ("French", 4), ("German", 4), ("Portuguese", 3),
    ("Russian", 3), ("Japanese", 3), ("Arabic", 3), ("Hindi", 3), ("Korean", 2), ("Italian", 2),
    ("Indonesian", 2), ("Turkish", 2), ("Vietnamese", 2), ("Polish", 2), ("Dutch", 2),
    ("Ukrainian", 1), ("Croatian", 1), ("Serbian", 1), ("Czech", 1), ("Swedish", 1), ("Greek", 1),
    ("Hebrew", 1), ("Persian", 1), ("Thai", 1), ("Bengali", 1), ("Swahili", 1), ("Romanian", 1),
    ("Hungarian", 1),
)
SELF_REQUEST_MAX = 1024  # low-effort reasoning plus the message; real ones end within a few hundred
DOCTASK_LIST_MAX = 2048  # low-effort reasoning over a long document plus a JSON list of 3-5 tasks
QUOTES = {'"': '"', "\u201c": "\u201d", "\u201e": "\u201c", "\u00ab": "\u00bb", "\u300c": "\u300d"}


def unquote(text: str) -> str:
    """The text without one pair of quotes around all of it (and none inside)."""
    text = text.strip()
    close = QUOTES.get(text[:1])
    if close and len(text) > 2 and text.endswith(close) and text[0] not in text[1:-1] \
            and close not in text[1:-1]:
        return text[1:-1].strip()
    return text


def self_flow(job, ctx, date, effort, sample_no):
    """self: the teacher writes the user message itself, then answers it as a
    fresh conversation. Stage 1 asks it, at low effort, for a message a real
    person might send about a drawn domain in a drawn language; the request
    never enters the row, the message does (it is the teacher's own output).
    Sampling at the user position instead (Magpie) does not work with this
    teacher: it loops and never ends the turn. A rejected message (cut off,
    a reply rather than a message, or close to one already written) is asked
    for again with a new domain and language."""
    rng = random.Random(f"{ctx.args.seed}:self:{job['id']}:{sample_no}")
    for attempt in range(SELF_MAX_TRIES):
        ids = ctx.render([{"role": "user", "content": _self_instruction(rng)}], effort="low", date=date)
        if ids is None or len(ids) > ctx.room():
            ctx.notes["jobs unrenderable"] += 1
            return None
        tokens, text, finish = yield Ask(ids=ids, max_new=SELF_REQUEST_MAX, tag="sample",
                                         seed=ctx.seed_of(job["id"], sample_no, 100 + attempt))
        question = unquote(history_answer(text)["content"]) if tokens and finish != "length" else ""
        low = question.lower()
        if (len(question) < 12 or "<|" in question
                or any(low.startswith(m) for m in SELF_PREFACES) or ctx.near_duplicate(question)):
            ctx.notes["self samples rejected"] += 1
            continue
        ctx.remember(question)
        conv = [{"role": "user", "content": question}]
        ids = ctx.render(conv, effort=effort, date=date)
        if ids is None:
            ctx.notes["jobs unrenderable"] += 1
            return None
        if len(ids) > ctx.room():
            ctx.notes["prompts skipped as overlong"] += 1
            return None
        tokens, _t, finish = yield Ask(ids=ids, max_new=ctx.cap(job, effort, len(ids)),
                                       seed=ctx.seed_of(job["id"], sample_no, 1))
        if not tokens:
            ctx.notes["empty answers"] += 1
            return None
        meta = row_meta(job, date, effort, sample_no, None, user=question)
        return Row(list(ids), meta, tokens, finish)
    ctx.notes["self jobs dropped after rejected samples"] += 1
    return None


# Language names for instructions that name one; packs carry ISO 639-1 or 639-3 codes.
LANG_NAMES = {
    "en": "English", "zh": "Chinese", "es": "Spanish", "hi": "Hindi", "ar": "Arabic", "pt": "Portuguese",
    "ru": "Russian", "ja": "Japanese", "de": "German", "fr": "French", "it": "Italian", "ko": "Korean",
    "tr": "Turkish", "vi": "Vietnamese", "th": "Thai", "fa": "Persian", "pl": "Polish", "nl": "Dutch",
    "uk": "Ukrainian", "ca": "Catalan", "el": "Greek", "sv": "Swedish", "id": "Indonesian",
    "bn": "Bengali", "ro": "Romanian", "cs": "Czech", "he": "Hebrew", "fi": "Finnish", "da": "Danish",
    "no": "Norwegian", "hu": "Hungarian", "sr": "Serbian", "hr": "Croatian", "bg": "Bulgarian",
    "sk": "Slovak", "sl": "Slovenian",
    "eng": "English", "cmn": "Chinese", "zho": "Chinese", "spa": "Spanish", "hin": "Hindi",
    "arb": "Arabic", "ara": "Arabic", "por": "Portuguese", "rus": "Russian", "jpn": "Japanese",
    "deu": "German", "fra": "French", "ita": "Italian", "kor": "Korean", "tur": "Turkish",
    "vie": "Vietnamese", "tha": "Thai", "pes": "Persian", "fas": "Persian", "pol": "Polish",
    "nld": "Dutch", "ukr": "Ukrainian", "cat": "Catalan", "ell": "Greek", "swe": "Swedish",
    "ind": "Indonesian", "ben": "Bengali", "ron": "Romanian", "ces": "Czech", "heb": "Hebrew",
    "fin": "Finnish", "dan": "Danish", "nob": "Norwegian", "hun": "Hungarian", "srp": "Serbian",
    "hrv": "Croatian", "bul": "Bulgarian", "slk": "Slovak", "slv": "Slovenian",
}


def lang_name(code) -> str:
    return LANG_NAMES.get(str(code).lower(), str(code))


def persona_flow(job, ctx, date, effort, sample_no):
    """persona: stage 1 has the teacher write the request the persona would
    send (low effort, room for its reasoning; a request cut off is dropped);
    stage 2 answers it as a fresh conversation. The persona instruction is not
    part of the final row."""
    persona, lang = job.get("persona"), job.get("lang")
    topic = job.get("topic") or (job.get("meta") or {}).get("topic")
    prompt = (f"Write one realistic request that the following person would send to an AI "
              f"assistant about the topic given. Return only the request text, nothing else.\n\n"
              f"Person: {persona}\n" + (f"Topic: {topic}\n" if topic else "")
              + (f"Write the request in {lang_name(lang)}.\n" if lang else ""))
    ids = ctx.render([{"role": "user", "content": prompt}], effort="low", date=date)
    if ids is None or len(ids) > ctx.room():
        ctx.notes["jobs unrenderable"] += 1
        return None
    tokens, _t, finish = yield Ask(ids=ids, max_new=SELF_REQUEST_MAX, seed=ctx.seed_of(job["id"], sample_no, 0))
    request = history_answer(_t)["content"].strip() if tokens and finish != "length" else ""
    if not request or len(request) < 12 or "<|" in request:
        ctx.notes["persona requests rejected"] += 1
        return None
    conv = [{"role": "user", "content": request}]
    ids = ctx.render(conv, effort=effort, date=date)
    if ids is None:
        ctx.notes["jobs unrenderable"] += 1
        return None
    if len(ids) > ctx.room():
        ctx.notes["prompts skipped as overlong"] += 1
        return None
    tokens, _t, finish = yield Ask(ids=ids, max_new=ctx.cap(job, effort, len(ids)),
                                  seed=ctx.seed_of(job["id"], sample_no, 1))
    if not tokens:
        ctx.notes["empty answers"] += 1
        return None
    return Row(list(ids), row_meta(job, date, effort, sample_no, None), tokens, finish)


def doctask_flow(job, ctx, date, effort, sample_no):
    """doctask: stage 1 asks for 3-5 diverse tasks on the document (low effort,
    JSON list of {request, type}); stage 2 asks and answers them in order in a
    conversation whose document placement follows one of four layout variants:
    70% the document joins its task in the user turn, 15% it is a tool result,
    10% the question is asked before and after the document, 5% it is in the
    system message."""
    doc = job.get("doc")
    if not isinstance(doc, str) or not doc.strip():
        ctx.notes["doctask jobs without a document"] += 1
        return None
    lang = job.get("lang")
    ask = ("Below is a document. Write 3 to 5 diverse tasks that can be answered from it: "
           "a question needing evidence from far-apart parts, a summary of a given length, "
           "an extraction into a table or JSON, a comparison, a critique, a timeline, or a "
           "quote location. "
           + (f"Write at least one task in {lang_name(lang)}. " if lang else "")
           + 'Return only a JSON list of objects with the keys "request" and "type".')
    ids = ctx.render([{"role": "user", "content": f"{ask}\n\n<Document>\n{doc}\n</Document>"}],
                    effort="low", date=date)
    if ids is None or len(ids) > ctx.room():
        ctx.notes["jobs unrenderable"] += 1
        return None
    tokens, _t, finish = yield Ask(ids=ids, max_new=min(DOCTASK_LIST_MAX, ctx.args.max_model_len - len(ids)),
                                   seed=ctx.seed_of(job["id"], sample_no, 0))
    listed = parse_json_list(history_answer(_t)["content"]) if tokens and finish != "length" else None
    tasks = [r for r in (task_request(t) for t in listed or []) if r]
    if len(tasks) < 3:
        ctx.notes["doctask task lists rejected"] += 1
        return None
    variant = random.Random(f"{ctx.args.seed}:layout:{job['id']}:{sample_no}").choices(
        ("in_turn", "tool", "around", "system"), weights=(0.70, 0.15, 0.10, 0.05))[0]
    history, system, tools = [], [], None
    if variant == "system":
        system = [{"role": "system", "content": f"Use this document:\n\n{doc}"}]
    if variant == "tool":
        tools = [{"type": "function", "function": {
            "name": "get_document", "description": "Return the document the tasks refer to.",
            "parameters": {"type": "object", "properties": {}}}}]
    last = None
    for i, request in enumerate(tasks):
        if variant == "tool" and not history:
            # the first task is asked first; the assistant fetches the document once
            history = [{"role": "user", "content": request},
                       {"role": "assistant", "tool_calls": [
                           {"id": "call_0", "type": "function",
                            "function": {"name": "get_document", "arguments": {}}}]},
                       {"role": "tool", "name": "get_document", "tool_call_id": "call_0",
                        "content": doc}]
            conv = list(history)
        elif variant == "tool":
            conv = [*history, {"role": "user", "content": request}]
        elif variant == "system":
            conv = [*system, *history, {"role": "user", "content": request}]
        elif variant == "around":
            conv = [*history,
                    {"role": "user",
                     "content": f"{request}\n\n<Document>\n{doc}\n</Document>\n\n{request}"}
                    if not history else {"role": "user", "content": request}]
        else:  # in_turn: the document travels with the first task only
            conv = [*history,
                    {"role": "user", "content": f"{request}\n\n<Document>\n{doc}\n</Document>"}
                    if not history else {"role": "user", "content": request}]
        ids = ctx.render(conv, tools, effort=effort, date=date)
        if ids is None or len(ids) > ctx.room():
            ctx.notes["chain conversations unrenderable" if last is None else "chains cut at the context"] += 1
            break
        tokens, _text, finish = yield Ask(ids=ids, max_new=ctx.cap(job, effort, len(ids)),
                                          seed=ctx.seed_of(job["id"], sample_no, i))
        if not tokens:
            ctx.notes["empty answers"] += 1
            break
        last = (list(ids), tokens, finish)
        answer = history_answer(_text)
        if finish == "length" or not answer["content"]:
            break  # a cut or structural answer cannot go into the history; it is still a row
        if conv[-1]["role"] == "user":  # the tool layout's first turn is already in history
            history.append(conv[-1])
        history.append(answer)
    if last is None:
        return None
    # the row is the last prompt that was answered plus that answer
    return Row(last[0], row_meta(job, date, effort, sample_no, None), last[1], last[2])


def task_request(task) -> str:
    """The request of one entry of a doctask task list (an object or a plain string)."""
    request = task.get("request") if isinstance(task, dict) else task
    return request.strip() if isinstance(request, str) else ""


def image_flow(job, ctx, date, effort, sample_no):
    """image: render the conversation as text, replace each image block the
    template emits by the server's media marker and send the images as base64
    (llama-server only; the vllm path refuses image jobs). The row carries no
    token ids: the server inserts its own image tokens, so the row keeps the
    rendered prompt and the answer text instead."""
    if ctx.vllm:
        ctx.notes["image jobs need llama-server"] += 1
        return None
    if getattr(ctx, "vision", True) is False:
        ctx.notes["image jobs skipped: no projector"] += 1
        return None
    images = ctx.images(job)
    if images is None:
        return None
    text = ctx.render(job.get("messages") or [], job.get("tools"), effort=effort, date=date,
                      tokenize=False)
    if not isinstance(text, str):
        ctx.notes["jobs unrenderable"] += 1
        return None
    parts = IMAGE_RE.split(text)
    if len(parts) - 1 != len(images):
        ctx.notes["image blocks missing"] += 1
        return None
    prompt = MEDIA_MARKER.join(parts)
    tokens, _t, finish = yield Ask(text=prompt, images=images,
                                   max_new=ctx.cap(job, effort),
                                   seed=ctx.seed_of(job["id"], sample_no, 0))
    if not tokens:
        ctx.notes["empty answers"] += 1
        return None
    meta = row_meta(job, date, effort, sample_no, None, images=job.get("images"))
    row = Row(None, meta, tokens, finish)
    row.prompt, row.answer = prompt, answer_text(ctx, tokens)
    return row


def parse_json_list(text: str):
    """A JSON list an LLM was asked for, tolerating code fences and surrounding prose."""
    text = text.strip()
    if "```" in text:
        block = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
        if block:
            text = block.group(1).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("["), text.rfind("]")
        if start < 0 or end <= start:
            return None
        try:
            parsed = json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            return None
    return parsed if isinstance(parsed, list) else None


JOB_FLOWS = {"single": single_flow, "chain": chain_flow, "agentcut": single_flow,
             "self": self_flow, "persona": persona_flow, "doctask": doctask_flow,
             "image": image_flow}


# Pack jobs longer than this many characters go to the long machine profile (few 128K slots),
# shorter ones to the short profile (many 32K slots): about 22K tokens at a conservative
# 2.5 characters per token, which leaves a short slot room for a long reasoning answer.
BAND_CHARS = 55_000


def job_band(job: dict) -> str:
    """short or long, from the job's own text only, so every machine classifies it alike."""
    n = len(job.get("doc") or "") + sum(len(t) for t in job.get("turns") or [])
    for m in job.get("messages") or []:
        c = m.get("content")
        if isinstance(c, str):
            n += len(c)
        elif isinstance(c, list):
            n += sum(len(str(part.get("text") or "")) for part in c if isinstance(part, dict))
        n += len(json.dumps(m["tool_calls"])) if m.get("tool_calls") else 0
    n += len(json.dumps(job["tools"])) if job.get("tools") else 0
    return "long" if n > BAND_CHARS else "short"


def pack_jobs(args, rng, done_samples, packs_dir=None):
    """The shard's pack jobs in mixture order, skipping work already written.

    Sources are interleaved by weight with a deterministic per-shard RNG; each
    source's jobs come in a deterministic per-shard shuffled order. A job with
    `samples` > 1 repeats with a fresh date and effort per sample; finished
    samples (any of a multi-sample job, the only one otherwise) are skipped
    on resume."""
    packs = packs_dir or args.packs
    sources, weights = [], []
    mix = auto_pack_mix(packs) if args.mix in ("", "auto") else parse_pack_mix(args.mix)
    for name, weight in mix:
        sources.append(PackSource(name, pack_files(packs, name), args.shard, args.num_shards,
                                  f"{args.seed}:{args.shard}"))
        weights.append(weight)
    jobs = pack_mix_stream(sources, weights, rng)
    band = getattr(args, "band", "all")
    for job in jobs:
        if band != "all" and job_band(job) != band:
            continue  # another machine profile takes it
        samples = max(1, int(job.get("samples") or getattr(args, "samples", 1) or 1))
        for sample_no in range(1, samples + 1):
            if (job["id"], sample_no) in done_samples:
                continue
            yield job, sample_no, samples


def flow_of(job, sample_no, ctx):
    """The job's flow generator (see JOB_FLOWS); a None flow (skipped job)
    becomes an empty generator that ends immediately. Samples beyond the
    first draw their own date so a rerun with more samples never repeats one."""
    key = run_key(job["id"])
    date_id = key if sample_no <= 1 else f"{key}:{sample_no}"
    flow = JOB_FLOWS[job.get("job") or "single"](job, ctx, sample_date(date_id),
                                                ctx.effort(job, sample_no), sample_no)
    return flow if flow is not None else _skip()


def drive_job(job, sample_no, ctx, complete):
    """Run one pack job to completion. `complete(ask, sampling) -> (tokens, finish)`
    performs the request. Returns its Row, or None when the job is skipped or
    its answers were all empty."""
    flow = flow_of(job, sample_no, ctx)
    live = LiveJob(flow)
    while live.ask is not None:
        ask = live.ask
        sampling = dict(ctx.sample)
        sampling.update(ask.sampling or {})
        tokens, finish = complete(ask, sampling)
        text = answer_text(ctx, tokens) if tokens else ""
        if live.deliver(tokens, text, finish) is None:
            break
    return live.row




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
            # A crash can leave complete JSON without its line terminator.
            # Keep that row, but never concatenate the next object onto it.
            if not raw.endswith(b"\n"):
                f.write(b"\n")
            good_end = f.tell()
    return written, answered


# ---------------------------------------------------------------- shard bookkeeping


def _pid_alive(pid) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    if os.name == "nt":  # os.kill(pid, 0) sends CTRL_C_EVENT on Windows
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True
    return True


class ShardLock:
    """One writer per shard file, also across machines that share the output directory.

    A background thread touches the lock file from the moment it is taken, through model
    loading and resuming, so a slow start never looks abandoned. A lock left by a run that is
    gone (untouched for `stale` seconds, or held by a process that no longer exists on this
    machine) is taken over, so a shard restarted elsewhere after a machine drops out resumes.
    A run whose lock was taken over stops before it writes another row.
    """

    def __init__(self, shard_path: str, stale: float, settle: float = 2.0):
        self.path = shard_path + ".lock"
        self.stale, self.settle = stale, settle
        self.me = {"host": socket.gethostname(), "pid": os.getpid(), "token": os.urandom(8).hex()}
        self.lost = False
        self._stop = threading.Event()

    def _read(self) -> dict:
        try:
            with open(self.path, encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            return {}

    def acquire(self) -> None:
        try:
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            other = self._read()
            try:
                age = time.time() - os.path.getmtime(self.path)
            except FileNotFoundError:  # released in the meantime
                return self.acquire()
            gone_here = other.get("host") == self.me["host"] and not _pid_alive(other.get("pid"))
            if age < self.stale and not gone_here:
                raise SystemExit(f"{self.path[:-5]} is being written by {other.get('host')} pid {other.get('pid')} "
                                 f"(lock touched {age:.0f} s ago); delete {self.path} if that run is gone")
            tmp = f"{self.path}.{self.me['token']}"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.me, f)
            os.replace(tmp, self.path)
            time.sleep(self.settle)  # a second run taking over at the same moment wins or loses here
            if self._read().get("token") != self.me["token"]:
                raise SystemExit(f"another run took over {self.path}")
            print(f"took over {self.path} from {other.get('host')} pid {other.get('pid')} "
                  f"(untouched for {age:.0f} s)", flush=True)
        else:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(self.me, f)
        atexit.register(self.release)
        every = min(60.0, self.stale / 5)
        threading.Thread(target=self._beat_until_released, args=(every,), daemon=True).start()

    def _beat_until_released(self, every: float) -> None:
        while not self._stop.wait(every) and self.beat():
            pass

    def beat(self) -> bool:
        """Touch the lock if it is still ours; return False once another run has taken it."""
        if self._read().get("token") != self.me["token"]:
            self.lost = True
            return False
        try:
            os.utime(self.path)
        except OSError:
            pass
        return True

    def check(self) -> None:
        # A previous owner may wake up and attempt a write before its next heartbeat.
        if self.lost or self._read().get("token") != self.me["token"]:
            self.lost = True
            raise SystemExit(f"another run took over {self.path}; stopping without writing more")

    def release(self) -> None:
        self._stop.set()
        if self._read().get("token") == self.me["token"]:
            try:
                os.remove(self.path)
            except OSError:
                pass


def _duration(seconds: float) -> str:
    return f"{seconds / 3600:.1f} h" if seconds >= 3600 else f"{seconds / 60:.0f} min"


class ShardWriter:
    """Appends rows, counts tokens and prints progress with throughput and time left."""

    WINDOW = 300.0  # seconds of history for the recent rate

    def __init__(self, out, path: str, written: int, target: int, shard: int, lock: ShardLock | None,
                 every: float):
        self.out, self.path, self.shard, self.lock, self.every = out, path, shard, lock, every
        self.written, self.target = written, target
        self.new = self.prompt = self.rows = self.printed_rows = 0  # this run only
        self.notes: collections.Counter = collections.Counter()
        self.begin = self.last_print = time.monotonic()
        self.history = collections.deque([(self.begin, 0, 0)])

    def start_clock(self) -> None:
        """Measure throughput from now on, once the model is loaded."""
        self.begin = self.last_print = time.monotonic()
        self.history = collections.deque([(self.begin, self.new, self.prompt)])

    @property
    def done(self) -> bool:
        return self.written >= self.target

    def add(self, ids, meta, new: list[int], finish: str) -> bool:
        """Append one row. `meta` is either the row dict as prepared by
        make_items (written as is, minus internal keys), or the legacy
        4-tuple (kind, effort, prompt_index, primary_id)."""
        if self.lock:
            self.lock.check()
        if not new:
            self.notes["empty"] += 1
            return False
        row = dict(meta) if isinstance(meta, dict) else {}
        if not isinstance(meta, dict):  # legacy tuple: kind, effort, index, id
            kind, strength, prompt_index, pid = meta
            row.update(kind=kind, prompt_index=prompt_index, primary_id=pid)
            if strength:
                row["strength"] = strength
        for key in [k for k in row if k.startswith("_")]:
            del row[key]  # internal fields never reach the shard file
        if row.get("kind") != "free":
            row.setdefault("prompt_index", None)
            row.setdefault("primary_id", None)
        row["input_ids"] = list(ids) + list(new)
        row["new_tokens"] = len(new)
        row["finish"] = finish
        self._write(row)
        self.written += len(new)
        self.new += len(new)
        self.prompt += len(ids)
        self.rows += 1
        self.history.append((time.monotonic(), self.new, self.prompt))
        return True

    def add_text(self, meta: dict, prompt: str, answer: str, new: list[int], finish: str) -> bool:
        """Append one text row (image jobs: the rendered prompt as text, since
        the server inserts its own image tokens and reports no prompt ids, and
        the answer both as text and as the exact token ids it reports).
        Meta keys only matter for counting and resume here."""
        if self.lock:
            self.lock.check()
        if not new or not answer:
            self.notes["empty"] += 1
            return False
        row = {k: v for k, v in meta.items() if not str(k).startswith("_")}
        row["prompt"], row["answer"], row["answer_ids"] = prompt, answer, list(new)
        row["new_tokens"], row["finish"] = len(new), finish
        self._write(row)
        self.written += len(new)
        self.new += len(new)
        self.rows += 1
        self.history.append((time.monotonic(), self.new, self.prompt))
        return True

    def _write(self, row: dict) -> None:
        self.out.write(json.dumps(row) + "\n")
        self.out.flush()

    def progress(self, force: bool = False) -> None:
        now = time.monotonic()
        if force and self.rows == self.printed_rows and self.rows:
            return  # nothing new since the last line
        if not force and now - self.last_print < self.every:
            return
        self.last_print, self.printed_rows = now, self.rows
        while len(self.history) > 1 and now - self.history[1][0] >= self.WINDOW:
            self.history.popleft()
        t0, n0, p0 = self.history[0]
        span, total = now - t0, now - self.begin
        line = f"shard {self.shard}: {self.written / 1e6:.1f}M / {self.target / 1e6:.1f}M tokens"
        if span > 0 and total > 0:
            new_rate, prompt_rate = (self.new - n0) / span, (self.prompt - p0) / span
            line += (f" | {new_rate:,.0f} generated + {prompt_rate:,.0f} prompt tok/s over the last "
                     f"{_duration(span)}, {self.new / total:,.0f} + {self.prompt / total:,.0f} since start")
            if new_rate > 0 and not self.done:
                line += f" | {_duration((self.target - self.written) / new_rate)} left"
        if self.notes:
            line += " | " + ", ".join(f"{n} {k}" for k, n in sorted(self.notes.items()))
        print(line, flush=True)


# ---------------------------------------------------------------- pack mode


def run_dry(args, tok, writer, sample, stop_ids, out_of_time):
    """Dry run: render `dry_run` jobs of each job type to stdout without a
    server, answering with an empty completion, and write nothing. Prints the
    notes a live run would collect, so pack files and chat-template rendering
    can be checked on a node before the real run."""
    done = finished_ids(writer.path)
    ctx = Ctx(args, tok, writer.notes, efforts_by_kind(json.loads(args.efforts_by_kind)),
              caps_of_json(args), sample, stop_ids)
    ctx.vllm = args.backend == "vllm"
    ctx.dry = True
    jobs = pack_jobs(args, random.Random(f"{args.seed}:{args.shard}:mix"), done)
    wanted = {jt: int(args.dry_run) for jt in JOB_TYPES}
    seen = collections.Counter()
    for job, sample_no, _samples in jobs:
        if out_of_time() or all(seen[jt] >= n for jt, n in wanted.items()):
            break
        jt = job.get("job") or "single"
        if seen[jt] < wanted[jt]:
            seen[jt] += 1
            drive_job(job, sample_no, ctx, lambda ask, sampling: ([], "stop"))
    if seen:
        print("dry run rendered: " + ", ".join(f"{n} {jt}" for jt, n in sorted(seen.items())), flush=True)
    unrendered = [jt for jt, n in wanted.items() if n > 0 and seen[jt] < n]
    if unrendered:
        print(f"dry run: no jobs of these types found: {', '.join(unrendered)}", flush=True)
    print(f"shard {args.shard}: dry run walked {sum(seen.values())} jobs; nothing written", flush=True)
    if writer.notes:
        print("notes: " + ", ".join(f"{n} {k}" for k, n in sorted(writer.notes.items())), flush=True)
    return True  # the dry run ends as a finished run, whatever the shard holds


def run_pack_mode(args, tok, writer, sample, stop_ids, out_of_time):
    """Pack mode: run this shard's pack jobs to completion through the backend.

    Jobs come from the pack directory, sources interleaved by weight, and are
    run concurrently: every job's current Ask occupies one server slot until
    its flow ends and its row is written. Returns True when the token target
    is reached, False on the time limit and None when no jobs are left."""
    if args.dry_run:
        return run_dry(args, tok, writer, sample, stop_ids, out_of_time)
    done = finished_ids(writer.path)
    ctx = Ctx(args, tok, writer.notes, efforts_by_kind(json.loads(args.efforts_by_kind)),
              caps_of_json(args), sample, stop_ids)
    ctx.vllm = args.backend == "vllm"
    jobs = pack_jobs(args, random.Random(f"{args.seed}:{args.shard}:mix"), done)
    props = wait_for_server(args.server_url, args.server_wait)
    fit_slot(args, props)
    slots = int(props.get("total_slots") or 1)
    workers = max(1, args.concurrency or slots)
    vision = bool((props.get("modalities") or {}).get("vision"))
    ctx.vision = vision

    writer.start_clock()
    print(f"shard {args.shard}: llama-server at {args.server_url} with {slots} slots, "
          f"{workers} requests at a time", flush=True)
    sampling = server_sampling(sample)
    pool = _RequestPool(workers)

    def complete(ask, sampling_):
        """One Ask through llama-server: token-id prompts as before, string
        prompts (with or without image data) as a text completion; returns
        (tokens, answer text, finish reason). The answer text is decoded here
        with the stop tokens left in (the flow owns them)."""
        if ask.text is not None:
            tokens, finish = server_complete_text(
                args.server_url, ask.text, ask.images, ask.max_new,
                server_sampling(dict(sample, **(ask.sampling or {}))), ask.stop_strs,
                ask.seed, args.request_timeout)
            return tokens, answer_text_from_tokens(tok, tokens), finish
        tokens, finish, _resumes = server_complete(args.server_url, ask.ids, ask.max_new,
                                                   server_sampling(dict(sample, **(ask.sampling or {}))),
                                                   stop_ids, ask.seed, args.request_timeout)
        return tokens, answer_text_from_tokens(tok, tokens), finish

    def submit(ask):
        return pool.submit(complete, ask, sampling)

    finished, active, drain_end = None, collections.deque(), None
    rejected_in_a_row = 0
    # Cuts of one agent run come one after another (PackSource); each waits until the one before
    # it is answered, so it reaches llama-server when that prefix is in a slot or its RAM cache.
    busy: set[str] = set()
    waiting: dict[str, collections.deque] = {}

    def launch(job):
        live = LiveJob(flow_of(job[0], job[1], ctx), writer.notes)
        live.job_id = job[0].get("id")
        live.run = run_key(live.job_id) if job[0].get("job") == "agentcut" else None
        if live.ask is not None:
            live.fut = submit(live.ask)
            active.append(live)
            if live.run:
                busy.add(live.run)
        elif live.row is not None:
            write_row(writer, live.row)

    def release(live):
        """live's job is over: the next cut of its run, if one is waiting, goes out now. A cut
        that ends without a request (too long, say) passes the turn to the one after it."""
        if not live.run:
            return
        busy.discard(live.run)
        queued = waiting.get(live.run)
        while queued and finished is None and live.run not in busy:
            launch(queued.popleft())
        if queued is not None and (not queued or finished is not None):
            del waiting[live.run]

    try:
        while True:
            while finished is None and len(active) < workers * 4:
                if writer.done:
                    finished = True
                elif out_of_time():
                    finished = False
                else:
                    job = next(jobs, None)
                    if job is None:
                        break
                    key = run_key(job[0].get("id"))
                    if job[0].get("job") == "agentcut" and key in busy:
                        waiting.setdefault(key, collections.deque()).append(job)
                        continue
                    launch(job)
            if finished is not None:
                # Requests not yet sent are dropped; answers already being written are
                # finished and kept, and a job that would need another request ends there.
                for live in list(active):
                    if live.fut.cancel():
                        active.remove(live)
                drain_end = drain_end or time.monotonic() + DRAIN_SECONDS
                if active and time.monotonic() > drain_end:
                    writer.notes["answers dropped after the drain limit"] += len(active)
                    return finished
                if not active:
                    return finished
            if not active:
                return None
            done, _ = concurrent.futures.wait([live.fut for live in active],
                                              timeout=min(args.progress_every, 30),
                                              return_when=concurrent.futures.FIRST_COMPLETED)
            if not done:
                writer.progress()
                continue
            live = next(fut_live for fut_live in active if fut_live.fut in done)
            active.remove(live)
            try:
                tokens, text, finish = live.fut.result()
            except ServerRejected as e:
                # One request the server cannot take (a bad image, say) ends its job only.
                # A resumed shard would otherwise stop at the same job every time.
                key = f"jobs failed (llama-server {e.code})"
                writer.notes[key] += 1
                if writer.notes[key] <= 3:
                    print(f"shard {args.shard}: job {live.job_id}: {e}", file=sys.stderr, flush=True)
                rejected_in_a_row += 1
                if rejected_in_a_row >= 64:
                    raise RuntimeError(f"llama-server refused {rejected_in_a_row} requests in a row") from e
                release(live)
                continue
            rejected_in_a_row = 0
            if live.deliver(tokens, text, finish) is not None:
                if finished is None:
                    live.fut = submit(live.ask)
                    active.append(live)
                else:
                    writer.notes["jobs left unfinished at the time limit"] += 1
            else:
                write_row(writer, live.row)
                if writer.done:
                    return True
                release(live)
            if not writer.rows and writer.notes["empty"] >= 64:
                raise RuntimeError("teacher returned only empty completions")
            failed = sum(n for k, n in writer.notes.items() if k.startswith("jobs failed"))
            if failed >= 64 and failed > writer.rows:
                raise RuntimeError(f"most jobs fail ({failed} so far); the first errors are printed above")
            writer.progress()
    finally:
        writer.progress(force=True)


def write_row(writer, row) -> None:
    """One finished Row: token ids for normal jobs; for image rows, whose
    prompt ids the server never reports, the prompt as text and the answer as
    text and token ids."""
    if row is None:
        return
    if row.ids is None:
        writer.add_text(row.meta, row.prompt, row.answer, row.new, row.finish)
    else:
        writer.add(row.ids, row.meta, row.new, row.finish)


def _skip():
    return None
    yield  # pragma: no cover - makes this a generator


# ---------------------------------------------------------------- llama-server backend

# vLLM applies the temperature before top-p; top-k does not depend on the order.
SERVER_SAMPLERS = ["top_k", "temperature", "top_p"]


def server_sampling(sample: dict) -> dict:
    """llama-server request fields that sample like the vLLM path.

    Every sampler outside the teacher's generation_config is switched off explicitly, since
    llama-server's own defaults (top-k 40, min-p 0.05, a repetition penalty) would pull the
    data away from the teacher's real distribution.
    """
    top_k = sample.get("top_k")
    return {"temperature": float(sample.get("temperature", 1.0)),
            "top_k": int(top_k) if top_k is not None and top_k > 0 else 0,
            "top_p": float(sample.get("top_p", 1.0)),
            "min_p": 0.0, "typical_p": 1.0, "top_n_sigma": -1.0, "dynatemp_range": 0.0,
            "repeat_penalty": 1.0, "repeat_last_n": 0, "presence_penalty": 0.0, "frequency_penalty": 0.0,
            "dry_multiplier": 0.0, "xtc_probability": 0.0, "mirostat": 0,
            "samplers": SERVER_SAMPLERS, "logit_bias": [], "stop": [], "ignore_eos": False, "n_probs": 0,
            "return_tokens": True, "cache_prompt": True, "stream": False}


def server_complete_text(url: str, prompt: str, images: list[str], max_tokens: int, sampling: dict,
                         stop_strs: list[str] = (), seed: int = 0, timeout: float = 3600.0,
                         retries: int = 5) -> tuple[list[int], str]:
    """One multimodal answer from llama-server as (new token ids, finish reason).

    String prompts with base64 image payloads follow the chat-template path:
    the rendered prompt carries the model's image block, which the caller has
    replaced by the marker the server rewrites into its own image tokens, and
    the images are sent alongside in `image_data`. The answer-cost headers
    around a stop string are stripped by the caller via answer_text()."""
    body = {**sampling, "n_predict": max_tokens, "seed": seed % 2 ** 31, "stop": list(stop_strs),
            "prompt": {"prompt_string": prompt, "multimodal_data": list(images)} if images else prompt}
    res = _post_retrying(f"{url}/completion", body, timeout, retries)
    tokens = [int(t) for t in res.get("tokens") or ()]
    finish = "stop" if res.get("stop_type") in ("eos", "stop") or res.get("stopped_eos") else "length"
    return tokens, finish if tokens else "length"


# The server is local: never route it through an http_proxy set for the cluster.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _request(url: str, body: dict | None = None, timeout: float = 30.0) -> dict:
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with _OPENER.open(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


class ServerRejected(RuntimeError):
    """llama-server refused this one request (4xx), e.g. an image it cannot read or a
    prompt longer than the slot. The server itself is fine; the request is not."""

    def __init__(self, code: int, detail: str):
        super().__init__(f"llama-server answered {code}: {detail}")
        self.code = code


class RequestTimedOut(ServerRejected):
    """No answer within --request-timeout. llama-server sends a non-streamed answer only when it
    is complete, so this is one answer that took too long (a slot running slowly at the longest
    caps), not a broken server: the same request again would take as long, so its job ends."""

    def __init__(self, timeout: float):
        RuntimeError.__init__(self, f"no answer within {timeout:.0f} s")
        self.code = "timeout"


def _timed_out(e: BaseException) -> bool:
    return isinstance(e, TimeoutError) or isinstance(getattr(e, "reason", None), TimeoutError)


def _post_retrying(url: str, body: dict, timeout: float, retries: int) -> dict:
    for attempt in range(retries + 1):
        try:
            return _request(url, body, timeout)
        except urllib.error.HTTPError as e:
            if e.code < 500 or attempt == retries:
                detail = e.read().decode("utf-8", "replace")[:500]
                if e.code < 500:
                    raise ServerRejected(e.code, detail) from e
                raise RuntimeError(f"llama-server answered {e.code}: {detail}") from e
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as e:
            if _timed_out(e):
                raise RequestTimedOut(timeout) from e
            if attempt == retries:
                raise
        time.sleep(min(2 ** attempt, 30))
    raise AssertionError("unreachable")


def wait_for_server(url: str, minutes: float) -> dict:
    """Wait until the model is loaded; return the server's /props."""
    deadline = time.monotonic() + minutes * 60
    while True:
        try:
            if _request(f"{url}/health").get("status") == "ok":
                return _request(f"{url}/props")
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError, ValueError):
            pass
        if time.monotonic() > deadline:
            raise SystemExit(f"llama-server at {url} not ready after {minutes:g} min")
        time.sleep(5)


def fit_slot(args, props: dict) -> None:
    """Never plan for longer sequences than the server's slots hold: a smaller
    per-slot context in /props lowers --max-model-len (and says so)."""
    n_ctx = (props.get("default_generation_settings") or {}).get("n_ctx")
    if isinstance(n_ctx, int) and 0 < n_ctx < args.max_model_len:
        print(f"shard {args.shard}: the server's slots hold {n_ctx} tokens, so --max-model-len "
              f"{args.max_model_len} becomes {n_ctx}", flush=True)
        args.max_model_len = n_ctx


def server_complete(url: str, ids: list[int], max_tokens: int, sampling: dict, stop_ids: list[int], seed: int,
                    timeout: float = 3600.0, retries: int = 5, max_resumes: int = 32) -> tuple[list[int], str, int]:
    """One answer from llama-server as (new token ids, finish reason, resumes).

    The teacher's stop tokens decide where an answer ends, not llama.cpp's own end-of-generation
    list: an answer cut by a token llama.cpp treats as an end but the teacher does not is resumed
    from there, and one that runs past a teacher stop token is cut after it.
    """
    stops, new, resumes = set(stop_ids), [], 0
    while True:
        body = {**sampling, "prompt": list(ids) + new, "n_predict": max_tokens - len(new),
                "seed": (seed + resumes) % 2 ** 31}
        res = _post_retrying(f"{url}/completion", body, timeout, retries)
        got = [int(t) for t in res.get("tokens") or ()]
        for j, t in enumerate(got):
            if t in stops:
                return new + got[:j + 1], "stop", resumes
        new += got
        if res.get("stop_type") == "eos" and got:
            if not stops:
                return new, "stop", resumes
            if len(new) < max_tokens and resumes < max_resumes:
                resumes += 1
                continue
        return new, "length", resumes


# ---------------------------------------------------------------- config

CONFIG_KEYS = ("source", "prompts", "prompts_split", "passes", "out_dir", "name", "free_ratio",
               "max_new", "max_model_len", "min_room", "strength_key", "strengths", "temperature",
               "top_p", "top_k", "exclude_repos", "decontaminate", "resolved_only", "max_per_task",
               "cut_budgets", "packs", "mix", "samples", "self_prompts", "efforts_by_kind",
               "max_new_by_effort", "dry_run")


def config_defaults(path: str, section: str, num_shards: int) -> dict:
    """Defaults from a training config: its `section` and the teacher, with the token target split over shards."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if os.path.isfile(os.path.join(root, "tg", "utils.py")):  # prefer this checkout's package
        sys.path.insert(0, root)
        if getattr(sys.modules.get("tg"), "__file__", "") is None:  # a namespace package shadowed it
            del sys.modules["tg"]
    from tg.utils import load_config
    cfg = load_config(path)
    gen = cfg.get(section)
    if not isinstance(gen, dict):
        raise SystemExit(f"{path} has no '{section}' section")
    out = {k: gen[k] for k in CONFIG_KEYS if gen.get(k) is not None}
    if gen.get("tokens") is not None:
        out["tokens"] = float(gen["tokens"]) / num_shards
    teacher = (cfg.get("model") or {}).get("teacher")
    if teacher:
        out["model"] = teacher
    return out


# ---------------------------------------------------------------- main


def prompt_length(tok, base_kwargs: dict, msgs: list[dict], tools) -> int | None:
    """Rendered length of an agent prompt, or None if the template rejects it.
    Reasoning effort is left at the template default: it moves the length by
    a few tokens only; the date line always has the same length."""
    tkw = dict(base_kwargs, current_date=sample_date(prompt_id(msgs)),
               **({"tools": tools} if tools else {}))
    try:
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, **tkw)
    except Exception:  # noqa: BLE001 - any template failure: the cut cannot be used
        return None
    return len(ids["input_ids"] if hasattr(ids, "input_ids") else ids)


def make_items(args, tok, stream, rng, specials, strengths, base_kwargs, notes):
    """Yield (prompt ids, row meta dict) in the order rows are written.

    Every prompt gets a current_date drawn from its own hash, and a reasoning
    effort drawn from the configured mix; both go into the template kwargs and
    the row. Prompts longer than the context leaves room for are counted in
    the notes and skipped."""
    while True:
        if rng.random() < args.free_ratio:
            first = rng.randrange(tok.vocab_size)
            while first in specials:
                first = rng.randrange(tok.vocab_size)
            ids = ([tok.bos_token_id] if tok.bos_token_id is not None else []) + [first]
            yield ids, {"kind": "free", "date": ""}
            continue
        prompt_index, item = next(stream, (None, None))
        if item is None:
            return
        msgs, tools, *key = item
        date = sample_date(prompt_id(key[0] if key else msgs))
        strength, meta = None, {"kind": args.source, "prompt_index": prompt_index,
                                "primary_id": prompt_id(key[0] if key else msgs), "date": date}
        tkw = dict(base_kwargs, current_date=date)
        if args.strength_key:
            strength = rng.choices([s for s, _ in strengths], weights=[w for _, w in strengths])[0]
            tkw[args.strength_key] = strength
            meta["strength"] = strength
        if tools:
            tkw["tools"] = tools
        try:
            ids = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, **tkw)
        except Exception:  # a recorded run the template cannot render
            if args.source != "agent":
                raise
            notes["runs unrenderable"] += 1
            continue
        if hasattr(ids, "input_ids"):
            ids = ids["input_ids"]
        if len(ids) > args.max_model_len - args.min_room:
            notes["prompts skipped as overlong"] += 1
            continue
        yield list(ids), meta


class _Raised:
    def __init__(self, error: BaseException):
        self.error = error


def prefetch(items, size: int):
    """Produce items on a daemon thread, up to `size` ahead, so preparing the
    next prompts (several chat-template renders per agent run, to pick its cut)
    overlaps with generation instead of leaving the GPU idle between batches.
    Order and content are unchanged; an error in the producer is raised here.
    Only the producer uses the tokenizer while it runs."""
    q: queue.Queue = queue.Queue(maxsize=max(1, size))
    end = object()

    def work():
        try:
            for item in items:
                q.put(item)
        except BaseException as e:  # noqa: BLE001 - raised again in the consumer
            q.put(_Raised(e))
            return
        q.put(end)

    threading.Thread(target=work, daemon=True).start()
    while True:
        item = q.get()
        if item is end:
            return
        if isinstance(item, _Raised):
            raise item.error
        yield item


def run_vllm(args, writer, items, sample, stop_ids, out_of_time):
    from vllm import LLM, SamplingParams

    llm = LLM(model=args.model, max_model_len=args.max_model_len, seed=args.seed + args.shard,
              gpu_memory_utilization=0.92, enable_prefix_caching=True,
              limit_mm_per_prompt={"image": 0, "video": 0})
    writer.start_clock()
    while not writer.done:
        if out_of_time():
            return False
        writer.progress()
        batch = list(itertools.islice(items, args.batch))
        if not batch:
            return None
        params = [SamplingParams(**sample, stop_token_ids=stop_ids,
                                 max_tokens=min(args.max_new, args.max_model_len - len(ids)))
                  for ids, _ in batch]
        results = llm.generate([{"prompt_token_ids": ids} for ids, _ in batch], params)
        wrote = 0
        for (ids, meta), res in zip(batch, results, strict=True):
            done = res.outputs[0]
            new = list(done.token_ids)
            stop = getattr(done, "stop_reason", None)
            if new and done.finish_reason == "stop" and isinstance(stop, int) and new[-1] != stop:
                new.append(stop)  # keep the end-of-turn token in the training text
            wrote += writer.add(ids, meta, new, done.finish_reason)
            if writer.done:
                break
        if not wrote:
            raise RuntimeError("teacher returned only empty completions")
        writer.progress(force=True)
    return True


class _RequestPool:
    """At most `workers` requests at a time, on daemon threads.

    ThreadPoolExecutor joins its threads at interpreter exit even after
    shutdown(wait=False), so one request stuck in a hung server would keep the
    process, its lock heartbeat and the launcher waiting for up to
    --request-timeout. Daemon threads let the run stop at once; the launcher
    then stops llama-server, which ends the abandoned requests.
    """

    def __init__(self, workers: int):
        self.slots = threading.Semaphore(workers)

    def submit(self, fn, *args) -> concurrent.futures.Future:
        fut: concurrent.futures.Future = concurrent.futures.Future()

        def work():
            with self.slots:
                if not fut.set_running_or_notify_cancel():
                    return  # cancelled while queued
                try:
                    fut.set_result(fn(*args))
                except BaseException as e:  # noqa: BLE001 - handed to the caller via the future
                    fut.set_exception(e)

        threading.Thread(target=work, daemon=True).start()
        return fut


# After the time limit, answers in progress get at most this long to finish; the rest are dropped.
DRAIN_SECONDS = 15 * 60


def run_server(args, writer, items, sample, stop_ids, out_of_time):
    props = wait_for_server(args.server_url, args.server_wait)
    fit_slot(args, props)
    slots = int(props.get("total_slots") or 1)
    workers = args.concurrency or slots
    writer.start_clock()
    print(f"shard {args.shard}: llama-server at {args.server_url} with {slots} slots, "
          f"{workers} requests at a time", flush=True)
    sampling = server_sampling(sample)
    seeds = random.Random(f"{args.seed}:{args.shard}:{writer.written}:seeds")
    pool = _RequestPool(workers)
    pending: collections.deque = collections.deque()
    finished = None  # True: target reached, False: time limit, None: prompts exhausted
    drain_end = None
    try:
        while True:
            while finished is None and len(pending) < workers * 4:
                if writer.done:
                    finished = True
                elif out_of_time():
                    finished = False
                else:
                    nxt = next(items, None)
                    if nxt is None:
                        break
                    ids, meta = nxt
                    fut = pool.submit(server_complete, args.server_url, ids,
                                      min(args.max_new, args.max_model_len - len(ids)), sampling, stop_ids,
                                      seeds.getrandbits(31), args.request_timeout)
                    pending.append((fut, ids, meta))
            if finished is not None:  # drop queued requests; answers already being written are kept
                while pending and pending[-1][0].cancel():
                    pending.pop()
                drain_end = drain_end or time.monotonic() + DRAIN_SECONDS
                if pending and time.monotonic() > drain_end:
                    writer.notes["answers dropped after the drain limit"] += len(pending)
                    return finished
            if not pending:
                return finished
            fut, ids, meta = pending[0]
            # A request can itself raise TimeoutError. Distinguish that from
            # a pending future so an exhausted request isn't polled forever.
            done, _ = concurrent.futures.wait([fut], timeout=min(args.progress_every, 30))
            if not done:
                writer.progress()
                continue
            new, finish, resumes = fut.result()
            pending.popleft()  # rows are written in prompt order, so a resumed shard skips exactly these
            if resumes:
                writer.notes["answers resumed past a llama.cpp end token"] += 1
            writer.add(ids, meta, new, finish)
            if writer.done:
                return True  # don't append the rest of the speculative queue
            if not writer.rows and writer.notes["empty"] >= 64:
                raise RuntimeError("teacher returned only empty completions")
            writer.progress()
    finally:
        for fut, _, _ in pending:  # queued requests never start; running ones are abandoned
            fut.cancel()


def main():
    start_time = time.monotonic()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None,
                    help="training config to take the settings of a section and the teacher from; flags override")
    ap.add_argument("--section", default="generate", help="config section (generate or generate_agentic)")
    ap.add_argument("--model", default=None, help="teacher: tokenizer, chat template and generation_config")
    ap.add_argument("--backend", choices=("vllm", "llama-server"), default="vllm")
    ap.add_argument("--server-url", default="http://127.0.0.1:8080", help="llama-server serving the teacher")
    ap.add_argument("--concurrency", type=int, default=0, help="llama-server requests at a time; 0 = its slots")
    ap.add_argument("--server-wait", type=float, default=30.0, help="minutes to wait for llama-server to load")
    ap.add_argument("--request-timeout", type=float, default=10800.0,
                    help="seconds to wait for one answer; a longer one ends its job (at about 8 tokens/s per "
                         "slot, the longest xhigh answer takes most of an hour)")
    ap.add_argument("--source", choices=("chat", "agent"), default="chat")
    ap.add_argument("--packs", default=None,
                    help="pack mode: directory holding the <source>.jsonl[.gz] pack files")
    ap.add_argument("--mix", default="auto",
                    help="pack mode: sources and weights as source:weight,...; auto (default) "
                         "weights every source in the packs' MANIFEST.json by its jobs")
    ap.add_argument("--samples", type=int, default=1, help="pack mode: answers per prompt, CLI/config")
    ap.add_argument("--band", choices=("all", "short", "long"), default="all",
                    help=f"pack mode: only jobs up to (short) or over (long) {BAND_CHARS:,} characters, "
                         "so machines with short and long slots split every source between them")
    ap.add_argument("--self-prompts", default=None,
                    help="pack mode: file holding one self-instruct request per line; "
                         "{domain} and {lang} are filled in")
    ap.add_argument("--efforts-by-kind", default="{}",
                    help='pack mode: per-kind effort weights as JSON, e.g. {"code": ".15/.35/.35/.15"}')
    ap.add_argument("--max-new-by-effort", default="{}",
                    help='pack mode: per-effort output caps as JSON, e.g. {"low": 4096}')
    ap.add_argument("--dry-run", type=int, default=0, metavar="N",
                    help="pack mode: render N jobs of each type to stdout without a "
                         "server and write nothing; 0 = generate for real")
    ap.add_argument("--prompts", default="mlabonne/open-perfectblend",
                    help="agent: comma-separated dataset|config|split trajectory sets")
    ap.add_argument("--prompts-split", default="train")
    ap.add_argument("--passes", type=int, default=4, help="how often the prompt set may be cycled")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--name", default="selfgen", help="shard file prefix")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--tokens", type=float, default=None,
                    help="generated tokens to have in this shard (from a config: its total over all shards)")
    ap.add_argument("--free-ratio", type=float, default=0.15, help="share of unprompted samples")
    ap.add_argument("--max-new", type=int, default=4096)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--min-room", type=int, default=1, help="skip prompts with less room to answer")
    ap.add_argument("--batch", type=int, default=256, help="vllm: prompts per generate call")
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
    ap.add_argument("--resolved-only", action=argparse.BooleanOptionalAction, default=False,
                    help="agent: skip trajectories explicitly labeled resolved=False or target=False")
    ap.add_argument("--max-per-task", type=int, default=0,
                    help="agent: max runs kept per task id in one pass (0 = unlimited)")
    ap.add_argument("--cut-budgets", default="",
                    help="agent: prompt-length bands for cut points as min:max:weight,... "
                         "(e.g. 0:6656:0.7,6656:14336:0.3); empty = a random turn")
    ap.add_argument("--max-hours", type=float, default=None,
                    help="soft wall-clock limit in hours so a rerun can resume cleanly")
    ap.add_argument("--progress-every", type=float, default=60.0, help="seconds between progress lines")
    ap.add_argument("--lock-stale", type=float, default=900.0,
                    help="seconds after which another run's untouched shard lock counts as abandoned")
    pre, _ = ap.parse_known_args()
    if pre.config:
        ap.set_defaults(**config_defaults(pre.config, pre.section, max(pre.num_shards, 1)))
    args = ap.parse_args()
    if not args.model or not args.out_dir or args.tokens is None:
        ap.error("--model, --out-dir and --tokens are required unless a --config provides them")
    if not 0 <= args.shard < args.num_shards or not 0 <= args.free_ratio <= 1 or args.passes < 1:
        ap.error("invalid shard, free ratio or pass count")
    if args.packs and args.backend != "llama-server" and not args.dry_run:
        ap.error("pack mode needs --backend llama-server (image jobs and string prompts)")
    if min(args.max_new, args.batch, int(args.tokens), args.min_room) < 1 or args.max_model_len <= args.min_room:
        ap.error("positive batch, generation length and token target required")
    if args.max_hours is not None and args.max_hours <= 0:
        ap.error("max_hours must be positive")
    try:
        if any(hi > args.max_model_len - args.min_room for _, hi, _ in parse_budgets(args.cut_budgets)):
            ap.error("cut budgets must leave min_room below max_model_len")
    except ValueError as e:
        ap.error(str(e))
    if args.concurrency < 0 or min(args.progress_every, args.lock_stale, args.request_timeout) <= 0:
        ap.error("concurrency must be nonnegative and progress interval, lock age and request timeout positive")

    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, f"{args.name}-{args.shard:02d}.jsonl")
    lock = ShardLock(path, args.lock_stale)
    lock.acquire()
    try:
        generate_shard(args, path, lock, start_time)
    finally:
        lock.release()


def generate_shard(args, path: str, lock: ShardLock, start_time: float) -> None:
    from transformers import AutoTokenizer

    written, answered = _resume_shard(path)
    target = int(args.tokens)
    if written >= target and not args.dry_run:
        print(f"{path}: already has {written} tokens")
        return
    if getattr(args, "self_prompts", None):
        _self_instruction.file = args.self_prompts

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
    print(f"shard {args.shard}: {args.backend}, sampling {sample}, stop tokens {stop_ids}", flush=True)

    def out_of_time() -> bool:
        return args.max_hours is not None and (time.monotonic() - start_time) / 3600 >= args.max_hours

    with open(path, "a", encoding="utf-8") as out:
        writer = ShardWriter(out, path, written, target, args.shard, lock, args.progress_every)
        if args.packs:
            finished = run_pack_mode(args, tok, writer, sample, stop_ids, out_of_time)
        else:
            if args.samples > 1:
                raise SystemExit("--samples needs --packs")
            if args.source == "agent":
                exclude = tuple(r.strip() for r in args.exclude_repos.split(",") if r.strip())
                stream = trajectories(args.prompts, args.shard, args.num_shards, args.passes, args.seed,
                                      exclude, load_banned(args.decontaminate),
                                      resolved_only=bool(args.resolved_only),
                                      max_per_task=int(args.max_per_task),
                                      budgets=parse_budgets(args.cut_budgets),
                                      measure=partial(prompt_length, tok, base_kwargs))
            else:
                stream = prompts(args.prompts, args.prompts_split, args.shard, args.num_shards, args.passes)
            for _ in range(answered):
                next(stream, None)
            stream = enumerate(stream, start=answered)
            items = prefetch(make_items(args, tok, stream, rng, specials, strengths, base_kwargs,
                                         writer.notes), args.batch)
            run = run_server if args.backend == "llama-server" else run_vllm
            finished = run(args, writer, items, sample, stop_ids, out_of_time)
        writer.progress(force=True)
    if finished is False:
        print(f"shard {args.shard}: time limit reached at {writer.written / 1e6:.1f}M / {target / 1e6:.1f}M tokens; "
              "rerun to resume", flush=True)
    elif finished is None and writer.written < target:
        # Every prompt has been used up but the target is not met: the run is
        # done. Raising would mark a finished shard as failed, and a rerun
        # would immediately exhaust again; only say what happened.
        print(f"shard {args.shard}: prompts exhausted at {writer.written} of {target} tokens in {path}",
              flush=True)


def exit_now(code: int) -> None:
    """Exit without interpreter teardown. Dataset streaming leaves reader
    threads behind, and they can abort the process (SIGABRT) during teardown,
    after the shard is written, turning a finished run into a failed one. The
    exit handlers (shard lock, vLLM shutdown) still run first."""
    atexit._run_exitfuncs()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


if __name__ == "__main__":
    try:
        main()
    except SystemExit as e:
        if e.code is None or isinstance(e.code, int):
            exit_now(e.code or 0)
        print(e.code, file=sys.stderr)
        exit_now(1)
    exit_now(0)
