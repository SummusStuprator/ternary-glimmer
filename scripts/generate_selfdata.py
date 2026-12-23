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
import collections
import concurrent.futures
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
)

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
    if "<tools>" not in text.lower() and "<tool_call>" not in text.lower():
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

    def add(self, ids: list[int], meta: tuple, new: list[int], finish: str) -> bool:
        kind, strength, prompt_index, pid = meta
        if self.lock:
            self.lock.check()
        if not new:
            self.notes["empty"] += 1
            return False
        row = {"input_ids": list(ids) + list(new), "new_tokens": len(new), "kind": kind, "finish": finish}
        if strength:
            row["strength"] = strength
        if kind != "free":
            row["prompt_index"] = prompt_index
            row["primary_id"] = pid
        self.out.write(json.dumps(row) + "\n")
        self.out.flush()
        self.written += len(new)
        self.new += len(new)
        self.prompt += len(ids)
        self.rows += 1
        self.history.append((time.monotonic(), self.new, self.prompt))
        return True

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


# The server is local: never route it through an http_proxy set for the cluster.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _request(url: str, body: dict | None = None, timeout: float = 30.0) -> dict:
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with _OPENER.open(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _post_retrying(url: str, body: dict, timeout: float, retries: int) -> dict:
    for attempt in range(retries + 1):
        try:
            return _request(url, body, timeout)
        except urllib.error.HTTPError as e:
            if e.code < 500 or attempt == retries:
                detail = e.read().decode("utf-8", "replace")[:500]
                raise RuntimeError(f"llama-server answered {e.code}: {detail}") from e
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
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

CONFIG_KEYS = ("source", "prompts", "prompts_split", "passes", "out_dir", "name", "free_ratio", "max_new",
               "max_model_len", "min_room", "strength_key", "strengths", "temperature", "top_p", "top_k",
               "exclude_repos", "decontaminate", "resolved_only", "max_per_task", "cut_budgets")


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
    a few tokens only."""
    tkw = dict(base_kwargs, **({"tools": tools} if tools else {}))
    try:
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, **tkw)
    except Exception:  # noqa: BLE001 - any template failure: the cut cannot be used
        return None
    return len(ids["input_ids"] if hasattr(ids, "input_ids") else ids)


def make_items(args, tok, stream, rng, specials, strengths, base_kwargs, notes):
    """Yield (prompt ids, row metadata) in the order rows are written."""
    while True:
        if rng.random() < args.free_ratio:
            first = rng.randrange(tok.vocab_size)
            while first in specials:
                first = rng.randrange(tok.vocab_size)
            ids = ([tok.bos_token_id] if tok.bos_token_id is not None else []) + [first]
            yield ids, ("free", None, None, None)
            continue
        prompt_index, item = next(stream, (None, None))
        if item is None:
            return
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
            notes["runs unrenderable"] += 1
            continue
        if hasattr(ids, "input_ids"):
            ids = ids["input_ids"]
        if len(ids) > args.max_model_len - args.min_room:
            continue
        yield list(ids), (args.source, strength, prompt_index, prompt_id(key[0] if key else msgs))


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


def run_server(args, writer, items, sample, stop_ids, out_of_time):
    props = wait_for_server(args.server_url, args.server_wait)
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
    ap.add_argument("--request-timeout", type=float, default=3600.0, help="seconds per llama-server request")
    ap.add_argument("--source", choices=("chat", "agent"), default="chat")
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
    print(f"shard {args.shard}: {args.backend}, sampling {sample}, stop tokens {stop_ids}", flush=True)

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

    def out_of_time() -> bool:
        return args.max_hours is not None and (time.monotonic() - start_time) / 3600 >= args.max_hours

    with open(path, "a", encoding="utf-8") as out:
        writer = ShardWriter(out, path, written, target, args.shard, lock, args.progress_every)
        items = prefetch(make_items(args, tok, stream, rng, specials, strengths, base_kwargs, writer.notes),
                         args.batch)
        run = run_server if args.backend == "llama-server" else run_vllm
        finished = run(args, writer, items, sample, stop_ids, out_of_time)
        writer.progress(force=True)
    if finished is False:
        print(f"shard {args.shard}: time limit reached at {writer.written / 1e6:.1f}M / {target / 1e6:.1f}M tokens; "
              "rerun to resume", flush=True)
    elif finished is None and writer.written < target:
        raise SystemExit(f"prompts exhausted at {writer.written} of {target} tokens in {path}")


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
