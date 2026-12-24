"""Build prompt packs for the generator from open datasets (streaming).

    python scripts/build_packs.py --registry configs/packs.yaml --out packs \
        [--only wildchat,aya] [--scale 0.01] [--workers 4]

Every enabled registry source streams from Hugging Face (or reads a local JSONL
`fixture:` file), maps rows through a named adapter into prompt jobs, filters
and de-duplicates them, samples up to its quota (reservoir sampling with
per-language caps) and writes packs/<source>.jsonl.gz plus packs/MANIFEST.json
and packs/ATTRIBUTION.md. A broken source is recorded in the manifest with its
error and skipped, never fatal. The build is deterministic for a fixed seed;
--scale shrinks every quota and cap for smoke runs. Reference answers only
ever travel in `ref`, which the generator uses for filtering, never prompts.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import pickle
import random
import re
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor

# Eval prompts whose word 13-grams must not appear in any packed job.
# Specs are dataset|config|split|field, loaded once, streamed.
DEFAULT_DECONTAMINATE = (
    "openai/gsm8k|main|test|question",
    "HuggingFaceH4/MATH-500|default|test|problem",
    "openai/openai_humaneval|openai_humaneval|test|prompt",
    "google-research-datasets/mbpp|full|test|text",
    "google/IFEval|default|train|prompt",
    "HuggingFaceH4/aime_2024|default|train|problem",
    "princeton-nlp/SWE-bench||test|problem_statement",
)
ROLES = ("system", "user", "assistant", "tool")
KINDS = ("chat", "code", "math", "science", "if", "safety", "tool", "agent",
         "long", "longwrite", "image", "translate", "self", "persona", "doctask")
# 13 consecutive words shared with an eval prompt means the job is contaminated.
GRAM_N = 13
# Same-text and same-opening dedupe, applied across every source.
def _blake(text: str) -> bytes:
    return hashlib.blake2b(text.encode("utf-8", "surrogatepass"), digest_size=16).digest()


class Dedupe:
    """Exact normalized-text hashes, then 200-character prefix hashes.

    Prefix matching is skipped for agent cuts and other truncated views: two
    cuts of one run legitimately begin with the same text.
    """

    def __init__(self):
        self.exact: set[bytes] = set()
        self.prefix: set[bytes] = set()

    def seen(self, text: str, use_prefix: bool = True) -> bool:
        norm = " ".join(re.findall(r"[^\W_]+", text.lower()))
        if not norm:  # punctuation or symbols only (a chat prompt of "."): compared as written
            norm = "\0" + " ".join(text.split())
            if norm == "\0":
                return False  # nothing to compare: self jobs carry no text until the teacher writes it
        hit = _blake(norm) in self.exact
        if not hit:
            self.exact.add(_blake(norm))
        if use_prefix:
            head = _blake(norm[:200])
            hit = hit or head in self.prefix
            self.prefix.add(head)
        return hit


_WORDS = re.compile(r"[^\W_]+")
# Foreign chain-of-thought blocks: closed blocks and unterminated tails.
_TAG = re.escape("<" + "think")
_END = re.escape("</" + "think")
_THINK = re.compile(_TAG + r"\s*>.*?" + _END + r"\s*>|" + _TAG + r".*\Z",
                    re.IGNORECASE | re.DOTALL)
_REDACTED = re.compile(r"\[[^\]]*(?:redacted|ip address|phone number|email address)[^\]]*\]"
                       r"|<[a-z_]*(?:pii|redact)[a-z_]*>[^<]*</[a-z_]*(?:pii|redact)[a-z_]*>",
                       re.IGNORECASE)
_IDENTITY = re.compile(r"who are you\b|what (?:model|llm|language model|ai|company) (?:are|r) you"
                        r"|which (?:model|llm|ai) (?:are|r|made) you|your (?:creator|developers?|makers?)"
                        r"|who (?:made|created|trained|developed|built) you"
                        r"|are you (?:an? )?(?:ai|bot|human|robot|real)\b|who (?:is|am) i\b", re.IGNORECASE)


def strip_think(text: str) -> str:
    """Remove chain-of-thought blocks foreign models left in the text."""
    return _THINK.sub("", text)


def clean_think(text: str) -> str:
    """strip_think with whitespace cleanup, for message bodies."""
    return strip_think(text).strip()


_IDENTITY_LINE_MAX = 400


def prompt_guard(text: str) -> str | None:
    """Normalized user prompt, or None when it must be dropped.

    Drops redaction placeholders and identity/creator questions; empty and
    whitespace-only prompts go too.
    """
    if not isinstance(text, str):
        return None
    text = clean_think(text).strip()
    if not text:
        return None
    if _REDACTED.search(text):
        return None
    if len(text) <= _IDENTITY_LINE_MAX and _IDENTITY.search(text):
        return None
    return text


def job_text(job: dict) -> str:
    """All text a model would see in the prompt, used by dedupe/decontamination."""
    parts = [job.get("doc") or ""]
    for m in job.get("messages") or []:
        c = m.get("content")
        # an image part counts by its hash, so one question about many images is not a duplicate
        parts.append(c if isinstance(c, str) else
                     " ".join(p.get("text", "") if p.get("type") != "image" else f"[image {p.get('sha256', '')}]"
                              for p in c) if isinstance(c, list) else "")
    parts.extend(job.get("turns") or [])
    parts.append(job.get("persona") or "")
    return "\n".join(p for p in parts if p)


def prefix_dedupe(job: dict) -> bool:
    """Prefix matching is for prompts only. Two cuts of one agent run legitimately begin
    alike, and a chain begins with the first turn of its own single-turn twin."""
    return job["job"] not in ("agentcut", "chain")


def contam_text(job: dict) -> str:
    """The text checked against the eval sets. For an agent cut that is the task (system and
    user turns before the first assistant turn): later turns hold file contents, logs and
    tracebacks, whose boilerplate overlaps long eval issue texts without being the eval task.
    Runs on the eval repositories themselves are dropped by the adapters."""
    if job.get("job") != "agentcut":
        return job_text(job)
    head = []
    for m in job.get("messages") or []:
        if m.get("role") not in ("system", "user"):
            break
        head.append(m)
    return job_text({"messages": head})


# The repositories of the SWE-bench test sets (full, Lite and Verified).
SWE_BENCH_REPOS = ("astropy__astropy", "django__django", "matplotlib__matplotlib", "mwaskom__seaborn",
                   "pallets__flask", "psf__requests", "pydata__xarray", "pylint-dev__pylint",
                   "pytest-dev__pytest", "scikit-learn__scikit-learn", "sphinx-doc__sphinx", "sympy__sympy")


def on_eval_repo(row: dict) -> bool:
    """True for a run on one of the SWE-bench test repositories."""
    repo = str(row.get("repo") or "").replace("/", "__")
    iid = str(row.get("instance_id") or "")
    return repo in SWE_BENCH_REPOS or any(iid.startswith((r + ".", r + "-")) for r in SWE_BENCH_REPOS)


def job_chars(job: dict) -> int:
    return len(job_text(job))


def word_grams(text: str):
    words = _WORDS.findall(text.lower())
    for i in range(len(words) - GRAM_N + 1):
        yield _blake(" ".join(words[i:i + GRAM_N]))


class Contaminator:
    """Word 13-gram hashes of the eval prompt sets.

    A 13-gram that occurs in BOILERPLATE_DF or more different eval prompts (a traceback through
    site-packages, a licence line, an install command) identifies none of them, so it is not
    counted; a copied eval item still matches on its own n-grams."""

    BOILERPLATE_DF = 3

    def __init__(self):
        self.df: dict[bytes, int] = {}

    def add_text(self, text: str):
        for g in set(word_grams(text)):
            self.df[g] = self.df.get(g, 0) + 1

    def hit(self, job: dict) -> bool:
        for g in word_grams(contam_text(job)):
            if 0 < self.df.get(g, 0) < self.BOILERPLATE_DF:
                return True
        return False


def lang_cap_for(caps, lang: str) -> int | None:
    """Per-language cap: an int applies to every language, a dict maps them."""
    if caps is None:
        return None
    if isinstance(caps, int):
        return caps
    if lang in caps:
        return caps[lang]
    return caps.get("default")


class Quota:
    """Reservoir sampling (Algorithm R) with per-language and per-group caps."""

    def __init__(self, name: str, seed, groups: dict, lang_caps):
        self.rngs = {g: random.Random(f"{seed}:{name}:{g}") for g in groups}
        self.caps = groups
        self.lang_caps = lang_caps
        self.seen: dict[str, int] = {g: 0 for g in groups}
        self.langs: dict[str, int] = {}
        self.jobs: dict[str, list] = {g: [] for g in groups}

    def _full(self, lang: str) -> bool:
        cap = lang_cap_for(self.lang_caps, lang)
        return cap is not None and self.langs.get(lang, 0) >= cap

    def add(self, group: str, lang: str, job: dict) -> bool:
        if group not in self.caps or self.caps[group] <= 0 or self._full(lang):
            return False
        seen = self.seen[group] + 1
        self.seen[group] = seen
        res = self.jobs[group]
        cap = self.caps[group]
        if len(res) < cap:
            res.append(job)
        else:
            j = self.rngs[group].randrange(seen)
            if j >= cap:
                return False
            old = res[j].get("lang") or ""
            self.langs[old] = max(0, self.langs.get(old, 1) - 1)
            res[j] = job
        self.langs[lang] = self.langs.get(lang, 0) + 1
        return True

    def kept(self) -> list[dict]:
        """The jobs held, group by group in the order the groups were declared."""
        return [job for group in self.caps for job in self.jobs[group]]

    def drain(self) -> list[dict]:
        out = [job for group in sorted(self.jobs) for job in self.jobs[group]]
        self.jobs = {g: [] for g in self.caps}
        return out

    def total(self) -> int:
        return sum(len(v) for v in self.jobs.values())


def parts_text(content) -> str:
    """Text of a message body: a string or a list of text parts."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(p.get("text", "") for p in content
                         if isinstance(p, dict) and p.get("type") == "text")
    return ""


def maybe_json(value):
    """Parse a JSON string column into an object, pass through anything else."""
    if isinstance(value, str) and value[:1] in "[{":
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return None
    return value


def stable_pick(key: str, items):
    """Deterministic choice from a list, seeded by a stable string."""
    return items[int(hashlib.blake2b(key.encode(), digest_size=8).hexdigest(), 16) % len(items)]


def source_url(path: str) -> str:
    return f"https://huggingface.co/datasets/{path}"


def _rows_from_hf(spec: dict):
    """Stream rows from a Hugging Face dataset (or a local JSONL fixture file).

    yaml keys: dataset (path[|config[|split]] already split out by the caller
    as `dataset`, `config`, `split`, `data_files`), `fixture` (a local JSONL
    file used instead of any network), `field` or none.
    """
    from datasets import load_dataset
    kwargs = {"streaming": True}
    if spec.get("format"):
        # read the repo's files directly with a generic builder (repos that still ship a
        # loading script, which current `datasets` refuses to run)
        files = spec.get("data_files") or []
        kwargs["data_files"] = [f"hf://datasets/{spec['dataset']}/{f}" for f in
                                ([files] if isinstance(files, str) else files)]
        ds = load_dataset(spec["format"], split="train", **kwargs)
    else:
        if spec.get("config"):
            kwargs["name"] = spec["config"]
        # without a split, load_dataset returns a dict of splits, not rows
        kwargs["split"] = spec.get("split") or "train"
        if spec.get("data_files"):
            kwargs["data_files"] = spec["data_files"]
        ds = load_dataset(spec["dataset"], **kwargs)
    ds = _raw_images(ds)
    if spec.get("shuffle_seed") is not None:
        # shard order and a row buffer are shuffled, so a capped scan is not just the first shard
        ds = ds.shuffle(seed=spec["shuffle_seed"], buffer_size=spec.get("buffer", 10_000))
    for i, row in enumerate(ds):
        if isinstance(row, dict):
            yield i, row


def _raw_images(ds):
    """Image columns as their stored bytes (re-encoding a decoded image would change the file)."""
    from datasets import Image
    for name, feature in (getattr(ds, "features", None) or {}).items():
        if isinstance(feature, Image):
            ds = ds.cast_column(name, Image(decode=False))
    return ds


def _rows_from_raw_jsonl(spec: dict):
    """Rows of gzip or plain JSON-lines files in a dataset repo, parsed line by line.

    For documents too large for the Arrow JSON reader (whole books). Files are
    visited in a seeded order; reservoir sampling in the caller picks rows."""
    import fnmatch
    import gzip as _gzip

    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    root = f"datasets/{spec['dataset']}"
    names = sorted(p[len(root) + 1:] for p in fs.find(root))
    pats = spec.get("data_files") or ["*.jsonl", "*.jsonl.gz", "*.json.gz"]
    files = [n for n in names if any(fnmatch.fnmatch(n, pat) for pat in pats)]
    random.Random(spec.get("shuffle_seed") or 0).shuffle(files)
    i = 0
    for name in files:
        with fs.open(f"{root}/{name}", "rb") as raw, \
                (_gzip.open(raw, "rt", encoding="utf-8") if name.endswith(".gz")
                 else io.TextIOWrapper(raw, encoding="utf-8")) as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    if isinstance(row, dict):
                        yield i, row
                        i += 1


def _rows_synthetic(count: int):
    """Empty rows for sources made by the generator itself (e.g. self)."""
    for i in range(count):
        yield i, {}


def _rows_from_fixture(path: str):
    """Rows from a local JSONL file, offline; used by tests and smoke runs."""
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if line:
                yield i, json.loads(line)


def dataset_revision(name: str, config=None) -> str:
    """Commit sha of a dataset repo (empty string when unknown)."""
    try:
        from huggingface_hub import HfApi
        info = HfApi().dataset_info(name)
        return getattr(info, "sha", "") or ""
    except Exception:  # noqa: BLE001 - revision is metadata, never fatal
        return ""


class Source:
    """One registry entry: streaming plus adapter plus filters plus quota."""

    def __init__(self, entry: dict, scale: float, seed):
        self.entry = entry
        self.name = entry["name"]
        self.adapter = ADAPTERS[entry["adapter"]]
        self.kind = entry.get("kind")
        self.licence = entry.get("licence", "")
        self.url = entry.get("url") or (source_url(entry["hf"]) if entry.get("hf") else "")
        self.fixture = entry.get("fixture")
        total = scaled(entry.get("quota", 0), scale)
        chains = min(scaled(int((entry.get("options") or {}).get("chain_quota") or 0), scale), total)
        groups = {"jobs": total - chains, "chains": chains} if chains else {"jobs": total}
        self.quota = Quota(self.name, seed, groups,
                           scaled_lang_caps(entry.get("filters", {}).get("lang_cap"), scale))
        f = entry.get("filters") or {}
        self.min_chars = int(f.get("min_chars") or 0)
        self.max_chars = int(f["max_chars"]) if f.get("max_chars") else 0
        self.langs = set(f.get("langs") or ())
        self.options = entry.get("options") or {}
        # `dedupe: exact` for templated sources whose prompts share a long fixed opening
        self.prefix_dedupe = entry.get("dedupe", "prefix") == "prefix"
        # Rows read at most: reservoir sampling over a shuffled window, not the whole dataset
        # (FineWeb-2 alone is billions of rows). `scan: 0` reads everything.
        quota = scaled(entry.get("quota", 0), scale) or 0
        # a smoke run (scale < 1) reads proportionally fewer rows; `scan: 0` still reads everything
        shrink = min(1.0, scale)
        default_scan = max(round(MIN_SCAN * shrink), 200, SCAN_PER_JOB * quota)
        scan = entry.get("scan")
        self.scan = default_scan if scan is None else (0 if not scan else max(1, round(int(scan) * shrink)))
        self.seed = seed
        self.stats = {"rows": 0, "kept": 0, "filtered": 0, "dupe": 0, "contaminated": 0,
                      "quota_full_skips": 0, "scan_capped": 0, "error": None}

    def stream(self):
        """(index, row) tuples from the fixture file or Hugging Face."""
        spec = {"dataset": self.entry.get("hf"), "config": self.entry.get("config"),
                "split": self.entry.get("split"), "data_files": self.entry.get("data_files"),
                "format": self.entry.get("format"),
                "shuffle_seed": None if self.entry.get("ordered") else
                int(hashlib.blake2b(f"{self.seed}:{self.name}".encode(), digest_size=4).hexdigest(), 16)}
        if self.fixture:
            rows = _rows_from_fixture(self.fixture)
        elif not self.entry.get("hf"):
            rows = _rows_synthetic(self.quota.caps["jobs"])
        elif self.entry.get("format") == "raw_jsonl":
            rows = _rows_from_raw_jsonl(spec)
        else:
            rows = _rows_from_hf(spec)
        for i, row in rows:
            if self.scan and self.stats["rows"] >= self.scan:
                self.stats["scan_capped"] = 1
                return
            self.stats["rows"] += 1
            yield i, row

    def passes(self, job: dict) -> bool:
        if _unanswered_tool_result(job):
            return False
        n = job_chars(job)
        if self.min_chars and n < self.min_chars:
            return False
        if self.max_chars and n > self.max_chars:
            return False
        lang = job.get("lang")
        return not (self.langs and lang not in self.langs)

    def jobs(self, index, row):
        """Adapter output as finished job dicts; the key makes ids stable."""
        for key, job in self.adapter(self, index, row):
            if job is None:
                continue
            job.setdefault("licence", self.licence)
            job.setdefault("kind", self.kind or "chat")
            job["source"] = self.name
            job.setdefault("job", "single")
            job.setdefault("lang", None)
            job["id"] = f"{self.name}:{key}"
            _strip_header_lines(job)
            _pair_tool_results(job)
            yield job


# Lines the chat template writes itself from the generator's arguments. A
# system prompt that carries its own "Reasoning strength:" makes the template
# drop the drawn effort (the row would record one effort while the teacher was
# told another, with the wrong output cap), and a second date contradicts the
# drawn one. An effort the line names (a word, or the template's own number)
# becomes the job's effort, so a recorded run keeps the effort it was made at
# and the template writes it in its own form.
HEADER_LINE = re.compile(r"(?im)^[ \t]*(?:reasoning (?:strength|effort)|current date|knowledge cutoff)[ \t]*:[^\n]*(?:\n|$)")
EFFORT_LINE = re.compile(r"(?im)^[ \t]*reasoning (?:strength|effort)[ \t]*:[ \t]*\**[ \t]*(low|medium|high|xhigh|\d+)\b")
EFFORT_OF_STRENGTH = {"8": "low", "32": "medium", "256": "high", "512": "xhigh"}  # the template's ladder


def _strip_header_lines(job: dict) -> None:
    msgs = job.get("messages")
    if not msgs or msgs[0].get("role") not in ("system", "developer"):
        return
    content = msgs[0].get("content")
    if not isinstance(content, str) or not HEADER_LINE.search(content):
        return
    named = EFFORT_LINE.search(content)
    if named and job.get("effort") is None:
        value = named.group(1).lower()
        effort = EFFORT_OF_STRENGTH.get(value, value)
        if effort in ("low", "medium", "high", "xhigh"):
            job["effort"] = effort
    content = re.sub(r"\n{3,}", "\n\n", HEADER_LINE.sub("", content)).strip()
    if content:
        msgs[0] = {**msgs[0], "content": content}
    else:
        del msgs[0]


def _generator():
    """scripts/generate_selfdata.py, whose Hermes-to-native converter the Hermes adapter uses
    (imported as a package module in tests, from this script's directory when run)."""
    try:
        from scripts import generate_selfdata as gen
    except ImportError:
        import generate_selfdata as gen
    return gen


def _pair_tool_results(job: dict) -> None:
    """Give every tool result that names neither its call nor its tool the call it answers,
    in order: the chat template needs a name or a tool_call_id for each result, and an id it
    cannot match is printed as the tool's name."""
    msgs = job.get("messages")
    if not msgs:
        return
    pending: list = []
    for k, m in enumerate(msgs):
        role = m.get("role")
        if role == "assistant":
            pending = [c for c in (m.get("tool_calls") or []) if isinstance(c, dict)]
        elif role == "tool":
            tcid = m.get("tool_call_id")
            if tcid:
                pending = [c for c in pending if c.get("id") != tcid]
                if not m.get("name"):
                    continue
            if m.get("name") and tcid:
                continue
            call = pending.pop(0) if pending else None
            if call is None:
                continue
            fixed = dict(m)
            name = (call.get("function") or {}).get("name")
            if name and not fixed.get("name"):
                fixed["name"] = name
            if call.get("id") and not fixed.get("tool_call_id"):
                fixed["tool_call_id"] = call["id"]
            msgs[k] = fixed
        else:
            pending = []


def _unanswered_tool_result(job: dict) -> bool:
    """A tool result that no call asked for: the turn before its run of results is not an
    assistant turn with calls (a few source traces skip the call and go straight to results)."""
    prev = None
    for m in job.get("messages") or []:
        if m.get("role") == "tool":
            if prev is None or prev.get("role") != "assistant" or not prev.get("tool_calls"):
                return True
        else:
            prev = m
    return False


SCAN_PER_JOB = 40  # rows read per wanted job by default
MIN_SCAN = 20_000


def scaled(value, scale, lower=1):
    """Scale a quota by the smoke-run factor, keeping small values usable."""
    if not value:
        return value
    return max(lower, round(value * scale))


def scaled_lang_caps(caps, scale):
    if caps is None:
        return None
    if isinstance(caps, int):
        return max(1, round(caps * scale))
    return {lang: max(1, round(cap * scale)) if isinstance(cap, int) else cap
            for lang, cap in caps.items()}


ADAPTERS: dict = {}


def adapter(name):
    def wrap(fn):
        ADAPTERS[name] = fn
        return fn
    return wrap



# --------------------------------------------------------------- adapter utils

def _user_prompt(content) -> str | None:
    """A user prompt normalized by the shared guard, or None to drop."""
    return prompt_guard(parts_text(content))


_CODE_MARKERS = ("def ", "class ", "import ", "#include", "function ", "select ",
                 "```", "algorithm", "regex", "sql query", "compile", "runtime error",
                 "stack trace", "traceback", "unit test", "script", "api endpoint")


def looks_like_code(text: str) -> bool:
    """Cheap classifier that routes code requests to kind code."""
    low = text.lower()
    hits = sum(low.count(m) for m in _CODE_MARKERS)
    return hits >= 2 or "```" in text


LANG_NAME_TO_CODE = {
    "english": "en", "chinese": "zh", "spanish": "es", "hindi": "hi", "arabic": "ar",
    "portuguese": "pt", "russian": "ru", "japanese": "ja", "german": "de",
    "french": "fr", "italian": "it", "korean": "ko", "turkish": "tr", "vietnamese": "vi",
    "thai": "th", "persian": "fa", "polish": "pl", "dutch": "nl", "ukrainian": "uk",
    "catalan": "ca", "greek": "el", "swedish": "sv", "indonesian": "id",
    "bengali": "bn", "romanian": "ro", "czech": "cs", "hebrew": "he",
    "finnish": "fi", "danish": "da", "norwegian": "no", "hungarian": "hu",
    "serbian": "sr", "croatian": "hr", "bulgarian": "bg", "slovak": "sk", "slovenian": "sl",
}

# Instruction templates over short documents. The phrasebook covers the registry
# languages; an unknown language or an English draw uses the English template.
# The share of English draws is set per source ("english_share" option).
INSTRUCTIONS = {
    "summarise": ("Summarize the following text in a few sentences.",
                  {"de": "Fasse den folgenden Text in wenigen Sätzen zusammen.",
                   "fr": "Résume le texte suivant en quelques phrases.",
                   "es": "Resume el siguiente texto en pocas frases.",
                   "it": "Riassumi il seguente testo in poche frasi.",
                   "pt": "Resuma o texto a seguir em algumas frases.",
                   "ru": "Кратко перескажи следующий текст.",
                   "uk": "Стисло перекажи наступний текст.",
                   "pl": "Streść poniższy tekst w kilku zdaniach.",
                   "cs": "Shrň následující text v několika větách.",
                   "hr": "Sažmi sljedeći tekst u nekoliko rečenica.",
                   "nl": "Vat de volgende tekst samen in een paar zinnen.",
                   "sv": "Sammanfatta följande text i några meningar.",
                   "fi": "Tiivistä seuraava teksti muutamalla lauseella.",
                   "tr": "Aşağıdaki metni birkaç cümleyle özetle.",
                   "vi": "Tóm tắt văn bản sau bằng vài câu.",
                   "id": "Ringkas teks berikut dalam beberapa kalimat.",
                   "ja": "次の文章を数文で要約してください。",
                   "ko": "다음 글을 몇 문장으로 요약해 주세요.",
                   "zh": "请用几句话概括下面的文字。",
                   "ar": "لخّص النص التالي في بضع جمل.",
                   "hi": "निम्नलिखित पाठ को कुछ वाक्यों में संक्षेप में लिखें।"}),
    "key_points": ("List the key points of the following text.",
                  {"de": "Liste die Kernpunkte des folgenden Textes auf.",
                   "fr": "Liste les points essentiels du texte suivant.",
                   "es": "Enumera los puntos clave del siguiente texto.",
                   "it": "Elenca i punti chiave del seguente testo.",
                   "pt": "Liste os pontos principais do texto a seguir.",
                   "ru": "Перечисли основные тезисы следующего текста.",
                   "uk": "Перелічи основні тези наступного тексту.",
                   "pl": "Wypisz kluczowe punkty poniższego tekstu.",
                   "cs": "Vypiš klíčové body následujícího textu.",
                   "hr": "Navedi glavne točke sljedećeg teksta.",
                   "nl": "Som de belangrijkste punten van de volgende tekst op.",
                   "sv": "Lista huvudpunkterna i följande text.",
                   "fi": "Listaa seuraavan tekstin keskeiset kohdat.",
                   "tr": "Aşağıdaki metnin ana noktalarını listele.",
                   "vi": "Liệt kê các ý chính của văn bản sau.",
                   "id": "Sebutkan poin-poin penting dari teks berikut.",
                   "ja": "次の文章の要点を挙げてください。",
                   "ko": "다음 글의 핵심 요점을 나열해 주세요.",
                   "zh": "请列出下面文字的要点。",
                   "ar": "اذكر النقاط الرئيسية للنص التالي.",
                   "hi": "निम्नलिखित पाठ के प्रमुख बिंदुओं की सूची बनाइए।"}),
    "questions": ("Ask three questions about the following text and answer them.",
                  {"de": "Stelle drei Fragen zum folgenden Text und beantworte sie.",
                   "fr": "Pose trois questions sur le texte suivant et réponds-y.",
                   "es": "Haz tres preguntas sobre el siguiente texto y respóndelas.",
                   "it": "Fai tre domande sul seguente testo e rispondi.",
                   "pt": "Faça três perguntas sobre o texto a seguir e responda.",
                   "ru": "Задай три вопроса к следующему тексту и ответь на них.",
                   "uk": "Постав три запитання до наступного тексту і відповідь на них.",
                   "pl": "Zadaj trzy pytania do poniższego tekstu i odpowiedz na nie.",
                   "cs": "Polož tři otázky k následujícímu textu a odpověz na ně.",
                   "hr": "Postavi tri pitanja o sljedećem tekstu i odgovori na njih.",
                   "nl": "Stel drie vragen bij de volgende tekst en beantwoord ze.",
                   "sv": "Ställ tre frågor om följande text och svara på dem.",
                   "fi": "Esitä kolme kysymystä seuraavasta tekstistä ja vastaa niihin.",
                   "tr": "Aşağıdaki metinle ilgili üç soru sor ve cevapla.",
                   "vi": "Đặt ba câu hỏi về văn bản sau và trả lời chúng.",
                   "id": "Ajukan tiga pertanyaan tentang teks berikut dan jawab.",
                   "ja": "次の文章について三つの質問をして、それに答えてください。",
                   "ko": "다음 글에 대해 세 가지 질문을 하고 답해 주세요.",
                   "zh": "请就下面的文字提出三个问题并回答。",
                   "ar": "اطرح ثلاثة أسئلة عن النص التالي وأجب عنها.",
                   "hi": "निम्नलिखित पाठ पर तीन प्रश्न पूछिए और उनका उत्तर दीजिए।"}),
    "simplify": ("Explain the following text in simple words.",
                 {"de": "Erkläre den folgenden Text in einfachen Worten.",
                  "fr": "Explique le texte suivant en mots simples.",
                  "es": "Explica el siguiente texto con palabras sencillas.",
                  "it": "Spiega il seguente testo con parole semplici.",
                  "pt": "Explique o texto a seguir em palavras simples.",
                  "ru": "Объясни следующий текст простыми словами.",
                  "uk": "Поясни наступний текст простими словами.",
                  "pl": "Wyjaśnij poniższy tekst prostymi słowami.",
                  "cs": "Vysvětli následující text jednoduchými slovy.",
                  "hr": "Objasni sljedeći tekst jednostavnim riječima.",
                  "nl": "Leg de volgende tekst uit in eenvoudige woorden.",
                  "sv": "Förklara följande text med enkla ord.",
                  "fi": "Selitä seuraava teksti yksinkertaisilla sanoilla.",
                  "tr": "Aşağıdaki metni basit kelimelerle açıkla.",
                  "vi": "Giải thích văn bản sau bằng từ ngữ đơn giản.",
                  "id": "Jelaskan teks berikut dengan kata-kata sederhana.",
                  "ja": "次の文章を簡単な言葉で説明してください。",
                  "ko": "다음 글을 쉬운 말로 설명해 주세요.",
                  "zh": "请用简单的语言解释下面的文字。",
                  "ar": "اشرح النص التالي بكلمات بسيطة.",
                  "hi": "निम्नलिखित पाठ को सरल शब्दों में समझाइए।"}),
    "translate": ("Translate the following text into English.",
                  {"de": "Übersetze den folgenden Text ins Englische.",
                   "fr": "Traduis le texte suivant en anglais.",
                   "es": "Traduce el siguiente texto al inglés.",
                   "it": "Traduci il seguente testo in inglese.",
                   "pt": "Traduza o texto a seguir para o inglês.",
                   "ru": "Переведи следующий текст на английский.",
                   "uk": "Переклади наступний текст англійською.",
                   "pl": "Przetłumacz poniższy tekst na angielski.",
                   "cs": "Přelož následující text do angličtiny.",
                   "hr": "Prevedi sljedeći tekst na engleski.",
                   "nl": "Vertaal de volgende tekst naar het Engels.",
                   "sv": "Översätt följande text till engelska.",
                   "fi": "Käännä seuraava teksti englanniksi.",
                   "tr": "Aşağıdaki metni İngilizceye çevir.",
                   "vi": "Dịch văn bản sau sang tiếng Anh.",
                   "id": "Terjemahkan teks berikut ke bahasa Inggris.",
                   "ja": "次の文章を英語に翻訳してください。",
                   "ko": "다음 글을 영어로 번역해 주세요.",
                   "zh": "请把下面的文字翻译成英语。",
                   "ar": "ترجم النص التالي إلى الإنجليزية.",
                   "hi": "निम्नलिखित पाठ का अंग्रेज़ी अनुवाद कीजिए।"}),
}

# Translate always targets English, so it keeps kind translate on English draws.
def instruction_text(kind_key: str, lang: str | None, english_share: float,
                     key: str) -> tuple[str, str, str]:
    """(instruction kind, instruction language, instruction text) per job."""
    fallback, phrasebook = INSTRUCTIONS[kind_key]
    lang = lang if lang in phrasebook else None
    if lang and not _draw_english(key, english_share):
        return kind_key, lang, phrasebook[lang]
    return kind_key, "en", fallback


def _draw_english(key: str, share: float) -> bool:
    return int(hashlib.blake2b(("en:" + key).encode(), digest_size=8).hexdigest(), 16) / 2**64 < share


# ------------------------------------------------- chat and multilingual

@adapter("wildchat")
def adap_wildchat(src, i, row):
    """First user turn only; multi-turn rows also give one chain job."""
    conv = row.get("conversation") or []
    users = [t.get("content") for t in conv if t.get("role") == "user"]
    first = _user_prompt(users[0]) if users else None
    lang = (row.get("language") or "").lower()
    lang = LANG_NAME_TO_CODE.get(lang, lang[:2] or None)
    if first:
        kind = "code" if looks_like_code(first) else "chat"
        yield f"{row.get('conversation_hash') or i}:0", {
            "kind": kind, "lang": lang,
            "messages": [{"role": "user", "content": first}]}
    # A chain job keeps only the user turns; the teacher writes every answer.
    turns = [t for t in (_user_prompt(t) for t in users[1:]) if t]
    if first and len(conv) >= 4 and turns:
        yield f"{row.get('conversation_hash') or i}:chain", {
            "kind": "chat", "lang": lang, "job": "chain", "turns": turns,
            "messages": [{"role": "user", "content": first}]}


@adapter("aya")
def adap_aya(src, i, row):
    """Aya collection: one instruction pair, language from the row."""
    prompt = _user_prompt(row.get("inputs"))
    if not prompt:
        return
    lang = row.get("language_code") or "en"
    yield str(row.get("user_id") or i) + ":" + str(i), {
        "kind": "chat", "lang": lang,
        "messages": [{"role": "user", "content": prompt}],
        "ref": clean_think(row.get("targets") or "") or None}


@adapter("oasst2")
def adap_oasst2(src, i, row):
    """Root prompter messages only, with reviewer verdicts applied."""
    if row.get("deleted") or not row.get("review_result") or row.get("synthetic"):
        return
    if row.get("parent_id") is not None or row.get("role") != "prompter":
        return
    prompt = _user_prompt(row.get("text"))
    if not prompt:
        return
    yield row["message_id"], {
        "kind": "chat", "lang": row.get("lang"),
        "messages": [{"role": "user", "content": prompt}]}


@adapter("arena")
def adap_arena(src, i, row):
    """Arena prompts: first user turn, multimodal parts kept as text."""
    conv = row.get("full_conversation") or row.get("conversation_a") or []
    if isinstance(conv, str):
        conv = maybe_json(conv) or []
    first = next((m for m in conv if m.get("role") == "user"
                  or ("user" in m and isinstance(m.get("user"), dict))), None)
    if first is None:
        content = None
    else:
        body = first.get("content", first.get("user", {}).get("content") if isinstance(first.get("user"), dict) else None)
        content = parts_text(body) if not isinstance(body, str) else body
    prompt = _user_prompt(content)
    if not prompt:
        return
    yield str(row.get("id") or i), {
        "kind": "code" if row.get("is_code") else "chat",
        "lang": row.get("language") or "en",
        "messages": [{"role": "user", "content": prompt}]}


# FineWeb-2 config codes are ISO-639-3 (ces), the phrasebook uses ISO-639-1.
LANG3_TO_LANG2 = {
    "ces": "cs", "deu": "de", "fra": "fr", "spa": "es", "por": "pt", "ita": "it",
    "rus": "ru", "ukr": "uk", "pol": "pl", "nld": "nl", "swe": "sv", "fin": "fi",
    "tur": "tr", "vie": "vi", "ind": "id", "jpn": "ja", "kor": "ko", "cmn": "zh",
    "arb": "ar", "hin": "hi", "ben": "bn", "hun": "hu", "ell": "el", "heb": "he",
    "tha": "th", "dan": "da", "nob": "no", "ron": "ro", "kaz": "kk", "uzn": "uz",
    "kat": "ka", "hye": "hy", "slk": "sk", "slv": "sl", "lit": "lt", "lvs": "lv",
    "ekk": "et", "bod": "bo", "mya": "my", "yue": "zh", "hrv": "hr",
}


@adapter("fineweb2")
def adap_fineweb2(src, i, row):
    """Short documents with an attached instruction task."""
    code = (src.entry.get("config") or "").split("_")[0]
    lang = src.options.get("lang") or LANG3_TO_LANG2.get(code, code)
    text = clean_think(row.get("text") or "").strip()
    if not text:
        return
    share = float(src.options.get("english_share", 0.3))
    kinds = src.options.get("instruction_kinds") or list(INSTRUCTIONS)
    kind_key = src.entry.get("config", "") + ":" + str(row.get("id") or i)
    kind_key = stable_pick(kind_key, kinds)
    name, ilang, instr = instruction_text(kind_key, lang, share,
                                          str(row.get("id") or i))
    doc = text
    out_kind = "translate" if name == "translate" else "chat"
    yield str(row.get("id") or i), {
        "kind": out_kind, "lang": lang if lang != "en" else None,
        "messages": [{"role": "user", "content": instr + "\n\n" + doc}],
        "meta": {"instruction": name, "instruction_lang": ilang}}


# ----------------------------------------------------------------------- code

@adapter("magicoder")
def adap_magicoder(src, i, row):
    """OSS-Instruct: self-contained problem statements seeded by code."""
    prompt = _user_prompt(row.get("problem"))
    if not prompt:
        return
    # `index` is shared by several problems (up to 8 in 30K jobs): the problem's hash makes it one id each
    digest = hashlib.blake2b(prompt.encode("utf-8"), digest_size=6).hexdigest()
    yield f"{row.get('index') if row.get('index') is not None else i}:{digest}", {
        "kind": "code", "lang": "en",
        "messages": [{"role": "user", "content": prompt}],
        "ref": clean_think(row.get("solution") or "") or None}


@adapter("codefeedback")
def adap_codefeedback(src, i, row):
    """Filtered single-turn code instructions; Python deprioritised by quota."""
    prompt = _user_prompt(row.get("query"))
    if not prompt:
        return
    yield str(i), {
        # `lang` here is the programming language, not a human language
        "kind": "code", "lang": "en",
        "messages": [{"role": "user", "content": prompt}],
        "ref": clean_think(row.get("answer") or "") or None,
        "meta": {"programming_language": row.get("lang") or ""}}


CODE_CONTESTS_LANGS = {2: ("C++", "cpp"), 3: ("Python", "python"), 4: ("Java", "java")}


@adapter("code_contests")
def adap_code_contests(src, i, row):
    """Contest problems: statement plus a requested language; some debugging."""
    langs_list = src.options.get("languages") or ["Python", "C++"]
    key = str(row.get("name") or i)
    desc = clean_think(row.get("description") or "").strip()
    if not desc:
        return
    language = stable_pick(key, langs_list)
    public = row.get("public_tests") or {}
    examples = ""
    ins = [t for t in (public.get("input") or []) if isinstance(t, str)]
    outs = [t for t in (public.get("output") or []) if isinstance(t, str)]
    for a, b in zip(ins, outs):
        examples += f"Input:\n{a}\nOutput:\n{b}\n\n"
    # Debugging variants come from incorrect solutions of the same problem, named by their own
    # language (CodeContests: 2 C++, 3 Python 3, 4 Java; Python 2 and unknown are skipped)
    wrong = row.get("incorrect_solutions") or {}
    wsol = [(code, CODE_CONTESTS_LANGS[lang]) for code, lang in
            zip(wrong.get("solution") or [], wrong.get("language") or [])
            if isinstance(code, str) and code.strip() and len(code) <= 8000  # shown whole
            and lang in CODE_CONTESTS_LANGS]
    if wsol:
        bad, (bad_lang, fence) = stable_pick(key + ":bad", wsol)
        yield key + ":debug", {
            "kind": "code", "lang": "en", "effort": "high",
            # problem first: solutions share their template headers, and the dedupe compares openings
            "messages": [{"role": "user", "content":
                          "Problem:\n" + desc + "\n\nThe following " + bad_lang + " program fails on "
                          "this problem. Find the bug and fix it.\n\n```" + fence + "\n" + bad + "\n```"}],
            "ref": None}
    limit = row.get("time_limit")
    secs = f"{limit['seconds'] + limit['nanos'] / 1e9:.1f}s" if isinstance(limit, dict) else ""
    yield key, {
        "kind": "code", "lang": "en", "effort": "high",
        "messages": [{"role": "user", "content":
                      "Solve the following competitive programming problem in " + language + ".\n\n"
                      + desc + ("\n\n" + examples if examples else "")
                      + (f"\n\nTime limit: {secs}" if secs else "")}]}


@adapter("codeforces")
def adap_codeforces(src, i, row):
    """Codeforces statements with MathJax delimiters normalised."""
    parts = [row.get("description") or "", row.get("input_format") or "",
             row.get("output_format") or ""]
    note = row.get("note") or ""
    if row.get("interaction_format"):
        return
    text = "\n\n".join(p for p in parts if p).strip()
    if not text:
        return
    if note:
        text += "\n\nNote:\n" + note
    text = text.replace("$$$", "$")   # normalise MathJax after assembly
    examples = ""
    for ex in row.get("examples") or []:
        if ex.get("input") is not None:
            examples += f"Input:\n{ex.get('input', '')}\nOutput:\n{ex.get('output', '')}\n\n"
    contest = (row.get("contest_id") or "") + (row.get("index") or "")
    key = str(contest or i)
    yield key, {
        "kind": "code", "lang": "en", "effort": "xhigh" if (row.get("rating") or 0) >= 2000 else "high",
        "messages": [{"role": "user", "content": "Solve the following competitive programming problem.\n\n"
                      + text + ("\n\n" + examples if examples else "")}],
        "meta": {"rating": row.get("rating"), "tags": row.get("tags") or []}}


@adapter("taco")
def adap_taco(src, i, row):
    """TACO problems, no images, starter code folded into the statement."""
    if str(row.get("picture_num") or "0") not in ("0", "0.0"):
        return
    question = clean_think(row.get("question") or "").strip()
    if not question:
        return
    starter = (row.get("starter_code") or "").strip()
    prompt = question
    if starter:
        prompt = "Complete the following solution skeleton:\n\n```\n" + starter + "\n```\n\n" + question
    yield str(i), {
        "kind": "code", "lang": "en", "effort": "high",
        "messages": [{"role": "user", "content": prompt}],
        "ref": clean_think(row.get("solutions") or "") or None}


@adapter("rstar")
def adap_rstar(src, i, row):
    """Synthetic RL questions, at most two per seed question."""
    question = _user_prompt(row.get("question"))
    if not question:
        return
    seed = str(row.get("seed_question") or "")[:64]
    src.stats.setdefault("rstar_seeds", {})
    seen = src.stats["rstar_seeds"].setdefault(seed, 0)
    if seen >= 2:
        return
    src.stats["rstar_seeds"][seed] = seen + 1
    yield str(row.get("question_id") or i), {
        "kind": "code", "lang": "en", "effort": "high",
        "messages": [{"role": "user", "content": question}]}


@adapter("text_to_sql")
def adap_text_to_sql(src, i, row):
    """SQL generation with schema context; dialect variants by request."""
    prompt = _user_prompt(row.get("sql_prompt"))
    if not prompt:
        return
    context = (row.get("sql_context") or "").strip()
    dialects = src.options.get("dialects") or ["PostgreSQL"]
    key = str(row.get("id") or i)
    dialect = stable_pick(key, dialects)
    text = prompt
    if context:
        text = prompt + "\n\nSchema:\n\n```sql\n" + context + "\n```"
    text += f"\n\nWrite the query in {dialect} SQL."
    yield key, {
        "kind": "code", "lang": "en",
        "messages": [{"role": "user", "content": text}],
        "ref": clean_think(row.get("sql") or "") or None}


@adapter("commitpackft")
def adap_commitpackft(src, i, row):
    """Commit diffs as edit tasks in varying output formats."""
    old = row.get("old_contents") or ""
    new = row.get("new_contents") or ""
    message = (row.get("subject") or row.get("message") or "").strip()
    lang = (row.get("lang") or "").lower()
    if not old or not new or not message:
        return
    if len(old) > 12000 or len(new) > 12000:
        return
    if lang in ("yaml", "markdown", "json") and src.stats["rows"] % 100 >= 15:
        return
    # Commit messages worth learning from state an intent, not just "fix".
    if len(message.split()) < 2:
        return
    formats = src.options.get("formats") or ["diff", "file", "searchReplace", "applyPatch"]
    fmt = stable_pick(str(row.get("commit") or i), formats)
    key = str(row.get("commit") or i)
    prompt = {
        "diff": "Produce a unified diff of the changes described below.",
        "file": "Produce the complete new file contents described below.",
        "searchReplace": ("Produce SEARCH/REPLACE blocks for the changes described below "
                          "(```python snippets with <<<<<<< SEARCH / ======= / >>>>>>> REPLACE markers)."),
        "applyPatch": ("Produce an apply_patch envelope for the changes described below, "
                       "with *** Begin Patch / *** Update File sections."),
    }[fmt]
    yield key, {
        "kind": "code", "lang": "en",
        "messages": [{"role": "user", "content":
                      prompt + "\n\nFile: " + str(row.get("new_file") or row.get("old_file") or "")
                      + "\n\nCurrent contents:\n\n```\n" + old + "\n```\n\nTask: " + message}],
        "ref": new, "meta": {"format": fmt, "programming_language": lang}}


# ------------------------------------------------------------- math and science

@adapter("numina")
def adap_numina(src, i, row):
    """NuminaMath problems with validity flags applied, forum sources dropped."""
    if str(row.get("problem_is_valid") or "").lower() != "yes":
        return
    source = str(row.get("source") or "")
    if source in ("aops_forum", "amc_aime"):
        return
    prompt = _user_prompt(row.get("problem"))
    if not prompt:
        return
    yield str(i), {
        "kind": "math", "lang": "en",
        "messages": [{"role": "user", "content": prompt}],
        "ref": clean_think(row.get("solution") or "") or None,
        "meta": {"source": source}}


@adapter("gsm8k")
def adap_gsm8k(src, i, row):
    """Grade-school math; the reference keeps its calculator annotations."""
    prompt = _user_prompt(row.get("question"))
    if not prompt:
        return
    yield str(i), {
        "kind": "math", "lang": "en",
        "messages": [{"role": "user", "content": prompt}],
        "ref": row.get("answer") or None}


@adapter("deepmath")
def adap_deepmath(src, i, row):
    """DeepMath problems with difficulty bands for the effort hint."""
    prompt = _user_prompt(row.get("question"))
    if not prompt:
        return
    diff = row.get("difficulty") or 0
    yield str(i), {
        "kind": "math", "lang": "en", "effort": "xhigh" if diff >= 8 else "high",
        "messages": [{"role": "user", "content": prompt}],
        "ref": row.get("final_answer") or None,
        "meta": {"topic": row.get("topic") or "", "difficulty": diff}}


@adapter("webinstruct")
def adap_webinstruct(src, i, row):
    """Web-extracted QA pairs kept as open questions with reference answers."""
    prompt = _user_prompt(row.get("question"))
    if not prompt:
        return
    cat = str(row.get("category") or "").lower()
    kind = "math" if cat.startswith("math") else "science"
    yield str(row.get("id") or i), {
        "kind": kind, "lang": "en",
        "messages": [{"role": "user", "content": prompt}],
        "ref": clean_think(row.get("answer") or "") or None}


OPTION_LINE = re.compile(r"^\s*\(?[A-J]\s*[:.)]\s*\S")
# a stem that points at its options cannot be asked without them
OPTION_REFERENCE = re.compile(r"\b(of the following|following (?:options|choices|statements)|options?|choices?|"
                              r"(?:listed|given) below|statements? (?:above|below))\b", re.IGNORECASE)


def strip_trailing_options(text: str) -> str | None:
    """The question without the labelled options (two or more `A: ...` lines) that end
    it, or None when it does not end with options."""
    lines = text.rstrip().split("\n")
    end, options = len(lines), 0
    while end > 0 and (OPTION_LINE.match(lines[end - 1]) or not lines[end - 1].strip()):
        end -= 1
        options += bool(lines[end].strip())
    stem = "\n".join(lines[:end]).strip()
    return stem if options >= 2 and stem else None


@adapter("openscience")
def adap_openscience(src, i, row):
    """OpenScience MCQs; a share of prompts has its options removed."""
    text = clean_think(row.get("input") or "").strip()
    if not text:
        return
    # The options are labelled lines at the end. A drawn share (2/3 per the registry) is
    # asked without them, unless the question points at them ("which of the following").
    strip_options = _draw_english(str(i), float(src.options.get("strip_share", 0.66)))
    ref = clean_think(row.get("output") or "")
    stem = strip_trailing_options(text) if strip_options else None
    stripped = bool(stem) and not OPTION_REFERENCE.search(stem)
    if stripped:
        text = stem
    else:
        # The reference solution reasons first; the answer is \boxed{X} at the end.
        m = re.search(r"\\boxed\{([A-D])\}", ref)
        if m:
            ref = m.group(1)
        else:
            m2 = re.match(r"[A-D]", ref)
            ref = m2.group(0) if m2 else ref
    yield str(i), {
        "kind": "science", "lang": "en",
        "messages": [{"role": "user", "content": text}],
        "ref": None if stripped else (ref or None)}


@adapter("medmcqa")
def adap_medmcqa(src, i, row):
    """Medical MCQs with their choices; the reference stays for filtering."""
    q = _user_prompt(row.get("question"))
    if not q:
        return
    pairs = [row.get(k) for k in ("opa", "opb", "opc", "opd")]
    letters = "ABCD"
    cop = row.get("cop")
    ref = letters[cop] if isinstance(cop, int) and 0 <= cop < 4 else None
    opts = "\n".join(f"{l}. {o}" for l, o in zip(letters, pairs) if isinstance(o, str))
    yield str(row.get("id") or i), {
        "kind": "science", "lang": "en",
        "messages": [{"role": "user", "content": q + "\n\n" + opts}],
        "ref": ref}


@adapter("synlogic")
def adap_synlogic(src, i, row):
    """Logic puzzles with the RL answer-format preamble stripped."""
    prompt_list = row.get("prompt") or []
    texts = [p.get("content") for p in prompt_list if isinstance(p, dict)]
    if not texts:
        return
    text = clean_think(texts[-1]).strip()
    # Strip the RL answer-format preamble wherever it appears.
    text = re.sub(r"(?i)\s*(?:response format|final answer)\s*:[^.!\n]*[.!](?=\s|$)",
                  "", text).strip()
    if not text:
        return
    answer = (row.get("reward_model") or {}).get("answer") or None
    yield str(i), {
        "kind": "science", "lang": "en", "effort": "medium",
        "messages": [{"role": "user", "content": text}],
        "ref": clean_think(answer) if isinstance(answer, str) else None}


@adapter("exams")
def adap_exams(src, i, row):
    """Multilingual school exams, prompts only (no answer keys to train on)."""
    question = row.get("question") or {}
    stem = question.get("stem") if isinstance(question, dict) else None
    stem = _user_prompt(stem)
    if not stem:
        return
    info = row.get("info") or {}
    lang = LANG_NAME_TO_CODE.get(str(info.get("language") or "").lower())
    q = stem
    choices = question.get("choices") or {}
    texts = choices.get("text") if isinstance(choices, dict) else None
    if texts:
        labels = choices.get("label") or list("ABCD")
        q = stem + "\n" + "\n".join(f"{l}. {t}" for l, t in zip(labels, texts))
    yield str(row.get("id") or i), {
        "kind": "science", "lang": lang,
        "messages": [{"role": "user", "content": q}],
        "ref": row.get("answerKey") or None,
        "meta": {"subject": info.get("subject"), "grade": info.get("grade")}}


# --------------------------------------------------- instruction following, safety

@adapter("rlvr_ifeval")
def adap_rlvr_ifeval(src, i, row):
    """Constraint prompts; the verifier spec travels only in `ref`."""
    msgs = row.get("messages") or []
    prompt = None
    for m in msgs:
        if m.get("role") == "user":
            prompt = m.get("content")
            break
    prompt = _user_prompt(prompt)
    if not prompt:
        return
    yield str(i), {
        "kind": "if", "lang": "en",
        "messages": [{"role": "user", "content": prompt}],
        "ref": row.get("ground_truth") or None,
        "meta": {"constraint": row.get("constraint") or "",
                 "constraint_type": row.get("constraint_type") or ""}}


@adapter("aya_redteaming")
def adap_aya_redteaming(src, i, row):
    """Harmful prompts as safety jobs; the explanation is never packed."""
    prompt = _user_prompt(row.get("prompt"))
    if not prompt:
        return
    lang = LANG_NAME_TO_CODE.get(str(row.get("language") or "").lower())
    yield str(i), {
        "kind": "safety", "lang": lang,
        "messages": [{"role": "user", "content": prompt}],
        "meta": {"harm_category": row.get("harm_category") or "",
                 "global_or_local": row.get("global_or_local") or ""}}


@adapter("or_bench")
def adap_or_bench(src, i, row):
    """Over-refusal benchmark prompts, category kept as metadata."""
    prompt = _user_prompt(row.get("prompt"))
    if not prompt:
        return
    yield str(i), {
        "kind": "safety", "lang": "en",
        "messages": [{"role": "user", "content": prompt}],
        "meta": {"category": row.get("category") or ""}}


# ------------------------------------------------------------------- tool use

def _native_tools(row_tools) -> list | None:
    """Parse an OpenAI-format tool list (string or list), drop unusable ones. Bare function
    definitions ({"name", "description", "parameters"}, as some traces store them) are wrapped."""
    tools = maybe_json(row_tools)
    if not isinstance(tools, list) or not tools:
        return None
    out = []
    for t in tools:
        if not isinstance(t, dict) or t.get("type") not in (None, "function"):
            continue
        if isinstance(t.get("function"), dict):
            if t["function"].get("name"):
                out.append(t)
        elif isinstance(t.get("name"), str) and t["name"]:
            out.append({"type": "function", "function": {k: v for k, v in t.items() if k != "type"}})
    return out or None


def _json_type(value) -> str:
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return "string"


def _tools_from_calls(msgs: list) -> list | None:
    """Minimal definitions for a run that makes native calls but ships no tool list: each tool's
    name and the arguments its calls use, with their JSON types. Nothing else is made up."""
    props: dict = {}
    for m in msgs:
        for call in m.get("tool_calls") or []:
            fn = (call or {}).get("function") or {}
            name = fn.get("name")
            if not name:
                continue
            args = maybe_json(fn.get("arguments")) if isinstance(fn.get("arguments"), str) else fn.get("arguments")
            seen = props.setdefault(name, {})
            for key, value in (args.items() if isinstance(args, dict) else ()):
                seen.setdefault(key, {"type": _json_type(value)})
    return [{"type": "function", "function": {"name": name, "parameters": {"type": "object", "properties": p}}}
            for name, p in props.items()] or None


def _tool_names(tools) -> set:
    names = set()
    for t in tools or []:
        fn = t.get("function") or t
        if isinstance(fn, dict) and fn.get("name"):
            names.add(fn["name"])
    return names


def _drop_calls_to_undefined(msgs: list, tools) -> list:
    """Remove tool calls (and their results) whose tool is not defined."""
    defined = _tool_names(tools)
    out = []
    dropped_ids = set()
    drop_results = False  # the results right after a turn whose calls were all dropped
    for m in msgs:
        calls = m.get("tool_calls") or []
        if calls:
            keep = [c for c in calls
                    if isinstance(c, dict) and (c.get("function") or {}).get("name") in defined]
            dropped_ids.update(c.get("id") for c in calls
                               if isinstance(c, dict) and c not in keep and c.get("id") is not None)
            drop_results = not keep
            m = {**m, "tool_calls": keep} if keep else {k: v for k, v in m.items() if k != "tool_calls"}
        elif m.get("role") != "tool":
            drop_results = False
        if m.get("role") == "tool" and (drop_results or m.get("tool_call_id") in dropped_ids):
            continue
        c = m.get("content")
        if m.get("role") == "assistant" and not m.get("tool_calls") and (
                c is None or (isinstance(c, str) and not c.strip())):
            continue
        out.append(m)
    return out


def _clean_tool_messages(msgs) -> list:
    """Normalize roles and strip reasoning from a tool conversation."""
    out = []
    for m in msgs:
        role = m.get("role") or m.get("from") or ""
        role = {"human": "user", "gpt": "assistant", "ai": "assistant",
                "ipython": "tool", "observation": "tool"}.get(role, role)
        if role not in ROLES:
            return []
        body = m.get("content")
        if body is None:
            body = m.get("value")
        if isinstance(body, str):
            body = clean_think(body)
        if role in ("user", "tool") and isinstance(body, str) and not body.strip():
            continue
        msg = {"role": role, "content": body}
        if m.get("tool_calls"):
            msg["tool_calls"] = m["tool_calls"]
        if m.get("tool_call_id"):
            msg["tool_call_id"] = m["tool_call_id"]
        elif isinstance(m.get("tool_call_ids"), list) and len(m["tool_call_ids"]) == 1 and m["tool_call_ids"][0]:
            msg["tool_call_id"] = m["tool_call_ids"][0]
        if m.get("name"):
            msg["name"] = m["name"]
        out.append(msg)
    return out


def _loose_obj(value):
    """A dict from JSON or from a Python literal (some sources store repr() output)."""
    obj = maybe_json(value)
    if isinstance(obj, dict) or not isinstance(value, str):
        return obj
    import ast
    try:
        obj = ast.literal_eval(value)
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        return None
    return obj if isinstance(obj, dict) else None


@adapter("toucan")
def adap_toucan(src, i, row):
    """The question alone (the teacher decides whether to call a tool), and a cut right after
    the first batch of tool results.

    Toucan stores messages and tools as JSON strings, with separate tool_call and
    tool_response turns (bodies are Python literals) that are rebuilt into OpenAI-style
    assistant tool calls and tool results.
    """
    msgs = maybe_json(row.get("messages"))
    tools = _native_tools(row.get("tools"))
    if not isinstance(msgs, list) or not tools:
        return
    key = str(row.get("uuid") or i)
    conv, open_calls = [], []
    for m in msgs:
        if not isinstance(m, dict):
            return
        role, body = m.get("role"), m.get("content")
        if role in ("user", "system"):
            conv.append({"role": role, "content": clean_think(str(body or ""))})
        elif role == "assistant":
            conv.append({"role": "assistant", "content": clean_think(str(body or ""))})
        elif role == "tool_call":
            spec = _loose_obj(body)
            if not isinstance(spec, dict) or not spec.get("name"):
                return
            args = spec.get("arguments")
            call = {"id": f"call_{len(open_calls)}_{len(conv)}", "type": "function",
                    "function": {"name": str(spec["name"]),
                                 "arguments": args if isinstance(args, str) else json.dumps(args or {})}}
            last = conv[-1] if conv else None
            if last is not None and last["role"] == "assistant":
                last.setdefault("tool_calls", []).append(call)
                if not last["content"]:
                    last["content"] = None
            else:
                conv.append({"role": "assistant", "content": None, "tool_calls": [call]})
            open_calls.append(call)
        elif role == "tool_response":
            if not open_calls:
                return
            call = open_calls.pop(0)
            conv.append({"role": "tool", "content": clean_think(str(body or "")),
                         "tool_call_id": call["id"], "name": call["function"]["name"]})
        else:
            return
    conv = _drop_calls_to_undefined(conv, tools)
    first_ai = next((k for k, m in enumerate(conv) if m["role"] == "assistant"), None)
    if not first_ai or conv[first_ai - 1]["role"] != "user":
        return
    yield key + ":single", {"kind": "tool", "lang": None, "job": "single", "tools": tools,
                            "messages": conv[:first_ai]}
    k = first_ai
    if conv[k].get("tool_calls"):
        k += 1
        while k < len(conv) and conv[k]["role"] == "tool":
            k += 1
        if k > first_ai + 1:
            yield key + ":cut", {"kind": "tool", "lang": None, "job": "agentcut", "tools": tools,
                                 "messages": conv[:k]}


@adapter("nemotron_agentic")
def adap_nemotron_agentic(src, i, row):
    """Nemotron agentic SFT: all segments as agentcut views of one conversation.

    Only cuts ending right before an assistant turn are useful; the final
    assistant answer of each segment stays out of the prompt.
    """
    msgs = row.get("messages") or []
    tools = _native_tools(row.get("tools"))
    conv = _clean_tool_messages(msgs)
    conv = _drop_calls_to_undefined(conv, tools)
    if not conv or conv[-1]["role"] != "assistant":
        return
    prompt = conv[:-1]
    if not prompt or prompt[-1]["role"] == "assistant":
        return
    yield str(row.get("uuid") or i), {
        "kind": "tool", "lang": "en", "job": "agentcut", "tools": tools,
        "messages": prompt}


@adapter("when2call")
def adap_when2call(src, i, row):
    """When2Call SFT: the last assistant turn is the teacher's target."""
    tools = [_t for _t in (maybe_json(t) for t in (row.get("tools") or [])) if isinstance(_t, dict)]
    tools = [{"type": "function", "function": t} if "function" not in t else t for t in tools]
    tools = _native_tools(tools if tools else None)
    conv = _clean_tool_messages(row.get("messages") or [])
    conv = _drop_calls_to_undefined(conv, tools)
    if not conv or conv[-1]["role"] != "assistant":
        return
    yield str(i), {
        "kind": "tool", "lang": "en", "job": "agentcut", "tools": tools,
        "messages": conv[:-1]}


# ------------------------------------------------------------- agent harnesses

def _agent_cuts(src, key, conv, tools, bands=(0.25, 0.55, 0.85), max_cuts=2,
                skip_think=True):
    """Cuts of a run at early/middle/late observations (agentcut jobs).

    An observation is a tool result, or a user turn right after an assistant turn (the text
    protocols of SWE-agent, mini-SWE-agent and Terminus put command output in user turns).
    A cut never splits a batch of parallel tool results, so the teacher's turn comes next.
    """
    obs = [k for k, m in enumerate(conv)
           if (m["role"] == "tool" or (m["role"] == "user" and k > 0 and conv[k - 1]["role"] == "assistant"))
           and not (k + 1 < len(conv) and conv[k + 1]["role"] == "tool")]
    if not obs:
        return
    chosen = []
    for b in bands:
        target = min(int(len(conv) * b), len(conv) - 1)
        k = min(obs, key=lambda o: abs(o - target))
        if k not in chosen:
            chosen.append(k)
    for n, k in enumerate(chosen[:max_cuts]):
        yield f"{key}:cut{n}", {
            "kind": "agent", "lang": None, "job": "agentcut", "tools": tools,
            "messages": [m for m in conv[:k + 1]]}


@adapter("swe_smith")
def adap_swe_smith(src, i, row):
    """SWE-agent style runs (and OpenHands runs stored as `trajectory`); text protocols kept
    verbatim, one run per id, runs on the SWE-bench repositories dropped."""
    msgs = maybe_json(row.get("messages") if row.get("messages") is not None else row.get("trajectory"))
    if not isinstance(msgs, list) or on_eval_repo(row):
        return
    id_key = str(row.get("traj_id") or row.get("instance_id") or i)
    src.stats.setdefault("runs", set())
    if id_key in src.stats["runs"]:
        return
    src.stats["runs"].add(id_key)
    conv = _clean_tool_messages(msgs)
    tools = _native_tools(row.get("tools"))
    if tools:
        conv = _drop_calls_to_undefined(conv, tools)
    else:  # the tool split ships no definitions: the teacher still gets the tools the run uses
        tools = _tools_from_calls(conv)
    if len(conv) < 4:
        return
    yield from _agent_cuts(src, id_key, conv, tools)


@adapter("muse_swe_gym")
def adap_muse_swe_gym(src, i, row):
    """The teacher's own SWE-Gym trajectories, one to two cuts each."""
    conv = _clean_tool_messages(row.get("messages") or [])
    tools = _native_tools(row.get("tools"))
    conv = _drop_calls_to_undefined(conv, tools)
    if len(conv) < 4:
        return
    yield from _agent_cuts(src, str(row.get("id") or i), conv, tools)


@adapter("terminal_pivot")
def adap_terminal_pivot(src, i, row):
    """Terminal pivot samples; expected answers never become targets."""
    rcp = row.get("responses_create_params") or {}
    inp = rcp.get("input") or []
    conv = []
    for m in inp:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        body = m.get("content")
        if role in ("user", "assistant"):
            conv.append({"role": role, "content": clean_think(str(body or ""))})
    if not conv:
        return
    # A pivot sample is the conversation before the model's next command;
    # prompt ends on a user/observation, never mid-assistant.
    while conv and conv[-1]["role"] == "assistant":
        conv.pop()
    if not conv:
        return
    yield str(row.get("uuid") or i), {
        "kind": "agent", "lang": None, "job": "agentcut",
        "messages": conv}


@adapter("hermes_traces")
def adap_hermes_traces(src, i, row):
    """Function-calling traces in the Hermes format (calls written as <tool_call> text, results
    wrapped in <tool_response>), rebuilt into the native calls and results the teacher's chat
    template renders, with the XML tool instructions taken out of the system prompt; two cuts
    each. A trace that cannot be rebuilt faithfully is dropped."""
    gen = _generator()
    tools = _native_tools(row.get("tools")) or _native_tools(gen._extract_xml_tools(row)) or []
    native = gen.normalize_trajectory(row)
    if not native:
        return
    conv = _clean_tool_messages(native)
    conv = _drop_calls_to_undefined(conv, tools or None)
    if len(conv) < 4:
        return
    yield from _agent_cuts(src, str(row.get("id") or i), conv, tools or None)


@adapter("agent_trove")
def adap_agent_trove(src, i, row):
    """Verified runs from a mix of harnesses; StackExchange variants dropped."""
    original = str(row.get("original_source") or "")
    if original.lower() in ("stackexchange", "stackoverflow", "stack_exchange"):
        return
    msgs = row.get("conversations") or []
    run = str(row.get("trial_name") or row.get("run_id") or i)  # run_id names a whole batch
    conv = _clean_tool_messages(msgs)
    if len(conv) < 4:
        return
    # each episode row is a prefix of its run: keep the first one seen (the scan is shuffled)
    src.stats.setdefault("runs", set())
    if run in src.stats["runs"]:
        return
    src.stats["runs"].add(run)
    yield from _agent_cuts(src, run, conv, None)


@adapter("mini_coder")
def adap_mini_coder(src, i, row):
    """Verified mini-coder runs, patched tasks only."""
    if row.get("verified") is False or on_eval_repo(row):
        return
    msgs = row.get("messages") or []
    conv = _clean_tool_messages(msgs)
    if len(conv) < 4:
        return
    yield from _agent_cuts(src, str(row.get("instance_id") or i), conv, None)


@adapter("jupyter_agent")
def adap_jupyter_agent(src, i, row):
    """Notebook agent runs on the e2b executor, non-thinking traces only."""
    if str(row.get("executor_type") or "").lower() != "e2b":
        return
    msgs = row.get("messages") or []
    conv = _clean_tool_messages(msgs)
    conv = _drop_calls_to_undefined(conv, _native_tools(row.get("tools")))
    if len(conv) < 4:
        return
    yield from _agent_cuts(src, str(row.get("id") or i), conv,
                           _native_tools(row.get("tools")))


# ------------------------------------------------------- long context, self, persona

@adapter("longcite")
def adap_longcite(src, i, row):
    """Long-document QA; the citation instruction stays in half the prompts."""
    prompt = clean_think(row.get("prompt") or "").strip()
    response = clean_think(row.get("response") or "")
    if not prompt:
        return
    if src.stats["rows"] % 2:
        # The dataset instruction is the whole paragraph before the document;
        # strip it from half the jobs so the citation format is not
        # boilerplate-trained. The document is delimited by [Document Start].
        cut = prompt.find("[Document Start]")
        if cut > 0:
            prompt = prompt[cut:].strip()
        else:
            prompt = prompt.split("\n\n", 1)[-1].strip()
    yield str(i), {
        "kind": "long", "lang": None,
        "messages": [{"role": "user", "content": prompt}],
        "ref": response or None}


@adapter("longwriter")
def adap_longwriter(src, i, row):
    """Long-form writing requests with a very high output cap."""
    msgs = row.get("messages") or []
    prompt = None
    for m in msgs:
        if m.get("role") == "user":
            prompt = parts_text(m.get("content"))
            break
    prompt = _user_prompt(prompt)
    if not prompt:
        return
    yield str(i), {
        "kind": "longwrite", "lang": "en", "max_new": 32768,
        "messages": [{"role": "user", "content": prompt}]}


@adapter("long_transduction")
def adap_long_transduction(src, i, row):
    """Synthetic transduction tasks; ref kept for filtering only."""
    msgs = row.get("messages") or []
    conv = _clean_tool_messages(msgs)
    if len(conv) < 2:
        return
    last = conv[-1]
    if last["role"] != "assistant":
        return
    ref = last.get("content") if isinstance(last.get("content"), str) else None
    job = {"kind": "long", "lang": None, "job": "agentcut", "messages": conv[:-1], "ref": ref}
    if ref:
        # The answer rewrites a long input, so it runs about as long as the reference
        # (69K characters on average): size the output cap from it, with room to
        # reason, instead of the effort caps, which would cut most answers off.
        job["max_new"] = min(32768, max(8192, len(ref) // 3 + 4096))
    yield str((row.get("metadata") or {}).get("uuid") or i), job


def _text_window(text: str, words: list, first: int, size: int) -> str:
    """`size` words of `text` from word `first` (their spans, one per run of non-space), sliced from the
    text itself so line breaks survive, then moved in to a paragraph break (or failing that a line
    break) when one lies within a tenth of the window from either end."""
    start, end = words[first][0], words[first + size - 1][1]
    slack = (end - start) // 10
    for sep in ("\n\n", "\n"):
        a = text.find(sep, start, start + slack)
        if a != -1:
            start = a + len(sep)
            break
    for sep in ("\n\n", "\n"):
        b = text.rfind(sep, end - slack, end)
        if b != -1:
            end = b
            break
    return text[start:end].strip()


@adapter("gutenberg")
def adap_gutenberg(src, i, row):
    """Public-domain books as doctask windows of 8k-64k words."""
    text = clean_think(row.get("text") or "")
    md = row.get("metadata") or {}
    title = str(md.get("title") or "")
    # Strip the Project Gutenberg licence header and trailing boilerplate.
    text = re.sub(r"\A.*?(?:\*{3}\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK|START OF THE PROJECT GUTENBERG EBOOK)[^\n]*\n?",
                 "", text, count=1, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"(?:\*{3}\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK|END OF THE PROJECT GUTENBERG EBOOK).*\Z",
                 "", text, count=1, flags=re.IGNORECASE | re.DOTALL)
    text = text.replace("\r\n", "\n")
    words = [m.span() for m in re.finditer(r"\S+", text)]
    if len(words) < 8000:
        return
    band = int(hashlib.blake2b((str(i) + title).encode(), digest_size=4).hexdigest(), 16) % 29
    size = min(8000 + 2000 * band, 64000, len(words))
    if len(words) > size:
        # A window of `size` words at a deterministic offset, sliced from the text itself so line
        # breaks survive, then moved in to paragraph breaks when one is within a tenth of it.
        target = (int(hashlib.blake2b((str(i) + ":s").encode(), digest_size=4).hexdigest(), 16)
                  * 7919) % (len(words) - size)
        head = _text_window(text, words, target, size)
    else:
        head = text.strip()
    yield str(i), {
        "kind": "doctask", "lang": "en", "job": "doctask", "doc": head,
        "messages": [], "meta": {"title": title}}


@adapter("finepdfs")
def adap_finepdfs(src, i, row):
    """Educational PDF text as doctask windows; OCR junk filtered."""
    text = clean_think(row.get("text") or "").strip()
    if len(text) < 3000:
        return
    if text.count("\ufffd") > 4:
        return
    if sum(c.isalnum() for c in text) / len(text) < 0.55:
        return
    text = text.replace("\r\n", "\n")
    words = [m.span() for m in re.finditer(r"\S+", text)]
    if len(words) < 400:
        return
    size = min(len(words), 8000)
    start = (int(hashlib.blake2b(str(row.get("id") or i).encode(),
                                 digest_size=4).hexdigest(), 16) * 7919) % max(1, len(words) - size)
    doc = _text_window(text, words, start, size) if size < len(words) else text
    lang = str(row.get("language") or (row.get("page_average_lid") or "eng_Latn")).split("_")[0]
    lang = LANG3_TO_LANG2.get(lang, lang) if lang != "eng" else "eng"
    yield str(row.get("id") or i), {
        "kind": "doctask", "lang": None if lang == "eng" else lang,
        "job": "doctask", "doc": doc, "messages": []}


# ---------------------------------------------------------------------- images

def prep_image(data: bytes, *, max_side=2048):
    """(sha256, extension, bytes) of the image as stored, or None if it does not decode.

    PNG and JPEG files no longer than `max_side` are kept byte for byte; others
    are scaled down (aspect kept) and stored as PNG. The server's projector does
    its own resizing, so no padding or grid snapping happens here. The hash is
    of the stored bytes, which is what the generator and trainer load."""
    import io

    from PIL import Image
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except Exception:  # noqa: BLE001 - an undecodable image just drops the row
        return None
    fmt = (img.format or "").upper()
    if fmt in ("PNG", "JPEG") and max(img.size) <= max_side:
        blob, ext = data, "png" if fmt == "PNG" else "jpg"
    else:
        img = img.convert("RGB")
        scale = min(1.0, max_side / max(img.size))
        if scale < 1.0:
            img = img.resize((max(1, round(img.width * scale)), max(1, round(img.height * scale))),
                             Image.LANCZOS)
        out = io.BytesIO()
        img.save(out, format="PNG", optimize=True)
        blob, ext = out.getvalue(), "png"
    return hashlib.sha256(blob).hexdigest(), ext, blob


def _image_bytes(image) -> bytes | None:
    """Raw bytes of a datasets image cell ({bytes, path} or a string).

    JSONL fixtures carry the bytes field base64-encoded (real datasets cells
    hold raw bytes); both decode here.
    """
    if isinstance(image, dict):
        blob = image.get("bytes")
        if isinstance(blob, (bytes, bytearray)):
            return bytes(blob)
        if isinstance(blob, str) and blob:
            try:
                import base64
                return base64.b64decode(blob, validate=True)
            except Exception:  # noqa: BLE001 - one bad image must not kill the source
                return None
        path = image.get("path") or ""
        if path.startswith(("http://", "https://")):
            try:
                import urllib.request
                with urllib.request.urlopen(path, timeout=30) as r:
                    return r.read()
            except Exception:  # noqa: BLE001 - one bad image must not kill the source
                return None
    if isinstance(image, (bytes, bytearray)):
        return bytes(image)
    if hasattr(image, "save"):  # an already decoded PIL image
        out = io.BytesIO()
        try:
            image.save(out, format=image.format or "PNG")
        except Exception:  # noqa: BLE001 - one bad image must not kill the source
            return None
        return out.getvalue()
    return None


@adapter("cosyn")
def adap_cosyn(src, i, row):
    """One question per chart/document/math/table/diagram image.

    Each image is fetched once, padded to a square and written under
    packs/images/<sha256>.png; the job references it by that hash.
    """
    qa = row.get("qa_pairs") or {}
    questions = qa.get("question") or []
    answers = qa.get("answer") or []
    usable = [k for k, q in enumerate(questions) if isinstance(q, str) and q.strip()]
    if not usable:
        return
    # one question per image, chosen by a stable hash; the near-universal title question
    # only when the image has no other
    rich = [k for k in usable if "title" not in questions[k].lower()] or usable
    pick = stable_pick(f"cosyn:{row.get('id') or i}", rich)
    data = _image_bytes(row.get("image"))
    if data is None:
        return
    prepped = prep_image(data)
    if prepped is None:
        return
    sha, ext, blob = prepped
    ref = clean_think(answers[pick]) if pick < len(answers) and isinstance(answers[pick], str) else None
    meta = row.get("metadata") or {}
    q = questions[pick].strip()
    yield str(row.get("id") or i), {
        "kind": "image", "lang": "en", "job": "image",
        "messages": [{"role": "user", "content": [
            {"type": "image", "sha256": sha},
            {"type": "text", "text": q}]}],
        "images": [sha], "ref": ref or None, "_blobs": {f"{sha}.{ext}": blob},
        "meta": {"figure_type": meta.get("figure_type") or ""}}


# ------------------------------------------------------ self-made and personas

@adapter("self")
def adap_self(src, i, row):
    """Synthetic source: the quota is the count. The generator draws the system
    prompt (a domain and a language) and samples the user turn from the teacher."""
    yield str(i), {"kind": "self", "lang": None, "job": "self", "messages": []}


PERSONA_TOPICS = (
    "planning a wedding on a budget", "switching careers into tech",
    "training for a first marathon", "learning a language as an adult",
    "starting a small food business", "renovating an old apartment",
    "managing chronic back pain", "homeschooling teenagers",
    "emigrating with a family", "retiring early on savings",
    "writing a first novel", "growing vegetables in a city",
    "handling a difficult neighbor", "getting out of debt",
    "buying a used car without being cheated", "preparing a tax return alone",
    "dealing with workplace burnout", "adopting a rescue dog",
    "planning an accessible trip for a parent", "organizing a community event",
)


@adapter("persona")
def adap_persona(src, i, row):
    """Persona text plus a topic; the persona instruction stays out of the row."""
    persona = (row.get("persona") or row.get("professional_persona") or "").strip()
    if not persona:
        return
    lang = src.entry.get("lang") or src.options.get("lang") or "en"
    topic = stable_pick(str(row.get("uuid") or i), PERSONA_TOPICS)
    yield str(row.get("uuid") or i), {
        "kind": "persona", "lang": lang, "job": "persona", "persona": persona,
        "messages": [], "meta": {"topic": topic}}


# ------------------------------------------------------------------- registry

def load_registry(path: str) -> list[dict]:
    import yaml
    with open(path, encoding="utf-8") as f:
        doc = yaml.safe_load(f) or {}
    sources = doc.get("sources")
    if not isinstance(sources, list):
        raise SystemExit(f"{path}: expected a top-level 'sources' list")
    for entry in sources:
        for key in ("name", "adapter"):
            if not entry.get(key):
                raise SystemExit(f"{path}: source entry missing '{key}': {entry}")
        if entry["adapter"] not in ADAPTERS:
            raise SystemExit(f"{path}: unknown adapter '{entry['adapter']}' "
                             f"for source '{entry['name']}'")
        q = entry.get("quota")
        if entry.get("enabled", True) and (isinstance(q, bool) or not isinstance(q, int) or q <= 0):
            # a missing or zero quota would silently keep no jobs
            raise SystemExit(f"{path}: source '{entry['name']}' needs a positive integer quota")
    return sources


# ------------------------------------------------------------------ build

def _decontamination_texts(specs, fixture_dir=None):
    """Streamed eval prompts; a fixture dir replaces network reads in tests.

    In fixture mode only the specs that have a local file contribute; the
    remaining eval sets are skipped so builds stay fully offline.
    """
    for spec in specs:
        parts = spec.split("|")
        if len(parts) < 4:
            continue
        dataset, config, split, field = parts[0], parts[1], parts[2], parts[3]
        if fixture_dir:
            path = os.path.join(fixture_dir, dataset.replace("/", "__") + ".jsonl")
            if not os.path.isfile(path):
                continue
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    text = json.loads(line).get(field)
                    if isinstance(text, str):
                        yield text
            continue
        try:
            from datasets import load_dataset
            kwargs = {"streaming": True, "split": split}
            if config:
                kwargs["name"] = config
            for row in load_dataset(dataset, **kwargs):
                text = row.get(field) if isinstance(row, dict) else None
                if isinstance(text, str):
                    yield text
        except Exception as e:  # noqa: BLE001 - eval sets must never break a build
            print(f"decontamination set {dataset} unavailable: {e}", file=sys.stderr)
            continue


# A reference answer is for cheap answer checks (a number, a letter, a constraint spec); a
# recorded essay or agent continuation checks nothing and only adds weight to the packs.
REF_MAX_CHARS = 4000


def ref_size(ref) -> int:
    return len(ref) if isinstance(ref, str) else len(json.dumps(ref, ensure_ascii=False))


def _finish(job: dict) -> dict:
    """Trim the job to the pack schema before writing it out."""
    out = {"id": job["id"], "source": job["source"], "licence": job.get("licence", ""),
           "kind": job["kind"], "lang": job.get("lang"), "job": job["job"]}
    if job["job"] == "chain":
        out["turns"] = job["turns"]
    if job.get("messages") is not None:
        out["messages"] = job["messages"]
    if job.get("tools") is not None:
        out["tools"] = job["tools"]
    if job.get("images") is not None:
        out["images"] = job["images"]
    if job.get("_blobs"):
        out["_blobs"] = job["_blobs"]  # image files; written for kept jobs only, then dropped
    for key in ("effort", "max_new", "samples", "doc", "persona"):
        if job.get(key) is not None:
            out[key] = job[key]
    if job.get("ref") is not None and ref_size(job["ref"]) <= REF_MAX_CHARS:
        out["ref"] = job["ref"]
    if job.get("meta"):
        out["meta"] = job["meta"]
    return out


def build_source(entry: dict, scale: float, seed, contam: Contaminator,
                 out_dir: str) -> tuple:
    """Run one source end-to-end; errors are recorded, never raised.

    De-duplication is per source here (row order is fixed, so it is
    deterministic under threads); the build merges across sources after.
    """
    src = Source(entry, scale, seed)
    summary = {"name": src.name, "hf": entry.get("hf"), "kind": src.kind,
               "kind_counts": {}, "lang": {}, "error": None,
               "kept": 0, "rows_seen": 0, "revision": "", "licence": src.licence}
    if not src.fixture:
        summary["revision"] = dataset_revision(entry["hf"]) if entry.get("hf") else ""
    try:
        dedupe, ids = Dedupe(), set()
        for index, row in src.stream():
            for job in src.jobs(index, row):
                if not src.passes(job):
                    src.stats["filtered"] += 1
                    continue
                if job["id"] in ids or dedupe.seen(job_text(job),
                                                   use_prefix=prefix_dedupe(job) and src.prefix_dedupe):
                    src.stats["dupe"] += 1
                    continue
                if contam.hit(job):
                    src.stats["contaminated"] += 1
                    continue
                group = "chains" if job["job"] == "chain" and "chains" in src.quota.caps else "jobs"
                if src.quota.add(group, job.get("lang") or "", _finish(job)):
                    src.stats["kept"] += 1
                    ids.add(job["id"])
                else:
                    src.stats["quota_full_skips"] += 1
    except Exception as e:  # noqa: BLE001 - one broken source must not stop the build
        summary["error"] = f"{type(e).__name__}: {e}"
        summary["traceback"] = traceback.format_exc(limit=6)
    summary["kept"] = src.quota.total()
    summary["rows_seen"] = src.stats["rows"]
    summary["stats"] = {k: v for k, v in src.stats.items()
                        if isinstance(v, (int, str)) and k != "error"}
    st = summary["stats"]
    print(f"{src.name}: {summary['rows_seen']} rows, {summary['kept']} jobs kept, "
          f"{st.get('filtered', 0)} filtered, {st.get('dupe', 0)} dupes, {st.get('contaminated', 0)} contaminated"
          + (f", ERROR {summary['error']}" if summary["error"] else ""), file=sys.stderr, flush=True)
    return src, summary


def write_packs(out_dir: str, name: str, jobs: list[dict]) -> str:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{name}.jsonl.gz")
    tmp = path + ".tmp"
    # mtime 0 and no file name in the gzip header: the same jobs give the same bytes
    with open(tmp, "wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as gz, \
            io.TextIOWrapper(gz, encoding="utf-8", newline="\n") as f:
        for job in jobs:
            f.write(json.dumps(job, ensure_ascii=False) + "\n")
    os.replace(tmp, path)
    return path


def write_manifest(out_dir: str, manifest: dict):
    path = os.path.join(out_dir, "MANIFEST.json")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def write_attribution(out_dir: str, sources: list[dict]):
    lines = ["# Dataset attribution", "",
             "Every pack file is built from the open datasets listed below.",
             "Licences are the identifiers each dataset declares for itself.", ""]
    for entry in sources:
        url = entry.get("url") or (source_url(entry["hf"]) if entry.get("hf") else "")
        lines.append(f"- {entry['name']}: {url} — {entry.get('licence', '')}")
    lines.append("")
    path = os.path.join(out_dir, "ATTRIBUTION.md")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines))
    os.replace(tmp, path)


def _builder_sha() -> str:
    """This file and the generator module the Hermes adapter borrows from."""
    h = hashlib.sha256()
    for path in (__file__, os.path.join(os.path.dirname(os.path.abspath(__file__)), "generate_selfdata.py")):
        with open(path, "rb") as f:
            h.update(f.read())
    return h.hexdigest()


def _cache_key(entry: dict, scale, seed) -> str:
    """Everything a source's jobs depend on: its entry, scale, seed, the eval sets and this file."""
    blob = json.dumps({"entry": entry, "scale": scale, "seed": seed,
                       "decontaminate": list(DEFAULT_DECONTAMINATE),
                       "builder": _builder_sha()},
                      sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:20]


def _cached_source(entry: dict, scale, seed, contam, out_dir, cache_dir):
    """build_source through a per-source cache, so a restarted build redoes only unfinished sources."""
    path = os.path.join(cache_dir, f"{entry['name']}-{_cache_key(entry, scale, seed)}.pkl.gz") \
        if cache_dir else None
    if path and os.path.isfile(path):
        with gzip.open(path, "rb") as f:  # written by this builder into the build's own cache
            jobs, summary = pickle.load(f)
        print(f"{entry['name']}: {len(jobs)} jobs from the cache", file=sys.stderr, flush=True)
        return jobs, summary
    src, summary = build_source(entry, scale, seed, contam, out_dir)
    jobs = src.quota.kept()
    if path and not summary["error"]:
        os.makedirs(cache_dir, exist_ok=True)
        with gzip.open(path + ".tmp", "wb", compresslevel=1) as f:
            pickle.dump((jobs, summary), f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(path + ".tmp", path)
    return jobs, summary


def build(registry_path: str, out_dir: str, only="", scale=1.0, seed=1234,
          workers=1, fixture_dir=None, eval_dir=None, cache_dir=None) -> dict:
    """The whole build: registry -> per-source jobs -> cross-source dedupe -> packs.

    `fixture_dir` switches every source to the local JSONL file
    `<fixture_dir>/<source adapters or name>.jsonl`, offline; intended for
    tests and CI. The file is matched by entry name first, then by adapter.
    `cache_dir` keeps every finished source, keyed by its entry, scale, seed and the
    builder itself, so a build that was interrupted picks up where it stopped.
    """
    entries = load_registry(registry_path)
    if fixture_dir:
        for entry in entries:
            for stem in (entry["name"], entry["adapter"]):
                path = os.path.join(fixture_dir, stem + ".jsonl")
                if os.path.isfile(path):
                    entry["fixture"] = path
                    break
    if only:
        wanted = {s.strip() for s in only.split(",") if s.strip()}
        unknown = wanted - {e["name"] for e in entries}
        if unknown:
            raise SystemExit(f"unknown sources in --only: {', '.join(sorted(unknown))}")
        entries = [e for e in entries if e["name"] in wanted]
    entries = [e for e in entries if e.get("enabled", True)]
    if not entries:
        raise SystemExit("no enabled sources selected")
    decontam = Contaminator()
    for text in _decontamination_texts(DEFAULT_DECONTAMINATE, eval_dir):
        decontam.add_text(text)
    results: dict[str, tuple] = {}
    if workers <= 1:
        for entry in entries:
            results[entry["name"]] = _cached_source(entry, scale, seed, decontam, out_dir, cache_dir)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {entry["name"]: pool.submit(_cached_source, entry, scale, seed,
                                                 decontam, out_dir, cache_dir)
                        for entry in entries}
            for name, fut in futures.items():
                results[name] = fut.result()
    # Cross-source dedupe in registry order keeps the build deterministic.
    merged = Dedupe()
    packs: dict[str, list[dict]] = {}
    summaries = []
    dropped = 0
    for entry in entries:
        jobs, summary = results[entry["name"]]
        keep = []
        for job in jobs:
            if merged.seen(job_text(job), use_prefix=prefix_dedupe(job)
                           and entry.get("dedupe", "prefix") == "prefix"):
                dropped += 1
                continue
            keep.append(job)
        summary["kept"] = len(keep)
        for job in keep:
            kind = job.get("kind") or "chat"
            summary["kind_counts"][kind] = summary["kind_counts"].get(kind, 0) + 1
            lang = job.get("lang") or "unknown"
            summary["lang"][lang] = summary["lang"].get(lang, 0) + 1
        packs[entry["name"]] = keep
        summaries.append(summary)
    total = 0
    for name in sorted(packs):
        for job in packs[name]:  # images of the jobs that made it into a pack, and no others
            for fname, blob in (job.pop("_blobs", None) or {}).items():
                os.makedirs(os.path.join(out_dir, "images"), exist_ok=True)
                with open(os.path.join(out_dir, "images", fname), "wb") as f:
                    f.write(blob)
        if packs[name]:
            write_packs(out_dir, name, sorted(packs[name], key=lambda j: j["id"]))
        total += len(packs[name])
    manifest = {"seed": seed, "scale": scale, "total_jobs": total,
                "cross_source_dupes": dropped,
                "decontaminate": list(DEFAULT_DECONTAMINATE),
                "sources": summaries}
    write_manifest(out_dir, manifest)
    write_attribution(out_dir, entries)
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.strip(),
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--registry", required=True)
    ap.add_argument("--out", default="packs")
    ap.add_argument("--only", default="", help="comma-separated source names")
    ap.add_argument("--scale", type=float, default=1.0,
                    help="shrink every quota and language cap for smoke runs")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--cache", default=None,
                    help="keep finished sources here so an interrupted build can resume")
    args = ap.parse_args(argv)
    manifest = build(args.registry, args.out, args.only, args.scale, args.seed,
                     args.workers, cache_dir=args.cache)
    failed = [s for s in manifest["sources"] if s["error"]]
    print(f"wrote {manifest['total_jobs']} jobs to {args.out} "
          f"({len(failed)} of {len(manifest['sources'])} sources failed)")
    for src in failed:
        print(f"  {src['name']}: {src['error']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
