"""Long-text rows for long-context training and evaluation, built where the training runs.

    python -m tg.longtext --model /models/teacher --out /data/long

Stage A calibrates on, and stage B distils on, the teacher's view of long inputs: whole stretches
of real code repositories and whole public-domain books, each one user turn in the teacher's own
chat template (rendered by its tokenizer, as an agent sees a large tool result or an attached
file). No answer is generated: both stages take their targets from the teacher's forward pass, so
these rows cost no generation at all.

Sources are permissively licensed repositories at pinned tags, Project Gutenberg books, and the
PG-19 books pinned in tg.pg19_books (checked against their MD5), fetched from their public hosts. Repositories used by software-engineering benchmarks (SWE-bench and its
multilingual and Java variants, Multi-SWE-bench) are left out so that no benchmark repository is
seen in training. A repository becomes several documents: its source files in path order (as a
directory is read), cut into contiguous stretches of about `doc_tokens` tokens, taken evenly from
the whole tree. One document of every source is held out (`holdout`: true) for evaluation, and a
few sources also give a held-out document of about 1M tokens for llama.cpp runs at full context.
A source that cannot be fetched is skipped with a warning; MANIFEST.json records what was built.

Rows: {"id", "kind": "long_code" | "long_book", "source", "licence", "holdout", "n_tokens",
"input_ids"} in long-00.jsonl; the held-out documents are also written as text to eval/<id>.txt.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import re
import ssl
import sys
import tarfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from tg.pg19_books import PG19

# (name, repository, tag, licence). Not: SWE-bench (django, scikit-learn, sympy, matplotlib,
# astropy, requests, flask, pytest, sphinx, xarray, pylint, seaborn), SWE-bench Multilingual and
# Multi-SWE-bench (among them redis, tokio, serde, vue, laravel, ripgrep, fmt, jq, axios).
REPOS = [
    ("cpython", "python/cpython", "v3.13.1", "PSF-2.0"),
    ("numpy", "numpy/numpy", "v2.2.1", "BSD-3-Clause"),
    ("pandas", "pandas-dev/pandas", "v2.2.3", "BSD-3-Clause"),
    ("go", "golang/go", "go1.23.4", "BSD-3-Clause"),
    ("etcd", "etcd-io/etcd", "v3.5.17", "Apache-2.0"),
    ("postgres", "postgres/postgres", "REL_17_2", "PostgreSQL"),
    ("sqlite", "sqlite/sqlite", "version-3.47.2", "blessing (public domain)"),
    ("curl", "curl/curl", "curl-8_11_1", "curl"),
    ("lua", "lua/lua", "v5.4.7", "MIT"),
    ("libuv", "libuv/libuv", "v1.49.2", "MIT"),
    ("julia", "JuliaLang/julia", "v1.11.2", "MIT"),
    ("react", "facebook/react", "v19.0.0", "MIT"),
    ("nest", "nestjs/nest", "v10.4.15", "MIT"),
    ("guava", "google/guava", "v33.4.0", "Apache-2.0"),
    ("newtonsoft-json", "JamesNK/Newtonsoft.Json", "13.0.3", "MIT"),
    ("rails", "rails/rails", "v8.0.1", "MIT"),
    ("regex", "rust-lang/regex", "1.11.1", "MIT OR Apache-2.0"),
    ("hyper", "hyperium/hyper", "v1.5.2", "MIT"),
    # large projects, each a sample of about 100 stretches over its whole tree (LONG_DOCS_PER_REPO)
    ("llvm", "llvm/llvm-project", "llvmorg-19.1.6", "Apache-2.0 WITH LLVM-exception"),
    ("v8", "v8/v8", "13.1.201.22", "BSD-3-Clause"),
    ("rust", "rust-lang/rust", "1.83.0", "MIT OR Apache-2.0"),
    ("dotnet-runtime", "dotnet/runtime", "v9.0.0", "MIT"),
    ("godot", "godotengine/godot", "4.3-stable", "MIT"),
    ("kubernetes", "kubernetes/kubernetes", "v1.32.0", "Apache-2.0"),
    ("pytorch", "pytorch/pytorch", "v2.5.1", "BSD-3-Clause"),
    ("swift", "swiftlang/swift", "swift-6.0.3-RELEASE", "Apache-2.0"),
    ("otp", "erlang/otp", "OTP-27.2", "Apache-2.0"),
    ("elixir", "elixir-lang/elixir", "v1.17.3", "Apache-2.0"),
    ("zig", "ziglang/zig", "0.13.0", "MIT"),
]
# Project Gutenberg ebook numbers (public domain in the US): long novels, two not in English
BOOKS = [
    ("war-and-peace", 2600), ("les-miserables", 135), ("moby-dick", 2701), ("don-quixote", 996),
    ("middlemarch", 145), ("brothers-karamazov", 28054), ("bleak-house", 1023), ("anna-karenina", 1399),
    ("don-quijote-es", 2000), ("faust-de", 2229),
]
EVAL_1M = ("cpython", "go", "postgres", "guava")  # sources that also give a ~1M-token document
HOLDOUT_BOOKS = ("middlemarch", "bleak-house")
GUTENBERG_HOSTS = ("www.gutenberg.org", "gutenberg.pglaf.org")  # the site, then its main mirror
PG19_URL = "https://storage.googleapis.com/deepmind-gutenberg/train/{}.txt"  # the dataset's public bucket
PG19_LICENCE = "public domain (Project Gutenberg, via PG-19)"
EVAL_ROOM = 16384  # tokens a 1M evaluation document leaves free for a question and an answer


def room(eval_tokens: int) -> int:
    return min(EVAL_ROOM, eval_tokens // 8)

CODE_EXT = {".py", ".pyi", ".c", ".h", ".cc", ".cpp", ".hpp", ".cxx", ".go", ".rs", ".ts", ".tsx", ".js",
            ".jsx", ".mjs", ".java", ".kt", ".cs", ".rb", ".php", ".jl", ".lua", ".sql", ".sh", ".md",
            ".rst", ".toml", ".yaml", ".yml", ".cmake", ".mk", ".tcl", ".y", ".l", ".pl", ".pm", ".erb",
            ".swift", ".zig", ".ex", ".exs", ".erl", ".hrl"}
CODE_NAMES = {"Makefile", "CMakeLists.txt", "Dockerfile", "README", "LICENSE", "configure.ac"}
SKIP_DIRS = {"vendor", "third_party", "thirdparty", "node_modules", "testdata", "dist", "build", ".git",
             "__snapshots__", "fixtures", "external", "deps"}
LANG = {".py": "python", ".pyi": "python", ".c": "c", ".h": "c", ".cc": "cpp", ".cpp": "cpp", ".hpp": "cpp",
        ".cxx": "cpp", ".go": "go", ".rs": "rust", ".ts": "typescript", ".tsx": "tsx", ".js": "javascript",
        ".jsx": "jsx", ".mjs": "javascript", ".java": "java", ".kt": "kotlin", ".cs": "csharp", ".rb": "ruby",
        ".php": "php", ".jl": "julia", ".lua": "lua", ".sql": "sql", ".sh": "bash", ".md": "markdown",
        ".rst": "rst", ".toml": "toml", ".yaml": "yaml", ".yml": "yaml", ".tcl": "tcl", ".pl": "perl",
        ".swift": "swift", ".zig": "zig", ".ex": "elixir", ".exs": "elixir", ".erl": "erlang", ".hrl": "erlang"}
MAX_FILE = 96 * 1024     # bytes; larger files are mostly generated tables or data
MAX_LINE = 400           # characters; longer lines mean minified or generated text
CHARS_PER_TOKEN = 3.3    # to plan stretches before tokenizing; documents are measured exactly after


def fetch(url: str, tries: int = 3, timeout: int = 180) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "tg-longtext/1"})
    for k in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except OSError as e:
            reason = getattr(e, "reason", e)
            if k == tries - 1 or isinstance(reason, ssl.SSLCertVerificationError) or getattr(e, "code", 0) == 404:
                raise  # a certificate or a missing file will not change on retry
            print(f"  retrying {url}: {e}", file=sys.stderr, flush=True)
            time.sleep(5 * (k + 1))
    raise AssertionError("unreachable")


def fetch_any(urls: list[str], get=None) -> bytes:
    """The first of `urls` that can be fetched (a host and its mirror)."""
    get = get or fetch
    for k, url in enumerate(urls):
        try:
            return get(url)
        except OSError:
            if k == len(urls) - 1:
                raise
    raise OSError("no urls")


def keep_file(path: str, size: int) -> bool:
    parts = path.split("/")
    if size > MAX_FILE or size == 0 or any(p in SKIP_DIRS or p.startswith(".") for p in parts[:-1]):
        return False
    name = parts[-1]
    if name.endswith((".min.js", ".lock", "-lock.json", ".map", ".pb.go", "_pb2.py")):
        return False
    return name in CODE_NAMES or os.path.splitext(name)[1].lower() in CODE_EXT


def repo_files(archive: bytes) -> list[tuple[str, str]]:
    """(path, text) of the source files of a .tar.gz repository archive, in path order, without
    the archive's top directory; binary, non-UTF-8, huge, minified and vendored files left out."""
    out = []
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        for m in tar:
            if not m.isfile():
                continue
            path = m.name.split("/", 1)[1] if "/" in m.name else m.name
            if not keep_file(path, m.size):
                continue
            f = tar.extractfile(m)
            if f is None:
                continue
            raw = f.read()
            if b"\x00" in raw:
                continue
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                continue
            if max((len(line) for line in text.splitlines()), default=0) > MAX_LINE or not text.strip():
                continue
            out.append((path, text.replace("\r\n", "\n")))
    out.sort(key=lambda pf: pf[0])
    return out


def file_block(path: str, text: str) -> str:
    lang = LANG.get(os.path.splitext(path)[1].lower(), "")
    return f"File: {path}\n```{lang}\n{text.rstrip()}\n```\n\n"


def stretches(files: list[tuple[str, str]], chars: int, n: int) -> list[list[tuple[str, str]]]:
    """Keep the original evaluation files fixed when raising the five-document cap."""
    if n <= 0 or chars <= 0:
        raise ValueError("docs_per_repo and document length must be positive")
    runs = _stretches(files, chars, n)
    if n <= 5 or len(runs) <= 5:
        return runs
    held = _stretches(files, chars, 5)[-1]
    boundary = next(k for k, item in enumerate(files) if item == held[0])
    allowed = {path for path, _ in files[:boundary]}
    train = [[item for item in run if item[0] in allowed] for run in runs[:-1]]
    return [run for run in train if run] + [held]


def _stretches(files: list[tuple[str, str]], chars: int, n: int) -> list[list[tuple[str, str]]]:
    """n contiguous runs of files of about `chars` characters each, spread evenly over the whole
    path-ordered tree (fewer when the tree is smaller)."""
    sizes = [len(file_block(p, t)) for p, t in files]
    total = sum(sizes)
    if total < chars // 2:
        return []
    n = max(1, min(n, total // max(chars, 1)))
    starts, out = [round(k * (total - chars) / max(n - 1, 1)) if n > 1 else 0 for k in range(n)], []
    offsets = [0]
    for s in sizes:
        offsets.append(offsets[-1] + s)
    used_until = 0
    for start in starts:
        # Rounding one stretch up to a whole file can cross the next target offset.
        i = next((k for k in range(used_until, len(files)) if offsets[k + 1] > start), len(files))
        if i == len(files):
            break
        run, have = [], 0
        while i < len(files) and have < chars:
            run.append(files[i])
            have += sizes[i]
            i += 1
        out.append(run)
        used_until = i
    return out


def code_prompt(name: str, repo: str, tag: str, run: list[tuple[str, str]]) -> str:
    head = (f"Below are source files from the {name} repository ({repo}, {tag}), in directory order. "
            "Read them carefully; I will ask you questions about this code afterwards.\n\n")
    return head + "".join(file_block(p, t) for p, t in run)


def strip_gutenberg(text: str) -> str:
    """The book without Project Gutenberg's header and licence footer."""
    text = text.replace("\r\n", "\n")
    start = re.search(r"\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG[^\n]*\n", text)
    end = re.search(r"\n[^\n]*\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG", text)
    return text[start.end() if start else 0: end.start() if end else len(text)].strip()


def book_prompt(name: str, text: str, title: str | None = None) -> str:
    title = title or name.replace("-", " ").title()
    return (f"Here is the full text of a book ({title}). Read it carefully; I will ask you questions "
            f"about it afterwards.\n\n{text}")


def eval_tail(tok, name: str, repo: str, tag: str, files: list, eval_tokens: int, *, keep: int):
    """The files at the end of the tree that make one document of just under the context limit
    (room left for a question and its answer), and its token ids; they are removed from `files`,
    which keeps at least `keep` characters for training. ([], None) when the repository is too
    small for a document of at least half the context."""
    limit = eval_tokens - room(eval_tokens)
    sizes = [len(file_block(*f)) for f in files]
    total, take, have = sum(sizes), 0, 0
    while take < len(files) - 1 and have < limit * 5 and total - have - sizes[-1 - take] >= keep:
        have += sizes[-1 - take]  # generous at 5 characters a token; trimmed to the limit below
        take += 1
    tail, ids = files[len(files) - take:], None
    for _ in range(10):
        if not tail:
            break
        ids = render(tok, code_prompt(name, repo, tag, tail))
        if len(ids) <= limit:
            break
        have = sum(len(file_block(*f)) for f in tail)
        target = have * limit / len(ids) * 0.998
        while len(tail) > 1 and have > target:  # whole files off the front, by size
            have -= len(file_block(*tail[0]))
            tail = tail[1:]
    if not tail or ids is None or not limit // 2 <= len(ids) <= limit:
        return [], None
    del files[len(files) - len(tail):]  # the files cut from the front go back to training
    return tail, ids


def interleave(groups: list[list]) -> list:
    """The items of all groups in one list, each group spread evenly over it, in its own order."""
    keyed = [((j + 0.5) / len(g), n, item) for n, g in enumerate(groups) for j, item in enumerate(g)]
    return [item for *_, item in sorted(keyed, key=lambda t: (t[0], t[1]))]


def render(tok, content: str) -> list[int]:
    # current_date "" drops the date line, which would otherwise be the day of the build
    ids = tok.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True,
                                  tokenize=True, current_date="")
    if not isinstance(ids, list) and hasattr(ids, "input_ids"):
        ids = ids["input_ids"]
    return list(ids)


def pg19_text(raw: bytes, md5: str) -> str:
    """A PG-19 book's text, refused unless its bytes are the pinned ones (every machine that builds
    the rows must train on the same documents)."""
    if base64.b64encode(hashlib.md5(raw).digest()).decode("ascii") != md5:
        raise OSError("the file differs from the pinned PG-19 book (MD5)")
    return strip_gutenberg(raw.decode("utf-8", errors="replace"))


def settings(doc_tokens: int, docs_per_repo: int, eval_tokens: int, pg19=()) -> dict:
    return {"repos": REPOS, "books": BOOKS, "eval_1m": EVAL_1M, "holdout_books": HOLDOUT_BOOKS,
            "doc_tokens": doc_tokens,
            "docs_per_repo": docs_per_repo, "eval_tokens": eval_tokens, "max_file": MAX_FILE,
            "max_line": MAX_LINE, "eval_room": EVAL_ROOM,
            "pg19": [len(pg19), hashlib.sha256(json.dumps(list(pg19)).encode()).hexdigest()[:16]],
            "extensions": sorted(CODE_EXT), "language_tags": dict(LANG), "version": 8}


def build(tok, out_dir: str, *, doc_tokens: int = 160_000, docs_per_repo: int = 5,
          eval_tokens: int = 1_048_576, repos=REPOS, books=BOOKS, pg19=(), get=fetch) -> dict:
    """Write long-00.jsonl, eval/*.txt and MANIFEST.json to out_dir; returns the manifest."""
    os.makedirs(os.path.join(out_dir, "eval"), exist_ok=True)
    conf = settings(doc_tokens, docs_per_repo, eval_tokens, pg19)
    built, skipped, n_rows, n_tokens = [], [], 0, 0
    tmp = os.path.join(out_dir, "long-00.jsonl.tmp")
    lines: dict[tuple[str, str], list[str]] = {}  # per (kind, source), written round-robin at the end
    def emit(row_id, kind, source, licence, holdout, content, ids=None):
        nonlocal n_rows, n_tokens
        ids = render(tok, content) if ids is None else ids
        row = {"id": row_id, "kind": kind, "source": source, "licence": licence, "holdout": holdout,
               "n_tokens": len(ids), "input_ids": ids}
        lines.setdefault((kind, source), []).append(json.dumps(row, separators=(",", ":")) + "\n")
        if holdout:
            with open(os.path.join(out_dir, "eval", f"{row_id.replace(':', '_')}.txt"), "w",
                      encoding="utf-8") as f:
                f.write(content)
        n_rows += 1
        n_tokens += len(ids)
        return len(ids)

    for name, repo, tag, licence in repos:
        url = f"https://codeload.github.com/{repo}/tar.gz/refs/tags/{tag}"
        try:
            archive = get(url)
        except OSError as e:
            skipped.append({"source": name, "error": str(e)})
            print(f"skipping {name}: {e}", file=sys.stderr, flush=True)
            continue
        files = repo_files(archive)
        tail, tail_ids = (eval_tail(tok, name, repo, tag, files, eval_tokens,
                                    keep=int(min(5, docs_per_repo) * doc_tokens * CHARS_PER_TOKEN * 1.5))
                          if name in EVAL_1M else ([], None))
        runs = stretches(files, int(doc_tokens * CHARS_PER_TOKEN), docs_per_repo)
        sizes = []
        for k, run in enumerate(runs):  # the last stretch is held out
            sizes.append(emit(f"long:{name}:{k}", "long_code", name, licence, k == len(runs) - 1,
                              code_prompt(name, repo, tag, run)))
        if tail:
            sizes.append(emit(f"long:{name}:1m", "long_code", name, licence, True,
                              code_prompt(name, repo, tag, tail), tail_ids))
        built.append({"source": name, "url": url, "sha256": hashlib.sha256(archive).hexdigest(),
                      "bytes": len(archive), "files": len(files), "documents": sizes})
        print(f"{name}: {len(files)} files, documents of {sizes} tokens", flush=True)
    for name, number in books:
        urls = [f"https://{host}/cache/epub/{number}/pg{number}.txt" for host in GUTENBERG_HOSTS]
        url = urls[0]
        try:
            text = strip_gutenberg(fetch_any(urls, get).decode("utf-8", errors="replace"))
        except OSError as e:
            skipped.append({"source": name, "error": str(e)})
            print(f"skipping {name}: {e}", file=sys.stderr, flush=True)
            continue
        text = text[: int((eval_tokens - room(eval_tokens)) * CHARS_PER_TOKEN)]
        size = emit(f"long:{name}", "long_book", name, "public domain (Project Gutenberg)",
                    name in HOLDOUT_BOOKS, book_prompt(name, text))
        built.append({"source": name, "url": url, "documents": [size]})
        print(f"{name}: {size} tokens", flush=True)
    if pg19:
        # one source of many documents, so they take one turn among the sources below; the last
        # pinned book is held out. Fetched eight at a time, tokenized here in list order.
        def one(entry):
            gid, md5, _title = entry
            try:
                return pg19_text(get(PG19_URL.format(gid)), md5), None
            except OSError as e:
                return None, e
        sizes = []
        with ThreadPoolExecutor(8) as pool:
            for k, ((gid, _md5, title), (text, err)) in enumerate(zip(pg19, pool.map(one, pg19))):
                if err is not None:
                    skipped.append({"source": f"pg19:{gid}", "error": str(err)})
                    print(f"skipping pg19 book {gid}: {err}", file=sys.stderr, flush=True)
                    continue
                text = text[: int((eval_tokens - room(eval_tokens)) * CHARS_PER_TOKEN)]
                sizes.append(emit(f"long:pg19:{gid}", "long_book", "pg19", PG19_LICENCE, k == len(pg19) - 1,
                                  book_prompt("", text, title=title)))
        built.append({"source": "pg19", "url": PG19_URL.format("<id>"), "books": len(sizes), "documents": sizes})
        print(f"pg19: {len(sizes)} books, {sum(sizes)} tokens", flush=True)
    # one document of every source in turn, books spread evenly among the repositories, so that
    # a prefix of the file (stage A takes about 16 rows) mixes the sources and the two kinds
    order = interleave([[key for key in lines if key[0] == kind] for kind in ("long_code", "long_book")])
    with open(tmp, "w", encoding="utf-8") as out:
        for k in range(max((len(v) for v in lines.values()), default=0)):
            for key in order:
                if k < len(lines[key]):
                    out.write(lines[key][k])
    os.replace(tmp, os.path.join(out_dir, "long-00.jsonl"))
    manifest = {"settings": conf, "rows": n_rows, "tokens": n_tokens, "built": built, "skipped": skipped}
    with open(os.path.join(out_dir, "MANIFEST.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)
    return manifest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True, help="teacher directory (its tokenizer and chat template)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--doc-tokens", type=int, default=160_000)
    ap.add_argument("--docs-per-repo", type=int, default=5)
    ap.add_argument("--eval-tokens", type=int, default=1_048_576)
    ap.add_argument("--pg19-books", type=int, default=-1,
                    help="how many of the pinned PG-19 books to add (default all, 0 for none)")
    ap.add_argument("--allow-missing", action="store_true",
                    help="keep the rows when a source fails to download (machines that build them apart may "
                         "then train on different documents)")
    args = ap.parse_args(argv)
    pg19 = PG19 if args.pg19_books < 0 else PG19[:args.pg19_books]
    path = os.path.join(args.out, "MANIFEST.json")
    if os.path.isfile(path) and os.path.isfile(os.path.join(args.out, "long-00.jsonl")):
        with open(path, encoding="utf-8") as f:
            cached = json.load(f)
            requested = json.loads(json.dumps(settings(args.doc_tokens, args.docs_per_repo, args.eval_tokens, pg19)))
            if (cached.get("rows") and os.path.getsize(os.path.join(args.out, "long-00.jsonl"))
                    and cached.get("settings") == requested and (args.allow_missing or not cached.get("skipped"))):
                print(f"long text already built in {args.out}", flush=True)
                return 0
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    m = build(tok, args.out, doc_tokens=args.doc_tokens, docs_per_repo=args.docs_per_repo,
              eval_tokens=args.eval_tokens, pg19=pg19)
    print(f"{m['rows']} long-text rows, {m['tokens']} tokens; {len(m['skipped'])} sources skipped", flush=True)
    if m["skipped"] and not args.allow_missing:
        print("sources failed to download (see above); run again, or pass --allow-missing", file=sys.stderr)
        return 1
    return 0 if m["rows"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
