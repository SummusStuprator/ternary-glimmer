"""tg.longtext: long-text rows from repository archives and books (no network: fetches are faked)."""

from __future__ import annotations

import io
import json
import tarfile

from tg import blockap, longtext


class CharTokenizer:
    """One token per character, rendered as the chat template would: a header, the text, a footer."""

    def apply_chat_template(self, msgs, add_generation_prompt=True, tokenize=True):
        text = f"<user>{msgs[0]['content']}<end><assistant>"
        return [ord(c) % 50000 for c in text]


def tarball(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for path, data in files.items():
            info = tarfile.TarInfo(f"repo-1.0/{path}")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def repo(n_files=40, size=900):
    files = {f"src/mod{k:02d}.py": (f"# module {k}\n" + "x = 1\n" * (size // 6)).encode() for k in range(n_files)}
    files.update({
        "vendor/lib.py": b"vendored = True\n",
        "node_modules/a/index.js": b"x\n",
        "src/app.min.js": b"var a=1;\n",
        "data/blob.bin.py": b"\x00\x01binary",
        "src/latin1.py": "caf\xe9 = 1\n".encode("latin-1"),
        "src/minified.js": b"x" * 1000 + b"\n",
        "src/huge.py": b"y = 2\n" * 40000,
        ".github/workflow.yml": b"on: push\n",
        "README.md": b"# Repo\n",
    })
    return tarball(files)


def test_repo_files_keep_only_readable_source_in_path_order():
    got = longtext.repo_files(repo())
    paths = [p for p, _ in got]
    assert paths == sorted(paths) and "README.md" in paths and "src/mod00.py" in paths
    for bad in ("vendor/lib.py", "node_modules/a/index.js", "src/app.min.js", "data/blob.bin.py",
                "src/latin1.py", "src/minified.js", "src/huge.py", ".github/workflow.yml"):
        assert bad not in paths, bad


def test_stretches_are_contiguous_spread_and_disjoint():
    files = [(f"f{k:03d}", "z" * 100) for k in range(100)]
    runs = longtext.stretches(files, chars=1000, n=4)
    assert len(runs) == 4
    seen = [p for run in runs for p, _ in run]
    assert len(seen) == len(set(seen))  # no file in two stretches
    assert runs[0][0][0] == "f000" and runs[-1][-1][0] == "f099"  # from the start to the end
    for run in runs:
        idx = [int(p[1:]) for p, _ in run]
        assert idx == list(range(idx[0], idx[0] + len(idx)))
    assert longtext.stretches(files[:2], chars=10_000, n=3) == []  # too small for one document


def test_strip_gutenberg():
    text = "Header\r\n*** START OF THE PROJECT GUTENBERG EBOOK X ***\r\nBody line.\r\n" \
           "*** END OF THE PROJECT GUTENBERG EBOOK X ***\r\nLicence"
    assert longtext.strip_gutenberg(text) == "Body line."


def test_build_writes_rows_holdouts_and_a_manifest_and_skips_what_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(longtext, "EVAL_1M", ("big",))
    archives = {"small": repo(40), "big": repo(120)}
    book = b"x\n*** START OF THE PROJECT GUTENBERG EBOOK B ***\n" + b"Once upon a time. " * 500 + \
        b"\n*** END OF THE PROJECT GUTENBERG EBOOK B ***\n"

    def get(url):
        if "gutenberg" in url:
            if "/9/" in url:
                raise OSError("unreachable")
            return book
        name = next(n for n in archives if f"/{n}/" in url)
        return archives[name]

    repos = [("small", "o/small", "v1", "MIT"), ("big", "o/big", "v1", "MIT"), ("gone", "o/gone", "v1", "MIT")]
    archives["gone"] = None

    def get_or_fail(url):
        if "/gone/" in url:
            raise OSError("404")
        return get(url)

    books = [("middlemarch", 7), ("tale", 8), ("missing", 9)]
    m = longtext.build(CharTokenizer(), str(tmp_path), doc_tokens=3000, docs_per_repo=3, eval_tokens=20_000,
                       repos=repos, books=books, get=get_or_fail)
    rows = [json.loads(line) for line in (tmp_path / "long-00.jsonl").read_text().splitlines()]
    assert {s["source"] for s in m["skipped"]} == {"gone", "missing"}
    by_source = {}
    for r in rows:
        by_source.setdefault(r["source"], []).append(r)
        assert r["n_tokens"] == len(r["input_ids"]) and r["kind"] in ("long_code", "long_book")
    small = by_source["small"]
    assert len(small) == 3 and [r["holdout"] for r in small] == [False, False, True]
    big = by_source["big"]
    assert big[-1]["id"] == "long:big:1m" and big[-1]["holdout"] and big[-1]["n_tokens"] > 15_000
    text_1m = (tmp_path / "eval" / "long_big_1m.txt").read_text(encoding="utf-8")
    train_text = "".join(chr(t) for r in big if not r["holdout"] for t in r["input_ids"])
    first_1m_file = text_1m.split("File: ", 2)[1].split("\n", 1)[0]
    assert f"File: {first_1m_file}\n" not in train_text  # the 1M document shares no file with training
    assert by_source["middlemarch"][0]["holdout"] and not by_source["tale"][0]["holdout"]
    assert m["rows"] == len(rows) and m["tokens"] == sum(r["n_tokens"] for r in rows)
    held = list(blockap.long_rows(str(tmp_path / "long-*.jsonl"), holdout=True))
    assert len(held) == sum(r["holdout"] for r in rows)
    # rebuilt with the same settings: nothing to do
    assert longtext.main(["--model", "unused", "--out", str(tmp_path), "--doc-tokens", "3000",
                          "--docs-per-repo", "3", "--eval-tokens", "20000"]) == 0
