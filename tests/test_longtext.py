"""tg.longtext: long-text rows from repository archives and books (no network: fetches are faked)."""

from __future__ import annotations

import io
import json
import tarfile

from tg import blockap, longtext


class CharTokenizer:
    """One token per character, rendered as the chat template would: a header, the text, a footer."""

    def apply_chat_template(self, msgs, add_generation_prompt=True, tokenize=True, current_date=None):
        assert current_date == ""  # no build-day date in the rows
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
    # Two four-file targets plus a character. Rounding up must not put file 4 on both sides.
    first, last = longtext.stretches(files[:9], chars=4 * len(longtext.file_block(*files[0])) + 1, n=2)
    assert not set(first) & set(last)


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
    assert big[-1]["id"] == "long:big:1m" and big[-1]["holdout"] and 16_500 < big[-1]["n_tokens"] <= 17_500
    text_1m = (tmp_path / "eval" / "long_big_1m.txt").read_text(encoding="utf-8")
    train_text = "".join(chr(t) for r in big if not r["holdout"] for t in r["input_ids"])
    first_1m_file = text_1m.split("File: ", 2)[1].split("\n", 1)[0]
    assert f"File: {first_1m_file}\n" not in train_text  # the 1M document shares no file with training
    assert by_source["middlemarch"][0]["holdout"] and not by_source["tale"][0]["holdout"]
    assert m["rows"] == len(rows) and m["tokens"] == sum(r["n_tokens"] for r in rows)
    held = list(blockap.long_rows(str(tmp_path / "long-*.jsonl"), holdout=True))
    assert len(held) == sum(r["holdout"] for r in rows)
    # rebuilt with the same settings: nothing to do, once missing sources are accepted (by default a
    # build that skipped one is built again, so machines that build apart get the same documents)
    assert m["skipped"]
    assert longtext.main(["--model", "unused", "--out", str(tmp_path), "--doc-tokens", "3000",
                          "--docs-per-repo", "3", "--eval-tokens", "20000", "--allow-missing",
                          "--pg19-books", "0"]) == 0


def test_long_probe_places_the_fact_and_scores_answers(tmp_path, monkeypatch):
    from scripts import long_probe
    doc = "\n".join(f"line {k} of some code" for k in range(4000))
    (tmp_path / "a.txt").write_text(doc, encoding="utf-8")
    body = long_probe.place(doc, 1000, 0.5, "\nFACT\n")
    assert body.count("FACT") == 1 and 450 < body.index("FACT") < 560 and body[body.index("FACT") - 2] == "\n"
    asked = []

    def post(url, payload, timeout=0):
        if url.endswith("/tokenize"):
            return {"tokens": list(range(len(payload["content"]) // 4))}
        prompt = payload["messages"][0]["content"]
        asked.append(prompt)
        number = prompt.split("archive is ")[1].split(".")[0]
        reply = number if len(asked) % 2 else "I do not know"
        return {"choices": [{"message": {"content": reply}}], "usage": {"prompt_tokens": len(prompt) // 4}}

    monkeypatch.setattr(long_probe, "post", post)
    out = tmp_path / "probe.jsonl"
    assert long_probe.main(["--server", "http://x", "--docs", str(tmp_path), "--lengths", "2000,9000000",
                            "--depths", "0.25,0.75", "--out", str(out)]) == 0
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows) == 2 and [r["pass"] for r in rows] == [True, False]  # 9M tokens: document too short
    assert all(1800 < r["prompt_tokens"] < 2100 for r in rows)


def test_rows_come_one_source_at_a_time(tmp_path):
    archives = {"a": repo(60), "b": repo(60)}
    m = longtext.build(CharTokenizer(), str(tmp_path), doc_tokens=3000, docs_per_repo=3, eval_tokens=10 ** 9,
                       repos=[("a", "o/a", "v1", "MIT"), ("b", "o/b", "v1", "MIT")],
                       books=[("tale", 8)], get=lambda url: archives[url.split("/")[4]] if "codeload" in url else
                       b"*** START OF THE PROJECT GUTENBERG EBOOK T ***\nText.\n*** END OF THE PROJECT GUTENBERG EBOOK T ***")
    ids = [json.loads(line)["id"] for line in (tmp_path / "long-00.jsonl").read_text().splitlines()]
    assert m["rows"] == 7 and ids[:3] == ["long:a:0", "long:tale", "long:b:0"] and ids[3:5] == ["long:a:1", "long:b:1"]
    assert longtext.interleave([list("abcdef"), list("XY")]) == list("abXcdeYf")


def test_eval_tail_fits_the_limit_keeps_training_text_and_gives_up_on_small_repos():
    files = longtext.repo_files(repo(120))
    n_files, total = len(files), sum(len(longtext.file_block(*f)) for f in files)
    tail, ids = longtext.eval_tail(CharTokenizer(), "big", "o/big", "v1", files, 20_000, keep=total // 2)
    assert tail and 17_000 < len(ids) <= 17_500 and len(files) + len(tail) == n_files
    assert sum(len(longtext.file_block(*f)) for f in files) >= total // 2  # training keeps its share
    small = longtext.repo_files(repo(5))  # under half the context in all
    before = list(small)
    assert longtext.eval_tail(CharTokenizer(), "s", "o/s", "v1", small, 20_000, keep=0) == ([], None)
    assert small == before  # nothing taken when it gives up


def test_pg19_books_are_checked_against_their_md5_and_take_one_turn_as_a_source(tmp_path):
    import base64
    import hashlib

    def md5(b):
        return base64.b64encode(hashlib.md5(b).digest()).decode()

    texts = {1: b"First book.\r\n" * 50, 2: b"Second book.\r\n" * 50, 3: b"Third book.\r\n" * 50}
    pinned = [(1, md5(texts[1]), "One by A"), (2, md5(b"other bytes"), "Two by B"), (3, md5(texts[3]), "Three by C")]
    archives = {"a": repo(60)}

    def get(url):
        if "deepmind-gutenberg" in url:
            return texts[int(url.rsplit("/", 1)[1].split(".")[0])]
        return archives[url.split("/")[4]]

    m = longtext.build(CharTokenizer(), str(tmp_path), doc_tokens=3000, docs_per_repo=3, eval_tokens=10 ** 9,
                       repos=[("a", "o/a", "v1", "MIT")], books=[], pg19=pinned, get=get)
    rows = [json.loads(line) for line in (tmp_path / "long-00.jsonl").read_text().splitlines()]
    books = [r for r in rows if r["source"] == "pg19"]
    assert [r["id"] for r in books] == ["long:pg19:1", "long:pg19:3"]  # book 2's bytes differ: skipped
    assert [s["source"] for s in m["skipped"]] == ["pg19:2"]
    assert [r["holdout"] for r in books] == [False, True] and (tmp_path / "eval" / "long_pg19_3.txt").is_file()
    text = "".join(chr(t) for t in books[0]["input_ids"])
    assert "(One by A)" in text and "\r" not in text
    # one turn among the sources: a document of each source, then the next ones
    assert [r["id"] for r in rows][:2] in (["long:a:0", "long:pg19:1"], ["long:pg19:1", "long:a:0"])
    assert m["settings"]["pg19"][0] == 3 and m["settings"]["version"] == 8


def test_exclude_alternate_edition_and_invalidate_cache_on_source_filter_changes(monkeypatch):
    # other editions of NarrativeQA books (test 5076 and 479, train 5366), found by normalized title
    assert not {5076, 51840, 479, 49579, 5366, 5373}.intersection(gid for gid, _, _ in longtext.PG19)
    assert len(longtext.PG19) == 790
    before = longtext.settings(160000, 100, 1048576, longtext.PG19)
    monkeypatch.setattr(longtext, "CODE_EXT", longtext.CODE_EXT - {".swift"})
    assert before != longtext.settings(160000, 100, 1048576, longtext.PG19)
