"""The shard pieces kept in a Krater job's checkpoint folder (scripts/krater_sync.py, gen_node.sh)."""

import os
import shutil
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import krater_sync


def _pieces(d):
    return sorted(n for n in os.listdir(d) if ".piece-" in n)


def test_save_keeps_whole_rows_and_never_rewrites_a_piece(tmp_path):
    ckpt, out = tmp_path / "ckpt", tmp_path / "out"
    out.mkdir()
    shard = out / "selfgen-03.jsonl"
    shard.write_bytes(b'{"a":1}\n{"a":2}\n{"a":')
    assert krater_sync.main(["save", str(ckpt), str(out), "3"]) == 0
    assert _pieces(ckpt) == ["selfgen-03.jsonl.piece-00000"]
    first = (ckpt / "selfgen-03.jsonl.piece-00000").read_bytes()
    assert first == b'{"a":1}\n{"a":2}\n'

    krater_sync.main(["save", str(ckpt), str(out), "3"])  # nothing new that is complete
    assert _pieces(ckpt) == ["selfgen-03.jsonl.piece-00000"]

    with open(shard, "ab") as f:
        f.write(b'3}\n{"a":4}\n')
    krater_sync.main(["save", str(ckpt), str(out), "3"])
    assert _pieces(ckpt) == ["selfgen-03.jsonl.piece-00000", "selfgen-03.jsonl.piece-00001"]
    assert (ckpt / "selfgen-03.jsonl.piece-00000").read_bytes() == first
    assert (ckpt / "selfgen-03.jsonl.piece-00001").read_bytes() == b'{"a":3}\n{"a":4}\n'
    assert not [n for n in os.listdir(ckpt) if n.endswith(".tmp")]


def test_restore_rebuilds_a_moved_shard_and_finish_copies_it(tmp_path):
    ckpt, old, new, outputs = (tmp_path / n for n in ("ckpt", "old", "new", "outputs"))
    old.mkdir()
    rows = b"".join(b'{"i":%d}\n' % i for i in range(1000))
    (old / "selfgen-07.jsonl").write_bytes(rows[:5000] + b'{"i":')
    (old / "agentic-07.jsonl").write_bytes(b'{"t":1}\n')
    (old / "selfgen-08.jsonl").write_bytes(b'{"other":1}\n')  # another shard: left alone
    krater_sync.main(["save", str(ckpt), str(old), "7"])
    assert not any(n.startswith("selfgen-08") for n in os.listdir(ckpt))

    # the job moved: a new machine starts with an empty local folder and the restored pieces
    krater_sync.main(["restore", str(ckpt), str(new), "7"])
    restored = (new / "selfgen-07.jsonl").read_bytes()
    assert restored == rows[: rows.rindex(b"\n", 0, 5000) + 1]
    assert (new / "agentic-07.jsonl").read_bytes() == b'{"t":1}\n'

    with open(new / "selfgen-07.jsonl", "ab") as f:
        f.write(rows[len(restored):])
    krater_sync.main(["finish", str(ckpt), str(new), "7", str(outputs)])
    assert (outputs / "selfgen-07.jsonl").read_bytes() == rows
    assert (outputs / "agentic-07.jsonl").read_bytes() == b'{"t":1}\n'


def test_restore_keeps_a_local_shard_that_is_ahead(tmp_path):
    ckpt, out = tmp_path / "ckpt", tmp_path / "out"
    out.mkdir()
    (out / "selfgen-00.jsonl").write_bytes(b"1\n")
    krater_sync.main(["save", str(ckpt), str(out), "0"])
    (out / "selfgen-00.jsonl").write_bytes(b"1\n2\n")  # written here after the last save
    krater_sync.main(["restore", str(ckpt), str(out), "0"])
    assert (out / "selfgen-00.jsonl").read_bytes() == b"1\n2\n"


def test_a_missing_piece_stops_the_restore(tmp_path):
    ckpt, out = tmp_path / "ckpt", tmp_path / "out"
    ckpt.mkdir()
    (ckpt / "selfgen-01.jsonl.piece-00000").write_bytes(b"1\n")
    (ckpt / "selfgen-01.jsonl.piece-00002").write_bytes(b"3\n")
    with pytest.raises(SystemExit, match="piece 00001"):
        krater_sync.main(["restore", str(ckpt), str(out), "1"])
    assert not (out / "selfgen-01.jsonl").exists()


def test_large_save_finds_the_last_newline_across_blocks(tmp_path, monkeypatch):
    monkeypatch.setattr(krater_sync, "BLOCK", 7)
    ckpt, out = tmp_path / "ckpt", tmp_path / "out"
    out.mkdir()
    body = b"x" * 40 + b"\n" + b"y" * 30  # the newline is several blocks back from the end
    (out / "selfgen-02.jsonl").write_bytes(body)
    krater_sync.main(["save", str(ckpt), str(out), "2"])
    assert (ckpt / "selfgen-02.jsonl.piece-00000").read_bytes() == b"x" * 40 + b"\n"


STUB_GENERATOR = r'''
import os, sys
a = sys.argv[1:]
out, shard = a[a.index("--out-dir") + 1], int(a[a.index("--shard") + 1])
assert a.count("--shard") == 1 and a[a.index("--num-shards") + 1] == "15", a
assert a[a.index("--max-model-len") + 1] == "32768", a
path = os.path.join(out, "selfgen-%02d.jsonl" % shard)
have = open(path, "rb").read().count(b"\n") if os.path.exists(path) else 0
print("stub generator: %d rows already" % have)
with open(path, "ab") as f:
    for i in range(have, have + 3):
        f.write(b'{"row":%d}\n' % i)
'''


def _bash():
    if os.name == "nt":  # System32's bash.exe is WSL; Git's bash runs the script on Windows itself
        git = shutil.which("git")
        d = os.path.dirname(git) if git else ""
        while d and os.path.dirname(d) != d:  # git.exe is in Git\cmd or Git\mingw64\bin
            if os.path.exists(os.path.join(d, "bin", "bash.exe")) and os.path.exists(os.path.join(d, "usr")):
                return os.path.join(d, "bin", "bash.exe")
            d = os.path.dirname(d)
        return None
    return shutil.which("bash")


@pytest.mark.skipif(_bash() is None, reason="needs bash")
def test_gen_node_in_a_krater_job(tmp_path):
    tg = tmp_path / "tg"
    (tg / "scripts").mkdir(parents=True)
    shutil.copy(os.path.join(ROOT, "scripts", "krater_sync.py"), tg / "scripts")
    (tg / "scripts" / "generate_selfdata.py").write_text(STUB_GENERATOR)
    server = tmp_path / "llama-server"
    server.write_text("#!/bin/sh\nexec sleep 30\n")
    server.chmod(0o755)
    model = tmp_path / "model.gguf"
    model.write_bytes(b"GGUF")
    ckpt, outputs = tmp_path / "ckpt", tmp_path / "outputs"

    def run(local):
        env = {k: v for k, v in os.environ.items() if not k.startswith(("KRATER_", "SHARD", "NUM_SHARDS"))}
        env.update(KRATER_CHECKPOINT_DIR=str(ckpt).replace("\\", "/"), KRATER_OUTPUT_DIR=str(outputs).replace("\\", "/"),
                   OUT_DIR=str(local).replace("\\", "/"), CACHE_DIR=str(tmp_path / "cache").replace("\\", "/"),
                   GGUF_PATH=str(model).replace("\\", "/"), TG_DIR=str(tg).replace("\\", "/"),
                   LLAMA_SERVER=str(server).replace("\\", "/"), PYTHON=sys.executable.replace("\\", "/"),
                   PATH=os.environ["PATH"])
        env.pop("CUDA_VISIBLE_DEVICES", None)
        r = subprocess.run([_bash(), os.path.join(ROOT, "scripts", "gen_node.sh").replace("\\", "/"),
                            "--shard", "4", "--num-shards=15", "--config", "x.yaml"],
                           env=env, capture_output=True, text=True, timeout=60, check=False)
        assert r.returncode == 0, r.stdout + r.stderr
        return r.stdout

    first = run(tmp_path / "machine-a")
    assert "0 rows already" in first
    assert (outputs / "selfgen-04.jsonl").read_bytes().count(b"\n") == 3

    # the same shard on another machine continues from the pieces, not from zero
    second = run(tmp_path / "machine-b")
    assert "3 rows already" in second
    assert (outputs / "selfgen-04.jsonl").read_bytes() == b"".join(b'{"row":%d}\n' % i for i in range(6))
    assert _pieces(ckpt) == ["selfgen-04.jsonl.piece-00000", "selfgen-04.jsonl.piece-00001"]


def test_finish_works_from_the_pieces_alone(tmp_path):
    ckpt, out, outputs = tmp_path / "ckpt", tmp_path / "out", tmp_path / "outputs"
    ckpt.mkdir()
    (ckpt / "selfgen-05.jsonl.piece-00000").write_bytes(b"1\n2\n")
    (ckpt / "selfgen-05.jsonl.piece-00001").write_bytes(b"3\n")
    krater_sync.main(["finish", str(ckpt), str(out), "5", str(outputs)])
    assert (outputs / "selfgen-05.jsonl").read_bytes() == b"1\n2\n3\n"


SLOW_GENERATOR = r'''
import os, sys, time
a = sys.argv[1:]
out, shard = a[a.index("--out-dir") + 1], int(a[a.index("--shard") + 1])
with open(os.path.join(out, "selfgen-%02d.jsonl" % shard), "ab") as f:
    for i in range(40):
        f.write(b'{"row":%d}\n' % i)
        f.flush()
        time.sleep(0.05)
'''


@pytest.mark.skipif(_bash() is None, reason="needs bash")
def test_gen_node_saves_while_running_and_finishes_without_a_race(tmp_path):
    # saves every second while the generator writes; the last save and the copy to the
    # outputs must not overlap a save of the loop. Krater's default folders are used.
    tg = tmp_path / "tg"
    (tg / "scripts").mkdir(parents=True)
    shutil.copy(os.path.join(ROOT, "scripts", "krater_sync.py"), tg / "scripts")
    (tg / "scripts" / "generate_selfdata.py").write_text(SLOW_GENERATOR)
    server = tmp_path / "llama-server"
    server.write_text("#!/bin/sh\nexec sleep 30\n")
    server.chmod(0o755)
    model = tmp_path / "model.gguf"
    model.write_bytes(b"GGUF")
    job = tmp_path / "krater"
    ckpt, outputs = job / "checkpoints", job / "outputs"
    env = {k: v for k, v in os.environ.items() if not k.startswith(("KRATER_", "SHARD", "NUM_SHARDS", "OUT_DIR",
                                                                      "CACHE_DIR"))}
    env.pop("CUDA_VISIBLE_DEVICES", None)
    fwd = lambda p: str(p).replace("\\", "/")
    env.update(KRATER_CHECKPOINT_DIR=fwd(ckpt), KRATER_OUTPUT_DIR=fwd(outputs), GGUF_PATH=fwd(model), TG_DIR=fwd(tg),
               LLAMA_SERVER=fwd(server), PYTHON=fwd(sys.executable), SYNC_SECONDS="1")
    r = subprocess.run([_bash(), fwd(os.path.join(ROOT, "scripts", "gen_node.sh")), "--shard", "6",
                        "--num-shards", "15"], env=env, capture_output=True, text=True, timeout=60, check=False)
    assert r.returncode == 0, r.stdout + r.stderr
    rows = b"".join(b'{"row":%d}\n' % i for i in range(40))
    assert (outputs / "selfgen-06.jsonl").read_bytes() == rows
    pieces = _pieces(ckpt)
    assert len(pieces) >= 2  # the loop saved while the generator ran
    assert b"".join((ckpt / p).read_bytes() for p in pieces) == rows
    assert not [n for n in os.listdir(ckpt) if n.endswith(".tmp")]
    assert (job / "selfgen-work" / "selfgen-06.jsonl").exists()  # the default working folder
    assert (job / "ternary-glimmer" / "logs").is_dir()  # the default cache, beside Krater's folders


@pytest.mark.skipif(_bash() is None, reason="needs bash")
def test_gen_node_retries_with_a_smaller_kv_pool(tmp_path):
    tg = tmp_path / "tg"
    (tg / "scripts").mkdir(parents=True)
    shutil.copy(os.path.join(ROOT, "scripts", "krater_sync.py"), tg / "scripts")
    (tg / "scripts" / "generate_selfdata.py").write_text("import time\ntime.sleep(3)\n")
    calls = str(tmp_path / "calls.txt").replace("\\", "/")
    server = tmp_path / "llama-server"  # fails at once with the big pool, runs with the small one
    server.write_text(f'#!/bin/sh\necho "$*" >> "{calls}"\n'
                      'case " $* " in *" -c 524288 "*) exit 1 ;; esac\nexec sleep 30\n')
    server.chmod(0o755)
    model = tmp_path / "model.gguf"
    model.write_bytes(b"GGUF")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("KRATER_", "SHARD", "NUM_SHARDS"))}
    env.update(OUT_DIR=str(tmp_path / "out").replace("\\", "/"),
               CACHE_DIR=str(tmp_path / "cache").replace("\\", "/"),
               GGUF_PATH=str(model).replace("\\", "/"), TG_DIR=str(tg).replace("\\", "/"),
               LLAMA_SERVER=str(server).replace("\\", "/"), PYTHON=sys.executable.replace("\\", "/"),
               PATH=os.environ["PATH"])
    env.pop("CUDA_VISIBLE_DEVICES", None)
    r = subprocess.run([_bash(), os.path.join(ROOT, "scripts", "gen_node.sh").replace("\\", "/"),
                        "--shard", "0", "--num-shards", "1"],
                       env=env, capture_output=True, text=True, timeout=60, check=False)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "did not start with 524288 KV tokens" in r.stdout
    started = (tmp_path / "calls.txt").read_text().splitlines()
    assert " -c 524288 " in f" {started[0]} " and " -c 196608 " in f" {started[1]} "
    assert "--metrics" in started[1] and "-cram 32768" in started[1]
