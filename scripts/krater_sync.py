#!/usr/bin/env python3
"""Keep a growing shard file in a Krater job's checkpoint folder as closed pieces.

Krater uploads every changed file in $KRATER_CHECKPOINT_DIR every 10 minutes. A shard that
grows by appending would go up whole each time, so the shard is written on local disk and
this script copies only the rows added since the last save, as a new piece that never
changes again: selfgen-03.jsonl.piece-00000, .piece-00001, ...

    krater_sync.py restore CKPT_DIR OUT_DIR N   rebuild the shard files from their pieces (after a move)
    krater_sync.py save    CKPT_DIR OUT_DIR N   add the complete rows written since the last save
    krater_sync.py finish  CKPT_DIR OUT_DIR N OUTPUT_DIR
                                                save, then put the whole shard files in OUTPUT_DIR

N is the shard number; every OUT_DIR/*-NN.jsonl (selfgen-03.jsonl, agentic-03.jsonl) is handled.

A piece ends at a newline, so it holds whole rows only. Pieces are written under a .tmp name
and renamed, because Krater skips .tmp files and so never uploads half a piece.
"""

from __future__ import annotations

import os
import re
import shutil
import sys

BLOCK = 1 << 20


def pieces(ckpt_dir: str, shard: str) -> list[str]:
    base = re.escape(os.path.basename(shard))
    pat = re.compile(base + r"\.piece-(\d{5})$")
    found = sorted((int(m.group(1)), name) for name in os.listdir(ckpt_dir) if (m := pat.match(name)))
    for i, (n, name) in enumerate(found):
        if n != i:
            raise SystemExit(f"krater_sync: piece {i:05d} of {os.path.basename(shard)} is missing (found {name})")
    return [os.path.join(ckpt_dir, name) for _, name in found]


def saved_bytes(parts: list[str]) -> int:
    return sum(os.path.getsize(p) for p in parts)


def _copy_range(src, dst, n: int) -> None:
    while n > 0:
        buf = src.read(min(BLOCK, n))
        if not buf:
            raise SystemExit("krater_sync: file shrank while copying")
        dst.write(buf)
        n -= len(buf)


def _publish(tmp: str, final: str) -> None:
    with open(tmp, "rb+") as f:
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, final)


def restore(ckpt_dir: str, shard: str) -> int:
    """Rebuild the local shard from the pieces unless it already holds at least as much."""
    os.makedirs(ckpt_dir, exist_ok=True)
    parts = pieces(ckpt_dir, shard)
    total = saved_bytes(parts)
    have = os.path.getsize(shard) if os.path.exists(shard) else 0
    if not parts or have >= total:
        return have
    os.makedirs(os.path.dirname(os.path.abspath(shard)), exist_ok=True)
    tmp = f"{shard}.restore.{os.getpid()}.tmp"
    with open(tmp, "wb") as out:
        for p in parts:
            with open(p, "rb") as f:
                shutil.copyfileobj(f, out, BLOCK)
    _publish(tmp, shard)
    return total


def save(ckpt_dir: str, shard: str) -> int:
    """Write the complete rows past the saved bytes as the next piece. Returns its size."""
    os.makedirs(ckpt_dir, exist_ok=True)
    if not os.path.exists(shard):
        return 0
    parts = pieces(ckpt_dir, shard)
    start = saved_bytes(parts)
    with open(shard, "rb") as f:
        size = f.seek(0, os.SEEK_END)
        if size <= start:
            return 0
        # find the last newline in [start, size)
        end, pos = 0, size
        while pos > start and not end:
            lo = max(start, pos - BLOCK)
            f.seek(lo)
            cut = f.read(pos - lo).rfind(b"\n")
            if cut >= 0:
                end = lo + cut + 1
            pos = lo
        if not end:
            return 0
        final = os.path.join(ckpt_dir, f"{os.path.basename(shard)}.piece-{len(parts):05d}")
        tmp = f"{final}.{os.getpid()}.tmp"
        f.seek(start)
        with open(tmp, "wb") as out:
            _copy_range(f, out, end - start)
    _publish(tmp, final)
    return end - start


def finish(ckpt_dir: str, shard: str, out_dir: str) -> int:
    restore(ckpt_dir, shard)  # also works when only the pieces are on this machine
    save(ckpt_dir, shard)
    parts = pieces(ckpt_dir, shard)
    total = saved_bytes(parts)
    os.makedirs(out_dir, exist_ok=True)
    final = os.path.join(out_dir, os.path.basename(shard))
    tmp = f"{final}.{os.getpid()}.tmp"
    with open(shard, "rb") as f, open(tmp, "wb") as out:
        _copy_range(f, out, total)
    _publish(tmp, final)
    return total


def shard_names(ckpt_dir: str, out_dir: str, shard: int) -> list[str]:
    """Names of this shard's files, from the pieces and from the local folder."""
    pat = re.compile(rf"([A-Za-z0-9_.-]+-{shard:02d}\.jsonl)(?:\.piece-\d{{5}})?$")
    names = set()
    for d in (ckpt_dir, out_dir):
        if os.path.isdir(d):
            names.update(m.group(1) for n in os.listdir(d) if (m := pat.match(n)))
    return sorted(names)


def main(argv: list[str]) -> int:
    usage = "usage: krater_sync.py restore|save CKPT_DIR OUT_DIR N | finish CKPT_DIR OUT_DIR N OUTPUT_DIR"
    if len(argv) < 4 or not argv[3].isdigit():
        print(usage, file=sys.stderr)
        return 2
    cmd, ckpt_dir, out_dir, shard_s, *rest = argv
    if not ((cmd in ("restore", "save") and not rest) or (cmd == "finish" and len(rest) == 1)):
        print(usage, file=sys.stderr)
        return 2
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    for name in shard_names(ckpt_dir, out_dir, int(shard_s)):
        path = os.path.join(out_dir, name)
        if cmd == "restore":
            n = restore(ckpt_dir, path)
            print(f"krater_sync: {name} has {n:,} bytes after restore")
        elif cmd == "save":
            n = save(ckpt_dir, path)
            if n:
                print(f"krater_sync: saved {n:,} new bytes of {name}")
        else:
            n = finish(ckpt_dir, path, rest[0])
            print(f"krater_sync: {name} ({n:,} bytes) copied to {rest[0]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
