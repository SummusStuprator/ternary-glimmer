"""Compare complete short-task and retrieval smoke tests, paired by prompt."""

import argparse
import json
from collections import defaultdict
from pathlib import Path


def load(path, *, long=False):
    data = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if long:
            key = row["doc"], row["length"], row["depth"]
            label = str(row["length"])
            signature = (row["prompt_sha256"], row["answer"], row["prompt_tokens"])
            passed = row["pass"]
            if not row["in_range"] or not 0.9 * row["length"] <= row["prompt_tokens"] <= 1.05 * row["length"]:
                raise ValueError(f"{path} has out-of-range prompt {key}")
        else:
            key, label = row["id"], row["kind"]
            signature = row["suite"], label
            passed = row["passed"]
        if key in data or type(passed) is not bool:
            raise ValueError(f"duplicate or invalid trial {key}")
        data[key] = (signature, label, passed)
    if not data:
        raise ValueError("empty trial log")
    if long:
        expected = {
            (doc, length, depth)
            for doc in {k[0] for k in data}
            for length in (8192, 32768, 65536, 131072)
            for depth in (0.1, 0.5, 0.9)
        }
        if set(data) != expected:
            raise ValueError("incomplete retrieval grid")
    elif set(data) != set(range(80)) or len({sig[0] for sig, _, _ in data.values()}) != 1:
        raise ValueError("expected one complete 80-case suite")
    return data


def paired(a, b):
    if a.keys() != b.keys():
        raise ValueError("trial IDs differ")
    totals = defaultdict(lambda: {"n": 0, "baseline": 0, "candidate": 0, "lost": [], "gained": []})
    for k, (sig, label, passed) in a.items():
        other, _, new = b[k]
        if sig != other:
            raise ValueError(f"mismatched prompt, length or suite at {k}")
        row = totals[label]
        row["n"] += 1
        row["baseline"] += int(passed)
        row["candidate"] += int(new)
        if passed != new:
            row["gained" if new else "lost"].append(k)
    return dict(totals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--long", action="store_true")
    args = parser.parse_args()
    try:
        table = paired(*(load(p, long=args.long) for p in (args.baseline, args.candidate)))
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(table, indent=2))
    return int(any(r["candidate"] < r["baseline"] for r in table.values()))


if __name__ == "__main__":
    raise SystemExit(main())
