"""Read completed generation shards with the cluster loader and report coverage without printing prompts:
per kind, source, language, effort and finish, how many answers hit their cap and how many end in a loop.

From the repo root, run python -m scripts.audit_cluster_rows --rows '/data/rows/**/*.jsonl'
Use the training environment. Shell quotes keep the glob intact. No model or GPU is needed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from array import array
from collections import Counter, defaultdict

from tg.blockap import fit_window, is_holdout, row_files


def looping(answer, tail=1024, n=8, floor=0.3):
    """An answer that ends going round in circles: few distinct n-grams among its last tokens
    (prose and code keep nearly all of them distinct; a loop of period p keeps about p)."""
    tail_ids = answer[-tail:]
    if len(tail_ids) < 256:
        return False
    grams = {tuple(tail_ids[i:i + n]) for i in range(len(tail_ids) - n + 1)}
    return len(grams) < floor * (len(tail_ids) - n + 1)


def audit(pattern, *, micro=4096, every=200, target=3_000_000_000, share=0.20, vocab=202048):
    if not (micro >= 2 and target > 0 and 0 <= share < 1 and every >= 2 and vocab > 0):
        raise ValueError("invalid window, budget, share, holdout modulus or vocabulary")
    files = row_files(pattern)
    windows, samples = {}, set()
    counts = Counter()
    groups = {k: defaultdict(Counter) for k in ("kind", "source", "lang", "effort", "finish")}
    for path in files:
        with open(path, encoding="utf-8") as f:
            for i, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise TypeError("expected an object")
                    ids = row.get("input_ids")
                    if not ids and row.get("images"):
                        counts["images_skipped"] += 1
                        continue
                    if not isinstance(ids, list) or len(ids) < 2:
                        counts["unusable"] += 1
                        continue
                    if "holdout" in row:
                        raise ValueError("long-text files must be outside the generated rows directory")
                    if min(ids) < 0 or max(ids) >= vocab:
                        raise ValueError("out-of-vocabulary token")
                    answer = int(row.get("new_tokens") or 0)
                    if not 0 <= answer < len(ids):
                        raise ValueError("invalid new_tokens")
                    key = row.get("pack_id")
                    if key:
                        sample = (key, int(row.get("sample") or 1))
                        if sample in samples:
                            counts["duplicate_pack_sample"] += 1
                        samples.add(sample)
                    held = is_holdout(line, every, row)
                    seq = fit_window(ids, micro)
                    h = hashlib.blake2b(array("I", seq), digest_size=16).digest()
                except (TypeError, KeyError, ValueError, OverflowError) as err:
                    raise ValueError(f"{path} line {i}: invalid generated row") from err
                old = windows.get(h, 0)
                if old:
                    counts["duplicate_windows"] += 1
                windows[h] = old | (2 if held else 1)
                if held:
                    counts["held_rows"] += 1
                    continue
                n = len(seq)
                if not old & 1:
                    counts["distinct_train_window_tokens"] += n
                stats = {"train_rows": 1, "raw_tokens": len(ids), "kept_tokens": n, "answer_tokens": answer,
                         "kept_answer_tokens": min(n - 1, answer), "cropped": int(n < len(ids)),
                         "cropped_to_bos_and_answer": int(n < len(ids) and answer >= n - 1),
                         "cut_at_cap": int(row.get("finish") == "length" and (
                             not row.get("max_tokens") or answer >= int(row["max_tokens"]))),
                         "looping": int(bool(answer) and looping(ids[-answer:]))}
                counts.update(stats)
                for k, table in groups.items():
                    table[str(row.get(k) or "unknown")].update(stats)
    counts["windows_in_both_splits"] = sum(x == 3 for x in windows.values())
    distinct = counts["distinct_train_window_tokens"]
    return {"files": len(files), "micro": micro, "holdout_every": every, "totals": counts, "training_groups": groups,
            "planned_generated_tokens": round(target * (1 - share)),
            "generated_passes": target * (1 - share) / counts["kept_tokens"] if counts["kept_tokens"] else None,
            "distinct_window_passes": target * (1 - share) / distinct if distinct else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", required=True)
    parser.add_argument("--micro", type=int, default=4096)
    parser.add_argument("--every", type=int, default=200)
    parser.add_argument("--target", type=int, default=3_000_000_000)
    parser.add_argument("--share", type=float, default=.20)
    parser.add_argument("--vocab", type=int, default=202048)
    args = vars(parser.parse_args())
    result = audit(args.pop("rows"), **args)
    print(json.dumps(result, indent=2, sort_keys=True))
    t = result["totals"]
    return int(not t["kept_tokens"] or not t["held_rows"] or t["duplicate_pack_sample"] > 0
               or t["windows_in_both_splits"] > 0 or t["unusable"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
