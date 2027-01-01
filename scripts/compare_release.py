"""Compare two release_eval.json reports from tg.e2eqp. A pass still requires functional evaluation."""

import argparse
import json
import math
from pathlib import Path

BUCKETS = ("0K-4K", "4K-32K", "32K-128K")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def compare(c, d):
    check(c["stage"] == "C" and d["stage"] == "D" and c["schema"] == d["schema"] == 1, "wrong roles/schema")
    for key in ("parent_stream", "parent_step", "parent_weights"):
        check(c[key] and c[key] == d[key], f"mismatched {key}")
    check(c["trained_positions"] == c["updates"] == 0, "C is not an untouched baseline")
    check(d["trained_positions"] >= d["budget"] > 0 and d["updates"] > 0, "unfinished D")
    deltas, reasons, review = {}, [], []

    def pair(name, a, b):
        check(type(a["tokens"]) is int and a["tokens"] == b["tokens"] > 0, f"{name} coverage mismatch")
        for r in (a, b):
            check(math.isfinite(r["kl"]) and r["kl"] >= 0 and 0 <= r["top1"] <= 1, f"invalid {name}")
        check(a["kl"] > 0, "zero KL in reference")
        delta = 100 * (b["kl"] / a["kl"] - 1)
        pp = 100 * (b["top1"] - a["top1"])
        deltas[name] = {"kl_pct": round(delta, 5), "top1_pp": round(pp, 5), "positions": a["tokens"]}
        if name.endswith("/all") and (delta > 1.000001 or pp < -0.300001):
            reasons.append(f"{name} regression")
        elif delta > 3 or pp < -0.5:
            review.append(name)

    for size in ("4096", "16384"):
        x, y = c["reports"][size], d["reports"][size]
        check(x["panels"] == y["panels"], f"{size} token sequences differ")
        required = {"generated": 64} if size == "4096" else {"generated": 64, "documents": 8}
        for kind, count in required.items():
            ident = x["panels"][kind]
            check(ident["rows"] >= count and len(ident["sha256"]) == 64, f"insufficient {kind} coverage")
        a, b = x["scores"], y["scores"]
        check(a.keys() == b.keys() and "all" in a, f"{size} category mismatch")
        exclude = {"long"} if size == "16384" else set()
        for k in sorted(a.keys() - exclude):
            pair(size + "/" + k, a[k], b[k])
        for r in (a, b):
            check(
                sum(r[k]["tokens"] for k in r.keys() - exclude - {"all"}) == r["all"]["tokens"],
                f"{size} missing category or aggregate mismatch",
            )
    for bucket in BUCKETS:
        pair("docs/" + bucket, a["long"][bucket], b["long"][bucket])

    # Weight by scored positions across documents beyond 4096. Never mix generated rows into this.
    def tail(r):
        return sum(r["long"][k]["tokens"] * r["long"][k]["kl"] for k in BUCKETS[1:])

    gain = 100 * (1 - tail(b) / tail(a))
    if gain < 1.999999:
        reasons.append("less than 2% KL improvement beyond 4K")
    if deltas["docs/32K-128K"]["kl_pct"] > 0:
        reasons.append("far-context KL regressed")
    return {
        "status": "hold" if reasons else "review" if review else "proceed_to_task_tests",
        "reasons": reasons,
        "inspect": review,
        "tail_gain_pct": round(gain, 5),
        "changes": deltas,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    try:
        result = compare(
            *(json.loads(path.read_text(encoding="utf-8")) for path in (args.baseline, args.candidate))
        )
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(f"Cannot compare reports. {exc}")
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["status"] == "proceed_to_task_tests" else 1


if __name__ == "__main__":
    raise SystemExit(main())
