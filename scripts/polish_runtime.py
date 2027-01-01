"""Estimate the Stage D wall time from a qualification run on the same hardware."""
import argparse
import json
import math
from pathlib import Path


def minutes(qualification, tokens, world):
    """Allow 30% above observed training time and four hours for staging and evaluation."""
    if type(tokens) is not int or tokens <= 0 or world <= 0 or world != qualification["world"]:
        raise ValueError("use a positive budget and the qualification run's world size")
    rate = float(qualification["positions_per_s"])
    if not math.isfinite(rate) or rate <= 0 or qualification["steps"] < 1:
        raise ValueError("expected completed training steps and a positive finite throughput")
    return math.ceil(60 * (4 + 1.30 * tokens / (3600 * rate)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("qualification", type=Path)
    parser.add_argument("--tokens", type=int, default=16_000_000)
    parser.add_argument("--world", type=int, required=True, help="total number of training ranks")
    args = parser.parse_args()
    try:
        timing = json.loads(args.qualification.read_text(encoding="utf-8"))
        limit = minutes(timing, args.tokens, args.world)
    except (ValueError, KeyError, TypeError, OSError, OverflowError) as exc:
        parser.error(str(exc))
    print(f"{limit}m")


if __name__ == "__main__":
    main()
