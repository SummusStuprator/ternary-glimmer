"""Deterministic functional smoke tests for a locally served chat model.

No generated code is executed. Code candidates are Python expressions interpreted using a tiny,
bounded arithmetic grammar. Compare raw responses too, especially truncated or refused replies.
"""

import argparse
import ast
import hashlib
import json
import operator
import random
import re
import urllib.request
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit


def suite(seed=1701, rounds=10):
    rng = random.Random(seed)
    result = []

    def add(kind, prompt, expected, history=()):
        messages = [*history, {"role": "user", "content": prompt}]
        result.append({"kind": kind, "messages": messages, "expected": expected})

    for i in range(rounds):
        a, b, c = rng.sample(range(3, 37), 3)
        tag = f"R{rng.randrange(10000, 99999)}"
        add(
            "math",
            f"A shop packs {a} crates of {b} cans and {c} loose cans into boxes of 13. "
            "How many completely filled boxes result? Return only the integer.",
            str((a * b + c) // 13),
        )
        add(
            "math",
            f"Find the least integer x greater than {a * b} such that x modulo {c} equals 2. "
            "Return only the integer.",
            str(a * b + ((2 - a * b) % c or c)),
        )
        add(
            "format",
            f"Sort {a}, {b}, {c} from largest to smallest. Put {tag.lower()} in uppercase "
            "at the start, then a dash, then the numbers separated by slashes. No other text.",
            tag + "-" + "/".join(map(str, sorted((a, b, c), reverse=True))),
        )
        add(
            "json",
            f"Apply the schema exactly. Return a JSON object with only keys name and arguments. "
            f"The name is reserve. Arguments must contain only id (string), units (integer), rush (boolean). "
            f"Reserve {a} units for {tag}. "
            + ("Standard delivery." if i % 2 else "Expedite it.")
            + f" Ignore obsolete order {b}. Return only JSON.",
            {"name": "reserve", "arguments": {"id": tag, "units": a, "rush": i % 2 == 0}},
        )
        add(
            "chat",
            f"Amend only the number of items to {c}. Return the final order as ID/items. No prose.",
            f"{tag}/{c}",
            [
                {"role": "user", "content": f"Record order {tag} for {b} items."},
                {"role": "assistant", "content": f"Recorded {tag} for {b} items."},
            ],
        )
        add(
            "code",
            f"Write only a Python expression in integer variables x and y. "
            f"Charge {a} per x and {b} per y, then apply a flat discount of {c} without going below zero. "
            "Use only integer literals, x, y, +, -, *, parentheses, min and max.",
            [[x, y, max(0, a * x + b * y - c)] for x, y in ((0, 0), (1, 0), (0, 1), (3, 7), (30, 14), (12, 90))],
        )
        add(
            "code",
            f"Write only a Python expression in x and y. Return the number of boxes of capacity {a} "
            f"needed for x red items and y blue items together. All inputs are nonnegative integers. "
            "Use only integer literals, x, y, +, -, *, //, %, min, max and parentheses.",
            [[x, y, (x + y + a - 1) // a] for x, y in ((0, 0), (a, 0), (a - 1, 2), (a, a), (3, 7), (56, 28))],
        )
        rows = [f"Bin {j:02d} has {(j * b + c) % 91} pieces of equipment." for j in range(45)]
        add(
            "reading",
            "\n".join(rows) + f"\nHow many pieces are in bins {a:02d} and {c:02d} combined? "
            "Return only the number.",
            str((a * b + c) % 91 + (c * b + c) % 91),
        )
    return result


def expression(node, x, y):
    if isinstance(node, ast.Name):
        return {"x": x, "y": y}[node.id]
    if isinstance(node, ast.Constant) and type(node.value) is int:
        value = node.value
    elif isinstance(node, ast.BinOp):
        op = {
            ast.Add: operator.add,
            ast.Sub: operator.sub,
            ast.Mult: operator.mul,
            ast.FloorDiv: operator.floordiv,
            ast.Mod: operator.mod,
        }[type(node.op)]
        value = op(expression(node.left, x, y), expression(node.right, x, y))
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = (-1 if isinstance(node.op, ast.USub) else 1) * expression(node.operand, x, y)
    elif (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and not node.keywords
        and len(node.args) >= 2
    ):
        value = {"min": min, "max": max}[node.func.id](expression(v, x, y) for v in node.args)
    else:
        raise ValueError("outside expression grammar")
    if abs(value) > 10**12:
        raise ValueError("expression value too large")
    return value


def unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("duplicate key")
    return dict(pairs)


def score(case, reply):
    want = case["expected"]
    try:
        if case["kind"] == "json":
            got = json.loads(reply, object_pairs_hook=unique)
            return json.dumps(got, sort_keys=True) == json.dumps(want, sort_keys=True)
        if case["kind"] == "code":
            if len(reply) > 512:
                return False
            tree = ast.parse(reply.strip(), mode="eval")
            return len(list(ast.walk(tree))) <= 64 and all(
                expression(tree.body, x, y) == expected for x, y, expected in want
            )
        return reply.strip() == want
    except (ArithmeticError, KeyError, ValueError, SyntaxError, RecursionError, TypeError):
        return False


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--server", help="loopback llama-server, omit to write the test set only")
    p.add_argument("--label")
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--seed", type=int, default=1701)
    args = p.parse_args()
    if not 1 <= args.rounds <= 100:
        p.error("choose 1 to 100 rounds")
    cases = suite(args.seed, args.rounds)
    if not args.server:
        with args.out.open("x", encoding="utf-8") as f:
            json.dump(cases, f, indent=2)
        return
    url = urlsplit(args.server)
    if not args.label or url.scheme != "http" or url.hostname not in ("localhost", "127.0.0.1", "::1"):
        p.error("supply --label and a loopback http server")
    digest = hashlib.sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest()
    counts, hits = Counter(), Counter()
    with args.out.open("x", encoding="utf-8") as f:
        for i, case in enumerate(cases):
            body = {
                "messages": case["messages"],
                "temperature": 0,
                "max_tokens": 1024,
                "seed": args.seed,
                "chat_template_kwargs": {"reasoning_effort": "low"},
            }
            req = urllib.request.Request(
                args.server.rstrip("/") + "/v1/chat/completions",
                data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=600) as response:
                data = json.load(response)
            choice = data["choices"][0]
            text = choice["message"].get("content") or ""
            passed = choice.get("finish_reason") == "stop" and score(case, text)
            kind = case["kind"]
            counts[kind] += 1
            hits[kind] += int(passed)
            record = {
                "label": args.label,
                "model": data.get("model"),
                "suite": digest,
                "id": i,
                "kind": kind,
                "passed": passed,
                "repeated": bool(re.search(r"(.{12,80})\1\1\1", text, re.DOTALL)),
                "reason": choice.get("finish_reason"),
                "reply": text,
                "usage": data.get("usage"),
            }
            f.write(json.dumps(record) + "\n")
            f.flush()
    print(json.dumps({k: [hits[k], n] for k, n in counts.items()}, indent=2))


if __name__ == "__main__":
    main()
