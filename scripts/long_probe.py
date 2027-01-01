"""Retrieval at long context through llama-server, for the teacher and the student alike.

    python scripts/long_probe.py --server http://127.0.0.1:8080 --docs /data/long/eval \
        --lengths 131072,262144,1048576 --depths 0.1,0.5,0.9 --out probe-student.jsonl

A short made-up fact (a code word and a number) is placed at a given depth of a held-out long-text
document (tg.longtext writes them to <LONG_DIR>/eval), the document is cut to about the given
number of tokens, and the question about the fact comes at the end. A trial passes when the
visible final answer is the number with optional terminal punctuation. Run it against llama-server serving the student
and serving the teacher (same -c, same cache type) and compare the pass rates per length and
depth; every trial's prompt size as the server counted it is in the output. The server needs a
context of at least the longest length plus --max-new.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import urllib.request

WORDS = ("kestrel", "basalt", "juniper", "quartz", "lantern", "meridian", "saffron", "tundra", "cobalt",
         "orchid", "falcon", "harbor")


def post(url: str, body: dict, timeout: int = 7200) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def needle(rng: random.Random) -> tuple[str, str, str]:
    """(fact, question, answer): a code word and a number that appear nowhere else."""
    word, number = rng.choice(WORDS), str(rng.randrange(100000, 999999))
    return (f"\n\nNote for later: the access number of the {word} archive is {number}.\n\n",
            f"What is the access number of the {word} archive? Answer with the number.", number)


def place(text: str, chars: int, depth: float, fact: str) -> str:
    """The first `chars` characters of text with `fact` at `depth` of them, at a line break."""
    body = text[:chars]
    at = int(len(body) * depth)
    brk = body.rfind("\n", 0, at)
    at = brk + 1 if brk > 0 else at
    return body[:at] + fact + body[at:]


def ask(server: str, prompt: str, max_new: int, effort: str) -> tuple[str, int]:
    """The visible final answer and the prompt tokens the server counted."""
    out = post(f"{server}/v1/chat/completions", {
        "messages": [{"role": "user", "content": prompt}], "max_tokens": max_new, "temperature": 0,
        "chat_template_kwargs": {"reasoning_effort": effort}})
    msg = out["choices"][0]["message"]
    text = msg.get("content") or ""
    return text, int(out.get("usage", {}).get("prompt_tokens", 0))


def correct(reply: str, answer: str) -> bool:
    """Score only the requested number. A sentence stop or emphasis is acceptable."""
    return bool(re.fullmatch(r"(\*\*|`)?" + re.escape(answer) + r"(?(1)\1)[.!。]?", reply.strip()))


def run(server: str, docs: list[str], lengths: list[int], depths: list[float], *, max_new: int,
        effort: str, seed: int, out) -> dict:
    rng = random.Random(seed)
    results: dict[tuple[int, float], list[bool]] = {}
    for path in docs:
        with open(path, encoding="utf-8") as f:
            text = f.read()
        n_doc = len(post(f"{server}/tokenize", {"content": text})["tokens"])
        per_token = len(text) / max(n_doc, 1)
        for length in lengths:
            if n_doc < length * 0.9:
                continue  # this document is too short for that length
            for depth in depths:
                fact, question, answer = needle(rng)
                body = place(text, int(length * 0.97 * per_token), depth, fact)
                prompt = f"{body}\n\n{question}"
                reply, n_prompt = ask(server, prompt, max_new, effort)
                ok = correct(reply, answer)
                in_range = 0.9 * length <= n_prompt <= 1.05 * length
                if in_range:
                    results.setdefault((length, depth), []).append(ok)
                out.write(json.dumps({"doc": os.path.basename(path), "length": length, "depth": depth,
                                      "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                                      "prompt_tokens": n_prompt, "in_range": in_range,
                                      "pass": ok if in_range else None, "exact": answer == reply.strip(), "answer": answer,
                                      "reply_tail": reply[-300:]}) + "\n")
                out.flush()
                print(f"{os.path.basename(path)} {length} tokens, depth {depth}: "
                      f"{'out of range' if not in_range else 'pass' if ok else 'FAIL'} ({n_prompt} prompt tokens)", flush=True)
    return {f"{length}@{depth}": sum(v) / len(v) for (length, depth), v in sorted(results.items())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--server", required=True, help="llama-server base URL")
    ap.add_argument("--docs", required=True, help="a folder of held-out long-text documents (.txt)")
    ap.add_argument("--lengths", default="131072,262144,1048576")
    ap.add_argument("--depths", default="0.1,0.5,0.9")
    ap.add_argument("--max-new", type=int, default=2048)
    ap.add_argument("--effort", default="low", help="reasoning effort for the answer")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True, help="one JSON line per trial")
    args = ap.parse_args(argv)
    docs = sorted(os.path.join(args.docs, n) for n in os.listdir(args.docs) if n.endswith(".txt"))
    if not docs:
        raise SystemExit(f"no .txt documents in {args.docs}")
    with open(args.out, "w", encoding="utf-8") as out:
        rates = run(args.server.rstrip("/"), docs, [int(x) for x in args.lengths.split(",")],
                    [float(x) for x in args.depths.split(",")], max_new=args.max_new, effort=args.effort,
                    seed=args.seed, out=out)
    print(json.dumps(rates, indent=1))
    return 0 if rates else 1


if __name__ == "__main__":
    sys.exit(main())
