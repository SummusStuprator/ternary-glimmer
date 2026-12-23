"""Streaming, packed token batches from a weighted mix of sources.

Source types (see configs/base.yaml):
  hf      Hugging Face dataset, streamed
  jsonl   local JSON-lines file
  random  random token ids, for smoke tests

Chat-style rows are rendered with the teacher's chat template so the student
sees exactly the format the teacher was tuned on. The format is detected per
row: `messages` / `conversations` lists, a `text` field, or prompt/response
pairs. Pretokenized rows bypass templating. Split membership is stable
across shuffling, epochs and distributed workers.
"""

from __future__ import annotations

import glob
import json
import random
import zlib
from collections.abc import Iterator

import torch

ROLE_MAP = {"human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant",
            "model": "assistant", "system": "system", "tool": "tool"}


def row_to_text(row: dict, tokenizer, src: dict, *, skip_special_tokens: bool = False) -> tuple[str | None, bool]:
    """Return (text, already_templated)."""
    def _strip(text: str) -> str:
        if skip_special_tokens and tokenizer is not None:
            for tok in getattr(tokenizer, "all_special_tokens", ()) or ():
                if tok:
                    text = text.replace(tok, "")
        return text

    if "input_ids" in row:
        return tokenizer.decode(row["input_ids"], skip_special_tokens=skip_special_tokens), True
    field = src.get("text_field")
    if field:
        val = row.get(field)
        return (val if isinstance(val, str) else None), False
    msgs = row.get("messages") or row.get("conversations")
    if isinstance(msgs, list) and msgs:
        norm = []
        for m in msgs:
            role = ROLE_MAP.get(str(m.get("role", m.get("from", ""))).lower())
            content = m.get("content", m.get("value"))
            if role is None or not isinstance(content, str):
                return None, False
            norm.append({"role": role, "content": content})
        return _strip(tokenizer.apply_chat_template(norm, tokenize=False)), True
    if isinstance(row.get("text"), str):
        return row["text"], False
    prompt = row.get("prompt") or row.get("instruction") or row.get("question")
    answer = row.get("response") or row.get("completion") or row.get("output") or row.get("answer")
    if isinstance(prompt, str) and isinstance(answer, str):
        return _strip(tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}],
            tokenize=False)), True
    return None, False


def _is_holdout(row: dict, mod: int) -> bool:
    # Rows that share a conversation id stay on the same side. Hash the row
    # itself, since positions change when files are shuffled or sharded.
    key = row.get("primary_id") or row.get("id") or row.get("text")
    if key is None:
        key = json.dumps(row.get("messages", row.get("input_ids", row)), sort_keys=True,
                         ensure_ascii=False, default=str)
    return zlib.crc32(str(key).encode("utf-8")) % mod == 0


def _rows(src: dict, rank: int, world: int, seed: int, holdout: bool) -> Iterator[dict]:
    """Iterate one source once. Only the training token stream repeats."""
    kind = src.get("type", "hf")
    mod = int(src.get("holdout_mod", 0) or 0)
    if mod < 0 or mod == 1:
        raise ValueError("holdout_mod must be zero or at least two")

    def keep(row: dict) -> bool:
        return not mod or src.get("eval_only") or _is_holdout(row, mod) == holdout

    if kind == "hf":
        from datasets import load_dataset
        from datasets.distributed import split_dataset_by_node
        ds = load_dataset(src["path"], src.get("name"), split=src.get("split", "train"), streaming=True)
        if not holdout:
            ds = ds.shuffle(seed=seed, buffer_size=int(src.get("shuffle_buffer", 10_000)))
        ds = split_dataset_by_node(ds, rank=rank, world_size=world)
        yield from filter(keep, ds)
    elif kind == "jsonl":
        files = sorted(glob.glob(src["path"]))  # one file or a glob of shards
        if not files:
            raise FileNotFoundError(f"no files match {src['path']}")
        if not holdout:
            random.Random(seed).shuffle(files)
        i = 0
        for path in files:
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    if i % world == rank:
                        row = json.loads(line)
                        if keep(row):
                            yield row
                    i += 1
    elif kind == "random":
        g = random.Random(f"{seed}:{rank}:{holdout}")
        for _ in range(int(src.get("rows", 10**9)) if not holdout else 64):
            yield {"ids": [g.randrange(int(src["vocab"])) for _ in range(g.randrange(16, 512))]}
    else:
        raise ValueError(f"unknown source type {kind}")


def _token_docs(src: dict, tokenizer, rank, world, seed, holdout) -> Iterator[list[int]]:
    eos = tokenizer.eos_token_id if tokenizer is not None else 0
    while True:
        emitted = False
        for row in _rows(src, rank, world, seed, holdout):
            ids = row.get("input_ids", row.get("ids"))
            if ids is None:
                text, templated = row_to_text(row, tokenizer, src)
                if not text:
                    continue
                ids = tokenizer(text, add_special_tokens=not templated)["input_ids"]
            if not ids:
                continue
            emitted = True
            yield list(ids) + ([eos] if eos is not None and ids[-1] != eos else [])
        if holdout or src.get("type") == "random":
            return
        if not emitted:
            raise ValueError(f"no usable training rows in {src['path']} for rank {rank}")
        seed += 1


def _source_weight(src: dict, holdout: bool) -> float:
    if holdout:
        default = 1.0 if src.get("eval_only") else src.get("weight", 1.0)
        return float(src.get("eval_weight", default))
    return float(src.get("weight", 1.0))


def packed_batches(sources: list[dict], tokenizer, *, seq_len: int, batch_size: int,
                   rank: int = 0, world: int = 1, seed: int = 0, holdout: bool = False,
                   max_batches: int | None = None, positions: bool = False) -> Iterator:
    """Yield LongTensor[batch_size, seq_len]. Documents are concatenated with EOS.

    A document of seq_len tokens or more is cut into whole rows from its end,
    so its last tokens (the teacher's turn in an agent run) keep as much of
    the run before them as fits; only the leftover start is packed with others.
    With positions=True, yield (ids, position_ids) instead. Position ids
    restart at 0 for every document, which makes transformers mask attention
    between packed documents, as at inference."""
    if holdout:
        srcs = [s for s in sources if (s.get("eval_only") or s.get("holdout_mod")) and _source_weight(s, True) > 0]
    else:
        srcs = [s for s in sources if not s.get("eval_only") and _source_weight(s, False) > 0]
    if min(seq_len, batch_size, world) < 1 or (max_batches is not None and max_batches < 1):
        raise ValueError("batch counts, sequence length and world size must be positive")
    iters = [_token_docs(s, tokenizer, rank, world, seed + i, holdout) for i, s in enumerate(srcs)]
    weights = [_source_weight(s, holdout) for s in srcs]
    rng = random.Random(seed + 17 * rank)
    buf: list[int] = []
    pos: list[int] = []
    rows: list[tuple[list[int], list[int]]] = []
    made = 0
    while iters:
        i = rng.choices(range(len(iters)), weights=weights)[0]
        try:
            doc = next(iters[i])
        except StopIteration:
            del iters[i], weights[i]
            continue
        head = len(doc) % seq_len
        rows += [(doc[j:j + seq_len], list(range(seq_len))) for j in range(head, len(doc), seq_len)]
        buf.extend(doc[:head])
        pos.extend(range(head))
        while len(buf) >= seq_len:
            rows.append((buf[:seq_len], pos[:seq_len]))
            buf, pos = buf[seq_len:], pos[seq_len:]
        while len(rows) >= batch_size:
            batch, rows = rows[:batch_size], rows[batch_size:]
            ids = torch.tensor([r[0] for r in batch], dtype=torch.long)
            yield (ids, torch.tensor([r[1] for r in batch], dtype=torch.long)) if positions else ids
            made += 1
            if max_batches is not None and made >= max_batches:
                return
