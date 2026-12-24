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

from .attention import cu_seqlens_from_positions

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


def _rows(src: dict, rank: int, world: int, seed: int, holdout: bool, *,
          cursor: dict | None = None, counters: dict | None = None, epoch: int = 0) -> Iterator[dict]:
    """Iterate one source once. Only the training token stream repeats.

    jsonl training rows are shuffled globally across all files of the source
    within a buffer of `shuffle_buffer` rows. `cursor` (a mutable dict) tracks
    the epoch in "_epoch" and, per file, the lines already consumed in that
    epoch, so a resumed run continues where it stopped instead of restarting
    at line 1; when a pass over the files ends the line counts reset, so rows
    only repeat once an epoch is over. Rows still in the shuffle buffer (or
    prefetched) when a run stops are skipped on resume, never repeated. Holdout
    streams stay deterministic (no shuffle, no cursor)."""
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
        rng = random.Random(seed)
        if not holdout:
            rng.shuffle(files)
        buf_size = 0 if holdout else int(src.get("shuffle_buffer", 10_000))
        if buf_size < 0:
            raise ValueError("shuffle_buffer must be nonnegative")
        if cursor is not None and not holdout and int(cursor.get("_epoch", 0)) != epoch:
            cursor.clear()
            cursor["_epoch"] = epoch  # a new epoch starts every file at line 1
        buf: list[dict] = []
        for path in files:
            start = 0 if holdout or cursor is None else int(cursor.get(path, 0))
            with open(path, encoding="utf-8") as f:
                for i, line in enumerate(f):
                    if i < start:
                        continue
                    if cursor is not None and not holdout:
                        cursor[path] = i + 1
                    if not line.strip():
                        continue
                    if i % world == rank:
                        row = json.loads(line)
                        if keep(row):
                            if buf_size:
                                buf.append(row)
                                if len(buf) >= buf_size:
                                    yield buf.pop(rng.randrange(len(buf)))
                            else:
                                yield row
        while buf:
            yield buf.pop(rng.randrange(len(buf)))
        if cursor is not None and not holdout:
            cursor.clear()
            cursor["_epoch"] = epoch + 1  # the epoch is over; the next pass restarts at line 1
    elif kind == "random":
        g = random.Random(f"{seed}:{rank}:{holdout}")
        for _ in range(int(src.get("rows", 10**9)) if not holdout else 64):
            yield {"ids": [g.randrange(int(src["vocab"])) for _ in range(g.randrange(16, 512))]}
    else:
        raise ValueError(f"unknown source type {kind}")


def _token_docs(src: dict, tokenizer, rank, world, seed, holdout, *,
                with_meta: bool = False, cursor: dict | None = None,
                counters: dict | None = None, epoch: int = 0) -> Iterator:
    eos = tokenizer.eos_token_id if tokenizer is not None else 0
    # Optional length band, e.g. a late long-context stage that reads only the
    # long agent cuts: {..., min_tokens: 8193, max_tokens: 16384}. The band is
    # applied to the document after the EOS append, so it counts the EOS.
    lo, hi = int(src.get("min_tokens") or 0), int(src.get("max_tokens") or 0)
    while True:
        emitted = False
        for row in _rows(src, rank, world, seed, holdout, cursor=cursor, counters=counters,
                         epoch=epoch):
            if row.get("images"):
                # Multimodal training has not landed yet; skip and count.
                if counters is not None:
                    counters["images"] = counters.get("images", 0) + 1
                continue
            ids = row.get("input_ids", row.get("ids"))
            pretok = ids is not None
            if ids is None:
                text, templated = row_to_text(row, tokenizer, src)
                if not text:
                    continue
                ids = tokenizer(text, add_special_tokens=not templated)["input_ids"]
            if not ids:
                continue
            finish = row.get("finish") if pretok else None
            # Generated rows keep their real stop token when finish=="stop", and
            # should not get a fabricated EOS when cut off by finish=="length".
            append_eos = (finish is None) and (eos is not None and ids[-1] != eos)
            doc = list(ids) + ([eos] if append_eos else [])
            if len(doc) < lo or (hi and len(doc) > hi):
                if counters is not None:
                    key = "short" if len(doc) < lo else "overlong"
                    counters[key] = counters.get(key, 0) + 1
                continue  # before `emitted`, so a band nothing falls into fails loudly
            emitted = True
            if with_meta:
                nt = row.get("new_tokens") if pretok else None
                yield doc, (int(nt) if isinstance(nt, int) and nt > 0 else None)
            else:
                yield doc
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


def _pad_id(tokenizer) -> int:
    if tokenizer is None:
        return 0
    if tokenizer.pad_token_id is not None:
        return int(tokenizer.pad_token_id)
    if tokenizer.eos_token_id is not None:
        return int(tokenizer.eos_token_id)
    return 0


def _flush_bin(toks: list[int], poss: list[int], seq_len: int, pad: int) -> tuple[list[int], list[int], list[bool]]:
    n = len(toks)
    rem = seq_len - n
    if rem == 0:
        return toks, poss, [True] * seq_len
    return toks + [pad] * rem, poss + [0] * rem, [True] * n + [False] * rem


def _generated_window(length: int, new_tokens: int, seq_len: int) -> int:
    """Start of the seq_len window of an overlength generated doc that keeps
    the start of the teacher's answer together with at least a quarter row
    of the prompt right before it (all of the answer, if it fits)."""
    prompt_len = max(0, length - new_tokens)
    min_prompt = min(prompt_len, max(1, seq_len // 4))
    keep_answer = min(new_tokens, seq_len - min_prompt)
    return max(0, prompt_len + keep_answer - seq_len)


def packed_batches(sources: list[dict], tokenizer, *, seq_len: int, batch_size: int,
                   rank: int = 0, world: int = 1, seed: int = 0, holdout: bool = False,
                   max_batches: int | None = None, positions: bool = False,
                   return_mask: bool = False, pack_bins: int = 16,
                   cursor: dict | None = None, counters: dict | None = None,
                   epoch: int = 0, varlen: bool = False) -> Iterator:
    """Yield packed token batches of shape [batch_size, seq_len].

    Documents of length <= seq_len are placed intact via best-fit bin packing so
    short examples are never split across rows; partially filled bins are right-padded
    when flushed and marked False in the valid-token mask. An overlength generated row
    (carrying `new_tokens`) gets one window holding the start of the answer and the
    prompt right before it; its remaining start and end still train as further
    pieces. Other overlength documents are sliced into full rows from their end.
    Pieces shorter than a row are bin-packed like documents.
    With positions=True, yield (ids, position_ids) — or (ids, position_ids, mask)
    when return_mask=True — with position_ids restarting at 0 for each document.
    With varlen=True, instead yield (ids, position_ids, mask, cu_seq_lens_q,
    cu_seq_lens_k, max_length_q, max_length_k) with the batch flattened to
    [1, batch_size * seq_len] and the cu_seq_lens/max_lengths precomputed on
    CPU from position_ids (no device syncs in the step).
    `cursor` (mutated in place) records per source and file how many lines of the
    current `epoch` were consumed, so a resumed run continues instead of repeating
    rows (pass the same `epoch` on resume; a cursor from a different epoch resets
    to line 1); `counters` (mutated in place) counts skipped image rows and band
    drops.
    """
    if holdout:
        srcs = [s for s in sources if (s.get("eval_only") or s.get("holdout_mod")) and _source_weight(s, True) > 0]
    else:
        srcs = [s for s in sources if not s.get("eval_only") and _source_weight(s, False) > 0]
    if min(seq_len, batch_size, world, pack_bins) < 1 or (max_batches is not None and max_batches < 1):
        raise ValueError("batch counts, sequence length, pack_bins and world size must be positive")
    iters = [_token_docs(s, tokenizer, rank, world, seed + i, holdout, with_meta=True,
                         cursor=None if cursor is None else cursor.setdefault(str(i), {}),
                         counters=counters, epoch=epoch)
             for i, s in enumerate(srcs)]
    weights = [_source_weight(s, holdout) for s in srcs]
    rng = random.Random(seed + 17 * rank)
    pad = _pad_id(tokenizer)
    bins: list[tuple[list[int], list[int]]] = []
    rows: list[tuple[list[int], list[int], list[bool]]] = []
    made = 0

    def place(seg: list[int]) -> None:
        if not seg:
            return
        if len(seg) == seq_len:
            rows.append((seg, list(range(seq_len)), [True] * seq_len))
            return
        best_idx, best_space = -1, seq_len + 1
        for idx, (bt, _) in enumerate(bins):
            space = seq_len - len(bt) - len(seg)
            if 0 <= space < best_space:
                best_idx, best_space = idx, space
        if best_idx >= 0:
            bt, bp = bins[best_idx]
            bt.extend(seg)
            bp.extend(range(len(seg)))
            if len(bt) == seq_len:
                bins.pop(best_idx)
                rows.append((bt, bp, [True] * seq_len))
        else:
            bins.append((list(seg), list(range(len(seg)))))
            if len(bins) > pack_bins:
                fullest = max(range(len(bins)), key=lambda idx: len(bins[idx][0]))
                bt, bp = bins.pop(fullest)
                rows.append(_flush_bin(bt, bp, seq_len, pad))

    def split(seg: list[int]) -> None:
        head = len(seg) % seq_len
        for j in range(head, len(seg), seq_len):
            rows.append((seg[j:j + seq_len], list(range(seq_len)), [True] * seq_len))
        place(seg[:head])

    def emit(batch):
        ids = torch.tensor([r[0] for r in batch], dtype=torch.long)
        if varlen:
            pos = torch.tensor([r[1] for r in batch], dtype=torch.long).reshape(1, -1)
            mask = torch.tensor([r[2] for r in batch], dtype=torch.bool).reshape(1, -1)
            cu, max_len = cu_seqlens_from_positions(pos)
            return (ids.reshape(1, -1), pos, mask, cu, cu.clone(), max_len, max_len)
        if not positions and not return_mask:
            return ids
        pos = torch.tensor([r[1] for r in batch], dtype=torch.long)
        if return_mask:
            mask = torch.tensor([r[2] for r in batch], dtype=torch.bool)
            return (ids, pos, mask) if positions else (ids, mask)
        return ids, pos

    while iters:
        i = rng.choices(range(len(iters)), weights=weights)[0]
        try:
            doc, new_tokens = next(iters[i])
        except StopIteration:
            del iters[i], weights[i]
            continue
        if len(doc) <= seq_len:
            place(doc)
        elif new_tokens is not None:
            start = _generated_window(len(doc), new_tokens, seq_len)
            rows.append((doc[start:start + seq_len], list(range(seq_len)), [True] * seq_len))
            split(doc[:start])
            split(doc[start + seq_len:])
        else:
            split(doc)
        while len(rows) >= batch_size:
            batch, rows = rows[:batch_size], rows[batch_size:]
            yield emit(batch)
            made += 1
            if max_batches is not None and made >= max_batches:
                return

    # Finite streams (e.g. holdout): flush remaining open bins fullest-first.
    bins.sort(key=lambda b: len(b[0]), reverse=True)
    for bt, bp in bins:
        rows.append(_flush_bin(bt, bp, seq_len, pad))
    while len(rows) >= batch_size:
        batch, rows = rows[:batch_size], rows[batch_size:]
        yield emit(batch)
        made += 1
        if max_batches is not None and made >= max_batches:
            return
