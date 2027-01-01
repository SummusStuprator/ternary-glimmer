"""Stage B of the single-machine pipeline: end-to-end tuning of scales and norms (E2E-QP).

    torchrun --standalone --nproc_per_node=2 -m tg.e2eqp --config configs/cluster.yaml
    python -m tg.e2eqp --config configs/cluster.yaml --eval-only

The ternary codes from stage A stay frozen. What trains is every group scale, every norm and the
final norm, against KL(teacher || student) over the full vocabulary at temperature 1, through the
teacher's frozen output head (built chunk by chunk, never as a full logit tensor).

The data comes in chunks of generated rows. For each chunk the teacher runs layer-major (each of its
layers streams from the page cache once per chunk, not once per step) and keeps only its final
hidden states. The student then trains on the chunk with all its packed codes resident on the GPU,
dequantising each layer inside an activation checkpoint so the backward pass recomputes it.
State (scales, norms, optimizer, data cursor) is saved atomically every few minutes and on SIGTERM.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import signal
import time
from dataclasses import dataclass

import torch
from torch.utils.checkpoint import checkpoint

from . import losses
from .blockap import (
    Dist,
    Streams,
    advance,
    apply_overrides,
    batch_context,
    content_digest,
    fit_window,
    generated_row,
    get,
    interleaved_lines,
    is_holdout,
    log,
    long_rows,
    lr_at,
    row_files,
    stack_options,
)
from .quant import EPS
from .stream import (
    LINEARS,
    NORMS,
    Stack,
    dequant,
    host_checkpoint,
    length_batches,
    unpack_codes,
)

STOP = {"flag": False}
KV = ("self_attn.k_proj", "self_attn.v_proj")  # kept in full precision (quant.exclude)


class Student:
    """All student layers: frozen packed codes (GPU), trainable scales and norms."""

    def __init__(self, stack: Stack, state_dir: str, device, *, codes_on_gpu: bool = True, train_kv: bool = False,
                 host_tokens: int | None = None):
        # a batch of more than host_tokens tokens (default: the stack's long_tokens or more) keeps
        # each layer's input in pinned host memory; stage B passes its micro-batch size, so every
        # long-text row does, whatever its length
        self.stack, self.device, self.host_tokens = stack, device, host_tokens
        self.override: dict[int, set[str]] = {}  # layer -> linear names run from teacher BF16 (--probe)
        self.codes, self.frozen = [], []
        self.scales = torch.nn.ParameterList()
        self.norms = torch.nn.ParameterList()
        self.layout = []  # per layer: names of ternary linears, in order
        self.kv = torch.nn.ParameterList()  # with train_kv: k_proj and v_proj, trained in fp32
        self._kv_at = []  # per layer: {name: index in self.kv}
        digest = hashlib.sha256()
        for i in range(stack.n_layers):
            path = os.path.join(state_dir, f"layer_{i:03d}.pt")
            if not os.path.isfile(path):
                raise SystemExit(f"stage A is not finished: {path} is missing")
            st = torch.load(path, weights_only=True)
            for name in sorted(st):
                if not name.endswith(".latent"):
                    digest.update(f"{i}/{name}".encode())
                    digest.update(st[name].detach().cpu().contiguous().view(torch.uint8).numpy())
            names = [n for n in LINEARS if f"{n}.codes" in st]
            self.layout.append(names)
            where = device if codes_on_gpu else "cpu"
            self.codes.append({n: (st[f"{n}.codes"].to(where) if codes_on_gpu else st[f"{n}.codes"].pin_memory()
                                   if device.type == "cuda" else st[f"{n}.codes"]) for n in names})
            teacher = None
            kept, kv_at = {}, {}
            for n in LINEARS:
                if n in names:
                    continue
                if f"{n}.weight" in st:
                    w = st[f"{n}.weight"]
                else:
                    teacher = teacher or stack.weights.layer(i)
                    w = teacher[f"{n}.weight"]
                if train_kv and n in KV:
                    kv_at[n] = len(self.kv)
                    self.kv.append(torch.nn.Parameter(w.to(device, torch.float32)))
                else:
                    kept[n] = w.to(device, stack.dtype)
            self.frozen.append(kept)
            self._kv_at.append(kv_at)
            for n in names:
                self.scales.append(torch.nn.Parameter(st[f"{n}.scales"].to(device, torch.float32)))
            for n in NORMS:
                self.norms.append(torch.nn.Parameter(st[f"{n}.weight"].to(device, torch.float32)))
        norm = os.path.join(state_dir, "final_norm.pt")  # a trained one (stage B's export, the pipeline's)
        self.final_norm = torch.nn.Parameter(
            torch.load(norm, weights_only=True)["weight"].to(device, torch.float32) if os.path.isfile(norm)
            else stack.norm.weight.detach().clone().float())
        digest.update(self.final_norm.detach().cpu().contiguous().numpy())
        self.source_digest = digest.hexdigest()
        self._scale_at, k = [], 0
        for names in self.layout:
            self._scale_at.append(k)
            k += len(names)

    def params(self) -> list[torch.nn.Parameter]:
        return [*self.scales, *self.norms, self.final_norm, *self.kv]

    def scale(self, i: int, j: int) -> torch.Tensor:
        """Scale j of layer i as used and saved: positive and at least EPS, as in stage A.
        Every bf16 value from 2**-17 up is exact as an fp16 GGUF block scale, so a scale
        that drifts towards zero still exports without rounding."""
        return self.scales[self._scale_at[i] + j].abs().clamp_min(EPS)

    def layer_params(self, i: int) -> dict[str, torch.Tensor]:
        out = {}
        ov = self.override.get(i)
        teacher = self.stack.weights.layer(i) if ov else None
        for j, n in enumerate(self.layout[i]):
            if ov and n in ov:
                out[f"{n}.weight"] = teacher[f"{n}.weight"].to(self.device, self.stack.dtype)
            else:
                codes = unpack_codes(self.codes[i][n].to(self.device, non_blocking=True))
                out[f"{n}.weight"] = dequant(codes, self.scale(i, j)).to(self.stack.dtype)
        for n, w in self.frozen[i].items():
            out[f"{n}.weight"] = w
        for n, k in self._kv_at[i].items():
            out[f"{n}.weight"] = self.kv[k].to(self.stack.dtype)
        for j, n in enumerate(NORMS):
            out[f"{n}.weight"] = self.norms[i * len(NORMS) + j]
        return out

    def trainables(self, i: int) -> list[torch.Tensor]:
        """The scales and norms of layer i."""
        k = self._scale_at[i]
        return [*(self.scales[k + j] for j in range(len(self.layout[i]))),
                *(self.norms[i * len(NORMS) + j] for j in range(len(NORMS))),
                *(self.kv[j] for j in self._kv_at[i].values())]

    def forward(self, ids: torch.Tensor, attn: torch.Tensor, *, ckpt: bool = True) -> torch.Tensor:
        x = self.stack.embed(ids)
        ctx = batch_context(self.stack, x, attn.to(self.device))
        # a long batch keeps each layer's input in pinned host memory instead of on the GPU
        long = (ids.numel() > self.host_tokens if self.host_tokens is not None
                else ids.numel() >= self.stack.long_tokens)
        for i in range(self.stack.n_layers):
            def run(h, i=i):
                return self.stack.run(i, self.layer_params(i), h, ctx)
            if ckpt and torch.is_grad_enabled():
                x = host_checkpoint(run, x, self.trainables(i)) if long else checkpoint(run, x, use_reentrant=False)
            else:
                x = run(x)
        return torch.func.functional_call(self.stack.norm, {"weight": self.final_norm}, (x,), strict=True)

    def save_states(self, state_dir: str, out_dir: str) -> None:
        """Stage A's layer files with the tuned scales and norms, plus the final norm."""
        os.makedirs(out_dir, exist_ok=True)
        for i in range(self.stack.n_layers):
            st = torch.load(os.path.join(state_dir, f"layer_{i:03d}.pt"), weights_only=True)
            for j, n in enumerate(self.layout[i]):
                st[f"{n}.scales"] = self.scale(i, j).detach().float().cpu()
                st.pop(f"{n}.latent", None)  # the latent no longer matches the tuned scales
            for j, n in enumerate(NORMS):
                st[f"{n}.weight"] = self.norms[i * len(NORMS) + j].detach().float().cpu()
            for n, k in self._kv_at[i].items():
                st[f"{n}.weight"] = self.kv[k].detach().to(torch.bfloat16).cpu()
            path = os.path.join(out_dir, f"layer_{i:03d}.pt")
            torch.save(st, path + ".tmp")
            os.replace(path + ".tmp", path)
        path = os.path.join(out_dir, "final_norm.pt")
        torch.save({"weight": self.final_norm.detach().float().cpu()}, path + ".tmp")
        os.replace(path + ".tmp", path)


def seq_len(cfg: dict) -> int:
    """The longest generated sequence trained or evaluated.

    With e2eqp.gen_max_len set (e.g. 32768 for PROFILE=long agent/long-doc shards), generated
    rows up to that length stay whole and use host checkpoints + piecewise layers just like
    long-text rows. Otherwise capped at min(max_len, micro_tokens)."""
    gen_max = int(get(cfg, "e2eqp.gen_max_len", 0) or 0)
    if gen_max > 0:
        return gen_max
    return min(int(get(cfg, "e2eqp.max_len", 8192)), int(get(cfg, "e2eqp.micro_tokens", 4096)))


@dataclass
class WindowCursor:
    """Stage C window references emitted across generated epochs, including any replayed prefix."""
    count: int = 0


def long_windows(pattern: str, cut: int, start: int = 0, *, by_window=False, seed=0,
                 windows: WindowCursor | None = None):
    """Visit documents in turn or shuffle all their windows, retaining the first token.

    Keep the small long-text corpus as compact integers. Read each JSON row only once.
    Align a partial last window to the end of the document for constant batch sizes.
    """
    from array import array
    if cut < 2:
        raise ValueError("long_max_len must be at least two")
    docs = [(kind, array("I", ids)) for kind, ids in long_rows(pattern, holdout=False)]
    width = cut - 1
    if by_window and docs:
        # A document can be many times longer than another. Give each window the
        # same number of visits in C. Only shuffle references, never token arrays.
        refs = [(i, min(j, max(0, len(ids) - cut)))
                for i, (_, ids) in enumerate(docs) for j in range(0, len(ids) - 1, width)]
        # A generated epoch can end before the long-text permutation does.
        # Reconstruct the current pass in O(len(refs)) even after a late restart.
        cycle, offset = divmod(windows.count, len(refs)) if windows and refs else (start, 0)
        while refs:
            order = refs.copy()
            random.Random(f"long:{seed}:{cycle}").shuffle(order)
            cycle += 1
            for index in range(offset, len(order)):
                i, at = order[index]
                if windows is not None:
                    windows.count += 1
                kind, ids = docs[i]
                yield kind, [ids[0], *ids[at + 1:at + cut]]
            offset = 0
        return
    turn = start
    while docs:
        for kind, ids in docs:
            windows = max(1, (len(ids) - 1 + width - 1) // width)
            at = min((turn % windows) * width, max(0, len(ids) - cut))
            yield kind, [ids[0], *ids[at + 1:at + cut]]
        turn += 1


def rows(cfg: dict, *, holdout: bool, files: list[str] | None = None, windows: WindowCursor | None = None):
    """(kind, ids, answer) of generated rows with token ids, all files read in turn (answer: how many
    of the last ids are the teacher's final answer). Stage A uses the same family split.
    With e2eqp.long_data, long_share comes from rotating windows of long documents."""
    short = generated_rows(cfg, holdout=holdout, files=files)
    pattern = get(cfg, "e2eqp.long_data")
    share = float(get(cfg, "e2eqp.long_share", 0.25)) if pattern and not holdout else 0.0
    if not 0 <= share < 1:
        raise ValueError("long_share must be in [0, 1)")
    if share == 0:
        yield from short
        return
    cut = int(get(cfg, "e2eqp.long_max_len", 32768))
    longs = long_windows(pattern, cut, int(get(cfg, "e2eqp.long_start", 0)),
                         by_window=get(cfg, "e2eqp.long_by_window", False), seed=cfg.get("seed", 0), windows=windows)
    n_short = n_long = 0
    while True:
        if longs is not None and n_long < share * (n_short + n_long):
            item = next(longs, None)
            if item is None:
                if get(cfg, "e2eqp.require_budget", False):
                    raise SystemExit("long_data contains no long training rows")
                longs = None
                continue
            kind, ids = item
            n_long += len(ids)
            yield kind, ids, 0  # no answer: the teacher only reads
            continue
        item = next(short, None)
        if item is None:
            return
        n_short += len(item[1])
        yield item


def generated_rows(cfg: dict, *, holdout: bool, files: list[str] | None = None):
    every, n = int(get(cfg, "e2eqp.holdout_every", 200)), seq_len(cfg)
    src_files = files if files is not None else row_files(get(cfg, "e2eqp.data"))
    for line in interleaved_lines(src_files):
        row = generated_row(line)
        if is_holdout(line, every, row) != holdout:
            continue
        ids = row.get("input_ids")
        if ids and len(ids) >= 2:
            seq = fit_window(ids, n)  # keeps the end, so the answer stays whole as far as it fits
            yield str(row.get("kind") or "chat"), seq, min(int(row.get("new_tokens") or 0), len(seq) - 1)


EVAL_POOL = 4  # held-out rows read per evaluation row, before the kinds take turns


def eval_rows(cfg: dict) -> list[tuple[str, list[int]]]:
    """The held-out rows to evaluate on, the same on every rank: EVAL_POOL times eval_rows are read
    from all files in turn, then the kinds take turns, so rare kinds and the long band count too."""
    want = int(get(cfg, "e2eqp.eval_rows", 64))
    by_kind: dict[str, list[list[int]]] = {}
    for n, (kind, ids, _answer) in enumerate(rows(cfg, holdout=True), 1):
        by_kind.setdefault(kind, []).append(ids)
        if n >= EVAL_POOL * want:
            break
    out = []
    while len(out) < want and any(by_kind.values()):
        for kind in sorted(by_kind):
            if by_kind[kind] and len(out) < want:
                out.append((kind, by_kind[kind].pop(0)))
    return out


def chunks(cfg: dict, rank: int, world: int, cursor: int, *, files: list[str] | None = None,
           windows: WindowCursor | None = None):
    """This rank's chunks of training sequences: (sequences, answer lengths, resume cursor).

    Every rank reads every row from `cursor` on and cuts the same chunks. Rows longer than a
    micro-batch (long text or PROFILE=long generated rows) are sorted longest-first and dealt out
    in turn, so each rank holds matched lengths; then the other rows go, in order, to the rank
    holding the fewest tokens, which evens the ranks out to within a row. A chunk ends once it
    holds chunk_tokens per rank; if its long rows do not pair up, it ends before the unpaired
    ones and the next chunk starts with them. Either way the cursor is the first row of the next
    chunk, so a resumed run repeats nothing. (When long rows are too rare to pair within half a
    chunk, a chunk reads on until they do.) At the end of the data, long rows beyond a multiple
    of the rank count are left out."""
    size = int(get(cfg, "e2eqp.chunk_tokens", 262144)) * world
    micro = int(get(cfg, "e2eqp.micro_tokens", 4096))

    def deal(items):
        """Long rows sorted longest-first and dealt in turn, then each other row to the lightest rank."""
        loads, buf, answers = [0] * world, [], []
        longs = sorted((x for x in items if len(x[0]) > micro), key=lambda x: -len(x[0]))
        for j, (ids, answer) in enumerate(longs + [x for x in items if len(x[0]) <= micro]):
            r = j % world if j < len(longs) else min(range(world), key=lambda q: (loads[q], q))
            loads[r] += len(ids)
            if r == rank:
                buf.append(ids)
                answers.append(answer)
        return buf, answers

    items, first, have, k = [], cursor, [0], cursor - 1  # have[j]: tokens in items[:j]
    for k, (_kind, ids, answer) in enumerate(rows(cfg, holdout=False, files=files, windows=windows)):
        if k < cursor:
            continue
        items.append((ids, answer))
        have.append(have[-1] + len(ids))
        if have[-1] < size:
            continue
        longs_at = [j for j, (x, _a) in enumerate(items) if len(x) > micro]
        extra = len(longs_at) % world
        cut = longs_at[-extra] if extra else len(items)
        if have[cut] < size // 2:
            continue  # too few long rows yet to pair: read on until they do
        yield *deal(items[:cut]), first + cut
        items, first, have = items[cut:], first + cut, [h - have[cut] for h in have[cut:]]
    longs_at = [j for j, (x, _a) in enumerate(items) if len(x) > micro]
    drop = set(longs_at[len(longs_at) - len(longs_at) % world:])
    items = [x for j, x in enumerate(items) if j not in drop]
    if len(items) >= world:  # every rank gets a row
        yield *deal(items), k + 1


def token_weights(mask: torch.Tensor, lengths: list[int], answers: list[int], answer_weight: float) -> torch.Tensor:
    """Per-token KL weights of a padded batch: 1 on every real token, answer_weight on the
    positions that predict the teacher's final answer (the token before each answer token)."""
    w = mask.float()
    if answer_weight != 1.0:
        for b, (n, a) in enumerate(zip(lengths, answers, strict=True)):
            if a > 0:
                w[b, n - a - 1:n - 1] = answer_weight
    return w


def teacher_hidden(stack: Stack, seqs: list[list[int]], dev, micro: int) -> Streams:
    """Final hidden states of the teacher (after its final norm) for `seqs`, layer-major."""
    st = Streams(seqs, stack.config.hidden_size, pin=dev.type == "cuda", dtype=stack.dtype, student=False)
    for batch in length_batches(st.lengths, micro):
        ids, _ = pad(st, batch)
        st.scatter(st.x_t, batch, stack.embed(ids).cpu())
    for i in range(stack.n_layers):
        advance(stack, i, st, st.x_t, stack.teacher_params(i), dev, micro)
    for batch in length_batches(st.lengths, micro):
        x, _ = st.gather(st.x_t, batch, dev)
        with torch.no_grad():
            st.scatter(st.x_t, batch, stack.final(x))
    return st


def pad(st: Streams, batch: list[int]):
    rows = [st.seqs[j] for j in batch]
    n = max(len(r) for r in rows)
    ids = torch.zeros((len(rows), n), dtype=torch.long)
    attn = torch.zeros((len(rows), n), dtype=torch.long)
    for b, r in enumerate(rows):
        ids[b, : len(r)] = torch.tensor(r)
        attn[b, : len(r)] = 1
    return ids, attn


def save_ckpt(path: str, student: Student, opt, meta: dict) -> None:
    torch.save({"scales": [p.detach().cpu() for p in student.scales],
                "norms": [p.detach().cpu() for p in student.norms],
                "kv": [p.detach().cpu() for p in student.kv],
                "final_norm": student.final_norm.detach().cpu(), "opt": opt.state_dict(), "meta": meta},
               path + ".tmp")
    os.replace(path + ".tmp", path)


def agree_on_checkpoint(opt, meta: dict, have: bool, dist: Dist) -> dict:
    """Give every rank the newest checkpoint. Rank 0 alone writes it, into its own machine's folder,
    and after a restart rank 0 may be on another machine: the lowest rank holding the newest one
    sends its parameters, optimizer state and progress to the others. Ranks that all loaded the
    same checkpoint exchange nothing."""
    mine = int(meta["step"]) if have else -1
    newest = -dist.min_int(-mine)
    if newest < 0 or dist.min_int(mine) == newest:
        return meta  # no rank has one, or every rank loaded the newest
    src = dist.min_int(dist.rank if mine == newest else dist.world)
    params = [p for g in opt.param_groups for p in g["params"]]
    with torch.no_grad():
        for p in params:
            dist.broadcast(p.data, src=src)
            st = opt.state[p]
            if not st:  # what AdamW's first step would create, then the sender's values
                st["step"] = torch.tensor(0.0)
                st["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                st["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)
            dist.broadcast(st["exp_avg"], src=src)
            dist.broadcast(st["exp_avg_sq"], src=src)
    steps = dist.broadcast_obj([float(opt.state[p]["step"]) for p in params], src=src)
    for p, s in zip(params, steps, strict=True):
        opt.state[p]["step"].fill_(s)
    return dist.broadcast_obj(meta, src=src)


def load_ckpt(path: str, student: Student, opt) -> dict:
    # Each rank owns one device. AdamW.load_state_dict will place its moments there.
    ck = torch.load(path, weights_only=True, map_location="cpu")
    with torch.no_grad():
        for p, v in zip(student.scales, ck["scales"], strict=True):
            p.copy_(v)
        for p, v in zip(student.norms, ck["norms"], strict=True):
            p.copy_(v)
        student.final_norm.copy_(ck["final_norm"])
        for p, v in zip(student.kv, ck.get("kv", []), strict=True):
            p.copy_(v)
    opt.load_state_dict(ck["opt"])
    return ck["meta"]


def panel_identity(held, dist: Dist) -> dict:
    """Bind the metric to ordered token IDs and kinds, including the actual truncation."""
    digest = hashlib.sha256()
    for row in held:
        digest.update(json.dumps(row, ensure_ascii=True, separators=(",", ":")).encode())
        digest.update(b"\n")
    identity = {"sha256": digest.hexdigest(), "rows": len(held)}
    if not dist.min_int(int(dist.broadcast_obj(identity) == identity)):
        raise SystemExit("evaluation rows differ between ranks")
    return identity


def evaluate(stack: Stack, student: Student, cfg: dict, dist: Dist, *, panels=None) -> dict:
    """KL(T=1) and top-1 agreement per kind on the held-out rows, summed over the ranks."""
    dev, micro = dist.device, int(get(cfg, "e2eqp.micro_tokens", 4096))
    held = eval_rows(cfg)
    if panels is not None:
        panels["generated"] = panel_identity(held, dist)
    kinds = sorted({k for k, _ in held})
    sums = torch.zeros((max(len(kinds), 1), 3), dtype=torch.float64, device=dev)
    for ki, kind in enumerate(kinds):
        mine = [ids for j, (k, ids) in enumerate(held) if k == kind and j % dist.world == dist.rank]
        if not mine:
            continue
        st = teacher_hidden(stack, mine, dev, micro)
        for batch in length_batches(st.lengths, micro):
            ids, attn = pad(st, batch)
            with torch.no_grad():
                s_h = student.forward(ids, attn, ckpt=False)
                t_h, mask = st.gather(st.x_t, batch, dev)
                stats = losses.agreement_stats(s_h, t_h, ids.to(dev), mask=mask, s_head=stack.head,
                                               t_head=stack.head)
            sums[ki] += torch.tensor([stats["kl"], stats["top1"], stats["n"]], dtype=torch.float64, device=dev)
    sums = dist.all_sum(sums).cpu().tolist()
    out = {k: {"kl": v[0] / max(v[2], 1), "top1": v[1] / max(v[2], 1), "tokens": int(v[2])}
           for k, v in zip(kinds, sums, strict=False)}
    tot = [sum(v[i] for v in sums) for i in range(3)]
    out["all"] = {"kl": tot[0] / max(tot[2], 1), "top1": tot[1] / max(tot[2], 1), "tokens": int(tot[2])}
    if get(cfg, "e2eqp.long_data"):
        # Preserve the generated "long" category alongside the position buckets.
        if "long" in out:
            out["generated_long"] = out.pop("long")
        out["long"] = evaluate_long(stack, student, cfg, dist, panels=panels)
    if not tot[2]:
        out["all"] = {"kl": None, "top1": None, "tokens": 0}
    return out


def position_buckets(n: int, edges: list[int]) -> list[tuple[int, int]]:
    """[a, b) token ranges of a sequence of n tokens: 0-edges[0], edges[0]-edges[1], ..."""
    out, a = [], 0
    for b in [*edges, n]:
        b = min(b, n)
        if b > a:
            out.append((a, b))
            a = b
    return out


def evaluate_long(stack: Stack, student: Student, cfg: dict, dist: Dist, *, panels=None) -> dict:
    """KL(T=1) and top-1 agreement by position on held-out long-text rows (their first
    long_eval_len tokens), forward only: whether the student still reads far back as the
    teacher does. Buckets end at 4K, 32K and 128K tokens."""
    dev = dist.device
    n = int(get(cfg, "e2eqp.long_eval_len", 131072))
    want = int(get(cfg, "e2eqp.long_eval_rows", 8))
    from itertools import islice
    held = [ids[:n] for _, ids in islice(long_rows(get(cfg, "e2eqp.long_data"), holdout=True), want)]
    if panels is not None:
        panels["documents"] = panel_identity(held, dist)
    edges = [4096, 32768, 131072]
    names = [f"{a // 1024}K-{b // 1024}K" for a, b in position_buckets(max(edges) * 8, edges)]
    sums = torch.zeros((len(names), 3), dtype=torch.float64, device=dev)
    for ids in held[dist.rank::dist.world]:
        st = teacher_hidden(stack, [ids], dev, len(ids))
        x_ids, attn = pad(st, [0])
        with torch.no_grad():
            s_h = student.forward(x_ids, attn, ckpt=False)
            for k, (a, b) in enumerate(position_buckets(len(ids), edges)):
                # Gather teacher hidden states per bucket instead of holding all 128K on GPU next to s_h.
                hi = min(b + 1, len(ids))
                t_sub = st.x_t[a:hi].unsqueeze(0).to(dev)
                stats = losses.agreement_stats(s_h[:, a:hi], t_sub, x_ids[:, a:hi].to(dev),
                                               s_head=stack.head, t_head=stack.head)
                del t_sub
                sums[k] += torch.tensor([stats["kl"], stats["top1"], stats["n"]], dtype=torch.float64, device=dev)
        del st, s_h
    sums = dist.all_sum(sums).cpu().tolist()
    return {name: {"kl": v[0] / max(v[2], 1), "top1": v[1] / max(v[2], 1), "tokens": int(v[2])}
            for name, v in zip(names, sums, strict=True) if v[2]}


def probe_sensitivity(stack: Stack, student: Student, cfg: dict, dist: Dist, mode: str = "groups") -> dict:
    """Measure KL reduction when swapping one projection group or one layer back to teacher BF16.

    Caches the teacher's final hidden states once across all candidates so each probe costs
    only a student forward pass, and reports dKL per extra GB of Q8_0 vs TQ1_0 (~0.85 B/param)."""
    from .blockap import layer_kind
    dev, micro = dist.device, int(get(cfg, "e2eqp.micro_tokens", 4096))
    held = eval_rows(cfg)
    kinds = sorted({k for k, _ in held})
    cached_short = {}
    for kind in kinds:
        mine = [ids for j, (k, ids) in enumerate(held) if k == kind and j % dist.world == dist.rank]
        if mine:
            cached_short[kind] = teacher_hidden(stack, mine, dev, micro)
    cached_long = None
    edges = [4096, 32768, 131072]
    long_names = [f"{a // 1024}K-{b // 1024}K" for a, b in position_buckets(max(edges) * 8, edges)]
    if get(cfg, "e2eqp.long_data"):
        n_l = int(get(cfg, "e2eqp.long_eval_len", 131072))
        want_l = int(get(cfg, "e2eqp.long_eval_rows", 8))
        held_l = [ids[:n_l] for _, ids in long_rows(get(cfg, "e2eqp.long_data"), holdout=True)][:want_l]
        cached_long = [(ids, teacher_hidden(stack, [ids], dev, len(ids)))
                       for ids in held_l[dist.rank::dist.world]]

    def eval_cached() -> dict:
        sums = torch.zeros((max(len(kinds), 1), 3), dtype=torch.float64, device=dev)
        for ki, kind in enumerate(kinds):
            st = cached_short.get(kind)
            if st is None:
                continue
            for batch in length_batches(st.lengths, micro):
                ids, attn = pad(st, batch)
                t_h, mask = st.gather(st.x_t, batch, dev)
                with torch.no_grad():
                    s_h = student.forward(ids, attn, ckpt=False)
                    stats = losses.agreement_stats(s_h, t_h, ids.to(dev), mask=mask,
                                                   s_head=stack.head, t_head=stack.head)
                sums[ki] += torch.tensor([stats["kl"], stats["top1"], stats["n"]],
                                         dtype=torch.float64, device=dev)
        sums = dist.all_sum(sums).cpu().tolist()
        out = {k: {"kl": v[0] / max(v[2], 1), "top1": v[1] / max(v[2], 1), "tokens": int(v[2])}
               for k, v in zip(kinds, sums, strict=False)}
        tot = [sum(v[i] for v in sums) for i in range(3)]
        out["all"] = {"kl": tot[0] / max(tot[2], 1), "top1": tot[1] / max(tot[2], 1), "tokens": int(tot[2])}
        if cached_long is not None:
            lsums = torch.zeros((len(long_names), 3), dtype=torch.float64, device=dev)
            for ids, st in cached_long:
                x_ids, attn = pad(st, [0])
                with torch.no_grad():
                    s_h = student.forward(x_ids, attn, ckpt=False)
                    for k, (a, b) in enumerate(position_buckets(len(ids), edges)):
                        hi = min(b + 1, len(ids))
                        t_sub = st.x_t[a:hi].unsqueeze(0).to(dev)
                        stats = losses.agreement_stats(s_h[:, a:hi], t_sub, x_ids[:, a:hi].to(dev),
                                                       s_head=stack.head, t_head=stack.head)
                        del t_sub
                        lsums[k] += torch.tensor([stats["kl"], stats["top1"], stats["n"]],
                                                 dtype=torch.float64, device=dev)
                del s_h
            lsums = dist.all_sum(lsums).cpu().tolist()
            # Preserve the generated "long" category alongside the position buckets.
            if "long" in out:
                out["generated_long"] = out.pop("long")
            out["long"] = {nm: {"kl": v[0] / max(v[2], 1), "top1": v[1] / max(v[2], 1), "tokens": int(v[2])}
                           for nm, v in zip(long_names, lsums, strict=True) if v[2]}
        return out

    base = eval_cached()
    if not base["all"]["tokens"]:
        raise SystemExit("sensitivity probe requires held-out tokens")
    base_kl = base["all"]["kl"]
    candidates: list[tuple[str, dict[int, set[str]]]] = []
    if mode == "layers":
        for i in range(stack.n_layers):
            if student.layout[i]:
                candidates.append((f"layer_{i:02d}", {i: set(student.layout[i])}))
    else:
        for kind in ("global", "local"):
            idxs = [i for i in range(stack.n_layers) if layer_kind(stack, i) == kind]
            for proj in LINEARS:
                ov = {i: {proj} for i in idxs if proj in student.layout[i]}
                if ov:
                    candidates.append((f"{kind}.{proj}", ov))
    report = []
    for label, ov in candidates:
        extra_params = sum(student.codes[i][n].numel() * 4 for i, names in ov.items() for n in names)
        extra_gb = extra_params * (1.06 - 0.21) / 1e9  # Q8_0 vs TQ1_0 bytes/param
        student.override = ov
        try:
            res = eval_cached()
        finally:
            student.override = {}
        d_kl = base_kl - res["all"]["kl"]
        entry = {"name": label, "kl": res["all"]["kl"], "d_kl": d_kl, "top1": res["all"]["top1"],
                 "extra_gb_q8": round(extra_gb, 3), "d_kl_per_gb": d_kl / max(extra_gb, 1e-6)}
        if "long" in res:
            entry["long"] = res["long"]
        report.append(entry)
    report.sort(key=lambda r: -r["d_kl_per_gb"])
    return {"base": base, "mode": mode, "candidates": report}


def polish_config(cfg: dict, overrides: list[str] = ()) -> dict:
    """Stage D's config: stage B's settings with the polish: section over them, starting from stage C's
    result (paths.pipeline, or STATE/pipeline) and writing to paths.polish (STATE/polish). The --set
    overrides (already applied to cfg) that name e2eqp.* are applied again on top, so they win over
    polish: as they win over the file; polish.* ones change stage D alone."""
    import copy
    cfg = copy.deepcopy(cfg)
    state = get(cfg, "paths.state")
    paths = cfg.setdefault("paths", {})
    src = paths.get("pipeline") or os.path.join(state, "pipeline")
    paths["polish"] = paths.get("polish") or os.path.join(state, "polish")
    paths["state"], paths["e2e"] = src, paths["polish"]
    cfg["e2eqp"] = {**cfg.get("e2eqp", {}), **(cfg.get("polish") or {})}
    return apply_overrides(cfg, [p for p in overrides if p.startswith("e2eqp.")])


def release_digest(folder, layers):
    """Fingerprint model files only. Excludes optimizer state and job metadata."""
    h = hashlib.sha256()
    for name in [*(f"layer_{i:03d}.pt" for i in range(layers)), "final_norm.pt"]:
        h.update(name.encode())
        with open(os.path.join(folder, name), "rb") as f:
            while chunk := f.read(4 << 20):
                h.update(chunk)
    return h.hexdigest()


def release_scores(stack, student, cfg, dist, parent, meta, stage):
    """Same generated families at both lengths, plus one long-document pass."""
    reports = {}
    for length in (4096, 16384):
        settings = dict(cfg["e2eqp"], max_len=length, gen_max_len=length, micro_tokens=4096)
        if length == 4096:
            settings.pop("long_data", None)
        panels = {}
        scores = evaluate(stack, student, dict(cfg, e2eqp=settings), dist, panels=panels)
        if not scores["all"]["tokens"] or (length == 16384 and not scores.get("long")):
            raise SystemExit("empty release panel")
        reports[str(length)] = {"panels": panels, "scores": scores}
    result = {"schema": 1, "stage": stage, "parent_step": parent["step"],
              "parent_stream": parent["stream_key"], "parent_weights": student.source_digest,
              "trained_positions": meta["tokens"], "updates": meta["step"],
              "budget": int(get(cfg, "e2eqp.tokens")) if stage == "D" else 0,
              "reports": reports}
    if dist.rank == 0:
        state = get(cfg, "paths.e2e" if stage == "D" else "paths.state")
        result["files_sha256"] = release_digest(state, stack.n_layers)
        folder = os.environ.get("KRATER_OUTPUT_DIR") or get(cfg, "paths.e2e")
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, "release_eval.json")
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(result, f, allow_nan=False, indent=2)
        os.replace(path + ".tmp", path)
        log(f"release evaluation written to {path}", dist.rank)
    return reports["16384"]["scores"]


def main(argv=None) -> int:
    import yaml
    ap = argparse.ArgumentParser(description="E2E-QP stage of the single-machine pipeline")
    ap.add_argument("--config", required=True)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--release-eval", type=int, metavar="C_STEP",
                    help="score C (--eval-only) or D against paired panels and require this parent step")
    ap.add_argument("--qualify", action="store_true", help="time a disposable D trial without saving weights")
    ap.add_argument("--probe", choices=["groups", "layers"], default=None,
                    help="measure KL drop when swapping each projection group or layer back to teacher BF16")
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many steps (tests)")
    ap.add_argument("--polish", action="store_true",
                    help="stage D: from stage C's result (paths.pipeline) to paths.polish, with the polish: "
                         "section's settings over e2eqp's (long context, k_proj/v_proj, codes frozen); "
                         "--set e2eqp.* still wins over polish:")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a config value, e.g. e2eqp.lr=2e-5 (repeatable)")
    args = ap.parse_args(argv)
    if (args.release_eval is not None or args.qualify) and (
            not args.polish or args.probe or args.max_steps or not args.release_eval or
            args.release_eval < 1 or (args.qualify and args.eval_only)):
        ap.error("release scoring and qualification require --polish --release-eval C_STEP and full budgets")
    with open(args.config, encoding="utf-8") as f:
        cfg = apply_overrides(yaml.safe_load(f), args.set)
    if args.polish:
        cfg = polish_config(cfg, args.set)
    signal.signal(signal.SIGTERM, lambda *_: STOP.update(flag=True))
    dist = Dist()
    dev = dist.device
    state_dir = get(cfg, "paths.state")
    out_dir = get(cfg, "paths.e2e", os.path.join(state_dir, "e2e"))
    os.makedirs(out_dir, exist_ok=True)
    stack = Stack(get(cfg, "paths.teacher"), dev, dtype=torch.float32 if get(cfg, "blockap.fp32", False)
                  else torch.bfloat16, **stack_options(cfg))
    # On several machines each needs stage A's layers in its own state folder; a rank that stopped
    # alone would leave the others waiting in their first collective until the timeout.
    here = all(os.path.isfile(os.path.join(state_dir, f"layer_{i:03d}.pt")) for i in range(stack.n_layers))
    if dist.min_int(1 if here else 0) == 0:
        raise SystemExit(f"stage A's layers are missing from {state_dir} "
                         + ("on another machine" if here else "here"))
    if args.polish and not dist.min_int(int(os.path.isfile(os.path.join(state_dir, "final_norm.pt")))):
        raise SystemExit("stage D needs the gathered stage C final norm")
    if args.polish:
        from .stream import check_gather
        parent = check_gather(state_dir, required=bool(args.release_eval or get(cfg, "e2eqp.require_gather", False)))
        if args.release_eval:
            if parent["step"] != args.release_eval or not parent.get("stream_key"):
                raise SystemExit("wrong Stage C parent step or missing stream key")
            if not get(cfg, "e2eqp.long_data") or not get(cfg, "e2eqp.train_kv"):
                raise SystemExit("release jobs require the long-text input and train_kv")
            if not get(cfg, "e2eqp.require_budget"):
                raise SystemExit("enable e2eqp.require_budget for release jobs")
            if (args.eval_only or args.qualify) and not dist.min_int(int(not any(
                    name.endswith(".pt") for name in os.listdir(out_dir)))):
                raise SystemExit("use a fresh output directory for the Stage C baseline or qualification")
    # an evaluation of a finished stage B (or D) whose optimizer checkpoint is gone measures the layers
    # it exported, never stage A's in their place
    src_dir = state_dir
    if args.eval_only and os.path.normpath(out_dir) != os.path.normpath(state_dir):
        exported = int(not os.path.isfile(os.path.join(out_dir, "e2eqp.pt")) and all(
            os.path.isfile(os.path.join(out_dir, f"layer_{i:03d}.pt")) for i in range(stack.n_layers)))
        if dist.min_int(exported) != -dist.min_int(-exported):
            raise SystemExit(f"{out_dir} holds exported layers on some machines only")
        if exported:
            src_dir = out_dir
    student = Student(stack, src_dir, dev, codes_on_gpu=bool(get(cfg, "e2eqp.codes_on_gpu", True)),
                      train_kv=bool(get(cfg, "e2eqp.train_kv", False)),
                      host_tokens=int(get(cfg, "e2eqp.micro_tokens", 4096)))
    lr = float(get(cfg, "e2eqp.lr", 1e-5))
    groups = [{"params": list(student.scales), "lr": lr},
              {"params": [*student.norms, student.final_norm], "lr": float(get(cfg, "e2eqp.lr_norms", lr))}]
    if len(student.kv):
        groups.append({"params": list(student.kv), "lr": float(get(cfg, "e2eqp.lr_kv", 5e-6))})
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), weight_decay=0.0)
    answer_weight = float(get(cfg, "e2eqp.answer_weight", 1.0))
    base_lrs = [g["lr"] for g in opt.param_groups]
    ckpt_path = os.path.join(out_dir, "e2eqp.pt")
    settings = ("micro_tokens", "max_len", "gen_max_len", "chunk_tokens", "grad_accum", "holdout_every",
                "long_data", "long_share", "long_max_len", "train_kv")
    long_key = content_digest(get(cfg, "e2eqp.long_data"))
    if not dist.min_int(int(dist.broadcast_obj(long_key) == long_key)):
        raise SystemExit("the long-text rows (e2eqp.long_data) differ between machines: build them once and give "
                         "every machine the same files (LONG_DIR, or the first job's checkpoints as an input)")
    spec = ["family-windows-v1", cfg.get("run_id"), student.source_digest, cfg.get("seed"),
            {k: get(cfg, "e2eqp." + k) for k in settings}] + ([long_key] if long_key else [])
    if args.release_eval:
        spec.append([args.release_eval, parent["stream_key"], get(cfg, "e2eqp.tokens"), base_lrs,
                     get(cfg, "e2eqp.clip"), answer_weight])
    key = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    meta = {"step": 0, "cursor": 0, "chunk_done": 0, "tokens": 0, "files": None, "source": key,
            "world": dist.world}
    have = os.path.isfile(ckpt_path)
    if have:
        meta = load_ckpt(ckpt_path, student, opt)
    meta = agree_on_checkpoint(opt, meta, have, dist)
    root_key = dist.broadcast_obj(key)
    if not dist.min_int(int(meta.get("source") == key == root_key)):
        raise SystemExit("stage inputs or cursor settings differ; check the parent weights and use a fresh output directory")
    if not (args.eval_only or args.probe) and not dist.min_int(int(meta.get("world") == dist.world)):
        raise SystemExit("changing world size invalidates the stage B/D data cursor")
    meta.setdefault("chunk_done", 0)
    meta.setdefault("files", None)
    if meta["step"]:
        log(f"resumed at step {meta['step']} ({meta['tokens']} tokens)", dist.rank)
    if args.probe:
        del opt
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        res = probe_sensitivity(stack, student, cfg, dist, mode=args.probe)
        log(json.dumps(res, indent=1), dist.rank)
        if dist.rank == 0:
            with open(os.path.join(out_dir, f"probe_{args.probe}.json"), "w", encoding="utf-8") as f:
                json.dump(res, f, indent=1)
        return 0
    if args.eval_only:
        del opt
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        res = (release_scores(stack, student, cfg, dist, parent, meta, "C") if args.release_eval
               else evaluate(stack, student, cfg, dist))
        res["evaluated"] = (f"{ckpt_path} at step {meta['step']}" if have else
                            f"the layers in {src_dir}" + (" (no e2eqp.pt beside them)" if src_dir != state_dir else ""))
        log(json.dumps(res), dist.rank)
        return 0
    micro = int(get(cfg, "e2eqp.micro_tokens", 4096))
    accum = max(1, int(get(cfg, "e2eqp.grad_accum", 1)))  # micro-batches per optimizer step
    budget = int(get(cfg, "e2eqp.tokens", 20_000_000))
    bf16_sync = bool(get(cfg, "e2eqp.bf16_sync", False))  # lossy: opt-in only
    total_steps = max(1, budget // (micro * dist.world * accum))
    save_every = 60 * float(get(cfg, "e2eqp.save_every_minutes", 20))
    last_save, t0, tokens0 = time.monotonic(), time.monotonic(), meta["tokens"]
    params = student.params()
    done = meta["tokens"] >= budget or bool(args.max_steps and meta["step"] >= args.max_steps)
    pending, local_tokens, local_weight = 0, 0, 0.0  # since the last step: micro-batches, tokens, KL weight
    opt.zero_grad(set_to_none=False)
    if not meta["files"]:
        meta["files"] = dist.broadcast_obj(row_files(get(cfg, "e2eqp.data")) if dist.rank == 0 else None)
    seen_files = set(meta.get("seen_files") or meta["files"])
    meta["seen_files"] = sorted(seen_files)
    data = chunks(cfg, dist.rank, dist.world, meta["cursor"], files=meta["files"])
    while not done:
        item = next(data, None)
        # Decide together before any broadcast, even when only one rank saw SIGTERM.
        if not dist.min_int(int(not STOP["flag"])):
            break
        available = dist.all_sum(torch.tensor([int(item is not None)], device=dev)).item()
        if available not in (0, dist.world):
            raise SystemExit("training data exhausted on only some ranks")
        if item is None:
            # Pick up any newly generated shards that arrived in ROWS_DIR while training ran
            # (broadcast from rank 0 so every rank switches to the exact same file list).
            fresh = dist.broadcast_obj(
                [p for p in row_files(get(cfg, "e2eqp.data")) if p not in seen_files] if dist.rank == 0 else None)
            if fresh:
                meta["files"], meta["cursor"], meta["chunk_done"] = fresh, 0, 0
                seen_files.update(fresh)
                meta["seen_files"] = sorted(seen_files)
                data = chunks(cfg, dist.rank, dist.world, 0, files=fresh)
                item = next(data, None)
        # some rank has no rows left, or was told to stop: check before the long teacher pass
        if dist.min_int(0 if item is None or STOP["flag"] else 1) == 0:
            break
        seqs, answers, next_cursor = item
        st = teacher_hidden(stack, seqs, dev, micro)
        batches = length_batches(st.lengths, micro)
        # a long row is a batch of its own; chunks() gives every rank as many, and they take the
        # same places on every rank among the shuffled micro-batches, so no rank waits on another
        seed = f"{get(cfg, 'seed', 0)}:{meta['cursor']}"
        longs = [b for b in batches if st.lengths[b[0]] > micro]
        shorts = [b for b in batches if st.lengths[b[0]] <= micro]
        random.Random(seed).shuffle(shorts)
        random.Random(seed + ":long").shuffle(longs)
        longs, shorts = longs[:dist.min_int(len(longs))], shorts[:dist.min_int(len(shorts))]
        order = [True] * len(longs) + [False] * len(shorts)
        random.Random(seed + ":order").shuffle(order)
        queue = {True: iter(longs), False: iter(shorts)}
        skip = int(meta.get("chunk_done", 0))
        for b_idx, is_long in enumerate(order):
            batch = next(queue[is_long])
            if b_idx < skip:
                continue
            ids, attn = pad(st, batch)
            t_h, mask = st.gather(st.x_t, batch, dev)
            weights = token_weights(mask, [st.lengths[j] for j in batch], [answers[j] for j in batch], answer_weight)
            s_h = student.forward(ids, attn)
            kl = losses.kd_kl(s_h, t_h, mask=weights, s_head=stack.head, t_head=stack.head)
            if not math.isfinite(kl.item()):
                raise FloatingPointError(f"non-finite KL at step {meta['step']}")
            n_w = float(weights.sum().item())
            # summed over tokens here and divided by the step's total below: every token of a step
            # weighs the same (answers answer_weight), so a long row counts by its length
            (kl * n_w).backward()
            pending += 1
            local_tokens += int(mask.sum().item())
            local_weight += n_w
            # every rank runs the same kinds of micro-batch in the same order, so they step
            # together; a long row (as many tokens as several micro-batches) ends its step
            # The saved cursor must never advance past a partial, unapplied gradient.
            if pending < accum and not is_long and b_idx + 1 < len(order):
                continue
            # summed over the ranks, so every rank sees the same count and stops at the same step
            step_tokens = int(dist.all_sum(torch.tensor([local_tokens], dtype=torch.int64, device=dev)).item())
            step_weight = float(dist.all_sum(torch.tensor([local_weight], dtype=torch.float64, device=dev)).item())
            # the schedule runs on tokens: steps with long rows hold more of them
            for g, base in zip(opt.param_groups, base_lrs, strict=True):
                g["lr"] = base * lr_at(meta["tokens"] + step_tokens - 1, budget)
            grads = [p.grad for p in params if p.grad is not None]
            dist.all_mean(grads, bf16=bf16_sync)
            torch._foreach_mul_(grads, dist.world / max(step_weight, 1e-9))
            gnorm = torch.nn.utils.clip_grad_norm_(params, float(get(cfg, "e2eqp.clip", 1.0)),
                                                  error_if_nonfinite=True)
            opt.step()
            opt.zero_grad(set_to_none=False)
            meta["step"] += 1
            meta["tokens"] += step_tokens
            meta["chunk_done"] = b_idx + 1
            pending, local_tokens, local_weight = 0, 0, 0.0
            if meta["step"] % int(get(cfg, "e2eqp.log_every", 10)) == 0:
                rate = (meta["tokens"] - tokens0) / max(time.monotonic() - t0, 1e-9)
                eta = (budget - meta["tokens"]) / max(rate, 1e-9) / 3600
                log(f"step {meta['step']}/{total_steps} kl {kl.item():.4f} grad {gnorm.item():.3f} "
                    f"{rate:.0f} tok/s, ETA {eta:.1f} h", dist.rank)
            stop_now = dist.min_int(0 if STOP["flag"] else 1) == 0
            if meta["tokens"] >= budget or (args.max_steps and meta["step"] >= args.max_steps) or stop_now:
                done = not stop_now
                break
            if not args.qualify and time.monotonic() - last_save > save_every and dist.rank == 0:
                save_ckpt(ckpt_path, student, opt, meta)
                last_save = time.monotonic()
        else:
            meta["cursor"] = dist.min_int(next_cursor)
            meta["chunk_done"] = 0
            continue
        break
    if args.qualify:
        if not done or meta["tokens"] < budget:
            raise SystemExit("qualification stopped early")
        elapsed = time.monotonic() - t0
        timing = {"positions": meta["tokens"], "steps": meta["step"], "seconds": elapsed,
                  "positions_per_s": meta["tokens"] / elapsed, "world": dist.world,
                  "parent_step": parent["step"], "parent_weights": student.source_digest,
                  "peak_allocated_bytes_rank0": torch.cuda.max_memory_allocated(dev) if dev.type == "cuda" else 0}
        if dist.rank == 0:
            folder = os.environ.get("KRATER_OUTPUT_DIR") or out_dir
            with open(os.path.join(folder, "qualification.json"), "w", encoding="utf-8") as f:
                json.dump(timing, f, indent=2, allow_nan=False)
            log(json.dumps(timing), dist.rank)
        return 0
    if dist.rank == 0:
        save_ckpt(ckpt_path, student, opt, meta)
    # the signal may reach only one rank: all of them finish (with collectives) or none does
    stopped = dist.min_int(0 if STOP["flag"] else 1) == 0
    if not stopped and meta["step"] == 0:
        raise SystemExit("no optimizer steps: check the token rows, holdout and number of ranks")
    if not stopped and not done:
        log(f"training data exhausted after {meta['tokens']} of {budget} tokens", dist.rank)
        if get(cfg, "e2eqp.require_budget", False):
            raise SystemExit("incomplete token budget; add new immutable shards and resume the checkpoint")
    if done or not stopped:
        if dist.rank == 0:
            student.save_states(state_dir, out_dir)
        # Free AdamW states and persistent grad buffers before 128K long-context evaluation.
        del opt
        for p in params:
            p.grad = None
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        res = (release_scores(stack, student, cfg, dist, parent, meta, "D") if args.release_eval
               else evaluate(stack, student, cfg, dist))
        log(f"finished at step {meta['step']}: {json.dumps(res)}", dist.rank)
        if dist.rank == 0:
            with open(os.path.join(out_dir, "eval.json"), "w", encoding="utf-8") as f:
                json.dump(res, f, indent=1)
    dist.barrier()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
