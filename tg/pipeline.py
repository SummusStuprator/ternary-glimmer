"""Stage C: every ternary weight, scale and norm trained at once, across machines (pipeline parallel).

    torchrun --nnodes=14 --node_rank=$K --master_addr=$HOST --nproc_per_node=2 -m tg.pipeline \\
        --config configs/cluster.yaml
    python -m tg.pipeline --config configs/cluster.yaml --eval-only

Stage A fits each layer to the teacher's own inputs and stage B tunes only the scales and norms. Here
the whole student trains end to end, as in tg.train, against KL(teacher || student) over the
full vocabulary plus cosine losses between hidden states, on cards far too small for the model: each
rank (one GPU) holds a few consecutive layers twice, the teacher's in bf16 and the student's
trainable fp32 copy. Hidden states pass from rank to rank, the student's and the teacher's going
forward and the student's gradient coming back; the last rank holds the output head and computes
the KL, and each hidden-state loss is computed on the rank that holds its layer. Nothing but those
hidden states and one small all-reduce per step crosses the network.

Schedule: one forward, one backward (PipeDream-flush): M micro-batches per optimizer step, every rank
holding at most (ranks - its index) of them between their forward and backward passes. Those keep
only their input and the teacher's states at loss layers, and recompute the student's forward pass in
the backward pass; the last ranks, holding few, keep their graphs. Forward and backward traffic go
through separate process groups for every pair of neighbouring ranks, so neither direction ever waits
behind the other, and every receive is posted a micro-batch ahead, so transfers overlap computing.

Between machines the teacher's hidden state can travel as FP8 of its difference from the student's,
one scale per block of 128 values (pipeline.wire: fp8), and the gradient as FP8 too (wire_grad: fp8).
The student's own hidden state always travels exactly. The ternary weights of a layer are computed
once per optimizer step, not once per micro-batch (cache_ternary): their gradient is gathered over
the step's micro-batches and passed through the straight-through estimator once, which is the same
sum in another order.

Start: stage B's output (paths.e2e) or stage A's (paths.state), with stage A's int8 latents placing each
weight inside its ternary bucket; without latents, the teacher's own weight clamped into the bucket
of its trained code; with neither stage done, the teacher with fitted scales. Every few minutes each
rank saves its layers and their AdamW state on its own disk (pipeline.ckpt_dir); a restart continues
from the newest step every rank still has, bit for bit. The output, written at the end and every
export_every_minutes, is stage A's per-layer format (paths.pipeline), so scripts/cluster_export.py
turns it into a checkpoint as for stage B; if ranks lost their full checkpoints, training goes on
from that output with a fresh optimizer and a short warmup.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import queue
import random
import shutil
import signal
import socket
import threading
import time
import types
from collections import deque

import torch
import torch.nn.functional as F

from . import losses
from .blockap import (
    Dist,
    apply_overrides,
    batch_context,
    build_student_layer,
    content_digest,
    get,
    layer_state,
    log,
    row_files,
    stack_options,
)
from .e2eqp import WindowCursor, chunks, eval_rows, token_weights
from .quant import (
    EPS,
    TernaryLinear,
    _quantized_weight_graph,
    export_from_tensors,
    quotient,
    ternary_codes,
)
from .stream import LINEARS, NORMS, Stack, length_batches, pack_codes, unpack_codes

STOP = {"flag": False}
FP8_MAX = 448.0  # largest float8_e4m3fn value
ALIGN = 16  # bytes: every piece of a message starts aligned for any dtype


def pget(cfg: dict, key: str, default=None):
    return get(cfg, f"pipeline.{key}", default)


# ------------------------------------------------------------------ layout

def inflight(stage: int, stages: int, micro_batches: int) -> int:
    """Micro-batches a stage holds between their forward and backward passes under 1F1B."""
    return min(stages - stage, micro_batches)


def recomputes(stage: int, stages: int, micro_batches: int, mode: str, keep: int) -> bool:
    """Whether a stage keeps only its inputs and recomputes its forward pass in the backward pass."""
    if mode == "always":
        return True
    if mode == "never":
        return False
    if mode != "auto":
        raise SystemExit(f"pipeline.recompute must be auto, always or never, got {mode!r}")
    return inflight(stage, stages, micro_batches) > keep


def partition(n_layers: int, stages: int, *, head_cost: float, recompute: list[bool]) -> list[tuple[int, int]]:
    """Consecutive layer ranges, one per stage, that make the slowest stage as fast as possible.

    Costs are in units of one layer's forward pass: a layer costs 4 (the teacher's forward pass, the
    student's, and its backward pass at twice that) plus 1 where the stage recomputes, and the last
    stage also pays head_cost for the teacher's and student's logits and the KL gradient (about 9 for
    Muse Glimmer: the head is as wide as 202,048 tokens). Every stage but the last holds a layer."""
    if stages == 1:
        return [(0, n_layers)]
    if n_layers < stages - 1:
        raise SystemExit(f"{stages} ranks need at least {stages - 1} layers")
    unit = [5.0 if r else 4.0 for r in recompute]

    def fits(cap: float):
        out, i = [], 0
        for s in range(stages - 1):
            need_after = stages - 2 - s  # later stages, except the last, each need a layer
            take = 0
            while i + take < n_layers - need_after and unit[s] * (take + 1) <= cap + 1e-9:
                take += 1
            if take == 0:
                return None
            out.append((i, i + take))
            i += take
        if head_cost + unit[-1] * (n_layers - i) > cap + 1e-9:
            return None
        return [*out, (i, n_layers)]

    lo, hi = 0.0, head_cost + 5.0 * n_layers
    for _ in range(100):
        mid = (lo + hi) / 2
        if fits(mid) is None:
            lo = mid
        else:
            hi = mid
    # With the optimal ceiling `hi` known, build a balanced, back-loaded split: fill the head stage
    # up to `hi`, then water-fill earlier stages from the back, preferring recomputed stages over
    # non-recomputed inflight>=2 stages (where a 3rd layer adds inflight x ~1.6 GiB of saved graphs)
    # and keeping stage 0 (embed_tokens + max inflight) light.
    cap_s = [int((hi + 1e-9) // u) for u in unit]
    take_last = min(max(0, int((hi - head_cost + 1e-9) // unit[-1])), n_layers - (stages - 1))
    counts = [1] * (stages - 1) + [take_last]
    left = n_layers - sum(counts)
    while left > 0:
        cands = [s for s in range(stages - 1) if counts[s] < cap_s[s]]
        if not cands:
            return fits(hi)
        best = min(cands, key=lambda s: (counts[s], 0 if recompute[s] else 1, -s))
        counts[best] += 1
        left -= 1
    out, i = [], 0
    for c in counts:
        out.append((i, i + c))
        i += c
    return out


def lr_factor(tokens: int, total: int, *, kind: str = "cosine", warmup: int = 0, floor: float = 0.1,
              decay: int = 0, start: int | None = None, top: float = 1.0) -> float:
    """The learning rate's multiplier after `tokens` of a run of `total`: a linear warmup over
    `warmup` tokens, then cosine to `floor` at `total`, or (wsd) level until `total - decay` and
    1 - sqrt down to `floor` at `total`. With wsd a run of unknown length is ended by setting its
    total to the tokens done plus `decay`: the rate never jumps, and a longer run stays level. A
    decay planned for a deadline runs from `start` (instead of total - decay), from the multiplier
    `top` it had there, so shortening one under way keeps the rate where it is."""
    # A short deadline can start an explicit decay while warmup is still in progress.
    if tokens < warmup and not (kind == "wsd" and start is not None and tokens >= start):
        return (tokens + 1) / warmup
    if kind == "cosine":
        t = (tokens - warmup) / max(1, total - warmup)
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(1.0, t)))
    if kind != "wsd":
        raise SystemExit(f"pipeline.schedule must be cosine or wsd, got {kind!r}")
    floor = min(floor, top)  # an early deadline must never raise the rate to reach the floor
    start = total - decay if start is None else start
    t = (tokens - start) / max(1, total - start)
    return 1.0 if t < 0 else floor + (top - floor) * (1 - math.sqrt(min(1.0, t)))


RATE_AFTER = 900  # seconds of a run before its token rate decides when an end_by deadline starts the decay


def run_end(meta: dict, budget: int) -> int:
    """The tokens the run trains to: its budget, or less when an end_by deadline has set its end."""
    end = meta.get("end_tokens")
    return budget if end is None else min(budget, int(end))


def parse_end_by(value) -> float | None:
    """pipeline.end_by as Unix seconds: a number, or an ISO 8601 time (UTC when it names no zone)."""
    if value in (None, ""):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    import datetime as dt
    try:  # YAML reads an unquoted time as a datetime already
        when = value if isinstance(value, dt.datetime) else dt.datetime.fromisoformat(str(value).strip().replace("Z", "+00:00"))
    except ValueError:
        raise SystemExit(f"pipeline.end_by must be an ISO 8601 time such as 2027-01-09T12:00:00Z, got {value!r}") from None
    if when.tzinfo is None:
        when = when.replace(tzinfo=dt.timezone.utc)
    return when.timestamp()


def plan_end(tokens: int, now: float, end_by: float, rate: float | None, *, decay: int,
             reserve: float = 0.0, left: int | None = None, margin: float = 1.1) -> int | None:
    """Where a wsd run must end to have its finished model saved by end_by, or None to go on as
    planned. `reserve` seconds before end_by are kept for the final save, gather and evaluation;
    `rate` is the measured speed in tokens per second (None while unknown). Before the decay
    (left None) it starts once the tokens trainable in the time left come to decay x margin, over
    only as many tokens as fit when that is less than `decay`. During one (left: its tokens still to
    go) the end comes closer only when those no longer fit. Once the time is up the run ends at once."""
    usable = end_by - reserve - now
    if usable <= 0:
        return tokens
    if not rate:
        return None
    fit = rate * usable
    if left is None:
        return tokens + min(decay, round(fit / margin)) if fit <= decay * margin else None
    return tokens + round(fit / margin) if fit < left else None


def explicit_partition(counts: list[int], n_layers: int, stages: int) -> list[tuple[int, int]]:
    if len(counts) != stages or sum(counts) != n_layers or min(counts[:-1] or [1]) < 1 or counts[-1] < 0:
        raise SystemExit(f"pipeline.layers must list {stages} layer counts summing to {n_layers}, "
                         f"each at least 1 but the last, got {counts}")
    out, i = [], 0
    for c in counts:
        out.append((i, i + c))
        i += c
    return out


# ------------------------------------------------------------------ the student's layers

def _into_bucket(q: torch.Tensor, codes: torch.Tensor, margin: float = 1e-3) -> torch.Tensor:
    """q (weight over scale) moved the least needed to round to `codes` (-1, 0 or 1, clamped)."""
    inf = torch.full_like(q, math.inf)
    lo = torch.where(codes > 0, 0.5 + margin, torch.where(codes < 0, -inf, -0.5 + margin))
    hi = torch.where(codes < 0, -0.5 - margin, torch.where(codes > 0, inf, 0.5 - margin))
    return torch.minimum(torch.maximum(q, lo), hi)


def _times(q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """q * scale for per-row or grouped scales (the inverse of quant.quotient)."""
    if s.shape[1] == 1:
        return q * s
    return (q.unflatten(1, (s.shape[1], -1)) * s.unsqueeze(-1)).reshape(q.shape)


RESTORED = "<exact checkpoint>"  # init when every parameter comes from the rank's exact checkpoint


def student_layer(stack: Stack, i: int, teacher_cpu: dict, cfg: dict, device, *, init: str | None,
                  latent: str | None, require_latents: bool = False):
    """Decoder layer i as a trainable fp32 copy with ternary linears: from the teacher with fitted
    scales, or from a saved state (stage A or B's layer file) with its codes, scales and norms.
    With init RESTORED the values are loaded later, so nothing is fitted or read here."""
    if init is not None:  # the saved scales replace whatever build_student_layer fits
        cfg = copy.deepcopy(cfg)
        cfg.setdefault("quant", {})["scale_init"] = "absmean"
        cfg.setdefault("blockap", {})["init"] = "fitted"
    layer, ternary = build_student_layer(stack, i, teacher_cpu, cfg, device)
    if init is None or init == RESTORED:
        return layer, ternary
    st = torch.load(os.path.join(init, f"layer_{i:03d}.pt"), weights_only=True)
    if require_latents and any(f"{name}.latent" not in st for name in ternary):
        raise SystemExit(f"missing continuation latents at layer {i}; attach every machine's KEEP folder")
    lat = st
    if not any(k.endswith(".latent") for k in st) and latent:
        path = os.path.join(latent, f"layer_{i:03d}.pt")
        lat = torch.load(path, weights_only=True) if os.path.isfile(path) else {}
    saved = {n for n in LINEARS if f"{n}.codes" in st}
    if saved != set(ternary):
        raise SystemExit(f"layer {i}: the saved state has ternary {sorted(saved)}, the config makes "
                         f"{sorted(ternary)} ternary (quant.exclude must match the run that saved it)")
    # pipeline.init_margin: how far inside its bucket, in scales, a weight starts at least
    margin = float(get(cfg, "pipeline.init_margin", 1e-3))
    off = total = 0
    with torch.no_grad():
        for name, mod in ternary.items():
            codes = unpack_codes(st[f"{name}.codes"].to(device), dtype=torch.float32)
            s = st[f"{name}.scales"].to(device, torch.float32)
            if f"{name}.latent" in lat:  # where stage A left the weight, relative to its scale
                q = lat[f"{name}.latent"].to(device, torch.float32) / 64
            else:  # the teacher's weight, kept within the bucket of the trained code
                q = quotient(teacher_cpu[f"{name}.weight"].to(device, torch.float32), s)
            off += int((q.round().clamp(-1, 1) != codes).sum().item())
            total += codes.numel()
            mod.scale.copy_(s)
            mod.weight.copy_(_times(_into_bucket(q, codes, margin), s))
            back = mod.export()[0].to(torch.float32)
            if not torch.equal(back, codes):
                raise AssertionError(f"layer {i} {name}: rebuilt weights change {(back != codes).sum().item()} codes")
        for name in LINEARS:
            if name not in ternary and f"{name}.weight" in st:
                layer.get_submodule(name).weight.copy_(st[f"{name}.weight"].float())
        for name in NORMS:
            layer.get_submodule(name).weight.copy_(st[f"{name}.weight"].float())
    if total and off > 0.02 * total:  # a latent from stage A rounds to its own code but at a tie
        src = latent if lat is not st else init
        print(f"[pipeline] layer {i}: {100 * off / total:.1f}% of the weights' starting points ({src or 'the teacher'}) "
              f"lie outside the buckets of the codes in {init}; they start {margin} of a scale inside "
              "(latents from another run? pipeline.latent names stage A's folder)", flush=True)
    return layer, ternary


class _CachedMatmul(torch.autograd.Function):
    """x @ W.T with the step's ternary weight W, computed once per step; the backward pass adds the
    weight's gradient to the layer's accumulator instead of passing it through the estimator."""

    @staticmethod
    def forward(ctx, x, owner):
        qw = owner._qw
        xc = x.to(qw.dtype)
        ctx.save_for_backward(xc)
        ctx.owner, ctx.x_dtype = owner, x.dtype
        return F.linear(xc, qw)

    @staticmethod
    def backward(ctx, g):
        xc, = ctx.saved_tensors
        qw = ctx.owner._qw
        g = g.to(qw.dtype)
        gx = g.matmul(qw)
        gw = g.reshape(-1, g.shape[-1]).t().matmul(xc.reshape(-1, xc.shape[-1]))
        ctx.owner._gacc.add_(gw)
        return gx.to(ctx.x_dtype), None


def _cached_forward(self, x):
    return _CachedMatmul.apply(x, self)


def _held_export(self) -> tuple[torch.Tensor, torch.Tensor]:
    """TernaryLinear.export with the codes the cache holds (pipeline.hysteresis, pipeline.predict)."""
    codes, scale = export_from_tensors(self.weight, getattr(self, "scale", None), self.mode,
                                       group_size=self.group_size)
    if self._qw is not None:
        codes = torch.sign(self._qw).to(codes.device, torch.int8)
    qs = getattr(self, "_qs", None)  # pipeline.predict: the scale the step's weights were made with
    if qs is not None:
        scale = qs.to(scale.device, scale.dtype)
    return codes, scale


class TernaryCache:
    """Each ternary linear's weight computed once per optimizer step (in the dtype the matmul uses)
    and its gradient gathered over the step, then sent through the straight-through estimator once.
    The estimator is linear in the gradient, so this is the per-micro-batch sum in another order.

    With host, the fp32 latent weights and scales live in host memory (pinned on CUDA), where the
    optimizer updates them in place: the GPU keeps only the step's ternary weights and the gathered
    gradient, about 2.7 GB per layer instead of 4.6, and each step moves the weights to the GPU
    twice and their gradient back once."""

    def __init__(self, mods: list[TernaryLinear], dtype: torch.dtype, device=None, host: bool = False,
                 hysteresis: float = 0.0, predict: bool = False, predict_latents: bool = True):
        self.mods, self.dtype, self.host = mods, dtype, host
        # pipeline.hysteresis h: a weight keeps its code until it is more than h (in scales) past the
        # threshold, so that the codes of weights jittering about a threshold stop flipping every step
        self.hyst = float(hysteresis)
        # pipeline.predict: with every gradient applied one step late (delay_update, overlap), a step's
        # codes come from the latents one update ahead, 2 X_t - X_{t-1}, near where its gradient lands
        self.predict = bool(predict)
        # pipeline.predict: dense extrapolates the scales (and, in Run, the other parameters) but takes the
        # codes from the latents as they are
        self.predict_latents = bool(predict_latents)
        self.ahead = False  # snap holds the latents from before the last update (refresh's prediction)
        self.restored = False  # hold() gave the codes of the step to resume
        self.device = torch.device(device) if device is not None else mods[0].weight.device
        for m in mods:
            if m.mode != "lsq" or m.bias is not None or m.act_bits or m.sub_norm is not None:
                raise SystemExit("pipeline.cache_ternary needs lsq linears without bias, act_bits or sub_norm")
        if host:
            self.to_host(mods, self.device)
        for m in mods:
            m._gacc = torch.zeros(m.weight.shape, dtype=torch.float32, device=self.device)
            m._qw = None
            m._qs = None  # pipeline.predict: the scale m._qw was made with
            m.forward = types.MethodType(_cached_forward, m)
            if self.hyst or self.predict:
                m.export = types.MethodType(_held_export, m)
        self.flips, self.n_weights = 0, sum(m.weight.numel() for m in mods)
        self.vers: dict[int, list[torch.Tensor]] = {}  # pipeline.overlap: ternary weights by version
        self.vflips: dict[int, int] = {}
        self.vsc: dict[int, list[torch.Tensor]] = {}  # pipeline.predict: the scales of each version
        self.snap: list[tuple[torch.Tensor, torch.Tensor]] | None = None

    @staticmethod
    def to_host(mods: list[TernaryLinear], device) -> None:
        """Each linear's latent weight and scale into host memory (pinned for CUDA), with a gradient
        buffer there; the optimizer updates them in place. Called per layer as the stage is built, so
        the GPU never holds more than one layer's fp32 weights."""
        pin = torch.device(device).type == "cuda"
        for m in mods:
            for p in (m.weight, m.scale):
                if getattr(p, "_host_master", False):
                    continue
                p.data = p.data.to("cpu", torch.float32)
                if pin:
                    p.data = p.data.pin_memory()
                p.grad = torch.zeros(p.shape, dtype=p.dtype, pin_memory=pin)  # overwritten by every flush
                p._host_master = True
        if pin:
            torch.cuda.empty_cache()

    def _on_device(self, m: TernaryLinear) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.host:
            return m.weight, m.scale
        return (m.weight.detach().to(self.device, non_blocking=True),
                m.scale.detach().to(self.device, non_blocking=True))

    def held(self, m: TernaryLinear, w: torch.Tensor, sc: torch.Tensor, ref: torch.Tensor | None):
        """The codes of the next step: round(w / s), or with hysteresis the previous codes `ref` (the
        sign of the previous ternary weight) wherever w / s is within h of their bucket."""
        if not self.hyst or ref is None:
            return None
        q = quotient(w, sc.abs().clamp_min(EPS).to(w.dtype))
        old = torch.sign(ref).to(q.dtype)
        return torch.where((q - old).abs() <= 0.5 + self.hyst, old, q.round().clamp(-1, 1))

    def ahead_of(self, m: TernaryLinear, w: torch.Tensor, sc: torch.Tensor, ref: torch.Tensor | None,
                 prev: tuple[torch.Tensor, torch.Tensor] | None) -> tuple[torch.Tensor | None, torch.Tensor]:
        """The codes (None: round(w / s), left to the quantizer) and the scale of the next step's
        ternary weights. With pipeline.predict both come from the latents and scales extrapolated one
        update ahead of prev (2 X - X_prev, exact when nothing moved), and the codes are always given,
        so every path rounds alike."""
        if not self.predict:
            return self.held(m, w, sc, ref), sc
        if prev is not None:
            pw, ps = (t.detach().to(self.device, non_blocking=True) for t in prev)
            w, sc = (2 * w - pw if self.predict_latents else w), 2 * sc - ps
        held = self.held(m, w, sc, ref)
        return (held if held is not None else ternary_codes(w, sc.abs().clamp_min(EPS).to(w.dtype))), sc

    def _made(self, m: TernaryLinear, w: torch.Tensor, codes: torch.Tensor | None, sc: torch.Tensor) -> torch.Tensor:
        qw = _quantized_weight_graph(w, sc, m.mode, m.ste_window, m.group_size, m._lsq_grad_g(),
                                     m.scale_clip, codes=codes).to(self.dtype)
        if self.predict:
            m._qs = sc.detach().abs().clamp_min(EPS).float()
        return qw

    def refresh(self) -> None:
        """The step's ternary weights; flips counts the codes that changed since the last refresh."""
        self.flips = 0
        restored, self.restored = self.restored and self.predict, False
        prev = self.snap if self.predict and self.ahead else None
        with torch.no_grad():
            for j, m in enumerate(self.mods):
                w, sc = self._on_device(m)
                if restored:  # the resumed step's codes and scales came from latents the checkpoint lacks
                    codes, fwd = torch.sign(m._qw).to(w.dtype), m._qs.to(self.device)
                else:
                    codes, fwd = self.ahead_of(m, w, sc, m._qw, prev[j] if prev is not None else None)
                qw = self._made(m, w, codes, fwd)
                if m._qw is not None:
                    self.flips += int((torch.sign(qw) != torch.sign(m._qw)).sum().item())
                m._qw = qw
                m._gacc.zero_()

    # ------------------------------------------------------ pipeline.overlap

    def make(self, v: int, ahead: list[tuple[torch.Tensor, torch.Tensor]] | None = None) -> None:
        """Version v of the ternary weights, from the latents as they are now, kept beside the version
        still in use; flips counts its codes that differ from the version before. ahead: the latents
        from before the last update, for pipeline.predict."""
        prev = self.vers.get(v - 1)
        self.flips = 0
        out, scales = [], []
        keep = [m._qs for m in self.mods] if self.predict else None  # _made sets them; use(v) does
        with torch.no_grad():
            for j, m in enumerate(self.mods):
                ref = prev[j] if prev is not None else m._qw
                w, sc = self._on_device(m)
                codes, fwd = self.ahead_of(m, w, sc, ref, ahead[j] if ahead is not None else None)
                qw = self._made(m, w, codes, fwd)
                if ref is not None:
                    self.flips += int((torch.sign(qw) != torch.sign(ref)).sum().item())
                out.append(qw)
                if self.predict:
                    scales.append(m._qs)
                    m._qs = keep[j]
        self.vers[v] = out
        self.vflips[v] = self.flips
        if self.predict:
            self.vsc[v] = scales

    def adopt(self, v: int) -> None:
        """The weights the cache holds now (from refresh) as version v."""
        self.vers[v] = [m._qw for m in self.mods]
        self.vflips.setdefault(v, self.flips)
        if self.predict:
            self.vsc[v] = [m._qs for m in self.mods]

    def use(self, v: int) -> None:
        for j, (m, qw) in enumerate(zip(self.mods, self.vers[v], strict=True)):
            m._qw = qw
            if self.predict:
                m._qs = self.vsc[v][j]

    def drop(self, v: int) -> None:
        self.vers.pop(v, None)
        self.vsc.pop(v, None)
        self.vflips.pop(v, None)

    def snapshot(self) -> None:
        """A copy of the latents and scales, taken before the update replaces them: the step still
        running on them needs them for its gradient (the estimator's window and the scales)."""
        if self.snap is None:
            pin = self.host and self.device.type == "cuda"
            self.snap = [(torch.empty(m.weight.shape, dtype=torch.float32, pin_memory=pin),
                          torch.empty(m.scale.shape, dtype=torch.float32, pin_memory=pin)) for m in self.mods]
        with torch.no_grad():
            for (w, s), m in zip(self.snap, self.mods, strict=True):
                w.copy_(m.weight.detach())
                s.copy_(m.scale.detach())

    def hold(self, codes: list[torch.Tensor], scales: list[torch.Tensor] | None = None) -> None:
        """Restores the codes held by hysteresis or predicted (from an exact checkpoint), and with
        pipeline.predict their scales, before the first refresh."""
        for j, (m, c) in enumerate(zip(self.mods, codes, strict=True)):
            m._qw = unpack_codes(c.to(self.device), dtype=self.dtype).reshape(m.weight.shape)
            if scales is not None:
                m._qs = scales[j].to(self.device)
        self.restored = scales is not None or not self.predict

    def flush(self, src: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
              qws: list[torch.Tensor] | None = None) -> None:
        """The gathered weight gradients, through the estimator, into weight.grad and scale.grad.
        pipeline.overlap passes the latents the step ran on (src, the snapshot once an update has
        replaced them) and its ternary weights (qws); the gradient then goes to the host buffers and
        the accumulators start the next step at zero."""
        for j, m in enumerate(self.mods):
            if src is None:
                w, sc = self._on_device(m)
            else:
                w, sc = (t.detach().to(self.device, non_blocking=True) for t in src[j])
            qw_used = m._qw if qws is None else qws[j]
            with torch.enable_grad():
                if self.host:
                    w, sc = w.requires_grad_(), sc.requires_grad_()
                held = torch.sign(qw_used).to(w.dtype) if self.hyst or self.predict else None  # the step's codes
                qw = _quantized_weight_graph(w, sc, m.mode, m.ste_window, m.group_size, m._lsq_grad_g(),
                                             m.scale_clip, codes=held)
                gw, gs = torch.autograd.grad(qw, [w, sc], m._gacc)
            if self.host:
                m.weight.grad.copy_(gw)
                m.scale.grad.copy_(gs)
                if src is not None:
                    m._gacc.zero_()
                continue
            m._gacc.copy_(gw)
            del gw
            m.weight.grad = m._gacc if m.weight.grad is None else m.weight.grad.add_(m._gacc)
            m.scale.grad = gs if m.scale.grad is None else m.scale.grad.add_(gs)


class StageModel:
    """The layers lo..hi-1 of the teacher (frozen bf16) and of the student (trainable fp32)."""

    def __init__(self, stack: Stack, lo: int, hi: int, cfg: dict, device, *, first: bool, last: bool,
                 init: str | dict[str, str] | None, latent: str | None, cache: bool, host: bool = False):
        self.stack, self.device, self.first, self.last = stack, torch.device(device), first, last
        self.idx = list(range(lo, hi))
        self.teacher, self.student, self.ternary = {}, {}, {}
        train_kept = bool(get(cfg, "quant.train_excluded", True))
        for i in self.idx:
            t_cpu = stack.weights.layer(i)
            self.teacher[i] = stack.teacher_params(i, cpu=t_cpu)
            source = init[f"layer_{i:03d}.pt"] if isinstance(init, dict) else init
            layer, tern = student_layer(stack, i, t_cpu, cfg, device, init=source, latent=latent,
                                        require_latents=isinstance(init, dict))
            layer.eval()  # no dropout; gradients flow all the same
            if not train_kept:
                for name in LINEARS:
                    if name not in tern:
                        layer.get_submodule(name).weight.requires_grad_(False)
            self.student[i], self.ternary[i] = layer, tern
            if host and cache and tern:
                TernaryCache.to_host(list(tern.values()), self.device)
            del t_cpu
        self.final_norm = None
        if last:
            w = stack.norm.weight.detach().clone().float()
            source = init["final_norm.pt"] if isinstance(init, dict) else init
            path = None if source in (None, RESTORED) else os.path.join(source, "final_norm.pt")
            if path and os.path.isfile(path):
                w = torch.load(path, weights_only=True)["weight"].float()
            self.final_norm = torch.nn.Parameter(w.to(self.device))
        cuda = self.device.type == "cuda"
        self.amp_dtype = torch.bfloat16 if cuda else None
        mods = [m for i in self.idx for m in self.ternary[i].values()]
        if host and not cache:
            raise SystemExit("pipeline.host_weights needs pipeline.cache_ternary")
        self.cache = (TernaryCache(mods, torch.bfloat16 if cuda else torch.float32, self.device, host=host,
                                   hysteresis=float(pget(cfg, "hysteresis", 0.0) or 0.0),
                                   predict=bool(pget(cfg, "predict", False)),
                                   predict_latents=pget(cfg, "predict", False) != "dense")
                      if cache else None)  # also on a stage of the head alone, for overlap's versions

    def amp(self):
        return torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda")

    def named_params(self) -> list[tuple[str, torch.nn.Parameter]]:
        out = []
        for i in self.idx:
            out += [(f"layers.{i}.{n}", p) for n, p in self.student[i].named_parameters() if p.requires_grad]
        if self.final_norm is not None:
            out.append(("final_norm", self.final_norm))
        return out

    def teacher_pass(self, x_t: torch.Tensor, ctx: dict, keep: set[int]):
        """The teacher's layers; its states after the layers in `keep` (1-based), and after its final
        norm on the last stage."""
        kept = {}
        with torch.no_grad():
            for i in self.idx:
                x_t = self.stack.run(i, self.teacher[i], x_t, ctx)
                if i + 1 in keep:
                    kept[i + 1] = x_t
            t_fin = self.stack.final(x_t) if self.last else None
        return x_t, kept, t_fin

    def student_layer(self, i: int, x: torch.Tensor, ctx: dict) -> torch.Tensor:
        xin = x if self.device.type == "cuda" else x.float()
        with self.amp():
            y = self.student[i](xin, **self.stack.layer_kwargs(i, ctx))
        return y.to(self.stack.dtype)

    def final(self, x: torch.Tensor) -> torch.Tensor:
        return torch.func.functional_call(self.stack.norm, {"weight": self.final_norm}, (x,), strict=True)

    def hop_pass(self, x_s: torch.Tensor, x_t: torch.Tensor, ctx: dict, keep: set[int], codec: Codec):
        """Teacher and student a layer at a time, both states coded across every layer boundary as
        between two ranks (pipeline.wire_every_layer: a study of the wire on one GPU). Returns the
        student's outputs as student_pass names them, the kept teacher states, and t_fin."""
        outs, kept = {}, {}
        with torch.enable_grad():
            for j, i in enumerate(self.idx):
                if j:
                    x_s, x_t = _Hop.apply(x_s, x_t, codec)
                with torch.no_grad():
                    x_t = self.stack.run(i, self.teacher[i], x_t, ctx)
                x_s = self.student_layer(i, x_s, ctx)
                if i + 1 in keep:
                    kept[i + 1] = x_t
                outs[i + 1] = x_s
            if self.last:
                outs["final"] = self.final(x_s)
        with torch.no_grad():
            t_fin = self.stack.final(x_t) if self.last else None
        return outs, kept, t_fin

    def student_pass(self, x: torch.Tensor, ctx: dict):
        """The student's layers; yields (layer number, output) after each, then the output after
        the final norm on the last stage (as layer n_layers, the way transformers reports it)."""
        for i in self.idx:
            x = self.student_layer(i, x, ctx)
            yield i + 1, x
        if self.last:
            yield "final", self.final(x)

    def state_files(self, cfg: dict) -> dict[str, dict]:
        """Stage A's per-layer format (codes, scales, norms, int8 latents) of this stage's layers."""
        out = {}
        keep = bool(get(cfg, "quant.train_excluded", True))
        latent = bool(pget(cfg, "export_latent", True))  # where each weight sits in its bucket, for resuming
        for i in self.idx:
            out[f"layer_{i:03d}.pt"] = layer_state(self.student[i], self.ternary[i], save_latent=latent,
                                                   train_excluded=keep)
        if self.final_norm is not None:
            out["final_norm.pt"] = {"weight": self.final_norm.detach().float().cpu()}
        return out


def _cos_sum(s: torch.Tensor, t: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Sum over real tokens of 1 - cos(student, teacher)."""
    d = 1 - F.cosine_similarity(s.float(), t.float(), dim=-1)
    return (d * mask.to(d.dtype)).sum()


# ------------------------------------------------------------------ the wire

def _aligned(n: int) -> int:
    return (n + ALIGN - 1) // ALIGN * ALIGN


def _block(h: int) -> int:
    b = 128
    while h % b:
        b //= 2
    return b


CODE_BITS = {"fp8": 8, "int8": 8, "int6": 6, "int4": 4}  # per value, plus one fp32 scale per block
BYTE_CODES = tuple(CODE_BITS)


def pack_bits(u: torch.Tensor, bits: int) -> torch.Tensor:
    """Unsigned values below 2^bits (their count a multiple of 8) in `bits` bytes per eight: bit
    plane j holds bit j of every value, eight values to a byte, so it is all byte-wide work."""
    u = u.to(torch.uint8).reshape(-1, 8)
    shifts = torch.arange(8, dtype=torch.uint8, device=u.device)
    out = torch.empty(bits, u.shape[0], dtype=torch.uint8, device=u.device)
    for j in range(bits):
        torch.sum(((u >> j) & 1) << shifts, dim=-1, dtype=torch.uint8, out=out[j])
    return out.reshape(-1)


def unpack_bits(p: torch.Tensor, bits: int) -> torch.Tensor:
    """pack_bits undone: the values as uint8."""
    p = p.reshape(bits, -1, 1)
    shifts = torch.arange(8, dtype=torch.uint8, device=p.device)
    u = torch.zeros(p.shape[1], 8, dtype=torch.uint8, device=p.device)
    for j in range(bits):
        u |= ((p[j] >> shifts) & 1) << j
    return u.reshape(-1)


def block_encode(d: torch.Tensor, kind: str = "fp8") -> tuple[torch.Tensor, torch.Tensor]:
    """[N, H] -> FP8 E4M3, or a signed integer of 8, 6 or 4 bits rounded to nearest, per value, and
    one fp32 scale per block of up to 128 values, the block's largest magnitude mapped to the
    code's largest value."""
    n, h = d.shape
    b = _block(h)
    v = d.float().reshape(n, h // b, b)
    top = FP8_MAX if kind == "fp8" else float((1 << (CODE_BITS[kind] - 1)) - 1)
    scale = (v.abs().amax(-1, keepdim=True) / top).clamp_min(1e-30)
    if kind == "fp8":
        q = (v / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)  # 448 * (1 + eps) would be NaN
        return q.view(torch.uint8).reshape(-1), scale.reshape(-1)
    q = (v / scale).round().clamp(-top, top)
    if kind == "int8":
        return q.to(torch.int8).view(torch.uint8).reshape(-1), scale.reshape(-1)
    return pack_bits(q + top, CODE_BITS[kind]), scale.reshape(-1)


def block_decode(q: torch.Tensor, scale: torch.Tensor, n: int, h: int, kind: str = "fp8") -> torch.Tensor:
    b = _block(h)
    if kind in ("fp8", "int8"):
        codes = q.view(torch.float8_e4m3fn if kind == "fp8" else torch.int8).float()
    else:
        top = (1 << (CODE_BITS[kind] - 1)) - 1
        codes = unpack_bits(q, CODE_BITS[kind]).float() - top
    v = codes.reshape(n, h // b, b) * scale.reshape(n, h // b, 1)
    return v.reshape(n, h)



STATE_CODES = {"exact": 0, "e5m7": 5, "e4m7": 4}  # bits of exponent offset per value


def state_encode(x: torch.Tensor, bits: int = 5, seen: bool = False) -> tuple[torch.Tensor, ...]:
    """bf16 [N, H] -> 8 + bits bits per value: a byte of sign and mantissa, the offset of the
    value's exponent below the largest exponent of its block of up to 128 (packed eight to `bits`
    bytes), and that largest exponent (a byte per block). Values within 2^(2^bits - 2) of their
    block's largest are kept exactly; smaller ones are sent as zero. On the real model's residual
    stream e5m7 (13 bits) kept every value of 12 hops exactly; e4m7 (12 bits) zeroed about 3
    values in 10,000, each within 0.4% of the token's RMS (final KL 3.6e-5, a twelfth of what bf16
    arithmetic itself moves). With seen, also the state as the receiver will decode it (x with
    the dropped values zeroed), without decoding it."""
    n, h = x.shape
    if (n * h) % 8:
        raise ValueError("the state codes pack values in eights")
    b = _block(h)
    v = x.to(torch.bfloat16).contiguous().view(torch.int16).reshape(n, h // b, b)
    e = ((v >> 7) & 0xFF).to(torch.uint8)  # the exponent (the arithmetic shift's sign bits are masked off)
    top = e.amax(-1, keepdim=True)
    flush = (1 << bits) - 1
    off = top - e
    drop = (off >= flush) | (e == 0)
    off.masked_fill_(drop, flush)
    sm = (((v >> 8) & 0x80) | (v & 0x7F)).to(torch.uint8)
    parts = (sm.reshape(-1), pack_bits(off, bits), top.reshape(-1))
    if seen:
        return (*parts, v.view(torch.bfloat16).masked_fill(drop, 0).reshape(n, h))
    return parts


def state_decode(sm: torch.Tensor, packed: torch.Tensor, top: torch.Tensor, n: int, h: int,
                 bits: int = 5) -> torch.Tensor:
    b = _block(h)
    flush = (1 << bits) - 1
    off = unpack_bits(packed, bits).reshape(n, h // b, b)
    smv = sm.reshape(n, h // b, b).to(torch.int16)
    sign = (smv & 0x80) << 8  # 0x8000 wraps to int16's sign bit
    e = top.reshape(n, h // b, 1).to(torch.int16) - off.to(torch.int16)
    v = torch.where(off == flush, sign, sign | (e << 7) | (smv & 0x7F))
    return v.view(torch.bfloat16).reshape(n, h)


class Codec:
    """How one hop carries hidden states. The student's state: 'exact' in the stack's dtype, or
    'e5m7' / 'e4m7', 13 or 12 bits a value that keep all but the tiniest values of a block exactly
    (state_encode).
    The teacher's state ('wire') and the gradient ('wire_grad'): 'exact', or one byte per value,
    'fp8' or 'int8' (the teacher's state as the code of its difference from the student's state as
    the receiver sees it, which the receiver adds back)."""

    def __init__(self, fwd: str, bwd: str, dtype: torch.dtype, hidden: int, state: str = "exact"):
        for kind in (fwd, bwd):
            if kind not in ("exact", *BYTE_CODES):
                raise SystemExit(f"pipeline.wire and wire_grad must be exact or one of {', '.join(BYTE_CODES)}, "
                                 f"got {kind!r}")
        if state not in STATE_CODES:
            raise SystemExit(f"pipeline.wire_state must be one of {', '.join(STATE_CODES)}, got {state!r}")
        self.fwd, self.bwd, self.state, self.dtype, self.h = fwd, bwd, state, dtype, hidden
        self.bits = STATE_CODES[state]
        self.es = torch.finfo(dtype).bits // 8

    def _code_bytes(self, n: int, kind: str) -> tuple[int, int]:
        return _aligned(n * self.h * CODE_BITS[kind] // 8), _aligned(n * self.h // _block(self.h) * 4)

    def _state_bytes(self, n: int) -> list[int]:
        if self.state == "exact":
            return [_aligned(n * self.h * self.es)]
        return [_aligned(n * self.h), _aligned(n * self.h * self.bits // 8), _aligned(n * self.h // _block(self.h))]

    HEADER = 16  # the forward message's last bytes: the number of micro-batches of its step (int32)

    def fwd_bytes(self, n: int) -> int:
        state = sum(self._state_bytes(n))
        if self.fwd == "exact":
            return state + _aligned(n * self.h * self.es) + self.HEADER
        a, b = self._code_bytes(n, self.fwd)
        return state + a + b + self.HEADER

    def count(self, buf: torch.Tensor) -> torch.Tensor:
        return buf[-self.HEADER:-self.HEADER + 4].view(torch.int32)

    def _encode_state(self, y_s: torch.Tensor, n: int) -> tuple[list[torch.Tensor], torch.Tensor]:
        """The parts that carry the student's state, and that state as the receiver will see it."""
        if self.state == "exact":
            y = y_s.to(self.dtype)
            return [y], y
        *parts, seen = state_encode(y_s.reshape(n, self.h), self.bits, seen=True)
        return parts, seen.to(self.dtype).reshape(y_s.shape)

    def _decode_state(self, buf: torch.Tensor, n: int, full: tuple) -> tuple[torch.Tensor, int]:
        sizes = self._state_bytes(n)
        if self.state == "exact":
            return buf[:n * self.h * self.es].view(self.dtype).reshape(full), sizes[0]
        b = _block(self.h)
        sm = buf[:n * self.h]
        packed = buf[sizes[0]:sizes[0] + n * self.h * self.bits // 8]
        top = buf[sizes[0] + sizes[1]:sizes[0] + sizes[1] + n * self.h // b]
        return state_decode(sm, packed, top, n, self.h, self.bits).to(self.dtype).reshape(full), sum(sizes)

    def bwd_bytes(self, n: int) -> int:
        if self.bwd == "exact":
            return _aligned(n * self.h * self.es)
        return sum(self._code_bytes(n, self.bwd))

    @staticmethod
    def _pack(parts: list[torch.Tensor], size: int, device) -> torch.Tensor:
        buf = torch.empty(size, dtype=torch.uint8, device=device)
        at = 0
        for p in parts:
            p = p.contiguous().reshape(-1).view(torch.uint8)
            buf[at:at + p.numel()] = p
            at = _aligned(at + p.numel())
        return buf

    def encode_fwd(self, y_s: torch.Tensor, y_t: torch.Tensor, count: int = 0) -> torch.Tensor:
        n = y_s.shape[0] * y_s.shape[1]
        parts, seen = self._encode_state(y_s, n)
        if self.fwd == "exact":
            buf = self._pack([*parts, y_t.to(self.dtype)], self.fwd_bytes(n), y_s.device)
        else:
            q, sc = block_encode((y_t.float() - seen.float()).reshape(n, self.h), self.fwd)
            buf = self._pack([*parts, q, sc], self.fwd_bytes(n), y_s.device)
        self.count(buf).fill_(count)
        return buf

    def decode_fwd(self, buf: torch.Tensor, shape: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
        n = shape[0] * shape[1]
        full = (*shape, self.h)
        x_s, at = self._decode_state(buf, n, full)
        if self.fwd == "exact":
            return x_s, buf[at:at + n * self.h * self.es].view(self.dtype).reshape(full)
        a, _ = self._code_bytes(n, self.fwd)
        q = buf[at:at + n * self.h * CODE_BITS[self.fwd] // 8]
        sc = buf[at + a:at + a + n * self.h // _block(self.h) * 4].view(torch.float32)
        x_t = (x_s.float().reshape(n, self.h) + block_decode(q, sc, n, self.h, self.fwd)).to(self.dtype)
        return x_s, x_t.reshape(full)

    def encode_bwd(self, g: torch.Tensor) -> torch.Tensor:
        n = g.shape[0] * g.shape[1]
        if self.bwd == "exact":
            return self._pack([g.to(self.dtype)], self.bwd_bytes(n), g.device)
        q, sc = block_encode(g.reshape(n, self.h), self.bwd)
        return self._pack([q, sc], self.bwd_bytes(n), g.device)

    def decode_bwd(self, buf: torch.Tensor, shape: tuple[int, int]) -> torch.Tensor:
        n = shape[0] * shape[1]
        if self.bwd == "exact":
            return buf[:n * self.h * self.es].view(self.dtype).reshape(*shape, self.h)
        a, _ = self._code_bytes(n, self.bwd)
        sc = buf[a:a + n * self.h // _block(self.h) * 4].view(torch.float32)
        q = buf[:n * self.h * CODE_BITS[self.bwd] // 8]
        return block_decode(q, sc, n, self.h, self.bwd).to(self.dtype).reshape(*shape, self.h)


class _Hop(torch.autograd.Function):
    """A hop between two ranks inside one process: the student's and teacher's states through the
    codec's forward message, the student's gradient back through its backward message."""

    @staticmethod
    def forward(ctx, x_s, x_t, codec):
        ctx.codec, ctx.shape, ctx.dtype = codec, tuple(x_s.shape[:2]), x_s.dtype
        a, b = codec.decode_fwd(codec.encode_fwd(x_s.detach(), x_t), ctx.shape)
        b = b.to(x_t.dtype)
        ctx.mark_non_differentiable(b)
        return a.to(x_s.dtype), b

    @staticmethod
    def backward(ctx, g_s, g_t):
        g = ctx.codec.decode_bwd(ctx.codec.encode_bwd(g_s.contiguous()), ctx.shape)
        return g.to(ctx.dtype), None, None


class Links:
    """Point-to-point traffic with the neighbouring ranks. Each direction between each pair of ranks
    has a process group of its own, so its messages go in order and never wait behind the other
    direction's; receives are posted ahead, sends complete in the background.

    The bytes go through gloo from host memory, never as NCCL kernels. A receive posted ahead on
    the GPU sits on the device until the neighbour sends, and anything that waits for the whole
    device meanwhile (the allocator's cudaFree when memory runs short, a pinned free) waits for it
    while the neighbour waits for this rank: both hang. Between machines NCCL's socket transport
    stages through host memory anyway, and no SMs are held by kernels waiting for the network.
    A sender thread hands each message to gloo as soon as its copy to the host is done."""

    def __init__(self, dist: Dist, codecs: list[Codec], device, *, stage: int | None = None,
                 stages: int | None = None, base: int = 0, replicas: int = 1):
        from datetime import timedelta
        td, self.td = dist.td, dist.td
        # rank and world count the stages of this rank's pipeline replica, whose first stage is the
        # global rank base
        self.rank = dist.rank if stage is None else stage
        self.world = dist.world if stages is None else stages
        self.base, self.device = base, torch.device(device)
        self.cuda = self.device.type == "cuda"
        self.codecs = codecs  # codecs[j]: the hop from stage j to stage j + 1
        # every rank creates every group of every replica, in the same order
        kw = {"backend": "gloo", "timeout": timedelta(hours=3)}
        pw = self.world
        fwd = [[td.new_group([r * pw + j, r * pw + j + 1], **kw) for j in range(pw - 1)] for r in range(replicas)]
        bwd = [[td.new_group([r * pw + j, r * pw + j + 1], **kw) for j in range(pw - 1)] for r in range(replicas)]
        self.fwd_g, self.bwd_g = fwd[base // pw], bwd[base // pw]
        self.copies = torch.cuda.Stream(self.device) if self.cuda else None
        self.posted = {"f": {}, "b": {}}
        self.sends: deque = deque()  # (work, host buffer) handed to gloo
        self.queue: queue.Queue = queue.Queue()  # (copy done event or None, host buffer, dst, group)
        self.failed: BaseException | None = None
        self.sender = threading.Thread(target=self._sender, name="tg-links-send", daemon=True)
        self.sender.start()
        self.shapes: list[tuple[int, int]] = []
        self.count = 0  # micro-batches in this step; lowered when the step is cut short
        self.wait_s = 0.0

    def _sender(self) -> None:
        while True:
            item = self.queue.get()
            try:
                if item is None:
                    return
                done, host, dst, group = item
                if done is not None:
                    done.synchronize()  # the copy to the host; never waits for the network
                if self.failed is None:
                    self.sends.append((self.td.isend(host, dst=dst, group=group), host))
            except BaseException as e:  # noqa: BLE001 - raised again on the main thread
                self.failed = e
            finally:
                self.queue.task_done()

    def _check(self) -> None:
        if self.failed is not None:
            raise RuntimeError("a pipeline send failed") from self.failed

    def _host(self, nbytes: int) -> torch.Tensor:
        return torch.empty(nbytes, dtype=torch.uint8, pin_memory=self.cuda)

    def begin(self, shapes: list[tuple[int, int]], count: int | None = None) -> None:
        self.shapes = list(shapes)
        self.count = len(shapes) if count is None else count
        self.posted = {"f": {}, "b": {}}

    def extend(self, shapes: list[tuple[int, int]]) -> None:
        """pipeline.overlap: the next step's micro-batches, for a segment whose count is OPEN."""
        self.shapes.extend(shapes)

    def _post(self, kind: str, i: int) -> None:
        if i >= self.count or i >= len(self.shapes) or i in self.posted[kind]:
            return
        n = self.shapes[i][0] * self.shapes[i][1]
        if kind == "f":
            buf = self._host(self.codecs[self.rank - 1].fwd_bytes(n))
            work = self.td.irecv(buf, src=self.base + self.rank - 1, group=self.fwd_g[self.rank - 1])
        else:
            buf = self._host(self.codecs[self.rank].bwd_bytes(n))
            work = self.td.irecv(buf, src=self.base + self.rank + 1, group=self.bwd_g[self.rank])
        self.posted[kind][i] = (work, buf)

    def _take(self, kind: str, i: int) -> torch.Tensor:
        """Micro-batch i's message, in host memory."""
        self._check()
        self._post(kind, i)
        self._post(kind, i + 1)  # the next one arrives while this one is used
        work, buf = self.posted[kind].pop(i)
        t0 = time.perf_counter()
        work.wait()
        self.wait_s += time.perf_counter() - t0
        return buf

    def _on_device(self, host: torch.Tensor) -> torch.Tensor:
        # pinned host memory is not reused before this copy is done (torch records it)
        return host.to(self.device, non_blocking=True) if self.cuda else host

    def recv_fwd(self, i: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        """The states, and the number of micro-batches the step will have, as the first rank last
        decided it."""
        codec = self.codecs[self.rank - 1]
        host = self._take("f", i)
        x_s, x_t = codec.decode_fwd(self._on_device(host), self.shapes[i])
        return x_s, x_t, int(codec.count(host).item())

    def recv_bwd(self, i: int) -> torch.Tensor:
        return self.codecs[self.rank].decode_bwd(self._on_device(self._take("b", i)), self.shapes[i])

    def send_fwd(self, y_s: torch.Tensor, y_t: torch.Tensor) -> None:
        buf = self.codecs[self.rank].encode_fwd(y_s, y_t, self.count)
        self._send(buf, self.base + self.rank + 1, self.fwd_g[self.rank])

    def send_bwd(self, g: torch.Tensor) -> None:
        buf = self.codecs[self.rank - 1].encode_bwd(g)
        self._send(buf, self.base + self.rank - 1, self.bwd_g[self.rank - 1])

    def _send(self, buf: torch.Tensor, dst: int, group) -> None:
        self._check()
        done = None
        if self.cuda:  # copied on a side stream once the encode is done; compute goes on meanwhile
            host = self._host(buf.numel())
            ready = torch.cuda.current_stream(self.device).record_event()
            self.copies.wait_event(ready)
            with torch.cuda.stream(self.copies):
                host.copy_(buf, non_blocking=True)
                done = self.copies.record_event()
            buf.record_stream(self.copies)
            buf = host
        self.queue.put((done, buf, dst, group))
        while len(self.sends) > 8 and self.sends[0][0].is_completed():
            self.sends.popleft()

    def drain(self) -> None:
        self.queue.join()
        self._check()
        while self.sends:
            self.sends.popleft()[0].wait()
        for kind in self.posted.values():
            if kind:
                raise RuntimeError("receives were posted for micro-batches that never came")

    def close(self) -> None:
        self.queue.put(None)
        self.sender.join(timeout=60)


# ------------------------------------------------------------------ the schedule

class Engine:
    """One rank's part of a step: 1F1B over the step's micro-batches, then nothing until the
    optimizer step."""

    def __init__(self, model: StageModel, links: Links | None, stage: int, stages: int, *, recompute: bool,
                 hid_layers: list[int], n_layers: int, temperature: float, profile: bool,
                 stash_host: bool = False, hop: Codec | None = None, noise: bool = False):
        self.m, self.links, self.stage, self.stages = model, links, stage, stages
        # pipeline.noise_scale: the squared size of this rank's gathered gradient after each micro-batch
        self.noise, self.partial = noise, []
        self.hop = hop  # pipeline.wire_every_layer: a coded hop between every two layers
        if hop is not None and (recompute or links is not None):
            raise SystemExit("pipeline.wire_every_layer is a study for one rank that keeps its graphs "
                             "(one process, recompute never or auto)")
        self.stash_host = stash_host
        self.recompute, self.temperature, self.profile = recompute, temperature, profile
        self.n_layers = n_layers
        lo, hi = (model.idx[0] + 1, model.idx[-1] + 1) if model.idx else (0, -1)
        # hidden-state losses on this stage (1-based layer numbers; n_layers is after the final norm)
        self.hid = sorted(L for L in hid_layers if (lo <= L <= hi and L < n_layers) or (L == n_layers and model.last))
        self.n_hid = max(len(hid_layers), 1)
        self.t = {"fwd": 0.0, "bwd": 0.0}
        self._solo = 0  # the step's micro-batch count on a single rank (with links: links.count)
        self._forwards = 0
        stop_at = os.environ.get("TG_PIPELINE_STOP_AT")  # tests: a SIGTERM before this forward of rank 0
        self._stop_at = int(stop_at) if stop_at else -1
        warm = os.environ.get("TG_PIPELINE_WARM")  # benchmarks: the first rank's memory in a deeper pipeline
        self._warm = int(warm) if warm and stage == 0 else None

    def _sync(self):
        """Waits for this rank's compute, for the timings (the links never put work on the device that
        waits for a neighbour, so a device-wide wait would be safe too, but slower)."""
        if self.profile and self.m.device.type == "cuda":
            torch.cuda.current_stream(self.m.device).synchronize()

    def _losses(self, outs: dict, kept: dict, t_fin, mb: dict, w_hid: float, k: dict):
        """This stage's share of the step's loss for one micro-batch, and its parts (detached)."""
        loss, parts = None, {"hid": 0.0, "kl": 0.0}
        if w_hid > 0:
            for L in self.hid:
                key = "final" if L == self.n_layers else L
                if key not in outs:
                    continue
                t = t_fin if L == self.n_layers else kept[L]
                term = _cos_sum(outs[key], t, mb["attn_d"]) * (w_hid / self.n_hid / k["tokens"])
                loss = term if loss is None else loss + term
                parts["hid"] += term.detach()
        if self.m.last and "final" in outs:
            kl = losses.kd_kl(outs["final"], t_fin, self.temperature, mask=mb["w_d"],
                              s_head=self.m.stack.head, t_head=self.m.stack.head)
            term = kl * (mb["n_w"] / k["weight"])
            loss = term if loss is None else loss + term
            parts["kl"] += term.detach()
        return loss, parts

    def _forward_student(self, x: torch.Tensor, ctx: dict, *, grad: bool) -> tuple[torch.Tensor, dict]:
        outs = {}
        with torch.set_grad_enabled(grad):
            for key, y in self.m.student_pass(x, ctx):
                outs[key] = y
                x = y if key != "final" else x
        return x, outs

    def forward(self, i: int, mb: dict, w_hid: float, k: dict, stats: dict) -> dict:
        self._sync()
        if self.m.first:
            x_s = x_t = self.m.stack.embed(mb["ids"])
        else:
            x_s, x_t, count = self.links.recv_fwd(i)
            self.links.count = min(self.links.count, count)
        t0 = time.perf_counter()
        mb["attn_d"] = mb["attn"].to(self.m.device, non_blocking=True)
        mb["w_d"] = mb["w"].to(self.m.device, non_blocking=True)
        ctx = batch_context(self.m.stack, x_s, mb["attn_d"])
        keep = set(self.hid) if w_hid > 0 else set()
        x_in = x_s.detach().requires_grad_(not self.m.first)
        if self.hop is not None:
            outs, kept, t_fin = self.m.hop_pass(x_in, x_t, ctx, keep, self.hop)
            rec = {"ctx": ctx, "kept": kept, "t_fin": t_fin, "mb": mb}
            loss, parts = self._losses(outs, kept, t_fin, mb, w_hid, k)
            rec.update(x=x_in, y=outs[self.m.idx[-1] + 1], loss=loss)
            for key, v in parts.items():
                stats[key] += v
            self._sync()
            self.t["fwd"] += time.perf_counter() - t0
            return rec
        y_t, kept, t_fin = self.m.teacher_pass(x_t, ctx, keep)
        rec = {"ctx": ctx, "kept": kept, "t_fin": t_fin, "mb": mb}
        if self.recompute:
            with torch.no_grad():
                stash, x = [], x_s
                for j, li in enumerate(self.m.idx):
                    if j:
                        stash.append(self._stash(x))
                    x = self.m.student_layer(li, x, ctx)
                y_s = x
            rec.update(x=x_in, stash=stash)
        else:
            y_s, outs = self._forward_student(x_in, ctx, grad=True)
            loss, parts = self._losses(outs, kept, t_fin, mb, w_hid, k)
            rec.update(x=x_in, y=y_s, loss=loss)
            for key, v in parts.items():
                stats[key] += v
        if not self.m.last:
            self.links.send_fwd(y_s.detach(), y_t)
        self._sync()
        self.t["fwd"] += time.perf_counter() - t0
        return rec

    def backward(self, i: int, rec: dict, w_hid: float, k: dict, stats: dict) -> None:
        dy = None if self.m.last else self.links.recv_bwd(i)
        self._sync()
        t0 = time.perf_counter()
        if self.recompute:
            self._layerwise_backward(rec, dy, w_hid, k, stats)
        else:
            self._backward(rec["y"], dy, rec["loss"])
        if not self.m.first:
            g = rec["x"].grad
            self.links.send_bwd(torch.zeros_like(rec["x"]) if g is None else g)
        if self.noise:  # after sending, so the next rank never waits for it
            self.partial.append(sum_squares(self._gathered(), self.m.device))
        self._sync()
        self.t["bwd"] += time.perf_counter() - t0

    def _gathered(self) -> list[torch.Tensor]:
        """The step's weight gradient so far: the ternary weights' gathered gradient, or the
        parameters' own."""
        if self.m.cache:
            return [m._gacc for m in self.m.cache.mods]
        return [p.grad for _, p in self.m.named_params() if p.grad is not None]

    def _stash(self, x: torch.Tensor) -> torch.Tensor:
        """A layer's input, kept until the backward pass; with stash_host, in pinned host memory (a
        few ms over PCIe each way), for a rank holding many layers and micro-batches in flight."""
        if not self.stash_host or self.m.device.type != "cuda":
            return x
        out = torch.empty(x.shape, dtype=x.dtype, pin_memory=True)
        out.copy_(x, non_blocking=True)
        return out

    @staticmethod
    def _backward(y: torch.Tensor, dy: torch.Tensor | None, loss: torch.Tensor | None) -> None:
        ts, gs = [], []
        if dy is not None:
            ts.append(y)
            gs.append(dy.to(y.dtype))
        if loss is not None:
            ts.append(loss)
            gs.append(None)
        if ts and any(t.requires_grad for t in ts):
            torch.autograd.backward(ts, gs)

    def _layerwise_backward(self, rec: dict, dy: torch.Tensor | None, w_hid: float, k: dict, stats: dict) -> None:
        """The stage's backward pass one layer at a time, each layer's forward recomputed from its
        stashed input: the same arithmetic as recomputing the whole stage, with one layer's
        activations on the GPU at a time instead of all of them."""
        g, idx = dy, self.m.idx
        if not idx:  # the head-only stage: the final norm and the loss
            with torch.enable_grad():
                loss, parts = self._losses({"final": self.m.final(rec["x"])}, rec["kept"], rec["t_fin"],
                                           rec["mb"], w_hid, k)
            for key, v in parts.items():
                stats[key] += v
            self._backward(rec["x"], None, loss)
        for j in range(len(idx) - 1, -1, -1):
            if j == 0:
                x = rec["x"]
            else:
                x = rec["stash"][j - 1].to(self.m.device, non_blocking=True).requires_grad_(True)
            with torch.enable_grad():
                y = self.m.student_layer(idx[j], x, rec["ctx"])
                outs = {idx[j] + 1: y}
                if self.m.last and j == len(idx) - 1:
                    outs["final"] = self.m.final(y)
                loss, parts = self._losses(outs, rec["kept"], rec["t_fin"], rec["mb"], w_hid, k)
            for key, v in parts.items():
                stats[key] += v
            self._backward(y, g, loss)
            g = x.grad if j else None
            del y, outs, loss
        rec["stash"] = None

    def train_step(self, micros: list[dict], w_hid: float, k: dict) -> dict:
        n, s, p = len(micros), self.stage, self.stages
        stats = {"hid": 0.0, "kl": 0.0}
        self.partial = []
        self.t = {"fwd": 0.0, "bwd": 0.0}
        if self.links is not None:
            self.links.wait_s = 0.0
        if self.links is not None:
            self.links.begin([tuple(mb["attn"].shape) for mb in micros])
        warm = min(p - s - 1 if self._warm is None else self._warm, n)
        pend = deque()
        # 1F1B: up to warm + 1 forwards ahead of the backwards, then one of each, then the rest of
        # the backwards. After a SIGTERM the first rank cuts the step short: the micro-batch after
        # the one under way becomes the last, every forward message carries the new count, and the
        # other ranks finish what is in flight. Only micro-batches that will come are ever received.
        f = b = 0
        cut = False
        self._solo = n
        while b < self._count(n):
            if f < self._count(n) and f - b <= warm:
                if s == 0 and self._forwards == self._stop_at:
                    STOP["flag"] = True
                self._forwards += 1
                if s == 0 and STOP["flag"] and not cut and f + 2 < n:
                    cut = True
                    self._set_count(f + 2)
                pend.append(self.forward(f, micros[f], w_hid, k, stats))
                f += 1
            else:
                self.backward(b, pend.popleft(), w_hid, k, stats)
                b += 1
        if self.links is not None:
            self.links.drain()
        out = {key: float(v) for key, v in stats.items()}
        out["cut"] = self._count(n) < n
        return out

    def stream(self, seg: Segment) -> None:
        """pipeline.overlap: a segment's micro-batches as one 1F1B schedule, with no flush between
        steps. Micro-batch j runs both ways on the weights of its step t (seg.use), and step t's
        gradient goes to the update after its last backward pass here (seg.step_done). Version t + 2
        exists once the update of step t is through; while it is not, the rank runs a backward pass
        if it has one in flight (only then waits), so no rank waits on work that waits on it."""
        s, p = self.stage, self.stages
        warm = p - s - 1 if self._warm is None else self._warm
        pend: deque = deque()
        f = b = 0
        self.partial = []
        self.t = {"fwd": 0.0, "bwd": 0.0}
        if self.links is not None:
            self.links.wait_s = 0.0
        while b < seg.count():
            fwd = f < seg.count() and f - b <= warm
            if fwd:
                t = seg.step_of(f)
                if f == seg.first(t) and not seg.ready(t):
                    if b < f:
                        fwd = False  # a backward pass while the update runs
                    else:
                        seg.wait(t)
            if fwd:
                seg.use(t)
                if s == 0:
                    if self._forwards == self._stop_at:
                        STOP["flag"] = True
                    seg.plan(f)  # the first rank decides where the segment ends, as early as it must
                self._forwards += 1
                st = seg.steps[t]
                pend.append(self.forward(f, seg.micro(f), st["w_hid"], st["k"], st["stats"]))
                f += 1
            else:
                t = seg.step_of(b)
                seg.use(t)
                st = seg.steps[t]
                self.backward(b, pend.popleft(), st["w_hid"], st["k"], st["stats"])
                if b == seg.last(t):
                    seg.step_done(t, self.partial)
                    self.partial = []
                b += 1
        if self.links is not None:
            self.links.drain()

    def _count(self, n: int) -> int:
        return self.links.count if self.links is not None else self._solo

    def _set_count(self, c: int) -> None:
        if self.links is not None:
            self.links.count = c
        else:
            self._solo = c

    @torch.no_grad()
    def eval_pass(self, micros: list[dict]) -> list[dict] | None:
        """Forward only; the last stage returns agreement sums per micro-batch."""
        if self.links is not None:
            self.links.begin([tuple(mb["attn"].shape) for mb in micros])
        out = []
        for i, mb in enumerate(micros):
            if self.m.first:
                x_s = x_t = self.m.stack.embed(mb["ids"])
            else:
                x_s, x_t, _ = self.links.recv_fwd(i)
            ctx = batch_context(self.m.stack, x_s, mb["attn"].to(self.m.device))
            y_t, _, t_fin = self.m.teacher_pass(x_t, ctx, set())
            y_s, outs = self._forward_student(x_s, ctx, grad=False)
            if self.m.last:
                st = losses.agreement_stats(outs["final"], t_fin, mb["ids"].to(self.m.device),
                                            mask=mb["attn"].to(self.m.device), s_head=self.m.stack.head,
                                            t_head=self.m.stack.head)
                out.append({"kind": mb.get("kind", "all"), "kl": st["kl"], "top1": st["top1"], "n": st["n"]})
            else:
                self.links.send_fwd(y_s, y_t)
        if self.links is not None:
            self.links.drain()
        return out if self.m.last else None


# ------------------------------------------------------------------ optimizer

GROUPS = ("codes", "scales", "norms", "dense")  # the step log's gradient norm by kind of parameter


class Optim:
    """AdamW over a stage's parameters, on the GPU or with fp32 master weights and moments in host
    memory (pipeline.optimizer: cpu), where the GPU holds only the weights and their gradients."""

    def __init__(self, named: list[tuple[str, torch.nn.Parameter]], cfg: dict, where: str,
                 ternary: set[int] | None = None):
        lr_w = float(pget(cfg, "lr_weights", 1e-5))
        lrs = {"weights": lr_w, "scales": float(pget(cfg, "lr_scales", lr_w)),
               "norms": float(pget(cfg, "lr_norms", lr_w))}
        # pipeline.lr_dense: the weights kept in full precision (k_proj, v_proj), which the forward uses
        # as they are, rather than through codes; unset, they train with the latents at lr_weights
        lr_d = pget(cfg, "lr_dense")
        if lr_d is not None:
            lrs["dense"] = float(lr_d)
        wd = float(pget(cfg, "weight_decay", 0.0))
        betas = tuple(pget(cfg, "betas", [0.9, 0.95]))
        self.named = named
        self.params = [p for _, p in named]
        self.where = where
        tern = ternary or set()  # ids of the ternary linears' latent weights
        self.gidx = [0 if id(p) in tern else GROUPS.index({"weights": "dense"}.get(self.kind(n), self.kind(n)))
                     for n, p in named]
        if where == "cpu":
            # parameters already in host memory in fp32 (pipeline.host_weights) are their own masters
            self.master = [p if self._own_master(p) else torch.nn.Parameter(p.detach().to("cpu", torch.float32, copy=True))
                           for p in self.params]
            for m in self.master:
                if m.grad is None:
                    m.grad = torch.zeros_like(m)
            targets = self.master
        else:
            targets = self.params
        groups = {"weights": [], "scales": [], "norms": [], "dense": []}
        for (n, p), t in zip(named, targets, strict=True):
            kind = self.kind(n)
            groups["dense" if kind == "weights" and "dense" in lrs and id(p) not in tern else kind].append(t)
        spec = [{"params": ps, "lr": lrs[g], "weight_decay": wd if g in ("weights", "dense") else 0.0, "name": g}
                for g, ps in groups.items() if ps]
        self.base = [g["lr"] for g in spec]
        kw = {}
        if where == "cpu":
            try:
                torch.optim.AdamW([torch.zeros(1, requires_grad=True)], fused=True)
                kw["fused"] = True
            except (RuntimeError, TypeError):
                kw["foreach"] = True
        self.opt = torch.optim.AdamW(spec, betas=betas, eps=1e-8, **kw) if spec else None

    @staticmethod
    def _own_master(p: torch.Tensor) -> bool:
        return getattr(p, "_host_master", False)

    @staticmethod
    def kind(name: str) -> str:
        if name.endswith(".scale"):
            return "scales"
        if name == "final_norm" or any(f".{n}." in f".{name}" for n in NORMS):
            return "norms"
        return "weights"

    def grads(self) -> list[torch.Tensor]:
        return [p.grad for p in self.params if p.grad is not None]

    def group_squares(self, grads: list[torch.Tensor | None], device) -> torch.Tensor:
        """The squared norm of the gradients (one per parameter, or None) of each kind in GROUPS."""
        out = torch.zeros(len(GROUPS), dtype=torch.float64, device=device)
        for k in range(len(GROUPS)):
            mine = [g for g, i in zip(grads, self.gidx, strict=True) if i == k and g is not None]
            if mine:
                out[k] = sum_squares(mine, device)
        return out

    def step(self, lr_factor: float, coef: float) -> None:
        if self.opt is None:
            return
        for g, base in zip(self.opt.param_groups, self.base, strict=True):
            g["lr"] = base * lr_factor
        grads = self.grads()
        if coef < 1.0 and grads:
            for group in by_device(grads):
                torch._foreach_mul_(group, coef)
        if self.where == "cpu":
            for p, m in zip(self.params, self.master, strict=True):
                if m is p:
                    continue
                if p.grad is None:
                    m.grad.zero_()
                else:
                    m.grad.copy_(p.grad)
            self.opt.step()
            with torch.no_grad():
                for p, m in zip(self.params, self.master, strict=True):
                    if m is not p:
                        p.copy_(m, non_blocking=True)
        else:
            self.opt.step()
        for p, m in zip(self.params, self.master if self.where == "cpu" else self.params, strict=True):
            if m is not p or self.where != "cpu":
                p.grad = None  # host masters keep their gradient buffers

    def clear_grads(self) -> None:
        """What step() leaves: no gradients, except the host buffers of parameters in host memory."""
        for p, m in zip(self.params, self.master if self.where == "cpu" else self.params, strict=True):
            if m is not p or self.where != "cpu":
                p.grad = None

    def apply(self, grads: list[torch.Tensor | None], lr_factor: float, coef: float) -> None:
        """pipeline.overlap: step() with the given gradients (one per parameter; a parameter in host
        memory passes its own gradient buffer), leaving the parameters themselves alone: the new
        values become the next version of the weights."""
        if self.opt is None:
            return
        for g, base in zip(self.opt.param_groups, self.base, strict=True):
            g["lr"] = base * lr_factor
        present = [g for g in grads if g is not None]
        if coef < 1.0 and present:
            for group in by_device(present):
                torch._foreach_mul_(group, coef)
        for g, m in zip(grads, self.master, strict=True):
            if g is m.grad:
                continue
            if g is None:
                m.grad.zero_()
            else:
                m.grad.copy_(g)
        self.opt.step()

    def values(self) -> dict[str, torch.Tensor]:
        src = self.master if self.where == "cpu" else self.params
        return {n: t.detach().cpu() for (n, _), t in zip(self.named, src, strict=True)}

    def load(self, values: dict[str, torch.Tensor], opt_state: dict | None) -> None:
        with torch.no_grad():
            for (n, p), i in zip(self.named, range(len(self.params)), strict=True):
                p.copy_(values[n].to(p.device))
                if self.where == "cpu":
                    self.master[i].copy_(values[n])
        if opt_state is not None and self.opt is not None:
            self.opt.load_state_dict(opt_state)


def grad_encode(t: torch.Tensor, kind: str) -> torch.Tensor:
    """A gradient as bytes for the replicas' exchange: bf16, or FP8 (e4m3) in blocks of 128 values
    with an fp32 scale each (1.03 bytes a value). Not int8: AdamW divides each value by its own
    running size, so the small values that int8 rounds to zero (or to a coarse step) would lose
    their updates; in a simulation of 200 AdamW steps on heavy-tailed gradients, int8 moved the
    weights 27-38% away from exact (with or without stochastic rounding), FP8 0.4%, bf16 0.03%."""
    x = t.detach().reshape(-1).float()
    if kind == "bf16":
        return x.to(torch.bfloat16).view(torch.uint8)
    blocks = torch.nn.functional.pad(x, (0, (-x.numel()) % 128)).view(-1, 128)
    scale = blocks.abs().amax(dim=1).clamp_min(1e-30) / FP8_MAX
    q = (blocks / scale[:, None]).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return torch.cat([q.view(-1).view(torch.uint8), scale.view(torch.uint8)])


def grad_decode(b: torch.Tensor, n: int, kind: str) -> torch.Tensor:
    if kind == "bf16":
        return b.view(torch.bfloat16).float()
    nb = (n + 127) // 128
    q = b[:nb * 128].view(torch.float8_e4m3fn).float().view(nb, 128)
    return (q * b[nb * 128:].view(torch.float32)[:, None]).view(-1)[:n]


def by_device(tensors: list[torch.Tensor]) -> list[list[torch.Tensor]]:
    groups: dict[torch.device, list[torch.Tensor]] = {}
    for t in tensors:
        groups.setdefault(t.device, []).append(t)
    return list(groups.values())


def sum_squares(tensors: list[torch.Tensor], device) -> torch.Tensor:
    total = torch.zeros((), dtype=torch.float64, device=device)
    for group in by_device(tensors):
        total += torch.stack(torch._foreach_norm(group)).double().pow(2).sum().to(device)
    return total


# ------------------------------------------------------------------ data

def stream_signature(cfg: dict) -> str:
    """The row ordering and parameter layout that a cursor depends on."""
    data = data_cfg(cfg)["e2eqp"]
    keys = ("data", "holdout_every", "micro_tokens", "chunk_tokens", "long_data", "long_share")
    spec = ["family-windows-v2", cfg.get("run_id"), cfg.get("seed"), cfg.get("quant"),
            get(cfg, "paths.teacher"), {k: data.get(k) for k in keys}]
    if data.get("long_data"):  # the documents themselves: a rebuilt corpus that differs cannot resume
        spec.extend(["continuous-windows-v1", content_digest(data["long_data"])])
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()


def data_cfg(cfg: dict) -> dict:
    """The config e2eqp's row readers see: the pipeline's data settings, every row cut to one
    micro-batch (keeping its end). With pipeline.long_data, long_share of the tokens are
    rotating windows of books and code."""
    c = copy.deepcopy(cfg)
    e = c.setdefault("e2eqp", {}) or {}
    c["e2eqp"] = e
    for key in ("data", "holdout_every", "eval_rows", "answer_weight"):
        if pget(cfg, key) is not None:
            e[key] = pget(cfg, key)
    micro = int(pget(cfg, "micro_tokens", 4096))
    e.update(micro_tokens=micro, max_len=micro, gen_max_len=0, long_data=pget(cfg, "long_data"),
             long_share=float(pget(cfg, "long_share", 0.2)), long_max_len=micro, long_by_window=True,
             chunk_tokens=int(pget(cfg, "chunk_tokens", 2_097_152)))
    return c


def micro_stream(dcfg: dict, files: list[str], pos: dict, seed: int):
    """(rows, answers, position after it) for every micro-batch from `pos` on: the rows of each chunk
    grouped by length into micro-batches, shuffled within the chunk; when the rows run out, again
    from the first with a new shuffle (epoch + 1)."""
    micro = int(get(dcfg, "e2eqp.micro_tokens"))
    epoch, cursor, skip = int(pos["epoch"]), int(pos["cursor"]), int(pos["chunk_done"])
    windows = None
    if get(dcfg, "e2eqp.long_data") and get(dcfg, "e2eqp.long_by_window", False):
        if epoch and "long_epoch_base" not in pos:
            raise SystemExit("missing Stage C window cursor for a nonzero epoch")
        windows = WindowCursor(int(pos.get("long_epoch_base", 0)))
    while True:
        # chunks() reads even the skipped rows. Always replay from this epoch's
        # base, never from the advanced iterator position after a prefetched batch.
        base = windows.count if windows else 0
        got = False
        for seqs, answers, nxt in chunks(dcfg, 0, 1, cursor, files=files, windows=windows):
            batches = length_batches([len(x) for x in seqs], micro)
            random.Random(f"{seed}:{epoch}:{cursor}").shuffle(batches)
            for j, b in enumerate(batches):
                if j < skip:
                    continue
                got = True
                after = ({"epoch": epoch, "cursor": cursor, "chunk_done": j + 1} if j + 1 < len(batches)
                         else {"epoch": epoch, "cursor": nxt, "chunk_done": 0})
                if windows:
                    after["long_epoch_base"] = base
                yield [seqs[q] for q in b], [answers[q] for q in b], after
            cursor, skip = nxt, 0
        if not got and cursor == 0 and skip == 0:
            raise SystemExit("no training rows: check pipeline.data")
        epoch, cursor, skip = epoch + 1, 0, 0


def build_micro(rows: list[list[int]], answers: list[int], answer_weight: float, kind: str | None = None) -> dict:
    n = max(len(r) for r in rows)
    ids = torch.zeros((len(rows), n), dtype=torch.long)
    attn = torch.zeros((len(rows), n), dtype=torch.long)
    for b, r in enumerate(rows):
        ids[b, :len(r)] = torch.tensor(r)
        attn[b, :len(r)] = 1
    w = token_weights(attn, [len(r) for r in rows], answers, answer_weight)
    mb = {"ids": ids, "attn": attn, "w": w, "n_w": float(w.sum()), "tokens": int(attn.sum())}
    if kind is not None:
        mb["kind"] = kind
    return mb


def eval_micros(dcfg: dict) -> list[tuple[str, list[list[int]]]]:
    micro = int(get(dcfg, "e2eqp.micro_tokens"))
    held = eval_rows(dcfg)
    out = []
    for kind in sorted({k for k, _ in held}):
        rows = [ids for k, ids in held if k == kind]
        for b in length_batches([len(r) for r in rows], micro):
            out.append((kind, [rows[q] for q in b]))
    return out


# ------------------------------------------------------------------ checkpoints

def ckpt_name(stage: int, stages: int, step: int, rep: str = "") -> str:
    return f"stage{stage:03d}of{stages:03d}{rep}-step{step:09d}.pt"


def ckpt_steps(ckpt_dir: str, stage: int, stages: int, rep: str = "") -> dict[int, str]:
    pre = f"stage{stage:03d}of{stages:03d}{rep}-step"
    out = {}
    if os.path.isdir(ckpt_dir):
        for name in os.listdir(ckpt_dir):
            if name.startswith(pre) and name.endswith(".pt"):
                try:
                    out[int(name[len(pre):-3])] = os.path.join(ckpt_dir, name)
                except ValueError:
                    pass
    return out


def write_atomic(path: str, obj) -> None:
    # ranks sharing a disk may write the same file, and containers on different machines may share a pid;
    # uploads skip *.tmp
    tmp = f"{path}.{socket.gethostname()}.{os.getpid()}.tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def write_status(folder: str, meta: dict, *, writing: bool, gathered: bool) -> None:
    """Distinguish a local resume snapshot from the complete student for D or export."""
    path = os.path.join(folder, "pipeline_meta.json")
    tmp = f"{path}.{socket.gethostname()}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({**meta, "writing": writing, "gathered": gathered}, f)
    os.replace(tmp, path)


KEEP = "KEEP"  # in a step folder: pruning (keep_steps) leaves it alone


def step_dir(root: str, step: int) -> str:
    """A Krater cluster's checkpoint folder for one step: step-<number>, without leading zeros."""
    return os.path.join(root, f"step-{int(step)}")


def step_folders(root: str) -> dict[int, str]:
    out = {}
    if os.path.isdir(root):
        for name in os.listdir(root):
            num = name[5:] if name.startswith("step-") else ""
            path = os.path.join(root, name)
            if num.isdigit() and num == str(int(num)) and os.path.isdir(path):
                out[int(num)] = path
    return out


# ------------------------------------------------------------------ the run

class Run:
    def __init__(self, cfg: dict, dist: Dist):
        self.cfg, self.dist = cfg, dist
        # pipeline.replicas copies of the pipeline, each over world / replicas consecutive ranks, each
        # taking its share of a step's micro-batches; their gradients are summed before every update
        self.replicas = int(pget(cfg, "replicas", 1) or 1)
        if self.replicas < 1 or dist.world % self.replicas:
            raise SystemExit(f"pipeline.replicas ({self.replicas}) must divide the {dist.world} ranks")
        self.stages = dist.world // self.replicas
        self.replica, self.stage = divmod(dist.rank, self.stages)
        self.base = self.replica * self.stages
        self.rep = f"r{self.replica}" if self.replicas > 1 else ""
        self.rep_wire = str(pget(cfg, "replica_wire", "fp8"))
        if self.rep_wire not in ("exact", "bf16", "fp8"):
            raise SystemExit(f"pipeline.replica_wire must be exact, bf16 or fp8, got {self.rep_wire!r}")
        dev = dist.device
        self.dev = dev
        dt = torch.float32 if get(cfg, "blockap.fp32", False) else torch.bfloat16
        self.stack = Stack(get(cfg, "paths.teacher"), dev, head=self.stage == self.stages - 1, dtype=dt,
                           **stack_options(cfg))
        n = self.stack.n_layers
        self.n_layers = n
        mb = pget(cfg, "micro_batches", 64)
        # micro_batches: auto sets each step's count from the measured gradient noise (choose_micro)
        self.m_auto = str(mb) == "auto"
        self.m_min, self.m_max = int(pget(cfg, "micro_min", 8)), int(pget(cfg, "micro_max", 256))
        self.m_count = self.m_min if self.m_auto else int(mb)
        mode, keep = str(pget(cfg, "recompute", "auto")), int(pget(cfg, "keep_graphs", 2))
        rec = [recomputes(j, self.stages, self.m_max if self.m_auto else self.m_count, mode, keep)
               for j in range(self.stages)]
        counts = pget(cfg, "layers")
        self.parts = (explicit_partition(list(counts), n, self.stages) if counts
                      else partition(n, self.stages, head_cost=float(pget(cfg, "head_cost", 9.0)), recompute=rec))
        # pipeline.host stands in for the machine's name (tests: ranks that act as separate machines).
        # Prefer KRATER_NODE_RANK / NODE_RANK over socket.gethostname(): Apptainer containers on
        # multi-node clusters can report identical hostnames, which breaks per-node export/wire/gather.
        node_id = os.environ.get("KRATER_NODE_RANK")
        if node_id in (None, ""):
            node_id = os.environ.get("NODE_RANK")
        default_host = f"node-{node_id}" if node_id not in (None, "") else socket.gethostname()
        self.hosts = self.gather(str(pget(cfg, "host") or default_host))
        # whole files go to rank 0 through host memory, not through the GPUs' NCCL buffers
        td = dist.td if dist.enabled else None
        self.cpu_group = td.new_group(backend="gloo") if td is not None and td.get_backend() != "gloo" else None
        state = get(cfg, "paths.state")
        self.out_dir = get(cfg, "paths.pipeline") or os.path.join(state, "pipeline")
        self.ckpt_dir = pget(cfg, "ckpt_dir") or os.path.join(state, "pipeline-ckpt")
        # On a Krater cluster (pipeline.step_root: KRATER_CHECKPOINT_DIR) each machine writes its compact
        # layers to step_root/step-<step>/ with DONE last, and resumes from pipeline.resume_step
        # (KRATER_RESUME_STEP), the newest step that every machine has or can get.
        self.step_root = pget(cfg, "step_root") or None
        if pget(cfg, "keep_best_eval", False) and not self.step_root:
            raise SystemExit("pipeline.keep_best_eval requires a separate step_root for compact checkpoints")
        resume = pget(cfg, "resume_step")
        self.resume_step = int(resume) if resume not in (None, "") else None
        if self.step_root:
            self.out_dir = None  # the step's folder, once there is one
            os.makedirs(self.step_root, exist_ok=True)
        os.makedirs(self.ckpt_dir, exist_ok=True)
        if self.out_dir:
            os.makedirs(self.out_dir, exist_ok=True)
        lo, hi = self.parts[self.stage]
        self.held = None  # codes held by pipeline.hysteresis or predicted, from an exact checkpoint
        self.held_scales = self.ahead_small = None  # pipeline.predict: the step's scales, other parameters
        self.loaded_pending = None  # pipeline.overlap: a checkpoint's gradient not yet applied
        self.pending_job = None
        # Only rank 0 reads the corpus. Other machines need not have long_data locally.
        self.stream_key = dist.broadcast_obj(stream_signature(cfg) if dist.rank == 0 else None)
        self.meta = {"stream_key": self.stream_key, "step": 0, "tokens": 0, "epoch": 0, "cursor": 0, "chunk_done": 0, "files": None,
                     "rewarm_from": None}
        init, latent, opt_state, values = self.choose_start(lo, hi)
        label = "kept step" if isinstance(init, dict) else init or "teacher"
        log(f"layers per rank {[b - a for a, b in self.parts]}; start: {label}", self.dist.rank)
        self.model = StageModel(self.stack, lo, hi, cfg, dev, first=self.stage == 0,
                                last=self.stage == self.stages - 1, init=init, latent=latent,
                                cache=bool(pget(cfg, "cache_ternary", True)),
                                host=bool(pget(cfg, "host_weights", False)))
        where = str(pget(cfg, "optimizer", "auto"))
        if where == "auto":
            where = "cpu" if dev.type == "cuda" else "gpu"
        if where not in ("cpu", "gpu"):
            raise SystemExit(f"pipeline.optimizer must be auto, cpu or gpu, got {where!r}")
        if pget(cfg, "host_weights", False) and where != "cpu":
            raise SystemExit("pipeline.host_weights needs the optimizer in host memory (pipeline.optimizer: cpu)")
        self.optim = Optim(self.model.named_params(), cfg, where,
                           ternary={id(lin.weight) for tern in self.model.ternary.values() for lin in tern.values()})
        if values is not None:
            self.optim.load(values, opt_state)
        if self.model.cache:
            if (self.model.cache.hyst or self.model.cache.predict) and self.held is not None:
                self.model.cache.hold(self.held, self.held_scales)
            self.model.cache.refresh()
            if self.model.cache.predict and self.ahead_small is not None and self.optim.where == "cpu":
                # the predicted values the checkpoint's step ran on, beside its predicted ternary weights,
                # for a resumed run and for --eval-only and --gather alike
                small = [i for i, (p, m) in enumerate(zip(self.optim.params, self.optim.master, strict=True))
                         if m is not p]
                with torch.no_grad():
                    for k, i in enumerate(small):
                        self.optim.params[i].copy_(self.ahead_small[k])
        self.ahead_small = None
        wire, wire_g = str(pget(cfg, "wire", "exact")), str(pget(cfg, "wire_grad", "exact"))
        wire_s = str(pget(cfg, "wire_state", "exact"))
        scope = str(pget(cfg, "wire_scope", "cross"))
        codecs = []
        for j in range(self.stages - 1):
            far = scope == "all" or self.hosts[self.base + j] != self.hosts[self.base + j + 1]
            codecs.append(Codec(wire if far else "exact", wire_g if far else "exact", dt,
                                self.stack.config.hidden_size, state=wire_s if far else "exact"))
        self.links = (Links(dist, codecs, dev, stage=self.stage, stages=self.stages, base=self.base,
                            replicas=self.replicas) if self.stages > 1 else None)
        self.rep_group = None
        if self.replicas > 1:  # the ranks holding the same layers, one per replica
            from datetime import timedelta
            groups = [dist.td.new_group([r * self.stages + j for r in range(self.replicas)], backend="gloo",
                                        timeout=timedelta(hours=3)) for j in range(self.stages)]
            self.rep_group = groups[self.stage]
        hop = (Codec(wire, wire_g, dt, self.stack.config.hidden_size, state=wire_s)
               if pget(cfg, "wire_every_layer", False) else None)
        self.engine = Engine(self.model, self.links, self.stage, self.stages, recompute=rec[self.stage],
                             hid_layers=list(pget(cfg, "hidden_layers", []) or []), n_layers=n,
                             temperature=float(pget(cfg, "temperature", 1.0)),
                             profile=bool(pget(cfg, "profile", False)),
                             stash_host=bool(pget(cfg, "stash_host", False)), hop=hop,
                             noise=bool(pget(cfg, "noise_scale", False)) or self.m_auto)
        self.dcfg = data_cfg(cfg)
        self._held = None
        self.delay, self.pending = bool(pget(cfg, "delay_update", False)), None
        # pipeline.overlap: no flush between steps (train_stream)
        self.overlap = bool(pget(cfg, "overlap", False))
        if pget(cfg, "predict", False) not in (False, True, "all", "dense"):
            raise SystemExit(f"pipeline.predict must be false, true (all) or dense, got {pget(cfg, 'predict')!r}")
        if pget(cfg, "predict", False) and not (self.delay or pget(cfg, "overlap", False)):
            raise SystemExit("pipeline.predict is for a gradient applied one step late (overlap, delay_update)")
        if pget(cfg, "predict", False) and (self.model.cache is None or self.optim.where != "cpu"):
            raise SystemExit("pipeline.predict needs pipeline.cache_ternary and optimizer: cpu")
        if self.overlap:
            if self.delay:
                raise SystemExit("pipeline.overlap applies every gradient one step late already; drop delay_update")
            if self.model.cache is None or not pget(cfg, "host_weights", False):
                raise SystemExit("pipeline.overlap needs pipeline.cache_ternary and pipeline.host_weights")
            if hop is not None:
                raise SystemExit("pipeline.overlap does not combine with wire_every_layer")
            if not self.m_auto and self.m_count < self.stages:
                raise SystemExit(f"pipeline.overlap needs at least as many micro-batches per step as stages "
                                 f"({self.stages}), got {self.m_count}")
            if self.m_auto:  # a step's micro-batches must fill the pipeline once
                self.m_min = max(self.m_min, self.stages)
                self.m_max = max(self.m_max, self.m_min)
                self.m_count = max(self.m_count, self.m_min)

        self.restore_batch_policy()

    def restore_batch_policy(self) -> None:
        # Old checkpoints averaged partial squares scaled by 1/(micro_batches * replicas)^2.
        # A varying batch count makes that average impossible to rescale after the fact.
        if self.meta.get("noise_version") != 2:
            self.meta.pop("noise", None)
            self.meta["noise_version"] = 2
        if self.m_auto and "m_next" in self.meta:
            self.meta["m_next"] = min(self.m_max, max(self.m_min, int(self.meta["m_next"])))

    # ---------------------------------------------------------- collectives

    def gather(self, obj) -> list:
        if not self.dist.enabled:
            return [obj]
        box = [None] * self.dist.world
        self.dist.td.all_gather_object(box, obj)
        return box

    def reduce_replicas(self, grads: list[torch.Tensor] | None = None) -> None:
        """The step's gradients summed over the replicas that hold these layers, the same sum on each,
        so that their weights stay identical. pipeline.replica_wire: exact sums them in fp32 (4 bytes
        a value); bf16 and fp8 code each replica's gradient once (2 or 1.03 bytes), gather every
        replica's and add them up in replica order. Each rank waits only for its own layers' copies,
        so the exchange of the last ranks overlaps the first ranks' last micro-batches."""
        td, g, kind = self.dist.td, self.rep_group, self.rep_wire
        for t in self.optim.grads() if grads is None else grads:
            host = t if t.device.type == "cpu" else t.detach().to("cpu", torch.float32)
            if kind == "exact":
                td.all_reduce(host, group=g)
            else:
                enc = grad_encode(host, kind)
                got = [torch.empty_like(enc) for _ in range(self.replicas)]
                td.all_gather(got, enc, group=g)
                total = grad_decode(got[0], host.numel(), kind)
                for b in got[1:]:
                    total += grad_decode(b, host.numel(), kind)
                host.copy_(total.view_as(host))
            if host is not t:
                t.copy_(host)

    def track_noise(self, sq: torch.Tensor) -> None:
        """The gradient noise scale (McCandlish et al. 2018), B = tr(cov) / |G|^2 in micro-batches:
        about the batch above which more tokens per step stop saving steps. After i of a step's
        micro-batches the gathered gradient S_i has E|S_i|^2 / i = i |G|^2 + tr(cov), so a straight
        line through |S_i|^2 / i gives both; meta keeps an average over steps of each."""
        if len(sq) < 2:  # a line needs two points
            return
        i = torch.arange(1, len(sq) + 1, dtype=torch.float64)
        y = sq / i
        slope = ((i - i.mean()) * (y - y.mean())).sum() / ((i - i.mean()) ** 2).sum()
        cur = [slope.item(), (y.mean() - slope * i.mean()).item()]
        old = self.meta.get("noise")
        self.meta["noise"] = cur if not old else [0.9 * o + 0.1 * c for o, c in zip(old, cur, strict=True)]

    def choose_micro(self, m: int, t_pipe: float, t_tail: float) -> None:
        """micro_batches: auto. A step of B micro-batches with noise scale c takes about S_min (1 + c / B)
        steps to the same loss as infinitely large ones (McCandlish et al. 2018), and each step takes
        (M + q) micro-batch times on the pipeline: M of its own, the P - 1 of filling and draining the
        pipeline, and the time between steps (gradient exchange, optimizer). With B = R M over R replicas,
        (1 + c / (R M)) (M + q) is least at M = sqrt(c q / R). q is measured on the first rank (or
        pipeline.micro_overhead, in micro-batch times, replaces the time between steps), and both
        averages go into meta, so a resumed run takes the same counts."""
        t_micro = t_pipe / max(m + self.stages - 1, 1)
        over = pget(self.cfg, "micro_overhead")
        q = self.stages - 1 + (float(over) if over is not None else t_tail / max(t_micro, 1e-9))
        self.meta["q"] = q if self.meta.get("q") is None else 0.9 * self.meta["q"] + 0.1 * q
        if not self.meta.get("noise"):
            return
        g2, tr = self.meta["noise"]
        if g2 <= 0 or tr < 0 or not math.isfinite(tr / g2):
            return  # noisy step pushed EMA slope <= 0; keep previous m_next instead of spiking to m_max
        c = max(tr / g2, 0.0)
        best = math.sqrt(c * max(self.meta["q"], 1e-3) / self.replicas)
        self.meta["m_next"] = int(min(self.m_max, max(self.m_min, round(best))))

    # ---------------------------------------------------------- start and resume

    def check_progress(self, meta: dict) -> None:
        from .krater import RESUME_KEYS
        progress = tuple(meta.get(k) for k in RESUME_KEYS)
        ranks = self.gather(progress)
        cursor = meta.get("last_eval_tokens", 0)
        if type(cursor) is not int or not 0 <= cursor <= meta["tokens"]:
            raise SystemExit("stage C checkpoint has an invalid evaluation cursor")
        if meta.get("stream_key") != self.stream_key or any(x != progress for x in ranks):
            raise SystemExit("stage C checkpoint input settings or rank cursors differ; use fresh state and checkpoint directories")

    def choose_start(self, lo: int, hi: int):
        """(init dir, latent dir, optimizer state, parameter values): the newest full checkpoint every
        rank has; else the pipeline's own output with a fresh optimizer; else stage B or A's output."""
        cfg = self.cfg
        carry = pget(cfg, "carry_step")
        if carry is not None and not self.step_root:
            raise SystemExit("pipeline.carry_step requires a cluster step_root")
        if carry is not None and self.resume_step is None:
            from .krater import kept_step, newest_step
            root = pget(cfg, "carry_inputs") or os.getenv("KRATER_INPUT_DIR", "")
            if str(carry) == "latest":  # the same run moved to new machines: its decay goes on
                carry, saved, sources, kept = newest_step(root, self.n_layers)
            else:
                (saved, sources), kept = kept_step(root, int(carry), self.n_layers), True
            self.check_progress(saved)
            same = True
            if self.dist.rank == 0:
                same = saved["files"] == row_files(get(data_cfg(cfg), "e2eqp.data"))
            if not self.dist.min_int(int(same)):
                raise SystemExit("continuation needs the identical ordered generated files")
            drop = ("writing", "gathered") + (("end_tokens", "decay_from", "decay_top") if kept else ())
            self.meta.update({k: v for k, v in saved.items() if k not in drop})
            self.meta["rewarm_from"] = saved["tokens"]
            log(f"importing {'KEEP ' if kept else ''}step {carry} at {saved['tokens']} tokens with a fresh optimizer",
                self.dist.rank)
            return sources, None, None, None
        mine = ckpt_steps(self.ckpt_dir, self.stage, self.stages, self.rep)
        if not pget(cfg, "exact_checkpoints", True):
            mine = {}
        steps = self.gather(sorted(mine))
        common = set(steps[0]).intersection(*map(set, steps[1:]))
        if self.step_root and self.resume_step is not None:
            common = {s for s in common if s >= self.resume_step}  # older than the step Krater kept
        while common:
            step = max(common)
            ck = torch.load(mine[step], map_location="cpu", weights_only=True)
            same = ck.get("partition") == [list(p) for p in self.parts]
            if self.dist.min_int(1 if same else 0):
                self.check_progress(ck["meta"])
                self.meta.update(ck["meta"])
                self.drop_full_after(mine, step)
                log(f"resuming at step {step} from the full checkpoints", self.dist.rank)
                self.held = ck.get("held")
                self.held_scales, self.ahead_small = ck.get("held_scales"), ck.get("ahead_small")
                self.loaded_pending = ck.get("pending")
                if self.loaded_pending is not None and not pget(cfg, "overlap", False):
                    log("the checkpoint's last gradient (pipeline.overlap) is dropped: overlap is off", self.dist.rank)
                    self.loaded_pending = None
                return RESTORED, None, ck["opt"], ck["params"]
            log(f"step {step}: checkpoints of another layer split; not used", self.dist.rank)
            common.remove(step)
            del ck
        layers = [f"layer_{i:03d}.pt" for i in range(lo, hi)] + (["final_norm.pt"] if self.stage == self.stages - 1
                                                                 else [])
        if self.step_root:
            return self.choose_step(lo, hi, mine, layers)
        meta_path = os.path.join(self.out_dir, "pipeline_meta.json")
        here = os.path.isfile(meta_path) and all(os.path.isfile(os.path.join(self.out_dir, f)) for f in layers)
        if self.dist.min_int(1 if here else 0):
            with open(meta_path, encoding="utf-8") as f:
                saved = json.load(f)
            if not self.dist.min_int(int(not saved.get("writing"))):
                raise SystemExit("stage C snapshot was interrupted while writing; restore full checkpoints")
            step = self.dist.min_int(int(saved["step"]))
            if step == -self.dist.min_int(-int(saved["step"])):  # every rank has the same step
                self.check_progress(saved)
                self.meta.update(saved)
                self.meta["rewarm_from"] = self.meta["tokens"]
                log(f"resuming at step {step} from the exported layers; the optimizer starts afresh", self.dist.rank)
                return self.out_dir, get(cfg, "paths.state"), None, None
        if any(steps) or self.dist.min_int(int(not os.path.isfile(meta_path))) == 0:
            raise SystemExit("incomplete or incompatible stage C state; restore a common checkpoint or use fresh directories")
        return self.start_dirs(lo, hi)[:2] + (None, None)

    def choose_step(self, lo: int, hi: int, mine: dict[int, str], layers: list[str]):
        """On a Krater cluster without a usable full checkpoint: the compact layers of the step Krater
        resumes from, or stage B's output when there is none. A machine that replaced a lost one has
        no full checkpoints, so the others' are dropped instead of refused."""
        cfg = self.cfg
        latent = pget(cfg, "latent") or get(cfg, "paths.state")
        if self.resume_step is None:
            self.drop_full_after(mine, -1)
            return self.start_dirs(lo, hi)[:2] + (None, None)
        folder = step_dir(self.step_root, self.resume_step)
        meta_path = os.path.join(folder, "pipeline_meta.json")
        here = (os.path.isfile(os.path.join(folder, "DONE")) and os.path.isfile(meta_path)
                and all(os.path.isfile(os.path.join(folder, f)) for f in layers))
        if not self.dist.min_int(1 if here else 0):
            raise SystemExit(f"step-{self.resume_step} (KRATER_RESUME_STEP) lacks DONE or this rank's layers on a machine")
        with open(meta_path, encoding="utf-8") as f:
            saved = json.load(f)
        if not self.dist.min_int(int(not saved.get("writing") and saved.get("step") == self.resume_step)):
            raise SystemExit(f"step-{self.resume_step} holds an unfinished or different step")
        self.check_progress(saved)
        self.meta.update(saved)
        marked = os.path.isfile(os.path.join(folder, KEEP))
        if any(other != marked for other in self.gather(marked)):
            raise SystemExit("resume shards disagree on KEEP")
        if marked:  # kept before a decay: go on from the level phase
            for k in ("end_tokens", "decay_from", "decay_top"):
                self.meta.pop(k, None)
        self.meta["rewarm_from"] = self.meta["tokens"]
        self.drop_full_after(mine, self.resume_step)
        self.out_dir = folder
        log(f"resuming at step {self.resume_step} from step-{self.resume_step}; the optimizer starts afresh",
            self.dist.rank)
        return folder, latent, None, None

    def drop_full_after(self, mine: dict[int, str], step: int) -> None:
        """Full checkpoints newer than the start belong to a run that was given up (Krater cluster)."""
        if self.step_root:
            for s, path in mine.items():
                if s > step and os.path.isfile(path):
                    os.remove(path)

    def start_dirs(self, lo: int, hi: int) -> tuple[str | None, str | None]:
        cfg = self.cfg
        init = pget(cfg, "init", "auto")
        state = get(cfg, "paths.state")
        e2e = get(cfg, "paths.e2e") or os.path.join(state, "e2e")

        def complete(d):
            return d and all(os.path.isfile(os.path.join(d, f"layer_{i:03d}.pt")) for i in range(lo, hi))

        if init in ("e2e", "auto"):
            ready = complete(e2e) and (self.stage != self.stages - 1 or os.path.isfile(os.path.join(e2e, "final_norm.pt")))
            have_e2e = self.dist.min_int(int(ready))
        if init == "e2e":
            if not have_e2e:
                raise SystemExit("pipeline.init=e2e needs all stage B layers and the final norm on the ranks using them")
            init = e2e
        elif init == "auto":
            lat_dir = pget(cfg, "latent")
            init = e2e if have_e2e else (
                lat_dir if self.dist.min_int(1 if complete(lat_dir) else 0) else (
                    state if self.dist.min_int(1 if complete(state) else 0) else None))
        elif init == "teacher":
            init = None
        elif not complete(init):
            raise SystemExit(f"pipeline.init {init} lacks layers {lo}..{hi - 1}")
        return init, pget(cfg, "latent") or state

    # ---------------------------------------------------------- saving

    def save_full(self) -> None:
        step = self.meta["step"]
        path = os.path.join(self.ckpt_dir, ckpt_name(self.stage, self.stages, step, self.rep))
        ck = {"meta": self.meta, "partition": [list(p) for p in self.parts], "params": self.optim.values(),
              "opt": self.optim.opt.state_dict() if self.optim.opt else {}}
        job = self.pending_job
        if job is not None:  # pipeline.overlap: the last step's gradient, applied by the next step
            ck["pending"] = {**{k: v for k, v in job.items() if k != "grads"},
                             "grads": {n: None if x is None else x.detach().to("cpu", copy=True)
                                       for (n, _), x in zip(self.optim.named, job["grads"], strict=True)}}
        cache = self.model.cache
        if cache and (cache.hyst or cache.predict):  # the step's codes are part of the state
            ck["held"] = [pack_codes(torch.sign(m._qw).to(torch.int8)).cpu() for m in cache.mods]
        if cache and cache.predict and getattr(self, "small", None) is not None:  # pipeline.overlap
            ck["held_scales"] = [m._qs.cpu() for m in cache.mods]
            ck["ahead_small"] = [self.optim.params[i].detach().cpu() for i in self.small]
        write_atomic(path, ck)
        keep = int(pget(self.cfg, "keep_checkpoints", 2))
        have = ckpt_steps(self.ckpt_dir, self.stage, self.stages, self.rep)
        for old in sorted(have)[:-keep]:
            os.remove(have[old])
        self.dist.barrier()

    def export(self, gather: bool = False, keep: bool = False) -> None:
        """Every rank's layers in stage A's format into paths.pipeline, each on its own machine's disk
        (with int8 latents, for resuming). With gather, rank 0's machine also receives the layers of
        the other machines, one file at a time over a CPU group, without latents unless
        pipeline.gather_latent: what scripts/cluster_export.py needs, in a twentieth of the bytes."""
        # A previous gather may have left all remote layers on the coordinator. Invalidate
        # its published snapshot before overwriting even one local file. Only rank zero
        # owns the adaptive microbatch decision, so publish that metadata on every host.
        publication = self.dist.broadcast_obj(self.meta if self.dist.rank == 0 else None)
        # one writer per machine: two ranks replacing one file at once fail on Windows
        first_here = self.hosts.index(self.hosts[self.dist.rank]) == self.dist.rank
        if self.step_root:
            # each step in its own folder; DONE goes first and comes back last, so Krater never takes
            # a half-written step (a resumed run may write the step it started from once more)
            self.out_dir = step_dir(self.step_root, publication["step"])
            if first_here:
                os.makedirs(self.out_dir, exist_ok=True)
                if os.path.exists(os.path.join(self.out_dir, "DONE")):
                    os.remove(os.path.join(self.out_dir, "DONE"))
        if first_here:
            write_status(self.out_dir, publication, writing=True, gathered=False)
        self.dist.barrier()
        files = self.model.state_files(self.cfg)
        # a later replica's copy of these layers is written only where the first replica's is not
        # (two writers of one file fail on Windows)
        own = self.replica == 0 or self.hosts[self.stage] != self.hosts[self.dist.rank]
        for name, st in files.items() if own else ():
            write_atomic(os.path.join(self.out_dir, name), st)
        if gather and self.dist.enabled and len(set(self.hosts[:self.stages])) > 1:
            td, g = self.dist.td, self.cpu_group
            keep_latent = bool(pget(self.cfg, "gather_latent", False))
            me = self.stage if self.replica == 0 else -1  # the first replica's layers make the whole model
            for r in range(1, self.stages):
                if self.hosts[r] == self.hosts[0]:
                    continue
                names = [sorted(files) if me == r else None]
                if me == r:
                    td.send_object_list(names, dst=0, group=g)
                elif me == 0:
                    td.recv_object_list(names, src=r, group=g)
                for name in names[0] if me in (0, r) else ():
                    box = [None]
                    if me == r:
                        st = files[name]
                        box[0] = st if keep_latent else {k: v for k, v in st.items() if not k.endswith(".latent")}
                        td.send_object_list(box, dst=0, group=g)
                    else:
                        td.recv_object_list(box, src=r, group=g)
                        write_atomic(os.path.join(self.out_dir, name), box[0])
                self.dist.barrier()
        self.dist.barrier()
        if first_here:
            write_status(self.out_dir, publication, writing=False, gathered=False)
        self.dist.barrier()
        if gather:
            if self.dist.rank == 0:
                write_status(self.out_dir, publication, writing=False, gathered=True)
            self.dist.barrier()
        if self.step_root:
            if first_here:
                if keep:  # before DONE, so a kept step is never seen finished without its mark
                    with open(os.path.join(self.out_dir, KEEP), "w", encoding="utf-8"):
                        pass
                self.mark_done()
            # Complete publication on every machine before retiring any previous best.
            self.dist.barrier()
            if first_here:
                best = (publication.get("best_eval") or {}).get("step")
                n_keep = max(2, int(pget(self.cfg, "keep_steps", 2)))
                older = sorted(s for s, path in step_folders(self.step_root).items()
                               if s < publication["step"] and not os.path.isfile(os.path.join(path, KEEP)))
                for s in older[:max(0, len(older) - (n_keep - 1))]:
                    if s != best:
                        shutil.rmtree(step_dir(self.step_root, s), ignore_errors=True)
            self.dist.barrier()

    def mark_done(self) -> None:
        with open(os.path.join(self.out_dir, "DONE"), "w", encoding="utf-8"):
            pass

    def write_eval(self, result: dict) -> None:
        """Rank 0: the final evaluation beside the gathered layers, written whole or not at all (the
        model is finished without it: a failed write leaves the folder and its DONE as they were)."""
        path = os.path.join(self.out_dir, "eval.json")
        tmp = f"{path}.{os.getpid()}.tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=1)
            os.replace(tmp, path)
        except OSError as e:
            log(f"could not write {path} ({e}); the gathered model stands without it", self.dist.rank)
            if os.path.exists(tmp):
                os.remove(tmp)

    # ---------------------------------------------------------- the loop

    def next_pack(self, stream, count: int) -> dict:
        """On rank 0: the next step's micro-batches (as token rows) and where the data stands after."""
        rows, after = [], None
        for _ in range(count):
            item = next(stream, None)
            if item is None:
                break
            r, a, after = item
            rows.append((r, a))
        return {"rows": rows, "after": after}

    def micros_of(self, pack: dict, answer_weight: float) -> list[dict]:
        return [build_micro(r, a, answer_weight) for r, a in pack["rows"]]

    def audit_batch(self, pack: dict, step: int, before: int, answer_weight: float) -> None:
        if self.dist.rank == 0 and pget(self.cfg, "audit_batches", False):
            # Include micro-batch boundaries, answer offsets and weighting. Overlap can read
            # ahead, so only pair planned batches whose training steps actually completed.
            data = json.dumps([pack["rows"], answer_weight], separators=(",", ":")).encode()
            log(f"planned step {step} before {before} batch_sha256 {hashlib.sha256(data).hexdigest()}", 0)

    def evaluate(self) -> dict:
        if self._held is None:
            self._held = self.dist.broadcast_obj(eval_micros(self.dcfg) if self.dist.rank == 0 else None)
            data = json.dumps(self._held, separators=(",", ":")).encode()
            self.panel_sha256 = hashlib.sha256(data).hexdigest()
            log(f"eval panel_sha256 {self.panel_sha256}", self.dist.rank)
        held = self._held
        micros = [build_micro(rows, [0] * len(rows), 1.0, kind=kind) for kind, rows in held]
        out = self.engine.eval_pass(micros) if self.replica == 0 else None
        res = self.dist.broadcast_obj(out, src=self.stages - 1)
        sums: dict[str, list[float]] = {}
        for r in res:
            s = sums.setdefault(r["kind"], [0.0, 0.0, 0.0])
            s[0] += r["kl"]
            s[1] += r["top1"]
            s[2] += r["n"]
        tot = [sum(v[i] for v in sums.values()) for i in range(3)]
        result = {k: {"kl": v[0] / max(v[2], 1), "top1": v[1] / max(v[2], 1), "tokens": int(v[2])}
                  for k, v in sums.items()}
        result["all"] = {"kl": tot[0] / max(tot[2], 1), "top1": tot[1] / max(tot[2], 1), "tokens": int(tot[2])}
        if not tot[2]:
            result["all"] = {"kl": None, "top1": None, "tokens": 0}
        return result

    def record_eval(self, *, periodic: bool = False) -> bool:
        """Return whether this periodic measurement needs a new compact export."""
        res = self.evaluate()
        if not res["all"]["tokens"]:
            raise SystemExit("no scored positions in the stage C evaluation panel")
        metrics = res["all"]
        if not all(math.isfinite(metrics[k]) for k in ("kl", "top1")):
            raise SystemExit("nonfinite Stage C evaluation")
        self.meta["last_eval_tokens"] = self.meta["tokens"]
        log(f"eval at {self.meta['tokens']} tokens: {json.dumps(res)}", self.dist.rank)
        # A startup measurement may be of an imported parent. Never rewrite its shards.
        if not (periodic and self.step_root and pget(self.cfg, "keep_best_eval", False)):
            return False
        best = self.meta.get("best_eval")
        if best and best["panel"] == self.panel_sha256:
            done = os.path.join(step_dir(self.step_root, best["step"]), "DONE")
            # A carry to fresh machines may have only the most recent checkpoint.
            if self.dist.min_int(int(os.path.isfile(done))) and metrics["kl"] >= best["kl"]:
                return False
        self.meta["best_eval"] = {
            "step": self.meta["step"], "tokens": self.meta["tokens"], "panel": self.panel_sha256,
            "kl": metrics["kl"], "top1": metrics["top1"],
        }
        log(f"new best periodic KL {metrics['kl']:.6f} at step {self.meta['step']}", self.dist.rank)
        return True

    def train(self, max_steps: int = 0) -> bool:
        # Legacy checkpoints never recorded evaluation progress. Catch up once if overdue.
        interval = float(pget(self.cfg, "eval_every_tokens", 0) or 0)
        elapsed = self.meta["tokens"] - self.meta.get("last_eval_tokens", 0)
        if pget(self.cfg, "eval_on_start", False) or (interval > 0 and elapsed >= interval):
            self.record_eval()
        if self.overlap:
            return self.train_stream(max_steps)
        cfg, meta = self.cfg, self.meta
        budget = int(float(pget(cfg, "tokens", 1e9)))
        floor = float(pget(cfg, "lr_floor", 0.1))
        kind = str(pget(cfg, "schedule", "cosine"))
        warm_tok = pget(cfg, "warmup_tokens")
        warm = max(1, int(float(warm_tok)) if warm_tok else int(budget * float(pget(cfg, "warmup_frac", 0.02))))
        decay = int(float(pget(cfg, "decay_tokens", 0) or 0))
        if kind == "wsd" and not 0 < decay <= budget:
            raise SystemExit("pipeline.schedule wsd needs 0 < decay_tokens <= tokens")
        end_by = parse_end_by(pget(cfg, "end_by"))
        if end_by is not None and kind != "wsd":
            raise SystemExit("pipeline.end_by needs schedule: wsd")
        rewarm = float(pget(cfg, "rewarm_frac", 0.005))
        w_hid0 = float(pget(cfg, "hidden_weight", 0.0))
        anneal = float(pget(cfg, "hidden_anneal_frac", 0.6))
        clip = float(pget(cfg, "clip", 1.0))
        aw = float(pget(cfg, "answer_weight", 1.0))
        save_every = 60 * float(pget(cfg, "save_every_minutes", 30))
        export_every = 60 * float(pget(cfg, "export_every_minutes", 120))
        exact = bool(pget(cfg, "exact_checkpoints", True))
        keep_predecay = bool(pget(cfg, "keep_predecay", False))
        eval_every = float(pget(cfg, "eval_every_tokens", 0) or 0)
        log_every = int(pget(cfg, "log_every", 1))
        dump = os.environ.get("TG_PIPELINE_DUMP")
        if not meta["files"]:
            meta["files"] = self.dist.broadcast_obj(row_files(get(self.dcfg, "e2eqp.data"))
                                                    if self.dist.rank == 0 else None)
        if not meta["files"]:
            raise SystemExit(f"no training rows match pipeline.data {get(self.dcfg, 'e2eqp.data')!r}")
        seed = int(get(cfg, "seed", 0))
        stream = (micro_stream(self.dcfg, meta["files"], meta, seed) if self.dist.rank == 0 else None)
        last_save = last_export = time.monotonic()
        t_run, tok_run = time.monotonic(), meta["tokens"]
        reserve = 60 * float(pget(cfg, "end_reserve_minutes", 45))
        took: dict[str, float] = {}  # seconds the last save, export and evaluation took (the end needs all three)
        while meta["tokens"] < run_end(meta, budget) and not (max_steps and meta["step"] >= max_steps):
            pack = None
            if self.dist.rank == 0:
                now = time.monotonic()
                m_step = int(meta.get("m_next") or self.m_count) if self.m_auto else self.m_count
                pack = self.next_pack(stream, m_step * self.replicas)
                pack["m"] = m_step
                pack["save"] = now - last_save > save_every
                pack["export"] = now - last_export > export_every
                if end_by is not None:
                    ran = now - t_run
                    rate = (meta["tokens"] - tok_run) / ran if ran >= RATE_AFTER and meta["tokens"] > tok_run else None
                    decaying = meta.get("end_tokens") is not None or meta["tokens"] >= budget - decay
                    pack["end_tokens"] = plan_end(
                        meta["tokens"], time.time(), end_by, rate, decay=decay,
                        reserve=max(reserve, 1.5 * sum(took.values())),
                        left=run_end(meta, budget) - meta["tokens"] if decaying else None)
            pack = self.dist.broadcast_obj(pack)
            new_end = pack.get("end_tokens")
            # Save the updated evaluation cursor even when a checkpoint is due at the same step.
            if (eval_every > 0 and meta["tokens"] - meta.get("last_eval_tokens", 0) >= eval_every
                    and (new_end is None or meta["tokens"] < new_end)):
                t1 = time.monotonic()
                if self.record_eval(periodic=True):
                    pack["export"] = True
                took["eval"] = time.monotonic() - t1
            if new_end is not None and int(new_end) < run_end(meta, budget):
                if keep_predecay and self.step_root and meta.get("decay_from") is None:
                    # the last state of the level phase, in a step folder that is never pruned: a later
                    # run with a larger pipeline.tokens goes on from it (fresh optimizer, rewarm_frac)
                    self.export(keep=True)
                    last_export = time.monotonic()
                    pack["export"] = False
                    log(f"pipeline.keep_predecay: step-{meta['step']} kept before the decay", self.dist.rank)
                # saved with the checkpoints, so a resumed run keeps it (and checks it against the time left)
                top = lr_factor(meta["tokens"], run_end(meta, budget), kind=kind, warmup=warm, floor=floor,
                                decay=decay, start=meta.get("decay_from"), top=float(meta.get("decay_top", 1.0)))
                meta.update(end_tokens=int(new_end), decay_from=meta["tokens"], decay_top=top)
                log(f"end_by: the decay starts at {meta['tokens']} tokens (lr x{top:.3f}) and the run ends at "
                    f"{meta['end_tokens']}", self.dist.rank)
            end = run_end(meta, budget)
            if meta["tokens"] >= end:
                break  # the deadline has come: the rows just read are not counted, so the cursor stays
            if exact and (pack["save"] or (pack["export"] and self.step_root)):
                t1 = time.monotonic()
                self.save_full()
                last_save = time.monotonic()
                took["save"] = last_save - t1
            if pack["export"]:
                t1 = time.monotonic()
                self.export()
                last_export = time.monotonic()
                took["export"] = last_export - t1
            if not pack["rows"]:
                break
            self.audit_batch(pack, meta["step"] + 1, meta["tokens"], aw)
            micros = self.micros_of(pack, aw)
            m_step = pack["m"]
            k = {"tokens": max(sum(mb["tokens"] for mb in micros), 1),
                 "weight": max(sum(mb["n_w"] for mb in micros), 1e-9)}
            factor = lr_factor(meta["tokens"] + k["tokens"] - 1, end, kind=kind, warmup=warm, floor=floor,
                               decay=decay, start=meta.get("decay_from"), top=float(meta.get("decay_top", 1.0)))
            if meta.get("rewarm_from") is not None:
                span = max(rewarm * budget, 1.0)
                factor *= min(1.0, (meta["tokens"] + k["tokens"] - meta["rewarm_from"]) / span)
            w_hid = w_hid0 * max(0.0, 1.0 - (meta["tokens"] / budget) / anneal) if anneal > 0 else w_hid0
            t0 = time.monotonic()
            # each replica its share; k counts the whole step, so the summed gradients are the step's
            stats = self.engine.train_step(micros[self.replica::self.replicas], w_hid, k)
            t_pipe = time.monotonic() - t0
            cut = stats["cut"]
            if self.rep_group is not None:  # a replica cut short makes every replica drop the step
                flag = torch.tensor([1.0 if cut else 0.0])
                self.dist.td.all_reduce(flag, op=self.dist.td.ReduceOp.MAX, group=self.rep_group)
                cut = flag.item() > 0
            if cut:  # every rank knows: the count came down the pipeline (and across the replicas)
                log(f"SIGTERM: step {meta['step']} was cut short and is dropped; a resumed run repeats it",
                    self.dist.rank)
                return False
            if self.model.cache:
                self.model.cache.flush()
            if self.rep_group is not None:
                self.reduce_replicas()
            if dump and meta["step"] == 0 and self.replica == 0:
                got = {n: p.grad.detach().cpu() for n, p in self.model.named_params() if p.grad is not None}
                got["__micros__"] = [{k: mb[k] for k in ("ids", "attn", "w")} for mb in micros]
                torch.save(got, f"{dump}.{self.stage}.pt")
            gsq = self.optim.group_squares([p.grad for p in self.optim.params], self.dev)
            sq = gsq.sum()
            red = torch.stack([sq.to(self.dev, torch.float64),
                               torch.tensor(stats["kl"], dtype=torch.float64, device=self.dev),
                               torch.tensor(stats["hid"], dtype=torch.float64, device=self.dev),
                               torch.tensor(1.0 if STOP["flag"] else 0.0, dtype=torch.float64, device=self.dev)])
            part = self.engine.partial[:m_step] if self.engine.noise else []
            n_part = m_step if self.engine.noise else 0
            if self.engine.noise:
                red = torch.cat([red, torch.zeros(m_step, dtype=torch.float64, device=self.dev)])
                if part:
                    red[4:4 + len(part)] = torch.stack(part).to(self.dev, torch.float64)
            red = torch.cat([red, gsq])
            self.dist.all_sum(red)
            if self.engine.noise and len(micros) == m_step * self.replicas:
                # Micro-batch losses are scaled by ~1/(m_step * replicas), so rescale partial squares
                # by (m_step * replicas)^2 before EMA so changing m_step stays apples-to-apples.
                scale_sq = float((m_step * self.replicas) ** 2) / self.replicas
                self.track_noise(red[4:4 + n_part].cpu() * scale_sq)
            by_kind = self.by_kind(red[4 + n_part:])
            gnorm = math.sqrt(max(red[0].item(), 0.0) / self.replicas)  # each replica holds every gradient
            if not math.isfinite(gnorm):
                raise FloatingPointError(f"non-finite gradient at step {meta['step']}")
            coef = min(1.0, clip / (gnorm + 1e-6))
            if self.delay:
                # pipeline.delay_update (a study): each step applies the previous step's gradient, as
                # a pipeline without a flush between steps would (PipeDream-2BW); the pending gradient
                # is not checkpointed
                cur = [g.detach().clone() for g in self.optim.grads()]
                if self.pending is not None:
                    for g, old in zip(self.optim.grads(), self.pending[0], strict=True):
                        g.copy_(old)
                    predict = self.model.cache is not None and self.model.cache.predict
                    if predict:
                        self.model.cache.snapshot()  # the next refresh extrapolates from it
                        self.model.cache.ahead = True
                        self.small = [i for i, (p, m) in enumerate(zip(self.optim.params, self.optim.master,
                                                                       strict=True)) if m is not p]
                        prev = [self.optim.master[i].detach().clone() for i in self.small]
                    self.optim.step(self.pending[1], self.pending[2])
                    if predict:
                        with torch.no_grad():
                            for i, v in zip(self.small, self.small_values(prev), strict=True):
                                self.optim.params[i].copy_(v)
                else:  # nothing to apply yet, but the next step's gradients must not add to these
                    self.optim.clear_grads()
                self.pending = (cur, factor, coef)
            else:
                self.optim.step(factor, coef)
            if self.model.cache:
                self.model.cache.refresh()
            meta["step"] += 1
            meta["tokens"] += k["tokens"]
            meta.update(pack["after"])
            dt = time.monotonic() - t0
            if self.m_auto and self.dist.rank == 0:
                self.choose_micro(m_step, t_pipe, dt - t_pipe)
            if meta["step"] % log_every == 0 and meta.get("noise"):
                g2, tr = meta["noise"]
                b = tr / g2 if g2 > 0 and tr >= 0 else math.nan
                log(f"gradient noise scale {b:.1f} micro-batches, {b * k['tokens'] / len(micros) / 1e3:.0f}K tokens "
                    f"(this step: {m_step * self.replicas} micro-batches"
                    + (f"; the next: {meta['m_next'] * self.replicas})" if self.m_auto and "m_next" in meta else ")"),
                    self.dist.rank)
            if meta["step"] % log_every == 0:
                rate = (meta["tokens"] - tok_run) / max(time.monotonic() - t_run, 1e-9)
                eta = (run_end(meta, budget) - meta["tokens"]) / max(rate, 1e-9) / 3600
                mem = (torch.cuda.max_memory_allocated(self.dev) / 2 ** 30 if self.dev.type == "cuda" else 0.0)
                cache = self.model.cache
                timing = self.gather({"fwd": self.engine.t["fwd"], "bwd": self.engine.t["bwd"],
                                      "wait": self.links.wait_s if self.links else 0.0, "mem": mem,
                                      "flips": cache.flips if cache else 0, "nw": cache.n_weights if cache else 0})
                busy = max(t["fwd"] + t["bwd"] for t in timing)
                flips = sum(t.pop("flips") for t in timing[:self.stages])  # one replica's layers
                nw = sum(t.pop("nw") for t in timing[:self.stages])
                log(f"step {meta['step']} kl {red[1].item():.4f} hid {red[2].item():.4f} grad {gnorm:.3f} "
                    f"({by_kind}) tokens {meta['tokens']:.4g} flips {100 * flips / max(nw, 1):.4f}% "
                    f"lr x{factor:.3f} {k['tokens'] / dt:.0f} tok/s now, {rate:.0f} avg, ETA {eta:.1f} h; "
                    f"busiest rank {busy:.1f} s of {dt:.1f}, peak GPU memory {max(t['mem'] for t in timing):.1f} GB",
                    self.dist.rank)
                if pget(cfg, "profile", False):
                    log("per rank: " + json.dumps([{key: round(v, 2) for key, v in t.items()} for t in timing]),
                        self.dist.rank)
            if red[3].item() > 0:
                return False
        return True


    # ---------------------------------------------------------- pipeline.overlap

    def snap_small(self) -> None:
        """pipeline.predict: the other parameters' values from before an update (host fp32 copies)."""
        if self.model.cache is not None and self.model.cache.predict:
            self.small_snap = [self.optim.master[i].detach().clone() for i in self.small]

    def small_values(self, prev: list[torch.Tensor] | None) -> list[torch.Tensor]:
        """The other parameters' values for the step's forward: the masters, or with prev (pipeline.
        predict) the masters one update ahead, 2 X - X_prev, computed in fp32 in host memory."""
        out = []
        for k, i in enumerate(self.small):
            m, p = self.optim.master[i].detach(), self.optim.params[i]
            v = m if prev is None else 2 * m - prev[k]
            out.append(v.to(p.device, p.dtype, copy=True))
        return out

    def next_m(self) -> int:
        """On rank 0 (the feed's thread): the micro-batch count of the next step to be read."""
        return int(self.meta.get("m_next") or self.m_count) if self.m_auto else self.m_count

    def version_ready(self, g: int) -> bool:
        return g in self.model.cache.vers or self.master_v == g

    def make_version(self, g: int) -> None:
        """Step g's weights from the latents, which must hold step g's (the update of step g - 2 is in)."""
        cache = self.model.cache
        if g in cache.vers:
            return
        if self.master_v != g:
            raise RuntimeError(f"step {g}'s weights were asked for while the latents hold step {self.master_v}'s")
        ahead = cache.predict and self.snap_v == g - 1
        cache.make(g, ahead=cache.snap if ahead else None)
        self.svers[g] = self.small_values(self.small_snap if ahead else None)

    def use_version(self, g: int) -> None:
        """The weights of step g in place: its ternary weights, and its copies of the parameters that
        the layers use as they are (norms, the full-precision projections)."""
        if self.cur_v == g:
            return
        self.make_version(g)
        cache = self.model.cache
        cache.use(g)
        for k, i in enumerate(self.small):
            self.optim.params[i].data = self.svers[g][k]
        self.cur_v = g

    def step_done(self, g: int, st: dict, partial: list, *, hold: bool) -> None:
        """After step g's last backward pass on this rank: its gradient through the estimator, at the
        latents it ran on, into the gradient buffers (once the previous update has read them), the
        next version made before the update replaces the latents, and the update queued; the last
        step of a segment keeps its gradient back (saved with a checkpoint) for the next segment."""
        t0 = time.perf_counter()
        self.updater.idle()  # the previous update read the buffers this flush overwrites
        self.waits += time.perf_counter() - t0
        cache = self.model.cache
        if self.snap_v == g:
            src = cache.snap
        elif self.master_v == g:
            src = [(m.weight, m.scale) for m in cache.mods]
        else:
            raise RuntimeError(f"step {g} ran on latents that are gone (latents {self.master_v}, copy {self.snap_v})")
        cache.flush(src=src, qws=cache.vers[g])
        grads: list[torch.Tensor | None] = []
        for p, m in zip(self.optim.params, self.optim.master, strict=True):
            if m is p:  # in host memory: the flush wrote its gradient buffer
                grads.append(p.grad)
            else:
                grads.append(None if p.grad is None else p.grad.detach().to("cpu", torch.float32, copy=True))
                p.grad = None
        flips = cache.vflips.get(g, 0)
        self.make_version(g + 1)  # before the update replaces the latents
        cache.drop(g)
        self.svers.pop(g, None)
        meta = self.meta
        meta["step"] = g + 1
        meta["tokens"] += st["k"]["tokens"]
        meta.update(st["after"])
        now = time.monotonic()
        job = {"g": g, "grads": grads, "kl": float(st["stats"]["kl"]), "hid": float(st["stats"]["hid"]),
               "partial": torch.stack(partial).to("cpu", torch.float64) if partial else None,
               "m": st["m"], "full": st["full"], "tokens": st["k"]["tokens"], "after_tokens": meta["tokens"],
               "factor": st["factor"], "flips": flips, "t_done": now, "t_step": now - (st["t0"] or now),
               "waits": self.waits}
        self.waits = 0.0
        if hold:
            self.pending_job = job
        else:
            self.updater.submit(job)

    def _update(self, job: dict) -> None:
        """The update thread's work for one step (see Updater)."""
        g, grads = job["g"], job["grads"]
        t1 = time.perf_counter()
        if self.rep_group is not None:
            self.reduce_replicas([x for x in grads if x is not None])
        t_xchg = time.perf_counter() - t1
        noise = self.engine.noise and job["partial"] is not None
        part = job["partial"] if noise else torch.zeros(0, dtype=torch.float64)
        gsq = self.optim.group_squares(grads, torch.device("cpu"))
        red = torch.cat([torch.stack([gsq.sum(),
                                      torch.tensor(job["kl"], dtype=torch.float64),
                                      torch.tensor(job["hid"], dtype=torch.float64),
                                      torch.tensor(float(job["flips"]), dtype=torch.float64),
                                      torch.tensor(float(self.model.cache.n_weights), dtype=torch.float64)]),
                         part, gsq])
        now = time.monotonic()
        want = {"save": False, "export": False}  # due by rank 0's clock (the segment's end serves them)
        if self.dist.rank == 0:
            want["save"] = now - self.last_save > self.save_every
            want["export"] = now - self.last_export > self.export_every
        mem = torch.cuda.max_memory_allocated(self.dev) / 2 ** 30 if self.dev.type == "cuda" else 0.0
        mx = torch.tensor([1.0 if STOP["flag"] else 0.0, float(want["save"]), float(want["export"]), mem,
                           job["waits"], self.t_work], dtype=torch.float64)
        if self.dist.enabled:
            td = self.dist.td
            td.all_reduce(red, op=td.ReduceOp.SUM, group=self.upd_group)
            td.all_reduce(mx, op=td.ReduceOp.MAX, group=self.upd_group)
        gnorm = math.sqrt(max(red[0].item(), 0.0) / self.replicas)
        if not math.isfinite(gnorm):
            raise FloatingPointError(f"non-finite gradient at step {g}")
        coef = min(1.0, self.clip / (gnorm + 1e-6))
        t2 = time.perf_counter()
        self.model.cache.snapshot()
        self.snap_small()
        self.snap_v = self.master_v
        self.optim.apply(grads, job["factor"], coef)
        self.t_work = t_xchg + time.perf_counter() - t2
        self.flags[g] = {"stop": mx[0].item() > 0, "save": mx[1].item() > 0, "export": mx[2].item() > 0}
        self.flags.pop(g - 4, None)
        if noise and job["full"] and len(part) == job["m"]:
            scale_sq = float((job["m"] * self.replicas) ** 2) / self.replicas
            self.track_noise(red[5:5 + len(part)] * scale_sq)
        self.master_v = g + 2
        if self.dist.rank == 0:
            self.report(job, red, mx, gnorm, self.by_kind(red[5 + len(part):]))

    def by_kind(self, gsq: torch.Tensor) -> str:
        """The step log's gradient norms by kind (GROUPS), from their all-reduced squares."""
        return " ".join(f"{n} {math.sqrt(max(v, 0.0) / self.replicas):.2f}" for n, v in zip(GROUPS, gsq.tolist(), strict=True))

    def report(self, job: dict, red: torch.Tensor, mx: torch.Tensor, gnorm: float, kinds: str = "") -> None:
        """Rank 0: a step's log line, and with micro_batches: auto the next steps' count."""
        meta = self.meta
        dt = job["t_done"] - self.last_done if self.last_done is not None else job["t_step"]
        self.last_done = job["t_done"]
        if self.m_auto and dt > 0:
            # with no flush, a step costs its own micro-batches only, so the fewest that leave the update
            # time to finish before the step after next reaches the first rank: the stages, plus the
            # slowest rank's update in micro-batch times
            avg = (lambda key, v: v if meta.get(key) is None else 0.9 * meta[key] + 0.1 * v)
            meta["t_micro"] = avg("t_micro", dt / max(job["m"], 1))
            meta["t_update"] = avg("t_update", mx[5].item())
            need = self.stages + math.ceil(meta["t_update"] / max(meta["t_micro"], 1e-9)) + 1
            meta["m_next"] = int(min(self.m_max, max(self.m_min, self.stages, need)))
        step = job["g"] + 1
        if step % self.log_every:
            return
        if meta.get("noise"):
            g2, tr = meta["noise"]
            b = tr / g2 if g2 > 0 and tr >= 0 else math.nan
            log(f"gradient noise scale {b:.1f} micro-batches, {b * job['tokens'] / max(job['m'] * self.replicas, 1) / 1e3:.0f}K "
                f"tokens (this step: {job['m'] * self.replicas} micro-batches"
                + (f"; the next: {meta['m_next'] * self.replicas})" if self.m_auto and "m_next" in meta else ")"), 0)
        rate = (job["after_tokens"] - self.tok_run) / max(time.monotonic() - self.t_run, 1e-9)
        eta = (self.budget - job["after_tokens"]) / max(rate, 1e-9) / 3600
        log(f"step {step} kl {red[1].item():.4f} hid {red[2].item():.4f} grad {gnorm:.3f} ({kinds}) "
            f"tokens {job['after_tokens']:.4g} flips {100 * red[3].item() / max(red[4].item(), 1):.4f}% "
            f"lr x{job['factor']:.3f} {job['tokens'] / max(dt, 1e-9):.0f} tok/s now, {rate:.0f} avg, ETA {eta:.1f} h; "
            f"update {mx[5].item():.1f} s, waits {mx[4].item():.1f} s (slowest rank), "
            f"peak GPU memory {mx[3].item():.1f} GB", 0)

    def train_stream(self, max_steps: int = 0) -> bool:
        """pipeline.overlap: training with no flush of the pipeline between steps (PipeDream-2BW).
        Each step runs on the weights the update of two steps before made, and its own gradient
        updates the weights two steps on: every gradient is applied one step late, as with
        pipeline.delay_update, which gives the same weights bit for bit. The first rank starts each
        step's micro-batches while the last steps' backward passes still run, so the pipeline never
        fills or drains between steps, and the exchange between replicas, the gradient norm and
        AdamW run on a thread of their own meanwhile. The pipeline drains only to evaluate, export,
        save, or stop (segments); a checkpoint keeps the gradient not yet applied, so a resumed run
        goes on exactly."""
        cfg, meta = self.cfg, self.meta
        budget = int(float(pget(cfg, "tokens", 1e9)))
        warm_tok = pget(cfg, "warmup_tokens")
        kind = str(pget(cfg, "schedule", "cosine"))
        decay = int(float(pget(cfg, "decay_tokens", 0) or 0))
        if kind == "wsd" and not 0 < decay <= budget:
            raise SystemExit("pipeline.schedule wsd needs 0 < decay_tokens <= tokens")
        if parse_end_by(pget(cfg, "end_by")) is not None:
            raise SystemExit("pipeline.end_by works with overlap: false only")
        plan = {"budget": budget, "kind": kind, "decay": decay, "floor": float(pget(cfg, "lr_floor", 0.1)),
                "warm": max(1, int(float(warm_tok)) if warm_tok else int(budget * float(pget(cfg, "warmup_frac", 0.02)))),
                "rewarm": float(pget(cfg, "rewarm_frac", 0.005)), "w_hid0": float(pget(cfg, "hidden_weight", 0.0)),
                "anneal": float(pget(cfg, "hidden_anneal_frac", 0.6)), "aw": float(pget(cfg, "answer_weight", 1.0)),
                "eval_every": float(pget(cfg, "eval_every_tokens", 0) or 0), "max_steps": max_steps}
        self.budget, self.clip = budget, float(pget(cfg, "clip", 1.0))
        self.save_every = 60 * float(pget(cfg, "save_every_minutes", 30))
        self.export_every = 60 * float(pget(cfg, "export_every_minutes", 120))
        self.log_every = int(pget(cfg, "log_every", 1))
        if not meta["files"]:
            meta["files"] = self.dist.broadcast_obj(row_files(get(self.dcfg, "e2eqp.data"))
                                                    if self.dist.rank == 0 else None)
        if not meta["files"]:
            raise SystemExit(f"no training rows match pipeline.data {get(self.dcfg, 'e2eqp.data')!r}")
        stream = (micro_stream(self.dcfg, meta["files"], meta, int(get(cfg, "seed", 0)))
                  if self.dist.rank == 0 else None)
        self.upd_group = None
        if self.dist.enabled:  # created before any thread uses a group
            from datetime import timedelta
            self.upd_group = self.dist.td.new_group(backend="gloo", timeout=timedelta(hours=3))
        self.flags: dict[int, dict] = {}
        self.waits = self.t_work = 0.0
        self.last_save = self.last_export = time.monotonic()
        self.served: dict[str, int] = {}  # the step at which each action was last done
        self.last_eval = meta.get("last_eval_tokens", 0)
        self.t_run, self.tok_run, self.last_done = time.monotonic(), meta["tokens"], None
        cache = self.model.cache
        self.small = [i for i, (p, m) in enumerate(zip(self.optim.params, self.optim.master, strict=True)) if m is not p]
        self.small_snap = None
        g = meta["step"]
        cache.adopt(g)  # the ternary weights made at the start
        self.svers = {g: [self.optim.params[i].data for i in self.small]}
        self.cur_v, self.master_v, self.snap_v = g, g, None
        if self.loaded_pending is not None:
            self.pending_job = self.restore_pending(self.loaded_pending)
            self.loaded_pending = None
        self.feeder = Feeder(self, stream)
        self.updater = Updater(self._update)
        try:
            while True:
                g0 = meta["step"]
                self.use_version(g0)
                if self.pending_job is not None:  # its update makes the version of the segment's second step
                    job, self.pending_job = self.pending_job, None
                    self.updater.submit(job)
                else:  # nothing to apply yet: the second step runs on the same weights as the first
                    cache.snapshot()
                    self.snap_small()
                    self.snap_v, self.master_v = g0, g0 + 1
                seg = Segment(self, plan)
                self.engine.stream(seg)
                self.updater.idle()
                wants = self.dist.broadcast_obj(sorted(seg.wants))
                stopped = self.dist.min_int(0 if STOP["flag"] else 1) == 0
                self.use_version(meta["step"])  # the newest weights: what is evaluated, exported, saved
                if "eval" in wants:
                    if self.record_eval(periodic=True) and "export" not in wants:
                        wants.append("export")
                    self.last_eval = meta["tokens"]
                if "done" in wants:
                    return True  # main saves and exports
                if pget(self.cfg, "exact_checkpoints", True) and ("save" in wants or ("export" in wants and self.step_root)):
                    self.save_full()
                    self.last_save, self.served["save"] = time.monotonic(), meta["step"]
                if "export" in wants:
                    self.export()
                    self.last_export, self.served["export"] = time.monotonic(), meta["step"]
                if "stop" in wants or stopped:
                    log(f"SIGTERM: stopped after step {meta['step']}; the checkpoint keeps its gradient",
                        self.dist.rank)
                    return False
        finally:
            self.feeder.close()
            self.updater.close()

    def restore_pending(self, saved: dict) -> dict:
        """A checkpoint's gradient not yet applied, back in the gradient buffers."""
        grads = []
        for (n, p), m in zip(self.optim.named, self.optim.master, strict=True):
            got = saved["grads"].get(n)
            if m is p and got is not None:
                p.grad.copy_(got)
                grads.append(p.grad)
            else:
                grads.append(got)
        return {**saved, "grads": grads}


# ------------------------------------------------------------------ pipeline.overlap

OPEN = 2 ** 31 - 1  # the count of a segment whose end is not decided yet


class Feeder:
    """pipeline.overlap: the steps' micro-batches, read on rank 0 a step or two ahead and handed to
    every rank by a thread of its own over a group of its own. A broadcast on the main thread at
    every step would hold the first rank until the last one got there: a flush in all but name."""

    def __init__(self, run: Run, stream, depth: int = 2):
        self.run, self.stream = run, stream
        self.q: queue.Queue = queue.Queue(maxsize=depth)
        self.stop = False
        self.failed: BaseException | None = None
        self.group = None
        if run.dist.enabled:
            from datetime import timedelta
            self.group = run.dist.td.new_group(backend="gloo", timeout=timedelta(hours=3))
        self.thread = threading.Thread(target=self._loop, name="tg-feed", daemon=True)
        self.thread.start()

    def _loop(self) -> None:
        run = self.run
        try:
            while True:
                pack = None
                if run.dist.rank == 0 and not self.stop:
                    m = run.next_m()
                    pack = run.next_pack(self.stream, m * run.replicas)
                    pack["m"] = m
                if self.group is not None:
                    box = [pack]
                    run.dist.td.broadcast_object_list(box, src=0, group=self.group)
                    pack = box[0]
                self.q.put(pack)
                if pack is None or not pack["rows"]:
                    return
        except BaseException as e:  # noqa: BLE001 - raised again on the main thread
            self.failed = e

    def get(self) -> dict | None:
        while True:
            try:
                return self.q.get(timeout=1.0)
            except queue.Empty:
                if self.failed is not None:
                    raise RuntimeError("reading the training rows failed") from self.failed
                if not self.thread.is_alive():
                    return None

    def close(self) -> None:
        """Every rank: rank 0's thread sends the end, the others pass it on; queues drained meanwhile."""
        self.stop = True
        while self.thread.is_alive():
            try:
                self.q.get(timeout=0.1)
            except queue.Empty:
                pass


class Updater:
    """pipeline.overlap: the optimizer's side of each step on a thread of its own: the gradient's
    exchange between replicas, its norm over all ranks, and AdamW, while the pipeline runs on."""

    def __init__(self, fn):
        self.fn = fn
        self.q: queue.Queue = queue.Queue()
        self.failed: BaseException | None = None
        self.cond = threading.Condition()
        self.thread = threading.Thread(target=self._loop, name="tg-update", daemon=True)
        self.thread.start()

    def _loop(self) -> None:
        while True:
            job = self.q.get()
            try:
                if job is None:
                    return
                if self.failed is None:
                    self.fn(job)
            except BaseException as e:  # noqa: BLE001 - raised again on the main thread
                self.failed = e
            finally:
                with self.cond:
                    self.cond.notify_all()
                self.q.task_done()

    def check(self) -> None:
        if self.failed is not None:
            raise RuntimeError("the update failed") from self.failed

    def submit(self, job: dict) -> None:
        self.check()
        self.q.put(job)

    def idle(self) -> None:
        self.q.join()
        self.check()

    def wait_for(self, pred) -> None:
        with self.cond:
            self.cond.wait_for(lambda: pred() or self.failed is not None)
        self.check()

    def close(self) -> None:
        self.q.put(None)
        self.thread.join(timeout=60)


class Segment:
    """The steps a stream runs between two drains of the pipeline (pipeline.overlap): the micro-batch
    indices of each step, its normalizers, learning rate factor and losses, and where it ends."""

    def __init__(self, run: Run, plan: dict):
        self.run, self.plan_cfg = run, plan
        self.steps: list[dict] = []
        self.firsts: list[int] = []
        self.n = 0  # micro-batches known
        self.g0 = run.meta["step"]  # the global index of the first step
        self.tokens = run.meta["tokens"]  # tokens before the next step to be read
        self.end = OPEN
        self.wants: set[str] = set()  # what the segment's end does: done, stop, eval, save, export
        self.dry = False
        if run.links is not None:
            run.links.begin([], count=OPEN)

    # the schedule's questions

    def count(self) -> int:
        links = self.run.links
        return links.count if links is not None else self.end

    def pull(self) -> bool:
        """The next step from the feed; False when the rows have run out."""
        if self.dry:
            return False
        pack = self.run.feeder.get()
        if pack is None or not pack["rows"]:
            self.dry = True
            return False
        run, c = self.run, self.plan_cfg
        run.audit_batch(pack, self.g0 + len(self.steps) + 1, self.tokens, c["aw"])
        allm = run.micros_of(pack, c["aw"])
        micros = allm[run.replica::run.replicas]
        k = {"tokens": max(sum(mb["tokens"] for mb in allm), 1), "weight": max(sum(mb["n_w"] for mb in allm), 1e-9)}
        factor = lr_factor(self.tokens + k["tokens"] - 1, c["budget"], kind=c["kind"], warmup=c["warm"],
                           floor=c["floor"], decay=c["decay"])
        if run.meta.get("rewarm_from") is not None:
            span = max(c["rewarm"] * c["budget"], 1.0)
            factor *= min(1.0, (self.tokens + k["tokens"] - run.meta["rewarm_from"]) / span)
        w_hid = (c["w_hid0"] * max(0.0, 1.0 - (self.tokens / c["budget"]) / c["anneal"]) if c["anneal"] > 0
                 else c["w_hid0"])
        self.steps.append({"micros": micros, "k": k, "factor": factor, "w_hid": w_hid, "m": pack["m"],
                           "full": len(allm) == pack["m"] * run.replicas,
                           "stats": {"hid": 0.0, "kl": 0.0}, "after": pack["after"],
                           "before": self.tokens, "t0": None})
        self.firsts.append(self.n)
        self.n += len(micros)
        self.tokens += k["tokens"]
        if run.links is not None:
            run.links.extend([tuple(mb["attn"].shape) for mb in micros])
        return True

    def step_of(self, j: int) -> int:
        while j >= self.n:
            if not self.pull():
                raise RuntimeError(f"micro-batch {j} of a segment whose rows ran out at {self.n}")
        lo, hi = 0, len(self.firsts) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self.firsts[mid] <= j:
                lo = mid
            else:
                hi = mid - 1
        return lo

    def first(self, t: int) -> int:
        return self.firsts[t]

    def last(self, t: int) -> int:
        return self.firsts[t] + len(self.steps[t]["micros"]) - 1

    def micro(self, j: int) -> dict:
        t = self.step_of(j)
        return self.steps[t]["micros"][j - self.firsts[t]]

    def plan(self, f: int) -> None:
        """The first rank of each replica, before forwarding micro-batch f: at a step's first
        micro-batch, whether the segment ends with this step. Every message of the step carries the
        end, so each rank knows it before it would post a receive past it; every reason is one all
        replicas share (counts, tokens, or flags all-reduced by the update of two steps before)."""
        t = self.step_of(f)
        if f != self.first(t) or self.end != OPEN:
            return
        run, c, g = self.run, self.plan_cfg, self.g0 + t
        after = self.steps[t]["before"] + self.steps[t]["k"]["tokens"]
        flags = run.flags.get(g - 2, {})
        wants = {k for k in ("stop", "save", "export")  # a request from before the action was done is stale
                 if flags.get(k) and g - 2 >= run.served.get(k, -2) - 1}
        if c["eval_every"] > 0 and after - run.last_eval >= c["eval_every"]:
            wants.add("eval")
        if after >= c["budget"] or (c["max_steps"] and g + 1 >= c["max_steps"]):
            wants.add("done")
        if not wants and not (self.n > self.last(t) + 1 or self.pull()):
            wants.add("done")  # the rows ran out
        if wants:
            self.end, self.wants = self.last(t) + 1, wants
            if run.links is not None:
                run.links.count = self.end

    # the weights' versions

    def ready(self, t: int) -> bool:
        return self.run.version_ready(self.g0 + t)

    def wait(self, t: int) -> None:
        t0 = time.perf_counter()
        self.run.updater.wait_for(lambda: self.ready(t))
        self.run.waits += time.perf_counter() - t0

    def use(self, t: int) -> None:
        st = self.steps[t]
        if st["t0"] is None:
            st["t0"] = time.monotonic()
        self.run.use_version(self.g0 + t)

    def step_done(self, t: int, partial: list) -> None:
        last = self.last(t) + 1 == self.count()
        self.run.step_done(self.g0 + t, self.steps[t], partial, hold=last)

class ProbeRun(Run):
    """Use a separate scratch directory. Never prune or publish a training checkpoint."""

    def drop_full_after(self, mine: dict[int, str], step: int) -> None:
        pass

    def save_full(self) -> None:
        raise RuntimeError("checkpoint write attempted in a probe")

    def export(self, gather: bool = False, keep: bool = False) -> None:
        raise RuntimeError("export attempted in a probe")


def main(argv=None) -> int:
    import yaml
    ap = argparse.ArgumentParser(description="pipeline-parallel end-to-end training (stage C)")
    ap.add_argument("--config", required=True)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--gather", action="store_true",
                    help="write the newest state of every rank's layers and gather them on rank 0's machine")
    ap.add_argument("--max-steps", type=int, default=0, help="stop at this absolute step (tests)")
    ap.add_argument("--probe-steps", type=int, help="run N additional updates in isolation, log scores, save nothing")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a config value, e.g. pipeline.lr_weights=2e-5 (repeatable)")
    args = ap.parse_args(argv)
    with open(args.config, encoding="utf-8") as f:
        cfg = apply_overrides(yaml.safe_load(f), args.set)
    signal.signal(signal.SIGTERM, lambda *_: STOP.update(flag=True))
    dist = Dist()
    if args.probe_steps is not None:
        if args.probe_steps < 1 or args.max_steps or args.eval_only or args.gather:
            ap.error("--probe-steps needs a positive count and no other action")
        if pget(cfg, "end_by") is not None or os.environ.get("TG_PIPELINE_DUMP"):
            ap.error("unset end_by and TG_PIPELINE_DUMP for paired probes")
        cfg["pipeline"].update(save_every_minutes=math.inf, export_every_minutes=math.inf,
                               audit_batches=True, eval_on_start=True, keep_best_eval=False)
        run = ProbeRun(cfg, dist)
        target = run.meta["step"] + args.probe_steps
        if not run.train(target) or run.meta["step"] != target:
            raise SystemExit("probe incomplete, discard the comparison")
        if run.meta.get("last_eval_tokens") != run.meta["tokens"]:
            run.record_eval()
        log(f"probe complete at step {target}, no weights saved", dist.rank)
        dist.barrier()
        return 0
    run = Run(cfg, dist)
    if args.eval_only:
        res = run.evaluate()
        log(json.dumps(res), dist.rank)
        return 0
    if args.gather:
        if not run.meta["step"]:
            raise SystemExit("no trained stage C checkpoint to gather here; to use a stopped run's checkpoints in "
                             "another job, add every machine's checkpoints of that job as inputs of the stage D or "
                             "export job, which puts its last whole step together")
        run.export(gather=True)
        return 0
    start = run.meta["step"]
    finished = run.train(args.max_steps)
    # stopped before a new step: the state it started from is saved already (and on a Krater cluster,
    # writing that step's folder again would only make it be copied and uploaded once more)
    if finished or run.meta["step"] != start:
        if pget(run.cfg, "exact_checkpoints", True):
            run.save_full()
        run.export(gather=finished)  # after SIGTERM there is no time to gather; --gather does it later
    if finished:
        res = run.evaluate()
        log(f"finished at step {run.meta['step']}: {json.dumps(res)}", dist.rank)
        if dist.rank == 0:
            run.write_eval({**res, "pipeline_step": run.meta["step"]})
    dist.barrier()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
