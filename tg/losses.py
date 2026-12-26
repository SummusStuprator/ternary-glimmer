"""Distillation losses, computed in token chunks to bound fp32 memory.

With a 202K vocabulary, full fp32 log-softmax over a 4K-token sequence is
~3.3 GB per model. Given logits, each chunk is checkpointed so only the
bf16 logits are kept for the backward pass. Given final hidden states and
the LM head (LogitHead), logits exist one chunk at a time: each chunk builds
both models' logits once and takes the gradient for its hidden states right
away, so the head costs no more compute than full logits would.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class LogitHead:
    """A model's output layer applied to chunks of its final hidden states.

    Reproduces the model's own logits op for op, including Muse Glimmer's
    output multiplier and tanh softcap (T * tanh(logits * mult / T)), so the
    loss can build logits one chunk at a time. The weight is frozen."""

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None = None, *,
                 multiplier: float | None = None, softcap: float | None = None):
        self.weight, self.bias = weight, bias
        self.multiplier, self.softcap = multiplier, softcap

    def __call__(self, h: torch.Tensor) -> torch.Tensor:
        logits = F.linear(h.to(self.weight.dtype), self.weight, self.bias)
        if self.multiplier is not None:
            logits = logits * self.multiplier
        if self.softcap:
            logits = logits / self.softcap
            logits = torch.tanh(logits)
            logits = logits * self.softcap
        return logits


def _logits(x: torch.Tensor, head: LogitHead | None) -> torch.Tensor:
    return x if head is None else head(x)


def _kl_chunk(s: torch.Tensor, t: torch.Tensor, temperature: float,
              w: torch.Tensor | None = None, s_head: LogitHead | None = None,
              t_head: LogitHead | None = None) -> torch.Tensor:
    s, t = _logits(s, s_head), _logits(t, t_head)
    s = s.float() / temperature
    t = t.float() / temperature
    log_ps = F.log_softmax(s, dim=-1)
    log_pt = F.log_softmax(t, dim=-1)
    kl = (log_pt.exp() * (log_pt - log_ps)).sum(-1)
    if w is not None:
        kl = kl * w.float()
    return kl.sum()


def _ce_chunk(s: torch.Tensor, y: torch.Tensor, w: torch.Tensor | None = None,
              head: LogitHead | None = None) -> torch.Tensor:
    ce = F.cross_entropy(_logits(s, head).float(), y, reduction="none")
    if w is not None:
        ce = ce * w.float()
    return ce.sum()


class _GradInForward(torch.autograd.Function):
    """Sum of per-chunk losses of `x` whose gradient is taken chunk by chunk
    during the forward pass and stored (one tensor the size of `x`).

    Checkpointing the chunks instead would build each chunk's logits twice,
    once for the loss and again for the backward pass. The loss is a plain
    sum, so its backward pass is the stored gradient times the incoming one."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, chunk_loss, chunk: int) -> torch.Tensor:
        grad = torch.empty_like(x)
        total = torch.zeros((), dtype=torch.float32, device=x.device)
        for i in range(0, x.shape[0], chunk):
            xc = x[i:i + chunk].detach().requires_grad_(True)
            with torch.enable_grad():
                part = chunk_loss(xc, i)
            g, = torch.autograd.grad(part, xc, allow_unused=True)
            grad[i:i + chunk] = 0 if g is None else g
            total += part.detach().float()
        ctx.save_for_backward(grad)
        return total

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        grad, = ctx.saved_tensors
        return (grad.float() * grad_out).to(grad.dtype), None, None


def _next_mask(ids: torch.Tensor, pos: torch.Tensor | None = None,
               mask: torch.Tensor | None = None) -> torch.Tensor | None:
    """Mask for valid next-token predictions (excludes cross-document and padded transitions)."""
    valid = None
    if pos is not None:
        valid = pos[:, 1:] > 0
    if mask is not None:
        m = mask[:, :-1].bool() & mask[:, 1:].bool()
        valid = m if valid is None else (valid & m)
    return valid


def kd_kl(student_logits, teacher_logits, temperature: float = 1.0, chunk: int = 512,
          mask: torch.Tensor | None = None, *, s_head: LogitHead | None = None,
          t_head: LogitHead | None = None) -> torch.Tensor:
    """Mean over valid tokens of KL(teacher || student), scaled by T^2.

    With heads, the first two arguments are final hidden states and logits
    are built per chunk, never in full."""
    s = student_logits.reshape(-1, student_logits.shape[-1])
    t = teacher_logits.reshape(-1, teacher_logits.shape[-1]).detach()
    # a 0/1 mask, or per-token weights (a weighted mean)
    w = None if mask is None else (mask.reshape(-1).float() if mask.is_floating_point() else mask.reshape(-1).bool())
    # Keep the denominator on device: this runs per micro-batch in the training
    # loop, where a host sync would stall the pipeline. A zero count gives a
    # zero loss either way (every weight is 0), so clamp instead of syncing.
    denom = w.sum().clamp_min(1) if w is not None else float(max(s.shape[0], 1))
    if s.requires_grad and s_head is not None:
        def part(xc, i):
            n = xc.shape[0]
            return _kl_chunk(xc, t[i:i + n], temperature, None if w is None else w[i:i + n], s_head, t_head)
        return _GradInForward.apply(s, part, chunk) / denom * temperature ** 2
    total = s.new_zeros((), dtype=torch.float32)
    for i in range(0, s.shape[0], chunk):
        wc = None if w is None else w[i:i + chunk]
        part = (s[i:i + chunk], t[i:i + chunk])
        if s.requires_grad:
            total = total + checkpoint(_kl_chunk, *part, temperature, wc, s_head, t_head, use_reentrant=False)
        else:
            total = total + _kl_chunk(*part, temperature, wc, s_head, t_head)
    return total / denom * temperature ** 2


def next_token_ce(logits, input_ids, chunk: int = 512, *,
                  pos: torch.Tensor | None = None, mask: torch.Tensor | None = None,
                  head: LogitHead | None = None) -> torch.Tensor:
    s = logits[:, :-1].reshape(-1, logits.shape[-1])
    y = input_ids[:, 1:].reshape(-1)
    valid = _next_mask(input_ids, pos, mask)
    w = None if valid is None else valid.reshape(-1)
    # Device-side denominator, as in kd_kl: no host sync in the training loop.
    denom = w.sum().clamp_min(1) if w is not None else float(max(s.shape[0], 1))
    if s.requires_grad and head is not None:
        def part(xc, i):
            n = xc.shape[0]
            return _ce_chunk(xc, y[i:i + n], None if w is None else w[i:i + n], head)
        return _GradInForward.apply(s, part, chunk) / denom
    total = s.new_zeros((), dtype=torch.float32)
    for i in range(0, s.shape[0], chunk):
        wc = None if w is None else w[i:i + chunk]
        if s.requires_grad:
            total = total + checkpoint(_ce_chunk, s[i:i + chunk], y[i:i + chunk], wc, head, use_reentrant=False)
        else:
            total = total + _ce_chunk(s[i:i + chunk], y[i:i + chunk], wc, head)
    return total / denom


def hidden_cosine(student_hidden, teacher_hidden, layers: list[int],
                  mask: torch.Tensor | None = None) -> torch.Tensor:
    """Mean (1 - cosine) between selected hidden states (BitDistill-style feature loss)."""
    w = None if mask is None else mask.bool()
    losses = []
    for i in layers:
        s, t = student_hidden[i].float(), teacher_hidden[i].float().detach()
        d = 1 - F.cosine_similarity(s, t, dim=-1)
        if w is not None:
            denom = w.sum().clamp_min(1)
            losses.append((d * w.float()).sum() / denom)
        else:
            losses.append(d.mean())
    return torch.stack(losses).mean()


def attention_cosine(student_parts, teacher_parts, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Mean (1 - cosine) per head between the student's and teacher's
    normalised queries, keys and gated attention outputs (see tg.capture).

    For Muse Glimmer's 13 global layers: they have no position encoding and
    carry all context beyond the 2K window, and their attention logits are
    about 44 x cos(q, k), so small angle errors in q and k move them a lot."""
    w = None if mask is None else mask.float()

    def mean(d: torch.Tensor, token_dim: int) -> torch.Tensor:  # d: per head and token
        if w is None:
            return d.mean()
        m = w.unsqueeze(1) if token_dim == 2 else w.unsqueeze(-1)  # [B,1,S] or [B,S,1]
        m = m.expand_as(d)
        return (d * m).sum() / m.sum().clamp_min(1)

    losses = []
    for (qs, ks, os_), (qt, kt, ot) in zip(student_parts, teacher_parts, strict=True):
        dq = 1 - F.cosine_similarity(qs.float(), qt.float().detach(), dim=-1)  # [B,H,S]
        dk = 1 - F.cosine_similarity(ks.float(), kt.float().detach(), dim=-1)
        D = qs.shape[-1]
        o_s = os_.float().unflatten(-1, (-1, D))  # [B,S,H,D]
        o_t = ot.float().detach().unflatten(-1, (-1, D))
        do = 1 - F.cosine_similarity(o_s, o_t, dim=-1)  # [B,S,H]
        losses.append((mean(dq, 2) + mean(dk, 2) + mean(do, 1)) / 3)
    return torch.stack(losses).mean()


@torch.no_grad()
def agreement_stats(student_logits, teacher_logits, input_ids, chunk: int = 512, *,
                    pos: torch.Tensor | None = None, mask: torch.Tensor | None = None,
                    s_head: LogitHead | None = None, t_head: LogitHead | None = None) -> dict:
    """Sums for KL(T=1), top-1 agreement and both models' next-token NLL.

    KL and top-1 cover every valid (non-padded) token in the shifted window;
    NLL additionally excludes artificial cross-document transitions where pos restarts at 0.
    """
    V = student_logits.shape[-1]
    s = student_logits[:, :-1].reshape(-1, V)
    t = teacher_logits[:, :-1].reshape(-1, V)
    y = input_ids[:, 1:].reshape(-1)
    # Keep the same shifted window for a row alone and with longer, right-padded peers.
    tok_w = None if mask is None else (mask[:, :-1].bool() & mask[:, 1:].bool()).reshape(-1)
    nll_valid = _next_mask(input_ids, pos, mask)
    nll_w = None if nll_valid is None else nll_valid.reshape(-1)
    n_tok = float(tok_w.sum().item()) if tok_w is not None else float(s.shape[0])
    n_nll = float(nll_w.sum().item()) if nll_w is not None else float(s.shape[0])
    out = {"kl": 0.0, "top1": 0.0, "nll_s": 0.0, "nll_t": 0.0, "n": n_tok, "n_nll": n_nll}
    for i in range(0, s.shape[0], chunk):
        sc = _logits(s[i:i + chunk], s_head).float()
        tc = _logits(t[i:i + chunk], t_head).float()
        yc = y[i:i + chunk]
        tw = None if tok_w is None else tok_w[i:i + chunk]
        nw = None if nll_w is None else nll_w[i:i + chunk]
        out["kl"] += _kl_chunk(sc, tc, 1.0, tw).item()
        agree = sc.argmax(-1) == tc.argmax(-1)
        out["top1"] += (agree & tw).sum().item() if tw is not None else agree.sum().item()
        out["nll_s"] += _ce_chunk(sc, yc, nw).item()
        out["nll_t"] += _ce_chunk(tc, yc, nw).item()
    return out
