"""Distillation losses, computed in token chunks to bound fp32 memory.

With a 202K vocabulary, full fp32 log-softmax over a 2K-token sequence is
~1.6 GB per model. Each chunk is checkpointed so only bf16 logits are kept
for the backward pass.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def _kl_chunk(s: torch.Tensor, t: torch.Tensor, temperature: float) -> torch.Tensor:
    s = s.float() / temperature
    t = t.float() / temperature
    log_ps = F.log_softmax(s, dim=-1)
    log_pt = F.log_softmax(t, dim=-1)
    return (log_pt.exp() * (log_pt - log_ps)).sum(-1).sum()


def _ce_chunk(s: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(s.float(), y, reduction="sum")


def kd_kl(student_logits, teacher_logits, temperature: float = 1.0, chunk: int = 1024) -> torch.Tensor:
    """Mean over tokens of KL(teacher || student), scaled by T^2."""
    s = student_logits.reshape(-1, student_logits.shape[-1])
    t = teacher_logits.reshape(-1, teacher_logits.shape[-1]).detach()
    total = s.new_zeros((), dtype=torch.float32)
    for i in range(0, s.shape[0], chunk):
        part = (s[i:i + chunk], t[i:i + chunk])
        if s.requires_grad:
            total = total + checkpoint(_kl_chunk, *part, temperature, use_reentrant=False)
        else:
            total = total + _kl_chunk(*part, temperature)
    return total / s.shape[0] * temperature ** 2


def next_token_ce(logits, input_ids, chunk: int = 1024) -> torch.Tensor:
    s = logits[:, :-1].reshape(-1, logits.shape[-1])
    y = input_ids[:, 1:].reshape(-1)
    total = s.new_zeros((), dtype=torch.float32)
    for i in range(0, s.shape[0], chunk):
        if s.requires_grad:
            total = total + checkpoint(_ce_chunk, s[i:i + chunk], y[i:i + chunk], use_reentrant=False)
        else:
            total = total + _ce_chunk(s[i:i + chunk], y[i:i + chunk])
    return total / s.shape[0]


def hidden_cosine(student_hidden, teacher_hidden, layers: list[int]) -> torch.Tensor:
    """Mean (1 - cosine) between selected hidden states (BitDistill-style feature loss)."""
    losses = []
    for i in layers:
        s, t = student_hidden[i].float(), teacher_hidden[i].float().detach()
        losses.append((1 - F.cosine_similarity(s, t, dim=-1)).mean())
    return torch.stack(losses).mean()


@torch.no_grad()
def agreement_stats(student_logits, teacher_logits, input_ids, chunk: int = 1024) -> dict:
    """Sums for KL(T=1), top-1 agreement and both models' next-token NLL."""
    V = student_logits.shape[-1]
    s = student_logits[:, :-1].reshape(-1, V)
    t = teacher_logits[:, :-1].reshape(-1, V)
    y = input_ids[:, 1:].reshape(-1)
    out = {"kl": 0.0, "top1": 0.0, "nll_s": 0.0, "nll_t": 0.0, "n": float(s.shape[0])}
    for i in range(0, s.shape[0], chunk):
        sc, tc, yc = s[i:i + chunk].float(), t[i:i + chunk].float(), y[i:i + chunk]
        out["kl"] += _kl_chunk(sc, tc, 1.0).item()
        out["top1"] += (sc.argmax(-1) == tc.argmax(-1)).sum().item()
        out["nll_s"] += F.cross_entropy(sc, yc, reduction="sum").item()
        out["nll_t"] += F.cross_entropy(tc, yc, reduction="sum").item()
    return out
