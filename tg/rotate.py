"""Output-preserving Hadamard rotation of the value/output projections.

QuaRot and SpinQuant rotate the whole residual stream, which only leaves the
network unchanged when every norm on the residual path is a plain pre-norm.
Muse Glimmer 1.5 also has post-norms (``post_norm_eps`` in its config), so a
residual rotation would change its outputs. The per-head rotation of
``v_proj`` rows and ``o_proj`` columns (QuaRot's "R2") does not touch the
residual stream. It requires channel-independent mixing between V and O.
Muse Glimmer's elementwise sigmoid gate violates that condition.

Math, per KV head h with an orthogonal H (head_dim x head_dim):
    W_v[h]  <- H^T W_v[h]          (v_h' = H^T v_h)
    W_o[:, q] <- W_o[:, q] H        for every query head q reading KV head h
Attention mixes positions, not channels, so o_q' = H^T o_q and
W_o' o' = W_o o. Using the same H for every head keeps GQA consistent.
"""

from __future__ import annotations

import math

import torch
from torch import nn


def hadamard(n: int, seed: int | None = 0) -> torch.Tensor:
    """Randomised normalised Sylvester Hadamard matrix (n must be a power of 2)."""
    if n < 1 or n & (n - 1):
        raise ValueError(f"head_dim {n} is not a power of two")
    h = torch.ones(1, 1, dtype=torch.float64)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    h = h / math.sqrt(n)
    if seed is not None:
        g = torch.Generator().manual_seed(seed)
        signs = torch.randint(0, 2, (n,), generator=g, dtype=torch.float64) * 2 - 1
        h = h * signs  # still orthogonal: H @ diag(signs)
    return h


def _v_norm_blocks(attn: nn.Module) -> bool:
    """True if a weighted norm on V would break the rotation."""
    for name, mod in attn.named_modules():
        if "v_norm" in name and getattr(mod, "weight", None) is not None:
            w = mod.weight.detach()
            if not torch.allclose(w, torch.ones_like(w)):
                return True
    return False


@torch.no_grad()
def rotate_vo(layers, *, head_dim: int, n_heads: int, n_kv_heads: int, seed: int = 0) -> int:
    """Rotate every attention block in `layers` in place. Returns blocks rotated."""
    if n_kv_heads <= 0 or n_heads <= 0 or n_heads % n_kv_heads:
        raise ValueError("invalid grouped-query head counts")
    H = hadamard(head_dim, seed)
    done = 0
    for layer in layers:
        attn = next((m for m in layer.modules() if hasattr(m, "v_proj") and hasattr(m, "o_proj")), None)
        if attn is None or hasattr(attn, "gate_proj") or _v_norm_blocks(attn):
            continue
        v, o = attn.v_proj, attn.o_proj
        H = H.to(v.weight.device)
        dt = v.weight.dtype
        Wv = v.weight.double().view(n_kv_heads, head_dim, -1)
        v.weight.copy_(torch.einsum("ji,kjc->kic", H, Wv).reshape_as(v.weight).to(dt))
        if v.bias is not None:
            bv = v.bias.double().view(n_kv_heads, head_dim)
            v.bias.copy_((bv @ H).reshape_as(v.bias).to(v.bias.dtype))
        Wo = o.weight.double().view(o.weight.shape[0], n_heads, head_dim)
        o.weight.copy_(torch.einsum("rqj,ji->rqi", Wo, H).reshape_as(o.weight).to(o.weight.dtype))
        done += 1
    return done
