"""Varlen (packed-sequence) attention for packed batches.

Registers a "varlen" attention function with transformers' AttentionInterface
that calls torch.nn.attention.varlen.varlen_attn with cu_seq_lens/max_lengths precomputed by the collator, so
a training step needs no host syncs. Batches are flattened to batch size 1.
On CPU or unsupported GPUs, resolve_attention falls back to the dense SDPA
masks.
"""

from __future__ import annotations

import itertools

import torch


def cu_seqlens_from_positions(pos: torch.Tensor) -> tuple[torch.Tensor, int]:
    """cu_seq_lens and max segment length for a flattened packed batch.

    A segment boundary is wherever pos[i] != pos[i-1] + 1, which matches
    transformers' packed-document masking (every document, and every pad
    token at position 0, starts a new segment). `pos` is the collator's
    CPU tensor [1, total], so this runs without any device sync.
    """
    p = pos.detach().reshape(-1).cpu()
    if p.numel() == 0:
        raise ValueError("cannot build cu_seq_lens for an empty batch")
    restart = (p[1:] != p[:-1] + 1).nonzero().flatten() + 1
    starts = torch.cat([torch.zeros(1, dtype=torch.long), restart, p.numel() * torch.ones(1, dtype=torch.long)])
    cu = starts.to(torch.int32)
    max_len = max(b - a for a, b in itertools.pairwise(starts))
    return cu, int(max_len)


def _varlen_kernel():
    """torch's varlen flash-attention kernel (sm80 and newer)."""
    from torch.nn.attention.varlen import varlen_attn

    def run(q, k, v, cu_q, cu_k, max_q, max_k, scale, window, gqa):
        return varlen_attn(q, k, v, cu_q, cu_k, max_q, max_k,
                           scale=scale, window_size=window, enable_gqa=gqa)

    return run


def varlen_attention_forward(module: torch.nn.Module, query: torch.Tensor, key: torch.Tensor,
                             value: torch.Tensor, attention_mask: torch.Tensor | None,
                             dropout: float = 0.0, scaling: float | None = None,
                             sliding_window: int | None = None, **kwargs):
    """AttentionInterface function for packed batches flattened to batch size 1.

    Expects cu_seq_lens_q/cu_seq_lens_k/max_length_q/max_length_k in kwargs
    (precomputed by the collator); query/key/value arrive as [1, H, S, D].
    Sliding layers use window (sliding_window - 1, 0), global layers full
    causal, matching the dense packed masks exactly. Like every transformers
    attention function, it returns [B, S, H, D], which the module reshapes to
    [B, S, H * D].
    """
    cu_q = kwargs.get("cu_seq_lens_q")
    cu_k = kwargs.get("cu_seq_lens_k")
    max_q = kwargs.get("max_length_q")
    max_k = kwargs.get("max_length_k")
    if cu_q is None or cu_k is None or max_q is None or max_k is None:
        # A plain call (no collator kwargs, e.g. a probe of the model's own logits): every
        # batch row is one whole sequence. Masks are never built for this implementation,
        # so a padded batch cannot be expressed here.
        if attention_mask is not None:
            raise ValueError("varlen attention got a mask but no cu_seq_lens; use sdpa for padded batches")
        b, s = query.shape[0], query.shape[2]
        cu_q = cu_k = torch.arange(0, (b + 1) * s, s, dtype=torch.int32, device=query.device)
        max_q = max_k = s
        query, key, value = (t.transpose(1, 2).reshape(1, b * s, t.shape[1], t.shape[3]).transpose(1, 2)
                             for t in (query, key, value))
        out, _ = varlen_attention_forward(module, query, key, value, None, dropout, scaling, sliding_window,
                                          cu_seq_lens_q=cu_q, cu_seq_lens_k=cu_k,
                                          max_length_q=max_q, max_length_k=max_k)
        # [1, B*S, H, D] -> [B, S, H, D]
        return out.reshape(b, s, out.shape[2], out.shape[3]), None
    if query.shape[0] != 1:
        raise ValueError("varlen attention expects the batch flattened to batch size 1")
    if query.device.type != "cuda":
        raise RuntimeError("varlen attention requires a CUDA device; use train.attention=auto or sdpa on CPU")
    if dropout and module.training:
        raise ValueError("varlen attention does not support dropout during training")
    # [1, H, S, D] -> [S, H, D]; after RoPE or a norm the view is strided, so pack it for the kernel
    q = query.squeeze(0).transpose(0, 1).contiguous()
    k = key.squeeze(0).transpose(0, 1).contiguous()
    v = value.squeeze(0).transpose(0, 1).contiguous()
    window = (int(sliding_window) - 1, 0) if sliding_window else (-1, 0)
    gqa = query.shape[1] != key.shape[1] and query.shape[1] % key.shape[1] == 0
    dtype = q.dtype
    if dtype not in (torch.float16, torch.bfloat16):  # the flash kernel takes half precision only
        q, k, v = q.to(torch.bfloat16), k.to(torch.bfloat16), v.to(torch.bfloat16)
    out = _varlen_kernel()(q, k, v, cu_q.to(q.device, torch.int32), cu_k.to(k.device, torch.int32),
                           int(max_q), int(max_k), scaling, window, gqa).to(dtype)
    # [S, H, D] -> [1, S, H, D]
    return out.unsqueeze(0), None


def register_varlen() -> None:
    """Register the "varlen" attention function with transformers."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    ALL_ATTENTION_FUNCTIONS.register("varlen", varlen_attention_forward)


def resolve_attention(mode, device) -> str:
    """Map train.attention (auto|varlen|sdpa) to a concrete implementation.

    auto picks varlen only on CUDA with a torch that has the varlen kernel and
    falls back to the dense SDPA masks otherwise; an explicit varlen that cannot
    run is an error rather than a silent fallback.
    """
    mode = str(mode or "auto").lower()
    if mode not in ("auto", "varlen", "sdpa"):
        raise ValueError(f"train.attention must be auto|varlen|sdpa, got {mode!r}")
    if mode == "varlen" and torch.device(device).type != "cuda":
        raise ValueError("train.attention=varlen needs a CUDA device; use auto or sdpa on CPU")
    if mode == "varlen" and not _have_varlen():
        raise ValueError("train.attention=varlen needs torch.nn.attention.varlen (a newer torch)")
    if mode == "auto":
        return "varlen" if torch.device(device).type == "cuda" and _have_varlen() else "sdpa"
    return mode


def _have_varlen() -> bool:
    import importlib.util
    try:
        return importlib.util.find_spec("torch.nn.attention.varlen") is not None
    except ModuleNotFoundError:
        return False
