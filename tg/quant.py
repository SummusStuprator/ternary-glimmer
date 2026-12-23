"""Ternary weight quantization with a straight-through estimator.

Two scale modes are supported:

* ``absmean``: the BitNet b1.58 rule. Per output row, scale = mean(|W|),
  codes = clamp(round(W / scale), -1, 1). The scale is recomputed every step.
* ``lsq``: the scale is a learned per-row parameter (initialised with the
  absmean rule) trained with the LSQ gradient, as in ParetoQ's 1.58-bit setting.

Both modes keep full-precision latent weights for the optimizer and expose
``ternary_codes()`` for export. Scales are per output row, so every block of
weights inside a row shares one scale. llama.cpp's Q2_0, TQ2_0 and TQ1_0
formats store a code per weight and an fp16 scale per block; fp16 holds any
bf16 scale in the trained range exactly, so the GGUF files reproduce these
weights bit for bit (scripts/to_gguf.py checks it).
"""

from __future__ import annotations

import contextlib
import fnmatch

import torch
import torch.nn.functional as F
from torch import nn

EPS = 1e-5


def round_ste(x: torch.Tensor) -> torch.Tensor:
    return x.detach().round() + (x - x.detach())


def grad_scale(x: torch.Tensor, g: float) -> torch.Tensor:
    return x.detach() + (x - x.detach()) * g


def absmean_scale(w: torch.Tensor) -> torch.Tensor:
    return w.abs().mean(dim=1, keepdim=True).clamp_min(EPS)


def ternary_codes(w: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return torch.clamp(torch.round(w / scale), -1, 1)


@torch.no_grad()
def fitted_scale(w: torch.Tensor, *, iters: int = 12, chunk_rows: int = 4096,
                 device: torch.device | str | None = None) -> torch.Tensor:
    """Per-row ternary scale fitted by alternating least squares, with every
    candidate rounded to bf16 as the export stores it. Codes are computed in
    fp32, as in the training forward pass.

    Starts from the absmean rule and keeps the lowest-error candidate per row,
    so the initial reconstruction error never exceeds absmean on any row.
    The fit runs on `device` (default: the current GPU if any), chunk by chunk,
    because rank 0 converts the whole model from a CPU copy.
    """
    if device is None:
        device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else w.device
    out = torch.empty((w.shape[0], 1), device=w.device, dtype=torch.float32)
    for start in range(0, w.shape[0], chunk_rows):
        chunk = w[start:start + chunk_rows].to(device)
        wf = chunk.float()
        s = absmean_scale(wf).to(torch.bfloat16).float().clamp_min(EPS)
        q = ternary_codes(wf, s)
        best_s = s.clone()
        best_err = (wf - q * s).square().sum(dim=1, keepdim=True)
        for _ in range(iters):
            denom = q.square().sum(dim=1, keepdim=True).clamp_min(1.0)
            cand = ((wf * q).sum(dim=1, keepdim=True) / denom).to(torch.bfloat16).float().clamp_min(EPS)
            q_next = ternary_codes(wf, cand)
            err = (wf - q_next * cand).square().sum(dim=1, keepdim=True)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_s = torch.where(better, cand, best_s)
            if torch.equal(cand, s) and torch.equal(q_next, q):
                break
            s, q = cand, q_next
        out[start:start + chunk_rows] = best_s.to(out.device)
    return out


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * self.weight.float()).to(dtype)


def act_quant(x: torch.Tensor, bits: int) -> torch.Tensor:
    """Per-token absmax activation quantization with STE (BitNet style)."""
    qmax = 2 ** (bits - 1) - 1
    s = x.detach().abs().amax(dim=-1, keepdim=True).clamp_min(EPS) / qmax
    return x + ((x / s).round().clamp(-qmax - 1, qmax) * s - x).detach()


class TernaryLinear(nn.Linear):
    """Drop-in nn.Linear whose forward pass uses ternary weights."""

    def __init__(self, in_features, out_features, bias=True, *, mode="absmean",
                 scale_init="absmean", act_bits=None, sub_norm=False, device=None, dtype=None):
        super().__init__(in_features, out_features, bias=bias, device=device, dtype=dtype)
        if mode not in ("absmean", "lsq"):
            raise ValueError(f"unknown ternary mode {mode!r}")
        if scale_init not in ("absmean", "fitted"):
            raise ValueError(f"unknown scale_init {scale_init!r}")
        self.mode = mode
        self.scale_init = scale_init
        if act_bits is not None and (not isinstance(act_bits, int) or act_bits < 2):
            raise ValueError("act_bits must be an integer >= 2 or null")
        self.act_bits = act_bits
        self.quant_enabled = True
        self.aliases: tuple[str, ...] = ()  # e.g. ("3.self_attn.k_proj", "global.self_attn.k_proj")
        if mode == "lsq":
            self.scale = nn.Parameter(torch.ones(out_features, 1, device=device, dtype=torch.float32))
        self.sub_norm = RMSNorm(in_features).to(device=device) if sub_norm else None

    @classmethod
    def from_linear(cls, lin: nn.Linear, **kw) -> TernaryLinear:
        dev = lin.weight.device
        m = cls(lin.in_features, lin.out_features, lin.bias is not None,
                device=dev, dtype=lin.weight.dtype, **kw)
        m.weight = lin.weight
        if lin.bias is not None:
            m.bias = lin.bias
        if m.mode == "lsq" and dev.type != "meta":
            with torch.no_grad():
                init = fitted_scale if m.scale_init == "fitted" else absmean_scale
                m.scale.copy_(init(lin.weight.detach().float()))
        return m

    def quantized_weight(self) -> torch.Tensor:
        w = self.weight
        if self.mode == "absmean":
            s = absmean_scale(w.detach())
            return ternary_codes(w.detach(), s) * s + (w - w.detach())
        g = 1.0 / (self.in_features ** 0.5)
        s = grad_scale(self.scale, g).abs().clamp_min(EPS).to(w.dtype)
        return round_ste((w / s).clamp(-1, 1)) * s

    def forward(self, x):
        if not self.quant_enabled:
            return F.linear(x, self.weight, self.bias)
        if self.sub_norm is not None:
            x = self.sub_norm(x)
        if self.act_bits:
            x = act_quant(x, self.act_bits)
        return F.linear(x, self.quantized_weight(), self.bias)

    @torch.no_grad()
    def export(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (int8 codes in {-1,0,1}, float32 per-row scale)."""
        return export_from_tensors(self.weight, getattr(self, "scale", None), self.mode)

    def extra_repr(self):
        return super().extra_repr() + f", mode={self.mode}, act_bits={self.act_bits}"


def export_from_tensors(weight: torch.Tensor, scale: torch.Tensor | None, mode: str):
    """Same as TernaryLinear.export, from raw checkpoint tensors."""
    if mode == "absmean":
        s = absmean_scale(weight)
    elif mode == "lsq" and scale is not None:
        s = scale.abs().clamp_min(EPS).to(weight.dtype)
    else:
        raise ValueError(f"invalid quantization mode or missing scale for {mode!r}")
    return ternary_codes(weight, s).to(torch.int8), s.float()


@contextlib.contextmanager
def quant_disabled(model: nn.Module, *, match: str | None = None):
    """Temporarily run TernaryLinear modules in full precision.

    When `match` is given, only modules whose dotted name, or one of the
    aliases conversion gave them ("3.self_attn.k_proj", "global.self_attn.k_proj"),
    matches the pattern (see `name_matches`) are switched off, enabling
    single-layer or single-projection sensitivity checks.
    """
    mods = [m for name, m in model.named_modules()
            if isinstance(m, TernaryLinear)
            and (match is None or any(name_matches(n, match) for n in (name, *m.aliases)))]
    old = [m.quant_enabled for m in mods]
    for m in mods:
        m.quant_enabled = False
    try:
        yield
    finally:
        for m, o in zip(mods, old):
            m.quant_enabled = o


def name_matches(name: str, pattern: str) -> bool:
    """True if the dotted `pattern` matches a run of whole components of `name`.

    Components may use shell wildcards. "self_attn.k_proj" matches it in every
    layer, "3.self_attn.k_proj" only in layer 3 (never 13 or 23)."""
    parts, want = name.split("."), pattern.split(".")
    return any(all(fnmatch.fnmatchcase(p, w) for p, w in zip(parts[i:i + len(want)], want))
               for i in range(len(parts) - len(want) + 1))


def convert_linears(root: nn.Module, *, include=None, exclude=(), prefixes=("",),
                    matched: set[str] | None = None, **kw) -> list[str]:
    """Replace nn.Linear children of `root` with TernaryLinear in place.

    include: optional list of leaf names (e.g. ["q_proj", "down_proj"]).
    exclude: dotted patterns (see name_matches), checked against each name
    with every one of `prefixes` in front, e.g. ("3.", "global.") for a layer.
    Returns the dotted names of the converted modules, relative to `root`."""
    if isinstance(exclude, str):
        raise TypeError("exclude must be a sequence of patterns, not a string")
    converted = []
    for name, module in list(root.named_modules()):
        for child_name, child in list(module.named_children()):
            if type(child) is not nn.Linear:
                continue
            full = f"{name}.{child_name}" if name else child_name
            if include and child_name not in include:
                continue
            hits = [x for x in exclude if any(name_matches(p + full, x) for p in prefixes)]
            if hits:
                if matched is not None:
                    matched.update(hits)
                continue
            new = TernaryLinear.from_linear(child, **kw)
            new.aliases = tuple(p + full for p in prefixes if p)
            setattr(module, child_name, new)
            converted.append(full)
    return converted


@torch.no_grad()
def ternary_stats(model: nn.Module) -> dict:
    n = zeros = 0
    for m in model.modules():
        if isinstance(m, TernaryLinear) and m.weight.device.type != "meta":
            q, _ = m.export()
            n += q.numel()
            zeros += (q == 0).sum().item()
    return {"ternary_params": n, "zero_fraction": zeros / max(n, 1)}
