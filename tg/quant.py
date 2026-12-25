"""Ternary weight quantization with a straight-through estimator.

Two scale modes are supported:

* ``absmean``: the BitNet b1.58 rule. Per output row, scale = mean(|W|),
  codes = clamp(round(W / scale), -1, 1). The scale is recomputed every step.
* ``lsq``: the scale is a learned parameter (initialised with the absmean or
  the fitted rule) trained with the LSQ gradient, as in ParetoQ's 1.58-bit
  setting.

Scales cover one output row, or contiguous groups of ``group_size`` inputs
along the row when ``group_size`` is given. Grouped scales match llama.cpp's
TQ1_0/TQ2_0 256-weight blocks, so they export at no extra size.

Both modes keep full-precision latent weights for the optimizer and expose
``export()`` for export. ``ste_window`` widens the straight-through window of
the learned-scale path beyond the code range: the latent weight takes
gradient wherever |w / s| <= ste_window (1.0 is the plain clamp window).
llama.cpp's Q2_0, TQ2_0 and TQ1_0 formats store a code per weight and an
fp16 scale per block; fp16 holds any bf16 scale in the trained range exactly,
so the GGUF files reproduce these weights bit for bit (scripts/to_gguf.py
checks it).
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


def _check_group(in_features: int, group_size) -> int:
    """Validate a group_size setting, mapping null and 0 to one scale per row."""
    if group_size is None or group_size == 0:
        return 0
    if not isinstance(group_size, int) or isinstance(group_size, bool) or group_size < 0:
        raise ValueError(f"group_size must be a nonnegative integer or null, got {group_size!r}")
    if in_features % group_size:
        raise ValueError(f"in_features {in_features} is not divisible by group_size {group_size}")
    return group_size


def resolve_group(in_features: int, group_size) -> int | None:
    """The group size to use for one linear, or None for one scale per row.

    A group setting that does not tile this linear's input exactly falls back
    to per-row scales rather than rejecting the whole model, so small test
    models can run under a production config.
    """
    if not group_size:
        return None
    return group_size if in_features % group_size == 0 else None


def absmean_scale(w: torch.Tensor, group_size: int | None = None) -> torch.Tensor:
    """Per-row scale ([out, 1]), or one per contiguous input group ([out, in//g])."""
    if not group_size:
        return w.abs().mean(dim=1, keepdim=True).clamp_min(EPS)
    _check_group(w.shape[1], group_size)
    n = w.shape[1] // group_size
    return w.unflatten(1, (n, group_size)).abs().mean(2).clamp_min(EPS)


def quotient(w: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """w / scale for per-row ([out, 1]) or grouped ([out, in//g]) scales."""
    if scale.shape[1] == 1:
        return w / scale
    n = scale.shape[1]
    if w.shape[1] % n:
        raise ValueError(f"weight width {w.shape[1]} is not divisible by {n} scale groups")
    return (w.unflatten(1, (n, -1)) / scale.unsqueeze(-1)).reshape(w.shape)


def ternary_codes(w: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return torch.clamp(quotient(w, scale).round(), -1, 1)


@torch.no_grad()
def fitted_scale(w: torch.Tensor, *, iters: int = 12, chunk_rows: int = 4096,
                 device: torch.device | str | None = None,
                 group_size: int | None = None) -> torch.Tensor:
    """Ternary scale fitted by alternating least squares, with every candidate
    rounded to bf16 as the export stores it. Codes are computed in fp32, as in
    the training forward pass.

    The scale covers one output row, or one input group when `group_size` is
    given. Starts from the absmean rule and keeps the lowest-error candidate
    per scale, so the initial reconstruction error never exceeds absmean.
    The fit runs on `device` (default: the current GPU if any), chunk by chunk,
    because rank 0 converts the whole model from a CPU copy.
    """
    if group_size:
        _check_group(w.shape[1], group_size)
        n = w.shape[1] // group_size
        flat = w.unflatten(1, (n, group_size)).reshape(-1, group_size)
        return fitted_scale(flat, iters=iters, chunk_rows=chunk_rows,
                             device=device).view(w.shape[0], n)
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


def _windowed_ste(x: torch.Tensor, window: float, codes: torch.Tensor | None = None) -> torch.Tensor:
    """Ternary codes in value, with straight-through gradient inside |x| <= window.

    The clamped window keeps the gradient of the latent quotient alive past the
    code range (ParetoQ uses 1.5); with window 1.0 this is exactly the
    gradient of the plain clamp path. `codes` replaces round(x) (stage C's hysteresis).
    """
    if codes is None:
        codes = x.detach().round().clamp(-1, 1)
    lat = x.clamp(-window, window)
    return codes + (lat - lat.detach())


def _quantized_weight_graph(weight: torch.Tensor, scale: torch.Tensor | None, mode: str,
                            window: float, group_size: int | None, grad_g: float,
                            scale_clip: float | None = None, codes: torch.Tensor | None = None,
                            deadzone: float = 0.0) -> torch.Tensor:
    """The quantized weight with its training gradient, from raw tensors.

    Used both by TernaryLinear's unfused forward and by the fused matmul's
    backward recomputation, so the two paths cannot drift apart.

    With scale_clip c, the scale's gradient is code - w/s inside |w/s| <= c and the code itself
    beyond, while the latent weight keeps its wider STE window: 1.0 is LSQ with the codes' own
    clip, 0 the code alone (the forward's derivative with the codes held fixed). Without it the
    scale's gradient follows the window, which beyond the clip gives code - w/s (-0.3 at w/s =
    1.3) where the forward pass's own derivative is the code (+1). On Qwen3-0.6B QAT both beat the
    window-wide gradient, 0 the more (held-out OOD KL 1.742 vs 1.812, 1.756 for 1.0).

    With deadzone d > 0, a weight whose code is 0 also passes d times its latent value: the
    weights in the dead zone keep acting on the output (and their gradient on the loss) while the
    layer learns. Training anneals d to 0, so what is exported stays ternary.
    """
    if mode == "absmean":
        if codes is not None or deadzone:
            raise ValueError("given codes and a dead-zone residual need the lsq mode")
        s = absmean_scale(weight.detach(), group_size)
        return dequantize(ternary_codes(weight, s), s) + (weight - weight.detach())
    s = grad_scale(scale, grad_g).abs().clamp_min(EPS).to(weight.dtype)
    if scale_clip is None or scale_clip == window:
        out = dequantize(_windowed_ste(quotient(weight, s), window, codes), s)
    else:
        sd = s.detach()
        out = dequantize(_windowed_ste(quotient(weight, sd), window, codes), s)  # the ternary weight; d/ds: the code
        if scale_clip > 0:
            lat = quotient(weight.detach(), s).clamp(-scale_clip, scale_clip)
            out = out + dequantize(lat - lat.detach(), s)  # adds zero; gives the scale its LSQ gradient
    if deadzone:
        zero = (codes == 0) if codes is not None else ternary_codes(weight.detach(), s.detach()) == 0
        out = out + deadzone * weight * zero.to(weight.dtype)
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
                 scale_init="absmean", act_bits=None, sub_norm=False,
                 group_size=None, ste_window=1.0, scale_clip=None, fused=True, device=None, dtype=None):
        super().__init__(in_features, out_features, bias=bias, device=device, dtype=dtype)
        if mode not in ("absmean", "lsq"):
            raise ValueError(f"unknown ternary mode {mode!r}")
        if scale_init not in ("absmean", "fitted"):
            raise ValueError(f"unknown scale_init {scale_init!r}")
        self.mode = mode
        self.scale_init = scale_init
        self.group_size = _check_group(in_features, group_size) or None
        n_groups = 1 if self.group_size is None else in_features // self.group_size
        if not isinstance(ste_window, (int, float)) or not float(ste_window) > 0:
            raise ValueError(f"ste_window must be a positive number, got {ste_window!r}")
        self.ste_window = float(ste_window)
        self.scale_clip = None if scale_clip is None else float(scale_clip)
        self.fused = bool(fused)
        if act_bits is not None and (not isinstance(act_bits, int) or act_bits < 2):
            raise ValueError("act_bits must be an integer >= 2 or null")
        self.act_bits = act_bits
        self.quant_enabled = True
        self.deadzone = 0.0  # set by stage A's schedule (blockap.deadzone)
        self.aliases: tuple[str, ...] = ()  # e.g. ("3.self_attn.k_proj", "global.self_attn.k_proj")
        if mode == "lsq":
            self.scale = nn.Parameter(torch.ones(out_features, n_groups, device=device, dtype=torch.float32))
        self.sub_norm = RMSNorm(in_features).to(device=device) if sub_norm else None

    def _lsq_grad_g(self) -> float:
        """LSQ gradient scale: one over the sqrt of the weights a scale covers."""
        span = self.in_features if self.group_size is None else self.group_size
        return 1.0 / (span ** 0.5)

    @classmethod
    def from_linear(cls, lin: nn.Linear, **kw) -> TernaryLinear:
        dev = lin.weight.device
        # Construct on meta so no throwaway full weight is ever Kaiming-
        # initialised; the real parameters are assigned (or emptied onto dev)
        # below.
        m = cls(lin.in_features, lin.out_features, lin.bias is not None,
                device="meta", dtype=lin.weight.dtype, **kw)
        if dev.type != "meta":
            m.to_empty(device=dev)  # uninitialised params on the real device
        m.weight = lin.weight
        if lin.bias is not None:
            m.bias = lin.bias
        if dev.type != "meta":
            if m.sub_norm is not None:
                with torch.no_grad():
                    m.sub_norm.weight.fill_(1.0)  # to_empty leaves garbage
            if m.mode == "lsq":
                with torch.no_grad():
                    init = fitted_scale if m.scale_init == "fitted" else absmean_scale
                    m.scale.copy_(init(lin.weight.detach().float(), group_size=m.group_size))
        return m

    def quantized_weight(self) -> torch.Tensor:
        return _quantized_weight_graph(self.weight, getattr(self, "scale", None), self.mode,
                                       self.ste_window, self.group_size, self._lsq_grad_g(), self.scale_clip,
                                       deadzone=self.deadzone)

    def forward(self, x):
        if not self.quant_enabled:
            return F.linear(x, self.weight, self.bias)
        if self.sub_norm is not None:
            x = self.sub_norm(x)
        if self.act_bits:
            x = act_quant(x, self.act_bits)
        if self.fused:
            return _TernaryMatmul.apply(x, self.weight, getattr(self, "scale", None), self.bias,
                                        self.mode, self.ste_window, self.group_size, self._lsq_grad_g(),
                                        self.scale_clip, self.deadzone)
        return F.linear(x, self.quantized_weight(), self.bias)

    @torch.no_grad()
    def export(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (int8 codes in {-1,0,1}, float32 scale [out, in//group])."""
        return export_from_tensors(self.weight, getattr(self, "scale", None), self.mode,
                                   group_size=self.group_size)

    def extra_repr(self):
        return super().extra_repr() + (f", mode={self.mode}, act_bits={self.act_bits}"
                                        + (f", group_size={self.group_size}" if self.group_size else "")
                                        + (f", ste_window={self.ste_window:g}" if self.ste_window != 1.0 else "")
                                        + (f", scale_clip={self.scale_clip:g}" if self.scale_clip is not None else ""))


class _TernaryMatmul(torch.autograd.Function):
    """F.linear against the ternary weight, recomputed in the backward pass.

    Instead of keeping the materialized ternary weight in the autograd graph,
    the forward saves the input and the latent weight and scale, and backward
    recomputes the same quantized-weight expression on a fresh graph. The
    fused and unfused paths therefore share one implementation and give
    bit-identical codes and gradients that differ only by GEMM reduction order.
    """

    @staticmethod
    def forward(ctx, x, weight, scale, bias, mode, window, group_size, grad_g, scale_clip=None, deadzone=0.0):
        qw = _quantized_weight_graph(weight, scale, mode, window, group_size, grad_g, scale_clip, deadzone=deadzone)
        ctx.save_for_backward(x, weight, scale, bias)
        ctx.meta = (mode, window, group_size, grad_g, scale_clip, deadzone)
        # the backward recomputes under the same autocast state, so it casts exactly as here
        dev = x.device.type
        ctx.amp = (dev, torch.is_autocast_enabled(dev), torch.get_autocast_dtype(dev))
        return F.linear(x, qw, bias)

    @staticmethod
    def backward(ctx, grad_out):
        x, weight, scale, bias = ctx.saved_tensors
        mode, window, group_size, grad_g, scale_clip, deadzone = ctx.meta
        if not any(ctx.needs_input_grad[:4]):
            return (None,) * 10
        dev, amp_on, amp_dtype = ctx.amp
        with torch.enable_grad(), torch.autocast(dev, dtype=amp_dtype, enabled=amp_on):
            leaves = [t.detach().requires_grad_(True) if t is not None and need else None
                      for t, need in zip((x, weight, scale, bias), ctx.needs_input_grad[:4])]
            if leaves[1] is None and leaves[2] is None:
                # only the input and bias train: the forward's ternary weight, as a constant
                with torch.no_grad():
                    qw = _quantized_weight_graph(weight, scale, mode, window, group_size, grad_g, scale_clip,
                                                 deadzone=deadzone)
            else:  # a frozen weight or scale enters as the constant the forward used
                qw = _quantized_weight_graph(leaves[1] if leaves[1] is not None else weight,
                                             leaves[2] if leaves[2] is not None else scale,
                                             mode, window, group_size, grad_g, scale_clip, deadzone=deadzone)
            redone = F.linear(leaves[0] if leaves[0] is not None else x, qw,
                              leaves[3] if leaves[3] is not None else bias)
            targets = [t for t in leaves if t is not None]
            grads = torch.autograd.grad(redone, targets, grad_out, allow_unused=True)
        by_id = {id(t): g for t, g in zip(targets, grads)}
        out = tuple(by_id.get(id(t)) for t in leaves)
        return (*out, None, None, None, None, None, None)


def export_from_tensors(weight: torch.Tensor, scale: torch.Tensor | None, mode: str,
                        group_size: int | None = None):
    """Same as TernaryLinear.export, from raw checkpoint tensors.

    A grouped export needs the group setting in absmean mode (the scale is
    recomputed); in lsq mode the stored scale's own width decides the groups.
    """
    if mode == "absmean":
        s = absmean_scale(weight, group_size)
    elif mode == "lsq" and scale is not None:
        s = scale.abs().clamp_min(EPS).to(weight.dtype)
    else:
        raise ValueError(f"invalid quantization mode or missing scale for {mode!r}")
    return ternary_codes(weight, s).to(torch.int8), s.float()


def dequantize(codes: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """codes * scale, honouring grouped ([out, in//g]) scales."""
    if scale.shape[1] == 1:
        return codes * scale
    n = scale.shape[1]
    return (codes.unflatten(1, (n, -1)) * scale.unsqueeze(-1)).reshape(codes.shape)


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
    Returns the dotted names of the converted modules, relative to `root`.

    A `group_size` in `kw` applies only to linears whose inputs it tiles
    exactly; the rest keep one scale per row (see `resolve_group`)."""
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
            child_kw = dict(kw)
            if child_kw.get("group_size"):
                child_kw["group_size"] = resolve_group(child.in_features, child_kw["group_size"])
            new = TernaryLinear.from_linear(child, **child_kw)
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
