import torch
from torch import nn

from tg.quant import (
    TernaryLinear,
    absmean_scale,
    convert_linears,
    fitted_scale,
    name_matches,
    quant_disabled,
    ternary_codes,
)


def _tq2_0_roundtrip(row: torch.Tensor) -> torch.Tensor:
    """Reference of llama.cpp's TQ2_0 rule: per 256-block, d = max|x|, q = round(x / d)."""
    out = torch.empty_like(row)
    for i in range(0, row.numel(), 256):
        blk = row[i:i + 256]
        d = blk.abs().max()
        out[i:i + 256] = 0 if d == 0 else torch.round(blk / d).clamp(-1, 1) * d
    return out


def test_codes_are_ternary_and_rowwise():
    torch.manual_seed(0)
    lin = nn.Linear(512, 8)
    t = TernaryLinear.from_linear(lin)
    q, s = t.export()
    assert set(q.unique().tolist()) <= {-1, 0, 1}
    assert s.shape == (8, 1)
    assert torch.allclose(t.quantized_weight().detach(), q.float() * s)


def test_export_is_exact_in_tq2_0():
    torch.manual_seed(1)
    t = TernaryLinear.from_linear(nn.Linear(1024, 4))
    q, s = t.export()
    w = q.float() * s
    for row in w:
        assert torch.allclose(_tq2_0_roundtrip(row), row)


def test_ste_passes_gradients():
    torch.manual_seed(2)
    t = TernaryLinear.from_linear(nn.Linear(64, 16))
    t(torch.randn(4, 64)).pow(2).sum().backward()
    assert t.weight.grad is not None and t.weight.grad.abs().sum() > 0


def test_lsq_scale_learns():
    torch.manual_seed(3)
    t = TernaryLinear.from_linear(nn.Linear(64, 16), mode="lsq")
    t(torch.randn(4, 64)).pow(2).sum().backward()
    assert t.scale.grad is not None and t.scale.grad.abs().sum() > 0


def test_convert_and_disable():
    torch.manual_seed(4)
    net = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 8))
    x = torch.randn(3, 32)
    ref = net(x)
    names = convert_linears(net)
    assert names == ["0", "2"] and all(isinstance(net[i], TernaryLinear) for i in (0, 2))
    with quant_disabled(net):
        assert torch.allclose(net(x), ref, atol=1e-6)
    assert not torch.allclose(net(x), ref, atol=1e-3)


def test_exclude_patterns_match_whole_components():
    assert name_matches("3.self_attn.k_proj", "self_attn.k_proj")
    assert name_matches("3.self_attn.k_proj", "3.self_attn.k_proj")
    assert not name_matches("13.self_attn.k_proj", "3.self_attn.k_proj")
    assert name_matches("global.self_attn.k_proj", "global.self_attn.*_proj")
    assert not name_matches("3.self_attn.k_proj", "attn.k_proj")

    layers = nn.ModuleList(nn.ModuleDict({"self_attn": nn.ModuleDict({"k_proj": nn.Linear(4, 4),
                                                                       "q_proj": nn.Linear(4, 4)})})
                           for _ in range(14))
    kinds = ["global" if i % 4 == 3 else "local" for i in range(14)]
    kept = []
    for i, layer in enumerate(layers):
        convert_linears(layer, exclude=("3.self_attn.q_proj", "global.self_attn.k_proj"),
                        prefixes=(f"{i}.", f"{kinds[i]}."))
        kept += [f"{i}.{n}" for n, m in layer.named_modules() if type(m) is nn.Linear]
    assert kept == ["3.self_attn.k_proj", "3.self_attn.q_proj", "7.self_attn.k_proj", "11.self_attn.k_proj"]


def test_fitted_scale_beats_absmean_and_halves_ste_clipping():
    torch.manual_seed(7)
    lin = nn.Linear(1024, 64, bias=False)
    nn.init.normal_(lin.weight, std=0.02)
    w = lin.weight.detach().float()
    s_abs = absmean_scale(w)
    s_fit = fitted_scale(w, chunk_rows=16)
    err_abs = (w - (ternary_codes(w.bfloat16(), s_abs.bfloat16()) * s_abs.bfloat16()).float()).square().sum(1)
    err_fit = (w - (ternary_codes(w.bfloat16(), s_fit.bfloat16()) * s_fit.bfloat16()).float()).square().sum(1)
    assert (err_fit <= err_abs + 1e-6).all(), "fitted scale must never worsen any row"
    assert err_fit.sum() < 0.75 * err_abs.sum(), "expected >25% MSE reduction on Gaussian weights"
    clipped_abs = ((w / s_abs).abs() > 1).float().mean()
    clipped_fit = ((w / s_fit).abs() > 1).float().mean()
    assert clipped_fit < 0.55 * clipped_abs

    t = TernaryLinear.from_linear(lin, mode="lsq", scale_init="fitted")
    assert torch.allclose(t.scale.detach(), s_fit)


def test_quant_disabled_pattern_match_and_string_exclude_guard():
    import pytest

    torch.manual_seed(8)
    net = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 8))
    x = torch.randn(2, 32)
    with pytest.raises(TypeError, match="not a string"):
        convert_linears(net, exclude="0")
    convert_linears(net)
    full_q = net(x)
    with quant_disabled(net, match="0"):
        assert not net[0].quant_enabled and net[2].quant_enabled
        partial = net(x)
    assert not torch.allclose(partial, full_q, atol=1e-4)
    assert net[0].quant_enabled and net[2].quant_enabled


def test_fitted_scale_is_chunk_and_device_independent():
    torch.manual_seed(3)
    w = torch.randn(37, 64)
    ref = fitted_scale(w, chunk_rows=64, device="cpu")
    for kw in ({"chunk_rows": 5}, {"chunk_rows": 5, "device": "cpu"}) + (
            ({"chunk_rows": 8, "device": "cuda"},) if torch.cuda.is_available() else ()):
        got = fitted_scale(w, **kw)
        assert got.device == w.device and got.shape == (37, 1)
        torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-6)
