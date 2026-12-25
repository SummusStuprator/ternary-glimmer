import pytest
import torch
from torch import nn

from tg.quant import (
    TernaryLinear,
    absmean_scale,
    convert_linears,
    dequantize,
    export_from_tensors,
    fitted_scale,
    name_matches,
    quant_disabled,
    quotient,
    resolve_group,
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


# ---------------------------------------------------------------- groups

def _ref_absmean_scale(w: torch.Tensor) -> torch.Tensor:
    """The per-row absmean rule as it was before group_size existed."""
    return w.abs().mean(dim=1, keepdim=True).clamp_min(1e-5)


def _ref_round_ste(x: torch.Tensor) -> torch.Tensor:
    return x.detach().round() + (x - x.detach())


def _ref_quantized_weight(w, scale, mode: str, grad_g: float) -> torch.Tensor:
    """The per-row quantized weight with its gradient, as at HEAD (no groups,
    no ste_window): the reference the grouped path must reproduce bit for bit
    when group_size is None and ste_window is 1.0."""
    if mode == "absmean":
        s = _ref_absmean_scale(w.detach())
        return torch.clamp(torch.round(w.detach() / s), -1, 1) * s + (w - w.detach())
    s = (scale.detach() + (scale - scale.detach()) * grad_g).abs().clamp_min(1e-5).to(w.dtype)
    return _ref_round_ste((w / s).clamp(-1, 1)) * s


def test_bit_identical_to_per_row_path_when_ungrouped():
    torch.manual_seed(11)
    x = torch.randn(5, 64)
    g_out = torch.randn(5, 8)
    for mode in ("absmean", "lsq"):
        for fused in (True, False):
            t = TernaryLinear(64, 8, mode=mode, group_size=None, ste_window=1.0, fused=fused)
            with torch.no_grad():
                t.weight.copy_(torch.randn(8, 64))
                if mode == "lsq":
                    t.scale.copy_(torch.rand(8, 1) + 0.5)
            g = 1.0 / (64 ** 0.5)
            ref_w = t.weight.detach().clone().requires_grad_(True)
            ref_s = t.scale.detach().clone().requires_grad_(True) if mode == "lsq" else None
            ref = _ref_quantized_weight(ref_w, ref_s, mode, g)
            ref_out = torch.nn.functional.linear(x, ref, t.bias)
            (ref_out * g_out).sum().backward()

            x2 = x.clone().requires_grad_(True)
            out = t(x2)
            (out * g_out).sum().backward()
            assert torch.equal(out.detach(), ref_out.detach()), (mode, fused)
            assert torch.equal(t.quantized_weight().detach(), ref.detach()), (mode, fused)
            assert torch.equal(t.weight.grad, ref_w.grad), (mode, fused)
            if mode == "lsq":
                assert torch.equal(t.scale.grad, ref_s.grad), (mode, fused)
            q, s = t.export()
            assert torch.equal(q, torch.clamp(torch.round(ref_w.detach() / (
                _ref_absmean_scale(ref_w.detach()) if mode == "absmean" else
                ref_s.detach().abs().clamp_min(1e-5).to(ref_w.dtype))), -1, 1).to(torch.int8))
            assert s.shape == (8, 1)


def test_group_codes_equal_per_row_codes_when_group_scales_match():
    torch.manual_seed(12)
    base = torch.randn(256)
    # every 256-group of a row is a permutation of the same values, so all
    # groups share one absmean and the grouped codes must equal the row codes
    rows = torch.stack([torch.cat([base, base[torch.randperm(256)]]) for _ in range(6)])
    s_row = absmean_scale(rows)
    s_grp = absmean_scale(rows, 256)
    assert s_grp.shape == (6, 2)
    assert torch.allclose(s_grp, s_row.expand(6, 2))
    assert torch.equal(ternary_codes(rows, s_grp), ternary_codes(rows, s_row))


def test_absmean_and_quotient_grouped_match_manual():
    torch.manual_seed(13)
    w = torch.randn(5, 64)
    s = absmean_scale(w, 16)
    assert s.shape == (5, 4)
    for i in range(4):
        assert torch.allclose(s[:, i], w[:, i * 16:(i + 1) * 16].abs().mean(1).clamp_min(1e-5))
    q = quotient(w, s)
    for i in range(4):
        assert torch.allclose(q[:, i * 16:(i + 1) * 16], w[:, i * 16:(i + 1) * 16] / s[:, i:i + 1])


def test_ste_window_widens_the_gradient_window():
    torch.manual_seed(14)
    vals = torch.tensor([0.5, -0.9, 1.2, -1.4, 1.5, -1.6, 2.0, -2.2])
    for window, expect_grad in ((1.0, [1, 1, 0, 0, 0, 0, 0, 0]), (1.5, [1, 1, 1, 1, 0, 0, 0, 0])):
        t = TernaryLinear(8, 4, bias=False, mode="lsq", ste_window=window)
        with torch.no_grad():
            t.weight.copy_(vals.unsqueeze(0).expand(4, 8))
            t.scale.fill_(1.0)
        t(torch.randn(3, 8)).sum().backward()
        got = (t.weight.grad[0] != 0).tolist()
        assert got == expect_grad, (window, got)


@pytest.mark.parametrize("fused", [True, False])
@pytest.mark.parametrize("clip", [1.0, 0.0])
def test_scale_clip_gives_the_scale_its_own_gradient_and_keeps_the_weight_window(fused, clip):
    """quant.scale_clip c: per weight, d q / d s is code - w/s inside |w/s| <= c and the code
    beyond (the window alone gives code - w/s up to 1.5): 1.0 is LSQ's own clip, 0 the code
    alone (the forward's derivative with the codes held). The weights' gradient and the forward
    value are unchanged."""
    vals = torch.tensor([0.3, -0.7, 0.9, 1.2, -1.4, 1.6, -2.0, 0.0])
    x = torch.ones(1, 8)
    out = {}
    for c in (None, clip):
        t = TernaryLinear(8, 1, bias=False, mode="lsq", ste_window=1.5, scale_clip=c, fused=fused)
        with torch.no_grad():
            t.weight.copy_(vals.unsqueeze(0))
            t.scale.fill_(1.0)
        y = t(x)
        y.sum().backward()
        out[c] = (y.detach(), t.weight.grad.clone(), t.scale.grad.clone())
    assert torch.equal(out[None][0], out[clip][0]) and torch.equal(out[None][1], out[clip][1])
    codes = vals.round().clamp(-1, 1)
    inside = vals.abs() <= clip
    g = 1 / 8 ** 0.5  # LSQ's gradient scale for 8 weights per scale
    want = torch.where(inside, codes - vals, codes).sum() * g
    assert torch.allclose(out[clip][2].sum(), want, atol=1e-6), (out[clip][2], want)
    window = (codes - torch.where(vals.abs() <= 1.5, vals, torch.zeros_like(vals))).sum() * g
    assert torch.allclose(out[None][2].sum(), window, atol=1e-6)


def _ref_windowed_lsq(w, scale, window, grad_g):
    """Reference windowed-STE LSQ path with grouped scales, plain autograd."""
    s = (scale.detach() + (scale - scale.detach()) * grad_g).abs().clamp_min(1e-5).to(w.dtype)
    n = s.shape[1]
    x = (w.unflatten(1, (n, -1)) / s.unsqueeze(-1)).reshape(w.shape) if n > 1 else w / s
    codes = x.detach().round().clamp(-1, 1)
    lat = x.clamp(-window, window)
    q = codes + (lat - lat.detach())
    return (q.unflatten(1, (n, -1)) * s.unsqueeze(-1)).reshape(w.shape) if n > 1 else q * s


def test_lsq_per_group_gradients_against_reference():
    torch.manual_seed(15)
    for group_size, window in ((None, 1.0), (16, 1.0), (16, 1.5), (64, 1.5)):
        t = TernaryLinear(64, 8, mode="lsq", group_size=group_size, ste_window=window)
        with torch.no_grad():
            t.weight.copy_(torch.randn(8, 64))
            t.scale.copy_(torch.rand(8, 1 if group_size is None else 64 // group_size) + 0.5)
        n_groups = 1 if group_size is None else 64 // group_size
        assert t.scale.shape == (8, n_groups)
        g = 1.0 / ((64 if group_size is None else group_size) ** 0.5)
        ref_w = t.weight.detach().clone().requires_grad_(True)
        ref_s = t.scale.detach().clone().requires_grad_(True)
        x = torch.randn(6, 64, requires_grad=True)
        ref = _ref_windowed_lsq(ref_w, ref_s, window, g)
        out_ref = torch.nn.functional.linear(x, ref, t.bias)
        g_out = torch.randn(6, 8)
        (out_ref * g_out).sum().backward()

        x2 = x.detach().clone().requires_grad_(True)
        out = t(x2)
        (out * g_out).sum().backward()
        assert torch.allclose(out.detach(), out_ref.detach(), rtol=1e-6, atol=1e-7)
        torch.testing.assert_close(t.weight.grad, ref_w.grad, rtol=1e-5, atol=1e-7)
        torch.testing.assert_close(t.scale.grad, ref_s.grad, rtol=1e-5, atol=1e-7)
        assert t.scale.grad.shape == (8, n_groups)


def test_grouped_export_and_dequantize():
    torch.manual_seed(16)
    for mode in ("absmean", "lsq"):
        t = TernaryLinear(64, 8, mode=mode, group_size=16)
        with torch.no_grad():
            t.weight.copy_(torch.randn(8, 64))
            if mode == "lsq":
                t.scale.copy_(torch.rand(8, 4) + 0.5)
        q, s = t.export()
        assert q.dtype == torch.int8 and q.shape == (8, 64) and s.shape == (8, 4)
        assert set(q.unique().tolist()) <= {-1, 0, 1}
        assert torch.equal(dequantize(q, s), t.quantized_weight().detach())
        q2, s2 = export_from_tensors(t.weight.detach(), getattr(t, "scale", None).detach()
                                     if mode == "lsq" else None, mode, group_size=t.group_size)
        assert torch.equal(q2, q) and torch.allclose(s2, s)
        if mode == "absmean":
            assert torch.allclose(s, absmean_scale(t.weight.detach(), 16))


def test_fitted_scale_per_group():
    torch.manual_seed(17)
    w = torch.randn(6, 64)
    s = fitted_scale(w, group_size=16, chunk_rows=3)
    assert s.shape == (6, 4)
    for i in range(4):
        ref = fitted_scale(w[:, i * 16:(i + 1) * 16], chunk_rows=3)
        assert torch.allclose(s[:, i:i + 1], ref)
    err_fit = (w - dequantize(ternary_codes(w, s), s)).square().sum(1)
    err_abs = (w - dequantize(ternary_codes(w, absmean_scale(w, 16)), absmean_scale(w, 16))).square().sum(1)
    assert (err_fit <= err_abs + 1e-6).all()


def test_group_and_window_validation():


    with pytest.raises(ValueError, match="divisible"):
        TernaryLinear(30, 8, group_size=16)
    with pytest.raises(ValueError, match="nonnegative"):
        TernaryLinear(64, 8, group_size=-4)
    with pytest.raises(ValueError, match="nonnegative"):
        TernaryLinear(64, 8, group_size=True)
    assert TernaryLinear(64, 8, group_size=0).group_size is None
    assert TernaryLinear(64, 8, group_size=None).group_size is None
    for bad in (0, -1.0, "1.5", 0.0):
        with pytest.raises(ValueError, match="ste_window"):
            TernaryLinear(64, 8, ste_window=bad)
    assert resolve_group(30, 16) is None and resolve_group(64, 16) == 16 and resolve_group(64, 0) is None

    net = nn.Sequential(nn.Linear(32, 32), nn.Linear(30, 8))
    convert_linears(net, mode="lsq", group_size=16)
    assert net[0].group_size == 16 and net[0].scale.shape == (32, 2)
    assert net[1].group_size is None and net[1].scale.shape == (8, 1), \
        "a group size that does not tile a linear falls back to per-row scales"


def test_build_plumbs_group_size_and_ste_window():
    import tempfile

    transformers = pytest.importorskip("transformers")

    from tg.model import build, unwrap
    from tg.utils import Dist

    torch.manual_seed(18)
    cfg = transformers.LlamaConfig(vocab_size=64, hidden_size=64, intermediate_size=128,
                                   num_hidden_layers=1, num_attention_heads=4,
                                   num_key_value_heads=2, head_dim=16)
    with tempfile.TemporaryDirectory() as d:
        transformers.LlamaForCausalLM(cfg).save_pretrained(d)
        run = {"model": {"teacher": d},
               "quant": {"mode": "lsq", "group_size": 16, "ste_window": 1.5, "fused": True},
               "train": {"gradient_checkpointing": False}}
        model, converted = build(d, run, Dist(), student=True)
        layers = unwrap(model).model.layers
        q = layers[0].self_attn.q_proj
        assert isinstance(q, TernaryLinear) and q.group_size == 16 and q.ste_window == 1.5
        assert q.scale.shape == (64, 4) and q.fused
        assert converted


# ---------------------------------------------------------------- fused matmul

def test_fused_matmul_matches_unfused_outputs_and_gradients():
    torch.manual_seed(21)
    for mode in ("absmean", "lsq"):
        for group_size, window in ((None, 1.0), (16, 1.5)):
            kw = {"mode": mode, "group_size": group_size, "ste_window": window}
            fused = TernaryLinear(64, 8, fused=True, **kw)
            plain = TernaryLinear(64, 8, fused=False, **kw)
            with torch.no_grad():
                w = torch.randn(8, 64)
                fused.weight.copy_(w)
                plain.weight.copy_(w)
                if mode == "lsq":
                    s = torch.rand(8, 1 if group_size is None else 4) + 0.5
                    fused.scale.copy_(s)
                    plain.scale.copy_(s)
                b = torch.randn(8)
                fused.bias.copy_(b)
                plain.bias.copy_(b)
            # forward codes are bit-identical between the two paths
            assert torch.equal(fused.quantized_weight().detach(), plain.quantized_weight().detach())
            x = torch.randn(6, 64, requires_grad=True)
            g = torch.randn(6, 8)
            out_f = fused(x)
            (out_f * g).sum().backward()
            x2 = x.detach().clone().requires_grad_(True)
            out_p = plain(x2)
            (out_p * g).sum().backward()
            assert torch.equal(out_f.detach(), out_p.detach()), (mode, group_size)
            torch.testing.assert_close(x.grad, x2.grad, rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(fused.weight.grad, plain.weight.grad, rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(fused.bias.grad, plain.bias.grad, rtol=1e-5, atol=1e-6)
            if mode == "lsq":
                torch.testing.assert_close(fused.scale.grad, plain.scale.grad, rtol=1e-5, atol=1e-6)


def test_fused_matmul_with_frozen_weight_or_scale_matches_unfused():
    # frozen layers (only the input gradient flows) and a frozen scale under a trained weight
    torch.manual_seed(8)
    cases = [("absmean", (False,)), ("lsq", (False, False)), ("lsq", (True, False)), ("lsq", (False, True))]
    for mode, trains in cases:
        fused = TernaryLinear(64, 8, mode=mode, group_size=16, ste_window=1.5, fused=True)
        plain = TernaryLinear(64, 8, mode=mode, group_size=16, ste_window=1.5, fused=False)
        plain.load_state_dict(fused.state_dict())
        params = ("weight", "scale")[:len(trains)]
        for m in (fused, plain):
            for name, on in zip(params, trains, strict=True):
                getattr(m, name).requires_grad_(on)
        x = torch.randn(5, 64)
        g = torch.randn(5, 8)
        grads = []
        for m in (fused, plain):
            xi = x.clone().requires_grad_(True)
            out = m(xi)
            (out * g).sum().backward()
            grads.append((out.detach(), xi.grad, *(getattr(m, n).grad for n in params)))
        (out_f, *gf), (out_p, *gp) = grads
        assert torch.equal(out_f, out_p), (mode, trains)
        for a, b in zip(gf, gp, strict=True):
            if b is None:
                assert a is None, (mode, trains)
            else:
                torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6, msg=lambda m, c=(mode, trains): f"{c}: {m}")


def test_fused_matmul_under_bf16_autocast_matches_unfused():
    # fp32 latent weights with bf16 activations under autocast (the two-GPU Block-AP setup)
    torch.manual_seed(5)
    fused = TernaryLinear(512, 16, mode="lsq", group_size=256, ste_window=1.5, fused=True)
    plain = TernaryLinear(512, 16, mode="lsq", group_size=256, ste_window=1.5, fused=False)
    plain.load_state_dict(fused.state_dict())
    x = torch.randn(4, 512, dtype=torch.bfloat16)
    g = torch.randn(4, 16)
    outs = []
    for m in (fused, plain):
        xi = x.clone().requires_grad_(True)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out = m(xi)
        (out.float() * g).sum().backward()
        assert out.dtype == torch.bfloat16 and m.weight.grad.dtype == torch.float32
        outs.append((out.detach(), xi.grad, m.weight.grad, m.scale.grad))
    for a, b in zip(*outs, strict=True):
        torch.testing.assert_close(a.float(), b.float(), rtol=1e-2, atol=1e-2)


def test_fused_matmul_backward_edge_cases():
    torch.manual_seed(22)
    for mode in ("absmean", "lsq"):
        t = TernaryLinear(64, 8, mode=mode, fused=True)  # input needs no grad
        t(torch.randn(3, 64)).sum().backward()
        assert t.weight.grad is not None and t.weight.grad.abs().sum() > 0
        if mode == "lsq":
            assert t.scale.grad is not None and t.scale.grad.abs().sum() > 0
    t = TernaryLinear(64, 8, mode="absmean", fused=True, bias=True)
    t.weight.requires_grad_(False)  # only the bias trains
    t(torch.randn(3, 64)).sum().backward()
    assert t.bias.grad is not None and t.bias.grad.abs().sum() > 0 and t.weight.grad is None
    t = TernaryLinear(64, 8, mode="absmean", fused=True, bias=False)
    t(torch.randn(3, 64)).sum().backward()
    assert t.weight.grad is not None


def test_from_linear_keeps_the_source_weight_and_inits_aux_params():
    torch.manual_seed(31)
    lin = nn.Linear(16, 8, bias=True)
    w = lin.weight.detach().clone()
    m = TernaryLinear.from_linear(lin, mode="lsq", group_size=8, sub_norm=True)
    assert m.weight is lin.weight and m.bias is lin.bias
    assert torch.equal(m.weight.detach(), w), "the source weight must be kept, not re-initialised"
    assert torch.equal(m.sub_norm.weight.detach(), torch.ones(16))
    torch.testing.assert_close(m.scale.detach(), absmean_scale(w.float(), group_size=8))
    m2 = TernaryLinear.from_linear(lin, mode="lsq", scale_init="fitted", group_size=8)
    torch.testing.assert_close(m2.scale.detach(), fitted_scale(w.float(), group_size=8))


def test_from_linear_on_meta_keeps_every_param_on_meta():
    lin = nn.Linear(16, 8, bias=True, device="meta")
    m = TernaryLinear.from_linear(lin, mode="lsq", group_size=8, sub_norm=True)
    assert m.weight is lin.weight and m.bias is lin.bias
    assert all(p.device.type == "meta" for p in m.parameters())


def test_dead_zone_residual_adds_the_zero_codes_latents_and_matches_between_paths():
    """deadzone d: a weight with code 0 passes d * w (and d of its gradient); the codes and the
    other weights are unchanged, the fused matmul agrees with the plain one, and 0 is ternary."""
    torch.manual_seed(5)
    for group_size, clip in ((None, 0.0), (16, None), (16, 1.0)):
        kw = {"mode": "lsq", "group_size": group_size, "scale_clip": clip}
        fused = TernaryLinear(64, 8, fused=True, **kw)
        plain = TernaryLinear(64, 8, fused=False, **kw)
        with torch.no_grad():
            w = torch.randn(8, 64) * 0.5
            s = torch.rand(8, 1 if group_size is None else 4) + 0.5
            for m in (fused, plain):
                m.weight.copy_(w)
                m.scale.copy_(s)
        ternary = plain.quantized_weight().detach()
        zero = plain.export()[0] == 0
        assert zero.any() and (~zero).any()
        for m in (fused, plain):
            m.deadzone = 0.25
        qw = plain.quantized_weight().detach()
        torch.testing.assert_close(qw, ternary + 0.25 * w * zero, rtol=0, atol=1e-7)
        assert torch.equal(plain.export()[0], fused.export()[0])
        x = torch.randn(6, 64, requires_grad=True)
        g = torch.randn(6, 8)
        (fused(x) * g).sum().backward()
        x2 = x.detach().clone().requires_grad_(True)
        (plain(x2) * g).sum().backward()
        torch.testing.assert_close(fused.weight.grad, plain.weight.grad, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(fused.scale.grad, plain.scale.grad, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(x.grad, x2.grad, rtol=1e-5, atol=1e-6)
        # the residual's share of the weight gradient: d times the plain gradient, on the zeros only
        base = TernaryLinear(64, 8, fused=False, **kw)
        with torch.no_grad():
            base.weight.copy_(w)
            base.scale.copy_(s)
        x3 = x.detach().clone()
        (base(x3) * g).sum().backward()
        dense = g.t() @ x3  # d(loss)/d(effective weight)
        torch.testing.assert_close(plain.weight.grad - base.weight.grad, 0.25 * dense * zero, rtol=1e-4, atol=1e-5)
    with pytest.raises(ValueError):
        m = TernaryLinear(16, 4, mode="absmean", fused=False)
        m.deadzone = 0.1
        m.quantized_weight()
