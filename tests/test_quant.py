import torch
from torch import nn

from tg.quant import TernaryLinear, convert_linears, quant_disabled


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
