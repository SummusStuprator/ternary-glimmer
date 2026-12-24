"""Varlen attention: cu_seq_lens construction on CPU and a CUDA-only parity
test against the dense-mask path."""

import itertools
import json

import pytest
import torch

transformers = pytest.importorskip("transformers")

from tg.attention import cu_seqlens_from_positions, register_varlen, resolve_attention
from tg.data import packed_batches


def test_cu_seqlens_from_positions():
    pos = torch.tensor([[0, 1, 2, 0, 1, 0, 2, 3, 4, 0]])
    cu, max_len = cu_seqlens_from_positions(pos)
    assert cu.dtype == torch.int32
    assert cu.tolist() == [0, 3, 5, 6, 9, 10], "every restart (incl. each pad at pos 0) starts a segment"
    assert max_len == 3
    cu, max_len = cu_seqlens_from_positions(torch.arange(7).reshape(1, -1))
    assert cu.tolist() == [0, 7] and max_len == 7
    with pytest.raises(ValueError, match="empty"):
        cu_seqlens_from_positions(torch.zeros(1, 0, dtype=torch.long))


def test_packed_batches_varlen_flattens_and_precomputes(tmp_path):
    path = tmp_path / "docs.jsonl"
    rows = [{"input_ids": [1, 2, 3, 4, 5]}, {"input_ids": [6, 7]}, {"input_ids": [8, 9, 10]}]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    src = [{"type": "jsonl", "path": str(path), "weight": 1.0}]
    batch = next(packed_batches(src, None, seq_len=8, batch_size=2, pack_bins=1,
                                positions=True, return_mask=True, varlen=True))
    ids, pos, mask, cu_q, cu_k, max_q, max_k = batch
    assert ids.shape == pos.shape == mask.shape == (1, 16), "the batch is flattened to batch size 1"
    # reference cu_seq_lens: a boundary wherever pos restarts (incl. every pad at pos 0)
    p = pos[0].tolist()
    starts = [0] + [i for i in range(1, len(p)) if p[i] != p[i - 1] + 1] + [len(p)]
    assert cu_q.dtype == torch.int32 and cu_q.tolist() == starts
    assert torch.equal(cu_q, cu_k)
    assert max_q == max_k == max(b - a for a, b in itertools.pairwise(starts))
    assert mask.dtype == torch.bool and not mask[0].all(), "right-padded rows carry False in the mask"
    # the default path is unchanged
    ids2, _pos2, _mask2 = next(packed_batches(src, None, seq_len=8, batch_size=2, pack_bins=1,
                                              positions=True, return_mask=True))
    assert ids2.shape == (2, 8) and torch.equal(ids2.reshape(1, -1), ids)


def test_resolve_attention():
    assert resolve_attention("auto", "cpu") == "sdpa", "auto falls back to dense SDPA on CPU"
    assert resolve_attention(None, torch.device("cpu")) == "sdpa"
    assert resolve_attention("auto", torch.device("cuda")) == "varlen"
    assert resolve_attention("sdpa", "cpu") == "sdpa"
    assert resolve_attention("varlen", torch.device("cuda:0")) == "varlen"
    with pytest.raises(ValueError, match="CUDA"):
        resolve_attention("varlen", "cpu")
    with pytest.raises(ValueError, match="auto\\|varlen\\|sdpa"):
        resolve_attention("flash", "cpu")


def test_varlen_registers_with_transformers():
    register_varlen()
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    assert "varlen" in ALL_ATTENTION_FUNCTIONS.valid_keys()
    assert ALL_ATTENTION_FUNCTIONS.get_interface("varlen", None) is not None


def _tiny_muse():
    torch.manual_seed(3)
    cfg = transformers.MuseGlimmerConfig(
        text_config={"vocab_size": 256, "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2,
                     "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "sliding_window": 8,
                     "layer_types": ["sliding_attention", "full_attention"],
                     "bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 0},
        vision_config={"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1, "num_attention_heads": 2},
        out_hidden_size=128, projector_hidden_size=64,
    )
    return transformers.MuseGlimmerForConditionalGeneration(cfg).eval()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="varlen kernels are CUDA-only")
def test_varlen_matches_dense_sdpa_on_cuda(tmp_path):
    from tg.model import text_config

    register_varlen()
    path = tmp_path / "docs.jsonl"
    rows = [{"input_ids": [11, 12, 13, 14, 15]}, {"input_ids": [16, 17]}, {"input_ids": [18, 19, 20]}]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    src = [{"type": "jsonl", "path": str(path), "weight": 1.0}]
    batch = next(packed_batches(src, None, seq_len=8, batch_size=2, pack_bins=1,
                                positions=True, return_mask=True, varlen=True))
    ids, pos, _mask, cu_q, cu_k, max_q, max_k = batch
    device = torch.device("cuda")
    ids, pos = ids.to(device), pos.to(device)
    cu_q, cu_k = cu_q.to(device), cu_k.to(device)
    vkw = {"cu_seq_lens_q": cu_q, "cu_seq_lens_k": cu_k, "max_length_q": max_q, "max_length_k": max_k}
    dense_ids, dense_pos = ids.reshape(2, 8), pos.reshape(2, 8)

    model = _tiny_muse().to(device)
    text_config(model.config)._attn_implementation = "sdpa"
    g = torch.randn(2, 8, 256, device=device)
    dense_out = model(input_ids=dense_ids, position_ids=dense_pos, use_cache=False).logits
    (dense_out * g).sum().backward()
    dense_grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}

    model.zero_grad(set_to_none=True)
    text_config(model.config)._attn_implementation = "varlen"
    var_out = model(input_ids=ids, position_ids=pos, use_cache=False, **vkw).logits
    assert var_out.shape == (1, 16, 256)
    # The flash kernel computes in bf16 (fp32 inputs are cast), so element-wise fp32 tolerances do not
    # apply. A wrong mask or position gives errors of order one; bf16 attention gives about a percent.
    def rel(a, b):
        return ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12)).item()

    out_err = rel(var_out.reshape(2, 8, 256), dense_out)
    (var_out.reshape(2, 8, 256) * g).sum().backward()
    grads = [(n, p.grad) for n, p in model.named_parameters() if p.grad is not None]
    assert {n for n, _ in grads} == set(dense_grads)
    grad_err = rel(torch.cat([gr.flatten() for _, gr in grads]), torch.cat([dense_grads[n].flatten() for n, _ in grads]))
    print(f"varlen vs dense: logits {out_err:.4f}, gradients {grad_err:.4f}")
    assert out_err < 3e-2 and grad_err < 6e-2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_varlen_plain_call_matches_sdpa(dtype):
    from tg.attention import varlen_attention_forward
    torch.manual_seed(0)
    b, hq, hk, s, d, window = 2, 4, 2, 24, 32, 6
    q, k, v = (torch.randn(b, h, s, d, device="cuda", dtype=dtype) for h in (hq, hk, hk))
    i = torch.arange(s, device="cuda")
    for sliding in (None, window):
        allowed = i[:, None] >= i[None, :]
        if sliding:
            allowed &= (i[:, None] - i[None, :]) < sliding
        ref = torch.nn.functional.scaled_dot_product_attention(
            q.float(), k.float().repeat_interleave(hq // hk, 1), v.float().repeat_interleave(hq // hk, 1),
            attn_mask=allowed, scale=d ** -0.5)
        out, _ = varlen_attention_forward(None, q, k, v, None, scaling=d ** -0.5, sliding_window=sliding)
        # transformers' attention functions return [B, S, H, D]
        assert out.dtype == dtype and out.shape == (b, s, hq, d)
        assert torch.allclose(out.float(), ref.transpose(1, 2), atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_varlen_handles_head_major_inputs():
    # q/k/v as the model hands them over after RoPE: contiguous in [1, H, S, D], so the
    # [S, H, D] view is strided; two packed documents must not see each other
    from tg.attention import varlen_attention_forward
    torch.manual_seed(1)
    h, hk, s, d = 4, 2, 10, 16
    q, k, v = (torch.randn(1, n, s, d, device="cuda", dtype=torch.bfloat16) for n in (h, hk, hk))
    cu = torch.tensor([0, 4, 10], dtype=torch.int32, device="cuda")
    out, _ = varlen_attention_forward(None, q, k, v, None, scaling=d ** -0.5, cu_seq_lens_q=cu,
                                      cu_seq_lens_k=cu, max_length_q=6, max_length_k=6)
    for a, b in ((0, 4), (4, 10)):
        ref = torch.nn.functional.scaled_dot_product_attention(
            q[:, :, a:b].float(), k[:, :, a:b].float().repeat_interleave(h // hk, 1),
            v[:, :, a:b].float().repeat_interleave(h // hk, 1), is_causal=True, scale=d ** -0.5)
        assert torch.allclose(out[:, a:b].float(), ref.transpose(1, 2), atol=2e-2, rtol=2e-2), (a, b)
