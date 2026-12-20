import pytest
import torch

from tg.rotate import hadamard, rotate_vo

transformers = pytest.importorskip("transformers")


def test_hadamard_is_orthogonal():
    h = hadamard(128, seed=5)
    assert torch.allclose(h @ h.T, torch.eye(128, dtype=h.dtype), atol=1e-12)


def _tiny(kind: str):
    common = {"vocab_size": 128, "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2,
              "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16}
    if kind == "llama":
        cfg = transformers.LlamaConfig(**common)
        return transformers.LlamaForCausalLM(cfg)
    # Gemma 2 has post-attention and post-FFN norms, like Muse Glimmer.
    cfg = transformers.Gemma2Config(**common, sliding_window=8, query_pre_attn_scalar=16)
    return transformers.Gemma2ForCausalLM(cfg)


@pytest.mark.parametrize("kind", ["llama", "gemma2"])
def test_rotation_preserves_outputs(kind):
    torch.manual_seed(0)
    model = _tiny(kind).float().eval()
    ids = torch.randint(0, 128, (2, 24))
    with torch.no_grad():
        before = model(input_ids=ids).logits
        n = rotate_vo(model.model.layers, head_dim=16, n_heads=4, n_kv_heads=2, seed=3)
        after = model(input_ids=ids).logits
    assert n == 2
    assert torch.allclose(before, after, atol=1e-4), (before - after).abs().max()
