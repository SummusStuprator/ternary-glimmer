"""Chunked LM head and attention loss against the model's own computation."""

import json
from pathlib import Path

import pytest
import torch
import transformers

from tg import losses, train
from tg.capture import Capture
from tg.model import find_decoder_layers
from tg.quant import TernaryLinear, convert_linears, quant_disabled

CONFIGS = Path(__file__).resolve().parent.parent / "configs"


def _muse(seed=5, **text):
    torch.manual_seed(seed)
    cfg = transformers.MuseGlimmerConfig(
        text_config={"vocab_size": 256, "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2,
                     "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "sliding_window": 16,
                     "layer_types": ["sliding_attention", "full_attention"],
                     "bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 0, **text},
        vision_config={"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1, "num_attention_heads": 2},
        out_hidden_size=128, projector_hidden_size=64,
    )
    model = transformers.MuseGlimmerForConditionalGeneration(cfg)
    with torch.no_grad():  # a head large enough that the softcap saturates
        model.lm_head.weight.normal_(0, 1.0)
    return model.eval()


# A small cap and a large multiplier put the tanh well into its curved range.
SOFT = {"final_logit_softcapping": 2.0, "output_multiplier": 3.0}


def test_kd_kl_and_ce_do_not_sync_in_the_hot_path(monkeypatch):
    """The token denominators stay on device: no .item() host sync per loss."""
    torch.manual_seed(7)
    s = torch.randn(4, 6, 32, requires_grad=True)
    t = torch.randn(4, 6, 32)
    ids = torch.randint(0, 32, (4, 6))
    pos = torch.arange(6).repeat(4, 1)
    mask = torch.ones(4, 6, dtype=torch.bool)
    ref_kl = losses.kd_kl(s.detach(), t, 1.3, chunk=7, mask=mask)
    ref_ce = losses.next_token_ce(s.detach(), ids, chunk=7, pos=pos, mask=mask)

    def no_item(self):
        raise AssertionError("host sync (.item()) in the loss hot path")

    monkeypatch.setattr(torch.Tensor, "item", no_item)
    kl = losses.kd_kl(s, t, 1.3, chunk=7, mask=mask)
    kl.backward()
    ce = losses.next_token_ce(s, ids, chunk=7, pos=pos, mask=mask)
    ce.backward()
    monkeypatch.undo()
    torch.testing.assert_close(kl.detach(), ref_kl)
    torch.testing.assert_close(ce.detach(), ref_ce)


def test_chunked_head_matches_model_logits_and_gradients():
    student, teacher = _muse(1, **SOFT), _muse(2, **SOFT)
    ids = torch.randint(3, 256, (2, 24))
    pos = torch.cat([torch.arange(10), torch.arange(14)]).repeat(2, 1)
    mask = torch.ones_like(ids, dtype=torch.bool)
    mask[1, -5:] = False

    full_s = train._forward(student, ids, None, pos).logits
    with torch.no_grad():
        full_t = train._forward(teacher, ids, None, pos).logits
    assert full_s.abs().max() > 1.5, "softcap must be active for the test to mean anything"
    ref_kl = losses.kd_kl(full_s, full_t, 1.3, chunk=7, mask=mask)
    ref_ce = losses.next_token_ce(full_s, ids, chunk=7, pos=pos, mask=mask)
    ref_grads = torch.autograd.grad(ref_kl + ref_ce, [p for p in student.parameters() if p.requires_grad],
                                    allow_unused=True)

    s_cap, t_cap = Capture(student, final=True), Capture(teacher, final=True)
    s_head, t_head = train.output_head(student), train.output_head(teacher)
    out = train._forward(student, ids, None, pos, s_cap)
    assert out.logits.shape[1] == 1, "the model itself builds logits for the last position only"
    with torch.no_grad():
        train._forward(teacher, ids, None, pos, t_cap)
    hs, ht = s_cap.values["final"], t_cap.values["final"]
    torch.testing.assert_close(s_head(hs), full_s, rtol=0, atol=1e-5)
    kl = losses.kd_kl(hs, ht, 1.3, chunk=7, mask=mask, s_head=s_head, t_head=t_head)
    ce = losses.next_token_ce(hs, ids, chunk=7, pos=pos, mask=mask, head=s_head)
    torch.testing.assert_close(kl, ref_kl, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(ce, ref_ce, rtol=1e-5, atol=1e-6)
    grads = torch.autograd.grad(kl + ce, [p for p in student.parameters() if p.requires_grad], allow_unused=True)
    names = [n for n, p in student.named_parameters() if p.requires_grad]
    for name, a, b in zip(names, grads, ref_grads, strict=True):
        if name.startswith("lm_head"):
            continue  # the chunked head is frozen by design (as in training)
        if a is None or b is None:
            assert a is None and b is None, name
            continue
        assert (a - b).abs().max() <= 1e-5 * b.abs().max() + 1e-7, name  # summation order only

    stats_ref = losses.agreement_stats(full_s.detach(), full_t, ids, chunk=7, pos=pos, mask=mask)
    stats = losses.agreement_stats(hs.detach(), ht, ids, chunk=7, pos=pos, mask=mask, s_head=s_head, t_head=t_head)
    for k in stats_ref:
        assert stats[k] == pytest.approx(stats_ref[k], rel=1e-5, abs=1e-6), k
    assert train.chunked_head(student, s_cap, torch.device("cpu"), head=s_head) is s_head


def test_chunked_head_refuses_a_wrong_head():
    model = _muse(3, **SOFT)
    cap = Capture(model, final=True)
    head = train.output_head(model)
    head.softcap = None  # forget the softcap
    with pytest.raises(ValueError, match="differs"):
        train.chunked_head(model, cap, torch.device("cpu"), head=head)


def test_attention_capture_reads_the_global_layer_once():
    model = _muse(4)
    _, layers = find_decoder_layers(model)
    assert train.attention_layers(model, "global") == [1]
    cap = Capture(model, attn_layers=[1])
    seen = []
    layers[1].self_attn.qk_norm.register_forward_hook(lambda m, i, o: seen.append(o))
    ids = torch.randint(3, 256, (1, 12))
    train._forward(model, ids, None, None, cap)
    (q, k, o), = cap.attention([1])
    assert q.shape == (1, 4, 12, 16) and k.shape == (1, 2, 12, 16) and o.shape == (1, 12, 64)
    assert q is seen[0] and k is seen[1], "queries are normalised first, keys second"
    assert torch.allclose(q.pow(2).mean(-1), torch.ones(()), atol=1e-3), "captured after qk_norm"
    with cap.no_attention():
        train._forward(model, ids, None, None, cap)
    assert ("q", 1) not in cap.values


def test_attention_loss_is_zero_for_the_teacher_and_trains_q_and_k():
    teacher, student = _muse(6), _muse(6)
    _, layers = find_decoder_layers(student)
    for i, layer in enumerate(layers):
        convert_linears(layer, mode="lsq", prefixes=(f"{i}.",))
    ids = torch.randint(3, 256, (2, 16))
    mask = torch.ones_like(ids, dtype=torch.bool)
    t_cap, s_cap = Capture(teacher, attn_layers=[1]), Capture(student, attn_layers=[1])
    with torch.no_grad():
        train._forward(teacher, ids, None, None, t_cap)
        with quant_disabled(student):
            train._forward(student, ids, None, None, s_cap)
    same = losses.attention_cosine(s_cap.attention([1]), t_cap.attention([1]), mask=mask)
    assert same.item() == pytest.approx(0, abs=1e-5)
    train._forward(student, ids, None, None, s_cap)
    loss = losses.attention_cosine(s_cap.attention([1]), t_cap.attention([1]), mask=mask)
    assert loss.item() > 1e-3
    loss.backward()
    attn = layers[1].self_attn
    assert isinstance(attn.k_proj, TernaryLinear) and attn.k_proj.weight.grad.abs().sum() > 0
    assert attn.q_proj.weight.grad.abs().sum() > 0 and attn.o_proj.weight.grad is None


def test_training_runs_with_chunked_head_and_attention_loss(tmp_path):
    model = _muse(7)
    model.save_pretrained(tmp_path / "teacher")
    train.main(["--config", str(CONFIGS / "smoke.yaml"), "--override", f"model.teacher={tmp_path / 'teacher'}",
                "--override", f"save.root={tmp_path}", "--override", "train.tokens=256",
                "--override", "quant.rotate_vo=false", "--override", "loss.attn_weight=0.5",
                "--override", "loss.ce_weight=0.1", "--override", "loss.hidden_weight=0.5",
                "--override", "loss.hidden_layers=[1,2]"])
    rows = [json.loads(x) for x in (tmp_path / "smoke/metrics.jsonl").read_text().splitlines()]
    assert rows and all(r["attn"] >= 0 and r["hid"] > 0 for r in rows)
    assert (tmp_path / "smoke/final/trained_index.json").exists()


def test_quant_disabled_matches_layer_kinds():
    model = _muse(8)
    _, layers = find_decoder_layers(model)
    for i, layer in enumerate(layers):
        convert_linears(layer, mode="lsq", prefixes=(f"{i}.", ("local." if i == 0 else "global.")))
    k0, k1 = layers[0].self_attn.k_proj, layers[1].self_attn.k_proj
    with quant_disabled(model, match="global.self_attn.k_proj"):
        assert not k1.quant_enabled and k0.quant_enabled
    with quant_disabled(model, match="0.self_attn.*"):
        assert not k0.quant_enabled and k1.quant_enabled
    assert k0.quant_enabled and k1.quant_enabled


def test_token_schedules_become_steps():
    cfg = {"train": {"warmup_tokens": 6.5e6}, "eval": {"every_tokens": 2.6e7},
           "save": {"every": 7, "every_tokens": 1e9}}
    train.resolve_token_schedule(cfg, 131072)
    assert cfg["train"]["warmup_steps"] == 50 and cfg["eval"]["every"] == 198
    assert cfg["save"]["every"] == 7, "a setting given in steps wins"
    assert "resume_warmup_steps" not in cfg["train"]
    off = {"eval": {"every_tokens": 0}}
    train.resolve_token_schedule(off, 131072)
    assert off["eval"]["every"] == 0
    with pytest.raises(ValueError, match="nonnegative"):
        train.resolve_token_schedule({"save": {"every_tokens": -1}}, 131072)


def test_two_process_fsdp_chunked_head_matches_full_logits(tmp_path):
    """FSDP on CPU (gloo): the chunked head gathers its unit once, closes every
    backward pass, and gives the same first step as full logits."""
    import os
    import subprocess
    import sys

    model = _muse(9, **SOFT)
    model.save_pretrained(tmp_path / "teacher")
    root = Path(__file__).resolve().parent.parent
    env = {**os.environ, "USE_LIBUV": "0", "CUDA_VISIBLE_DEVICES": ""}
    first = {}
    for chunked in ("true", "false"):
        runs = tmp_path / f"runs-{chunked}"
        r = subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2",
                            "-m", "tg.train", "--config", "configs/smoke.yaml",
                            "--override", f"model.teacher={tmp_path / 'teacher'}", "--override", f"save.root={runs}",
                            "--override", "train.tokens=512", "--override", "quant.rotate_vo=false",
                            "--override", "quant.mode=lsq", "--override", "loss.ce_weight=0.1",
                            "--override", "loss.attn_weight=0.5", "--override", f"loss.chunked_head={chunked}"],
                            cwd=root, env=env, check=True, capture_output=True, text=True)
        assert (runs / "smoke/final/trained_index.json").exists(), "checkpoint and export need idle FSDP units"
        if chunked == "true":
            assert "chunked LM head in bfloat16, one copy for student and teacher" in r.stdout
        first[chunked] = json.loads((runs / "smoke/metrics.jsonl").read_text().splitlines()[0])
    for key in ("loss", "kl", "ce", "attn"):
        assert first["true"][key] == pytest.approx(first["false"][key], rel=1e-4), key
    # Under FSDP the frozen head is stored in bf16 and the rest computes in
    # bf16, so the two paths differ by bf16 rounding (about 3e-3 per element
    # of the hidden-state gradient), which moves this toy model's gradient norm
    # by up to a few tenths of a percent. Exactness is checked in fp32 by
    # test_chunked_head_matches_model_logits_and_gradients.
    assert first["true"]["grad_norm"] == pytest.approx(first["false"]["grad_norm"], rel=1e-2)
