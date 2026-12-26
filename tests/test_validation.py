"""Offline checks for the production architecture, data split and release tools."""

import json
from pathlib import Path

import pytest
import torch
import transformers

from scripts.kld_gate import parse_metrics, reference_path
from tg import train
from tg.data import _rows, _token_docs
from tg.model import attention_kind, find_decoder_layers
from tg.quant import TernaryLinear
from tg.rotate import rotate_vo
from tg.utils import Dist, load_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_muse_training_and_rotation_guard(tmp_path):
    torch.manual_seed(9)
    cfg = transformers.MuseGlimmerConfig(
        text_config={"vocab_size": 256, "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2,
                     "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "sliding_window": 16,
                     "bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 0},
        vision_config={"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1, "num_attention_heads": 2},
        out_hidden_size=128, projector_hidden_size=64,
    )
    model = transformers.MuseGlimmerForConditionalGeneration(cfg).eval()
    name, layers = find_decoder_layers(model)
    assert name == "model.language_model.layers"
    before = layers[0].self_attn.v_proj.weight.detach().clone()
    assert rotate_vo(layers, head_dim=16, n_heads=4, n_kv_heads=2) == 0
    assert torch.equal(before, layers[0].self_attn.v_proj.weight)
    model.save_pretrained(tmp_path / "teacher")
    args = ["--config", str(CONFIGS / "smoke.yaml"), "--override", f"model.teacher={tmp_path / 'teacher'}",
            "--override", f"save.root={tmp_path}", "--override", "train.tokens=256"]
    with pytest.raises(ValueError, match="gated attention"):
        train.main(args)
    train.main(args + ["--override", "quant.rotate_vo=false", "--override", "quant.mode=lsq",
                       "--override", "loss.hidden_weight=0.5", "--override", "loss.hidden_layers=[1,2]"])
    index = json.loads((tmp_path / "smoke/final/trained_index.json").read_text())
    assert len(index["ternary"]) == 16 and not index["rotate_vo"]
    assert f"{name}.0.self_attn.gate_proj.weight" in index["ternary"]
    assert all(key.startswith(name) for key in index["weight_map"])


@pytest.mark.parametrize("mode", ["absmean", "lsq"])
def test_bf16_forward_matches_export(mode):
    torch.manual_seed(7)
    layer = TernaryLinear.from_linear(torch.nn.Linear(512, 16), mode=mode).bfloat16()
    codes, scale = layer.export()
    assert torch.equal(layer.quantized_weight(), (codes * scale).bfloat16())


def test_disjoint_conversations_across_ranks_and_epochs(tmp_path):
    path = tmp_path / "rows.jsonl"
    rows = [{"primary_id": str(i), "id": f"{i}_{j}", "input_ids": [1, i, 0]}
            for i in range(1, 200) for j in (0, 1)]
    src = {"type": "jsonl", "path": str(path), "holdout_mod": 5}
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    held = {r["primary_id"] for r in _rows(src, 0, 1, 5, True)}
    path.write_text("".join(json.dumps(row) + "\n" for row in reversed(rows)))
    seen = [{r["id"] for r in _rows(src, rank, 2, 10, False)} for rank in (0, 1)]
    assert held and not seen[0] & seen[1]
    assert seen[0] | seen[1] == {r["id"] for r in rows if r["primary_id"] not in held}
    assert all(len(doc) == 3 for doc in _token_docs(src, None, 0, 1, 5, True))


def test_empty_stream_and_evaluation_fail(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"unknown": 42}\n')
    src = {"type": "jsonl", "path": str(path)}
    with pytest.raises(ValueError, match="no usable training"):
        next(_token_docs(src, None, 0, 1, 0, False))
    cfg = {"data": {"sources": [src]}, "train": {"seq_len": 16}}
    with pytest.raises(ValueError, match="insufficient held-out"):
        train.evaluate(None, None, cfg, None, Dist())


def test_llama_cache_and_missing_metrics(tmp_path):
    text = tmp_path / "eval.txt"
    base = tmp_path / "base.gguf"
    text.write_text("one")
    base.write_bytes(b"fixture")
    ref = reference_path(text, base, ["-c", "128"])
    assert reference_path(text, base, [], "build 1") != reference_path(text, base, [], "build 2")
    assert ref != reference_path(text, base, ["-c", "256"])
    text.write_text("two")
    assert ref != reference_path(text, base, ["-c", "128"])
    with pytest.raises(ValueError, match="missing"):
        parse_metrics("Mean    KLD: 0.001")


def test_llama_metrics_parse_exponents_and_reject_bad_values():
    output = ("Mean PPL(Q) : 1.2e+2 ± 0.1\nMean PPL(base) : 19.5\nMean    KLD: 2e-5\n"
              "99.0%   KLD: 0.001\nSame top p: 88.125 ± 2.0 %\n")
    assert parse_metrics(output) == {"ppl": 120, "ppl_base": 19.5, "kl": 2e-5,
                                     "kl_p99": 0.001, "top1_pct": 88.125}
    for bad in ("1e9999", "120.0", "nan", "7..0"):
        with pytest.raises(ValueError):
            parse_metrics(output.replace("88.125", bad))


def test_resume_requires_same_global_tokens_per_step():
    old = load_config(CONFIGS / "phase2.yaml")
    shape = train._training_shape(load_config(CONFIGS / "phase3.yaml"))
    prior = {"tokens_per_step": 131072}
    train._check_resume_shape(prior, old, shape, world=8)
    with pytest.raises(ValueError, match="tokens per step changed"):
        train._check_resume_shape(prior, old, shape, world=4)
    # Legacy checkpoints retain the original per-rank check.
    with pytest.raises(ValueError, match="tokens per step changed"):
        train._check_resume_shape({}, old, (4096, 1, 2), world=8)


@pytest.mark.parametrize("override", ["train.tokens=0", "train.tokens=.nan", "train.seq_len=1",
                                      "train.micro_batch=0", "train.grad_accum=0", "loss.temperature=0",
                                      "train.log_every=0"])
def test_invalid_training_settings_fail_before_loading_model(override):
    with pytest.raises(ValueError, match="positive|requires"):
        train.main(["--config", str(CONFIGS / "smoke.yaml"), "--override", "model.teacher=unused",
                    "--override", override])


def test_phase_config_and_local_override():
    for phase in ("pilot", "phase2", "phase3"):
        cfg = load_config(CONFIGS / f"{phase}.yaml", ["data.sources.0.path=./shards/*.jsonl"])
        assert cfg["data"]["sources"][0]["path"] == "./shards/*.jsonl"
        assert not cfg["quant"]["rotate_vo"]
        assert float(cfg["train"]["tokens"]) > 0
        assert cfg["run_name"] == ("pilot" if phase == "pilot" else "phase2")
        assert int(cfg["loss"]["chunk_size"]) <= 512
        assert all("eval_weight" in s for s in cfg["data"]["sources"])


def test_lr_rewarm_and_eval_weights_and_special_strip(tmp_path):
    from tg.data import packed_batches, row_to_text

    cfg = {"train": {"lr": 2e-5, "min_lr_ratio": 0.1, "warmup_steps": 200}}
    end_p2 = train.lr_at(15257, 15258, cfg)
    rewarm = (15258, 200, end_p2)
    lrs = [train.lr_at(s, 76293, cfg, rewarm=rewarm) for s in range(15258, 15460)]
    assert lrs[0] < 2.5e-6 and lrs[0] < lrs[100] < lrs[199] < lrs[200]
    assert abs(lrs[200] - train.lr_at(15458, 76293, cfg)) < 1e-12

    a = tmp_path / "a.jsonl"
    b = tmp_path / "b.jsonl"
    a.write_text("".join(json.dumps({"input_ids": [11] * 20, "primary_id": f"a{i}"}) + "\n" for i in range(40)))
    b.write_text("".join(json.dumps({"input_ids": [22] * 20, "primary_id": f"b{i}"}) + "\n" for i in range(40)))
    srcs = [
        {"type": "jsonl", "path": str(a), "weight": 0.9, "eval_weight": 0.0, "holdout_mod": 2},
        {"type": "jsonl", "path": str(b), "weight": 0.1, "eval_weight": 1.0, "holdout_mod": 2},
    ]
    held = list(packed_batches(srcs, None, seq_len=16, batch_size=1, holdout=True, max_batches=5))
    assert held and all((x != 11).all() for x in held)

    class Tok:
        all_special_tokens = ("<|start|>", "<|eot|>")

        def decode(self, ids, skip_special_tokens=False):
            return "hello" if skip_special_tokens else "<|start|>hello<|eot|>"

        def apply_chat_template(self, msgs, tokenize=False):
            return "<|start|>" + msgs[0]["content"] + "<|eot|>"

    assert row_to_text({"input_ids": [1, 2]}, Tok(), {}, skip_special_tokens=True) == ("hello", True)
    assert row_to_text({"messages": [{"role": "user", "content": "hi"}]}, Tok(), {},
                       skip_special_tokens=True) == ("hi", True)


def test_eval_batches_cached_across_steps(monkeypatch, tmp_path):
    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(vocab_size=256, hidden_size=32, intermediate_size=64,
                                   num_hidden_layers=1, num_attention_heads=2,
                                   num_key_value_heads=2, head_dim=16, eos_token_id=0)
    model_dir = tmp_path / "tiny"
    transformers.LlamaForCausalLM(cfg).save_pretrained(model_dir)
    calls = 0
    orig = train.load_eval_batches

    def counting(*a, **kw):
        nonlocal calls
        calls += 1
        return orig(*a, **kw)

    monkeypatch.setattr(train, "load_eval_batches", counting)
    train.main(["--config", str(CONFIGS / "smoke.yaml"), "--override", f"model.teacher={model_dir}",
                "--override", f"save.root={tmp_path / 'runs'}", "--override", "eval.every=2",
                "--override", "train.tokens=512"])
    # Preflight + step 0 + step 2 + step 4 all reuse the single cached batch list.
    assert calls == 1


def test_utils_load_config_without_torch():
    import subprocess
    import sys

    code = (
        "import sys; from tg.utils import load_config; "
        "cfg = load_config('configs/pilot.yaml'); "
        "assert 'torch' not in sys.modules and cfg['run_name'] == 'pilot'"
    )
    subprocess.run([sys.executable, "-c", code], cwd=CONFIGS.parent, check=True)


def test_modal_override_split():
    pytest.importorskip("modal")
    from modal_app import _split_overrides as split

    assert split("train.seq_len=4096,train.grad_accum=4") == ["train.seq_len=4096", "train.grad_accum=4"]
    assert split("loss.hidden_layers=[13,26,39,52],train.lr=1e-5") == [
        "loss.hidden_layers=[13,26,39,52]", "train.lr=1e-5"
    ]
    assert split("strengths=low:0.5,high:0.5,tokens=3e7") == ["strengths=low:0.5,high:0.5", "tokens=3e7"]
    assert split("prompts=a||train,b||train,tokens=1e6") == ["prompts=a||train,b||train", "tokens=1e6"]


def _tiny_muse(seed=11):
    torch.manual_seed(seed)
    cfg = transformers.MuseGlimmerConfig(
        text_config={"vocab_size": 256, "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2,
                     "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "sliding_window": 16,
                     "layer_types": ["sliding_attention", "full_attention"],
                     "bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 0},
        vision_config={"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1, "num_attention_heads": 2},
        out_hidden_size=128, projector_hidden_size=64,
    )
    return transformers.MuseGlimmerForConditionalGeneration(cfg).eval()


@torch.no_grad()
def test_packed_documents_do_not_see_each_other():
    model = _tiny_muse()
    a, b = torch.randint(3, 256, (1, 7)), torch.randint(3, 256, (1, 9))
    ids = torch.cat([a, b], 1)
    pos = torch.cat([torch.arange(7), torch.arange(9)]).unsqueeze(0)
    alone = train._forward(model, b, None).logits
    packed = train._forward(model, ids, None, pos).logits[:, 7:]
    assert torch.allclose(packed, alone, atol=1e-5), "attention must stop at the document boundary"
    leaked = train._forward(model, ids, None).logits[:, 7:]
    assert not torch.allclose(leaked, alone, atol=1e-3), "without positions the second document sees the first"


def test_excluded_linears_train_in_full_precision(tmp_path):
    model = _tiny_muse()
    name, layers = find_decoder_layers(model)
    assert [attention_kind(x) for x in layers] == ["local", "global"]
    model.save_pretrained(tmp_path / "teacher")
    train.main(["--config", str(CONFIGS / "smoke.yaml"), "--override", f"model.teacher={tmp_path / 'teacher'}",
                "--override", f"save.root={tmp_path}", "--override", "train.tokens=256",
                "--override", "quant.rotate_vo=false",
                "--override", "quant.exclude=[global.self_attn.k_proj,0.mlp.down_proj]"])
    index = json.loads((tmp_path / "smoke/final/trained_index.json").read_text())
    kept = {f"{name}.1.self_attn.k_proj.weight", f"{name}.0.mlp.down_proj.weight"}
    assert len(index["ternary"]) == 14 and not kept & set(index["ternary"])
    assert kept <= set(index["weight_map"]), "excluded linears are saved because they train"


def test_cross_document_and_padding_loss_masking():
    from tg import losses

    torch.manual_seed(13)
    s = torch.randn(1, 8, 16, requires_grad=True)
    t = torch.randn(1, 8, 16)
    pos = torch.tensor([[0, 1, 2, 0, 1, 2, 0, 0]])
    mask = torch.tensor([[True, True, True, True, True, True, False, False]])
    ids_a = torch.tensor([[4, 5, 2, 7, 8, 2, 0, 0]])
    ids_b = torch.tensor([[4, 5, 2, 11, 8, 2, 9, 12]])  # changes doc-2 start (cross-boundary target) and pad

    st_a = losses.agreement_stats(s.detach(), t, ids_a, pos=pos, mask=mask)
    st_b = losses.agreement_stats(s.detach(), t, ids_b, pos=pos, mask=mask)
    assert st_a["n"] == 5 and st_a["n_nll"] == 4  # 5 real shifted slots, 4 intra-document pairs
    alone = losses.agreement_stats(s[:, :6], t[:, :6], ids_a[:, :6], pos=pos[:, :6])
    assert st_a == pytest.approx(alone)
    assert st_a["nll_s"] == pytest.approx(st_b["nll_s"], abs=1e-6)
    assert st_a["nll_t"] == pytest.approx(st_b["nll_t"], abs=1e-6)

    ce_a = losses.next_token_ce(s, ids_a, pos=pos, mask=mask)
    ce_b = losses.next_token_ce(s, ids_b, pos=pos, mask=mask)
    assert ce_a.item() == pytest.approx(ce_b.item(), abs=1e-6)

    # Perturbing logits at padded positions must not change kd_kl.
    s_pad = s.detach().clone()
    s_pad[:, 6:] += 50.0
    assert losses.kd_kl(s.detach(), t, mask=mask).item() == pytest.approx(
        losses.kd_kl(s_pad, t, mask=mask).item(), abs=1e-6)


def test_exclude_validation_and_legacy_quant_resume(tmp_path):
    model = _tiny_muse()
    model.save_pretrained(tmp_path / "teacher")
    base_cfg = {"model": {"teacher": str(tmp_path / "teacher")},
                "quant": {"mode": "lsq", "scale_init": "fitted", "rotate_vo": False}}
    with pytest.raises(ValueError, match="list of dotted"):
        from tg.model import build
        build(str(tmp_path / "teacher"), {**base_cfg, "quant": {**base_cfg["quant"], "exclude": "k_proj"}},
              Dist(), student=True)
    with pytest.raises(ValueError, match="matched no decoder"):
        from tg.model import build
        build(str(tmp_path / "teacher"), {**base_cfg, "quant": {**base_cfg["quant"], "exclude": ["no_such_proj"]}},
              Dist(), student=True)
    # Resuming compares only settings that change the trained model: the scale
    # init is overwritten by the checkpoint, and train_excluded is moot
    # without exclusions. Old runs with exclusions kept those linears frozen.
    norm = train._norm_quant
    assert norm({"mode": "lsq"}) == norm({"mode": "lsq", "scale_init": "fitted", "train_excluded": True,
                                          "exclude": []}) == {"mode": "lsq"}
    assert norm({"mode": "lsq", "exclude": ["global.self_attn.k_proj"]}) == {
        "mode": "lsq", "exclude": ["global.self_attn.k_proj"], "train_excluded": False}
    assert norm({"exclude": ["x"]}) != norm({"exclude": ["x"], "train_excluded": True})


def test_prefetch_preserves_order_and_reraises_producer_errors():
    assert list(train._prefetch(iter([1, 2, 3]), 2)) == [1, 2, 3]
    assert list(train._prefetch(range(5), 1)) == list(range(5))

    def bad():
        yield 1
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        list(train._prefetch(bad(), 2))


def test_hidden_weight_anneals_linearly_to_zero():
    assert train.hidden_weight_at(0, 100, 2.0, 0.6) == 2.0
    assert train.hidden_weight_at(30, 100, 2.0, 0.6) == 1.0
    assert train.hidden_weight_at(60, 100, 2.0, 0.6) == 0.0
    assert train.hidden_weight_at(90, 100, 2.0, 0.6) == 0.0
    assert train.hidden_weight_at(50, 100, 0.0, 0.6) == 0.0
    with pytest.raises(ValueError, match="hidden_anneal_frac"):
        train.main(["--config", str(CONFIGS / "smoke.yaml"), "--override", "model.teacher=unused",
                    "--override", "loss.hidden_weight=1.0", "--override", "loss.hidden_layers=[0]",
                    "--override", "loss.hidden_anneal_frac=0"])


def test_base_config_has_t1_keys():
    cfg = load_config(CONFIGS / "base.yaml")
    assert cfg["quant"]["group_size"] == 256
    assert cfg["quant"]["ste_window"] == 1.5
    assert cfg["quant"]["exclude"] == ["k_proj", "v_proj"]
    assert cfg["train"]["attention"] == "auto"


def test_modal_forwarded_keys():
    pytest.importorskip("modal")
    import modal_app

    cfg = load_config(CONFIGS / "base.yaml")
    keys = modal_app._forwarded_keys(cfg)
    assert "quant.group_size=256" in keys
    assert "quant.ste_window=1.5" in keys
    assert "train.attention=auto" in keys
    assert modal_app._forwarded_keys({}) == []
