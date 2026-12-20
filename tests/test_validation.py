"""Offline checks for the production architecture, data split and release tools."""

import json
from pathlib import Path

import pytest
import torch
import transformers

from scripts.kld_gate import parse_metrics, reference_path
from tg import train
from tg.data import _rows, _token_docs
from tg.model import find_decoder_layers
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
    assert ref != reference_path(text, base, ["-c", "256"])
    text.write_text("two")
    assert ref != reference_path(text, base, ["-c", "128"])
    with pytest.raises(ValueError, match="missing"):
        parse_metrics("Mean    KLD: 0.001")


def test_phase_config_and_local_override():
    for phase in ("pilot", "phase2", "phase3"):
        cfg = load_config(CONFIGS / f"{phase}.yaml", ["data.sources.0.path=./shards/*.jsonl"])
        assert cfg["data"]["sources"][0]["path"] == "./shards/*.jsonl"
        assert not cfg["quant"]["rotate_vo"]
        assert float(cfg["train"]["tokens"]) > 0
        assert cfg["run_name"] == ("pilot" if phase == "pilot" else "phase2")
