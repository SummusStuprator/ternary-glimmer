"""End to end on CPU: train a tiny model for a few steps, then export it."""

import json
import os

import pytest
import torch

transformers = pytest.importorskip("transformers")

HERE = os.path.dirname(__file__)
SMOKE = os.path.join(HERE, "..", "configs", "smoke.yaml")


@pytest.fixture()
def tiny_model(tmp_path):
    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(vocab_size=256, hidden_size=64, intermediate_size=128,
                                   num_hidden_layers=2, num_attention_heads=4,
                                   num_key_value_heads=2, head_dim=16, eos_token_id=0)
    path = tmp_path / "tiny"
    transformers.LlamaForCausalLM(cfg).save_pretrained(path)
    return str(path)


def test_train_and_export(tiny_model, tmp_path):
    from tg import export, train

    runs = tmp_path / "runs"
    train.main(["--config", SMOKE, "--override", f"model.teacher={tiny_model}",
                "--override", f"save.root={runs}"])
    run = runs / "smoke"
    pre = json.loads((run / "eval_preflight.json").read_text())
    assert pre["kl"] < 1e-3 and pre["top1"] > 0.95
    evals = sorted(run.glob("eval_step*.json"))
    assert len(evals) >= 2 and evals[0].name == "eval_step000000.json"
    assert (run / "ckpt" / "meta.json").exists()
    index = json.loads((run / "final" / "trained_index.json").read_text())
    assert len(index["ternary"]) == 2 * 7  # q k v o gate up down per layer

    out = tmp_path / "export"
    export.main(["--base", tiny_model, "--run", str(run), "--out", str(out)])
    assert json.loads((out / "ternary_info.json").read_text())["step"] == index["step"]
    assert not (out / "ternary_info.json.tmp").exists()
    model = transformers.AutoModelForCausalLM.from_pretrained(out, dtype=torch.float32)
    w = model.model.layers[0].mlp.down_proj.weight
    for row in w:
        vals = row.unique()
        nz = vals[vals != 0].abs()
        assert len(vals) <= 3 and torch.allclose(nz, nz[0].expand_as(nz), rtol=1e-2)
    assert torch.equal(model.model.embed_tokens.weight,
                       transformers.AutoModelForCausalLM.from_pretrained(tiny_model, dtype=torch.bfloat16)
                       .model.embed_tokens.weight.float())


def test_resume_continues(tiny_model, tmp_path):
    import shutil

    from tg import train

    runs = tmp_path / "runs"
    args = ["--config", SMOKE, "--override", f"model.teacher={tiny_model}", "--override", f"save.root={runs}"]
    train.main(args + ["--override", "train.tokens=512"])
    meta = json.loads((runs / "smoke" / "ckpt" / "meta.json").read_text())
    assert meta["step"] == 4
    assert meta["world_size"] == 1 and meta["tokens_per_step"] == 128
    # The scale init only shapes step 0, so changing it does not block a resume.
    train.main(args + ["--override", "quant.scale_init=absmean"])
    meta = json.loads((runs / "smoke" / "ckpt" / "meta.json").read_text())
    assert meta["step"] == 8
    metrics = [json.loads(line) for line in (runs / "smoke" / "metrics.jsonl").read_text().splitlines()]
    # Extending tokens from 512 (4 steps) to 1024 (8 steps) re-warms smoothly from the phase-end lr.
    assert metrics[3]["lr"] < metrics[4]["lr"] < metrics[5]["lr"]
    # Budget exhausted with up-to-date final/ exits without rewriting ckpt.
    train.main(args + ["--override", "train.tokens=2048", "--override", "budget.max_gpu_hours=1.0e-12"])
    assert json.loads((runs / "smoke" / "ckpt" / "meta.json").read_text()) == meta
    # Budget exhausted with missing final/ still writes final/ from the checkpoint.
    shutil.rmtree(runs / "smoke" / "final")
    train.main(args + ["--override", "train.tokens=2048", "--override", "budget.max_gpu_hours=1.0e-12"])
    assert json.loads((runs / "smoke" / "final" / "trained_index.json").read_text())["step"] == 8
    assert json.loads((runs / "smoke" / "ckpt" / "meta.json").read_text()) == meta
    with pytest.raises(ValueError, match="quant changed"):
        train.main(args + ["--override", "quant.mode=lsq"])


def test_train_persists_cursor_counters_and_final_eval(tiny_model, tmp_path, monkeypatch):
    from tg import train

    monkeypatch.setattr(train, "load_tokenizer", lambda cfg: None)  # rows are pretokenized
    shard = tmp_path / "train.jsonl"
    rows = [{"input_ids": [5] * 20}] * 40 + [{"input_ids": [1, 2, 3, 4]}] * 2000
    shard.write_text("".join(json.dumps(r) + "\n" for r in rows))
    runs = tmp_path / "runs"
    src = (f"data.sources=[{{type: jsonl, path: '{shard}', weight: 1.0, max_tokens: 10, shuffle_buffer: 0}}, "
           "{type: random, vocab: 256, eval_only: true}]")
    train.main(["--config", SMOKE, "--override", f"model.teacher={tiny_model}",
                "--override", f"save.root={runs}", "--override", src,
                "--override", "train.tokens=512"])
    run = runs / "smoke"
    meta = json.loads((run / "ckpt" / "meta.json").read_text())
    assert meta["data_cursors"].get("0"), "the per-rank data cursor is saved in checkpoint meta"
    assert meta["data_counters"]["0"].get("overlong") == 40, "band drops are counted per rank"
    metrics = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert metrics[-1].get("overlong") == 40, "counters are logged in the metrics record"
    index = json.loads((run / "final" / "trained_index.json").read_text())
    assert index["eval"]["tokens"] > 0, "save_final validates (every rank) before writing weights"
