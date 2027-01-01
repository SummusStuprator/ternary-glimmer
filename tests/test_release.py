"""Exercise the actual D trainer on a tiny Muse model and an isolated export."""

import json
from pathlib import Path

import pytest
import yaml

from tests.test_cluster import cluster_cfg, make_tiny, write_rows
from tests.test_long import write_long
from tg import blockap, e2eqp


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("release-muse"))
    return path, make_tiny(path)


def test_paired_release(tiny, tmp_path, monkeypatch):
    teacher, _ = tiny
    write_rows(tmp_path / "rows-0.jsonl", n=120)
    write_long(tmp_path / "docs.jsonl", n=8, length=80, holdout=(0, 1))
    path = Path(cluster_cfg(tmp_path, teacher, epochs=1))
    cfg = yaml.safe_load(path.read_text())
    src = tmp_path / "state"
    out = tmp_path / "scores"
    out.mkdir()
    monkeypatch.setenv("KRATER_OUTPUT_DIR", str(out))
    cfg["paths"]["pipeline"] = str(src)
    cfg["e2eqp"] = {
        "data": str(tmp_path / "rows*.jsonl"),
        "holdout_every": 3,
        "eval_rows": 8,
        "long_data": str(tmp_path / "docs.jsonl"),
        "long_share": 0.5,
        "long_max_len": 80,
        "micro_tokens": 128,
        "chunk_tokens": 320,
        "max_len": 64,
        "require_budget": True,
        "log_every": 1,
        "lr": 1e-4,
    }
    cfg["polish"] = {"tokens": 900, "train_kv": True, "lr_kv": 1e-4}
    path.write_text(yaml.safe_dump(cfg))
    assert blockap.main(["--config", str(path)]) == 0
    import torch

    from tg.stream import Stack

    stack = Stack(teacher, "cpu", dtype=torch.float32)
    torch.save({"weight": stack.norm.weight.detach().cpu()}, src / "final_norm.pt")
    (src / "pipeline_meta.json").write_text(json.dumps({"gathered": True, "step": 42, "stream_key": "trial"}))
    args = ["--config", str(path), "--polish", "--release-eval", "42"]
    with pytest.raises(SystemExit, match="wrong Stage C"):
        e2eqp.main([*args[:-1], "43", "--eval-only"])
    assert e2eqp.main([*args, "--qualify"]) == 0
    assert json.loads((out / "qualification.json").read_text())["positions"] >= 900
    assert not list((src / "polish").glob("*.pt"))
    assert e2eqp.main([*args, "--eval-only"]) == 0
    c = json.loads((out / "release_eval.json").read_text())
    assert e2eqp.main(args) == 0
    d = json.loads((out / "release_eval.json").read_text())
    assert (c["stage"], d["stage"]) == ("C", "D")
    assert c["parent_weights"] == d["parent_weights"]
    assert c["trained_positions"] == 0 and d["trained_positions"] >= 900
    for length in ("4096", "16384"):
        assert c["reports"][length]["panels"] == d["reports"][length]["panels"]
    assert c["reports"]["16384"]["panels"]["documents"]["rows"] == 2
    assert "long" not in d["reports"]["4096"]["scores"]
    assert d["reports"]["16384"]["scores"]["long"]["0K-4K"]["tokens"] > 0
    with pytest.raises(SystemExit, match="fresh output"):
        e2eqp.main([*args, "--eval-only"])
    with pytest.raises(SystemExit, match="cursor settings"):
        e2eqp.main([*args, "--set", "polish.tokens=1800"])


def test_streaming_matches_original_export(tiny, tmp_path, monkeypatch):
    import torch
    from transformers.models.muse_glimmer import modeling_muse_glimmer as muse

    from scripts import cluster_export
    from tg.stream import TeacherWeights

    teacher, _ = tiny
    write_rows(tmp_path / "rows-0.jsonl")
    cfg = cluster_cfg(tmp_path, teacher, epochs=1)
    assert blockap.main(["--config", cfg]) == 0
    src = tmp_path / "state"
    torch.save({"weight": torch.ones(64)}, src / "final_norm.pt")
    (src / "pipeline_meta.json").write_text(json.dumps({"step": 42, "gathered": True}))
    original, direct = tmp_path / "original", tmp_path / "direct"
    args = ["--teacher", teacher, "--state", str(src), "--out"]
    # The synthetic fixture has no processor files. Only stub the unrelated media processor.
    from unittest.mock import Mock

    monkeypatch.setattr("transformers.AutoProcessor.from_pretrained", Mock())
    assert cluster_export.main([*args, str(original)]) == 0
    assert cluster_export.main([*args, str(direct), "--stream"]) == 0
    a, b = TeacherWeights(str(original)), TeacherWeights(str(direct))
    assert a.where.keys() == b.where.keys()
    for k in a.where:
        assert torch.equal(a.get(k), b.get(k)), k
    info = json.loads((direct / "ternary_info.json").read_text())
    assert info["step"] == 42 and "base" not in info
    _, info = muse.MuseGlimmerForConditionalGeneration.from_pretrained(direct, output_loading_info=True)
    assert not info["missing_keys"] and not info["unexpected_keys"]
    with pytest.raises(FileExistsError):
        cluster_export.main([*args, str(direct), "--stream"])
    first = src / "layer_000.pt"
    layer = torch.load(first, weights_only=True)
    layer["self_attn.q_proj.codes"].fill_(255)
    torch.save(layer, first)
    with pytest.raises(SystemExit, match="invalid packed"):
        cluster_export.main([*args, str(tmp_path / "bad"), "--stream"])
    assert (tmp_path / "bad" / "ternary_info.json.tmp").exists()


def test_behavior_suite():
    from scripts.behavior_eval import score, suite

    assert suite() == suite() and len(suite()) == 80
    for case in suite():
        if case["kind"] == "json":
            assert score(case, json.dumps(case["expected"]))
            assert not score(case, '{"name":"foo","name":"reserve"}')
        elif case["kind"] == "code":
            assert not score(case, "__import__('os').getcwd()")
        else:
            assert score(case, case["expected"])
    t = {"kind": "code", "expected": [[0, 0, 0], [1, 3, 7]]}
    assert score(t, "max(0, 2*x + 2*y - 1)")
    assert not score(t, "max(0, x+y)")


def test_compare_release():
    from copy import deepcopy

    from scripts.compare_release import BUCKETS, compare

    panel = {"sha256": "a" * 64, "rows": 64}
    r = {"kl": 0.5, "top1": 0.8, "tokens": 999}
    short = {"panels": {"generated": panel}, "scores": {"all": r, "code": r}}
    long = deepcopy(short)
    long["panels"]["documents"] = {"sha256": "d" * 64, "rows": 8}
    long["scores"]["long"] = {k: dict(r) for k in BUCKETS}
    c = {
        "stage": "C",
        "schema": 1,
        "parent_stream": "abc",
        "parent_step": 3,
        "parent_weights": "xyz",
        "trained_positions": 0,
        "updates": 0,
        "budget": 0,
        "reports": {"4096": short, "16384": long},
    }
    d = dict(deepcopy(c), stage="D", updates=4, trained_positions=999, budget=990)
    assert compare(c, d)["status"] == "hold"
    for r in d["reports"]["16384"]["scores"]["long"].values():
        r["kl"] *= 0.96
    assert compare(c, d)["status"] == "proceed_to_task_tests"
    d["reports"]["4096"]["scores"]["all"]["kl"] = 0.55
    assert compare(c, d)["status"] == "hold"
    d["reports"]["16384"]["panels"]["documents"]["sha256"] = "b" * 64
    with pytest.raises(ValueError, match="sequences"):
        compare(c, d)


def test_export_guard(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from scripts import release_export

    llama, teacher, src = [tmp_path / k for k in ("llama", "teacher", "student")]
    (llama / "gguf-py" / "gguf").mkdir(parents=True)
    (llama / "convert_hf_to_gguf.py").touch()
    for name in ("llama-server", "llama-perplexity", "llama-quantize"):
        (llama / name).touch()
    teacher.mkdir()
    (teacher / "config.json").write_text(json.dumps({"num_hidden_layers": 52}))
    (teacher / "model.safetensors").write_bytes(b"fixture")
    (teacher / "tokenizer.json").write_text("{}")
    src.mkdir()
    for i in range(52):
        (src / f"layer_{i:03}.pt").write_bytes(b"ok")
    (src / "final_norm.pt").write_bytes(b"norm")
    (src / "pipeline_meta.json").write_text(json.dumps({"step": 7, "gathered": True, "stream_key": "test"}))
    report = {
        "stage": "C",
        "schema": 1,
        "parent_stream": "test",
        "parent_step": 7,
        "files_sha256": e2eqp.release_digest(src, 52),
    }

    def plan():
        return release_export.plan(teacher, src, tmp_path / "out", llama, report, "C", ["TQ1_0"])

    monkeypatch.setattr(release_export.shutil, "disk_usage", lambda _: SimpleNamespace(free=0))
    with pytest.raises(ValueError, match="scratch"):
        plan()
    monkeypatch.setattr(release_export.shutil, "disk_usage", lambda _: SimpleNamespace(free=2**40))
    (teacher / "config.json").write_text(json.dumps({"num_hidden_layers": 52, "vision_config": {"x": 1}}))
    with pytest.raises(ValueError, match="processor config"):
        plan()
    (teacher / "processor_config.json").write_text(
        json.dumps({"image_processor": {"image_mean": [0.5] * 3, "image_std": [0.5] * 3}})
    )
    export, gguf = plan()
    assert "--stream" in export and "--no-verify" not in gguf
    (src / "layer_032.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="evaluated files"):
        plan()


def test_behavior_pairing(tmp_path):
    from scripts.compare_behavior import load, paired

    path = tmp_path / "long.jsonl"
    trials = [
        dict(
            doc="a",
            length=n,
            depth=depth,
            prompt_tokens=n,
            prompt_sha256=f"{n}-{depth}",
            answer="121212",
            in_range=True,
            **{"pass": True},
        )
        for n in (8192, 32768, 65536, 131072)
        for depth in (0.1, 0.5, 0.9)
    ]

    def read():
        path.write_text("".join(json.dumps(t) + "\n" for t in trials))
        return load(path, long=True)

    base = read()
    trials[-1]["pass"] = False
    assert paired(base, read())["131072"]["candidate"] == 2
    trials[1]["prompt_sha256"] = "changed"
    with pytest.raises(ValueError, match="mismatched"):
        paired(base, read())
    trials.pop()
    with pytest.raises(ValueError, match="incomplete"):
        read()


def test_polish_runtime():
    from scripts.polish_runtime import minutes

    timing = {"world": 8, "steps": 16, "positions_per_s": 400}
    assert minutes(timing, 16_000_000, 8) == 1107
    assert minutes(dict(timing, positions_per_s=700), 50_000_000, 8) == 1788
    for rate in [0, -1, float("nan"), float("inf")]:
        with pytest.raises(ValueError):
            minutes(dict(timing, positions_per_s=rate), 16_000_000, 8)
    with pytest.raises(ValueError):
        minutes(timing, 16_000_000, 4)
