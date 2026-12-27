"""Stage C snapshots, long-text sampling, retrieval scoring and token budgets."""

import itertools
import json
from pathlib import Path

import pytest
import torch
import yaml

from scripts import cluster_export, long_probe
from tests.test_cluster import cluster_cfg, make_tiny, write_rows
from tg import blockap, e2eqp, longtext, pipeline, stream


def test_visible_number_only():
    for s in ["482913", "482913.", "**482913**!", " 482913。 ", "`482913`"]:
        assert long_probe.correct(s, "482913")
    for s in ["1482913", "-482913", "482913.5", "482913 is wrong", "482913 or 123456", "**482913"]:
        assert not long_probe.correct(s, "482913")


def test_c_visits_each_window_once_per_pass(tmp_path):
    p = tmp_path / "long.jsonl"
    docs = [list(range(13)), list(range(21, 26))]
    p.write_text("".join(json.dumps({"input_ids": d}) + "\n" for d in docs))
    def take():
        it = e2eqp.long_windows(str(p), 5, by_window=True, seed=3)
        return [r for _, r in itertools.islice(it, 8)]
    a = take()
    want = [[0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [0, 9, 10, 11, 12], docs[-1]]
    assert sorted(a[:4]) == sorted(a[4:]) == want
    assert a == take()
    assert pipeline.data_cfg({})["e2eqp"]["long_by_window"]


def test_c_window_order_survives_short_epochs_and_resume(tmp_path, monkeypatch):
    docs = [[i] * 5 for i in range(10, 18)]
    p = tmp_path / "long.jsonl"
    p.write_text("".join(json.dumps({"input_ids": d}) + "\n" for d in docs))
    cfg = pipeline.data_cfg({"seed": 1234, "pipeline": {"micro_tokens": 5, "long_data": str(p),
                                                        "long_share": 0.2, "chunk_tokens": 19}})
    def short(*args, **kwargs):
        for i in range(7):
            yield "chat", [i] * 5, 1
    monkeypatch.setattr(e2eqp, "generated_rows", short)
    def take(pos, n):
        return list(itertools.islice(pipeline.micro_stream(cfg, [], pos, 1234), n))
    seq = take({"epoch": 0, "cursor": 0, "chunk_done": 0}, 72)
    longs = [r for batch, _, _ in seq for r in batch if r[0] >= 10]
    assert len(longs) == 16
    assert sorted(longs[:8]) == sorted(longs[8:]) == docs
    for i, (_, _, after) in enumerate(seq[:-1]):
        assert take(after, 71 - i) == seq[i + 1:]
    with pytest.raises(SystemExit, match="missing Stage C window cursor"):
        take({"epoch": 1, "cursor": 0, "chunk_done": 0}, 1)


def test_training_does_not_consume_the_old_holdout_at_larger_caps():
    for n in (54, 91, 128, 207):
        files = [(f"{j:03}.py", "a" * (41 + 17 * (j % 7))) for j in range(n)]
        five = longtext.stretches(files, 690, 5)
        more = longtext.stretches(files, 690, 20)
        assert five[-1] == more[-1]
        assert not set(five[-1]).intersection(itertools.chain(*more[:-1]))


def test_gather_status(tmp_path):
    d = str(tmp_path)
    assert stream.check_gather(d) is None
    with pytest.raises(SystemExit, match="missing"):
        stream.check_gather(d, required=True)
    for writing, gathered in [(True, False), (False, False), (True, True)]:
        pipeline.write_status(d, {"step": 2}, writing=writing, gathered=gathered)
        with pytest.raises(SystemExit, match="incomplete"):
            stream.check_gather(d)
    pipeline.write_status(d, {"step": 4}, writing=False, gathered=True)
    assert stream.check_gather(d)["step"] == 4


def test_no_long_training_data(tmp_path):
    a, b = tmp_path / "short.jsonl", tmp_path / "long.jsonl"
    write_rows(a, n=20)
    b.write_text(json.dumps({"input_ids": [1, 2], "holdout": True}) + "\n")
    cfg = {"e2eqp": {"data": str(a), "long_data": str(b), "require_budget": True}}
    with pytest.raises(SystemExit, match="no long training"):
        list(e2eqp.rows(cfg, holdout=False))


def test_short_budget_saves_checkpoint_without_promotion_and_export_rejects_missing_linear(tmp_path):
    teacher = str(tmp_path / "teacher")
    make_tiny(teacher)
    p = tmp_path / "rows.jsonl"
    write_rows(p, n=16)
    cfg = Path(cluster_cfg(tmp_path, teacher, epochs=1))
    conf = yaml.safe_load(cfg.read_text())
    conf["e2eqp"] = {"data": str(p), "tokens": 1000000, "grad_accum": 100,
                     "chunk_tokens": 10000, "holdout_every": 3, "micro_tokens": 128, "require_budget": True}
    cfg.write_text(yaml.safe_dump(conf))
    args = ["--config", str(cfg)]
    assert blockap.main(args) == 0
    with pytest.raises(SystemExit, match="incomplete token budget"):
        e2eqp.main(args)
    state = tmp_path / "state"
    ck = torch.load(state / "e2e" / "e2eqp.pt", weights_only=True)
    assert ck["meta"]["step"] == 1
    assert not (state / "e2e" / "layer_000.pt").exists()
    layer = state / "layer_000.pt"
    st = torch.load(layer, weights_only=True)
    del st["mlp.down_proj.codes"]
    torch.save(st, layer)
    with pytest.raises(SystemExit, match="mlp.down_proj"):
        cluster_export.write_final(teacher, str(state), str(tmp_path / "run"))
