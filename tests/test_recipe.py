"""Tests for the four-stage cluster recipe. No downloads or CUDA required."""
import io
import itertools
import json
from pathlib import Path

import pytest
import torch
import yaml

from scripts import long_probe
from tests.test_cluster import cluster_cfg, make_tiny, write_rows
from tg import blockap, e2eqp, pipeline


def test_audit_counts_actual_tokens_and_detects_dupes(tmp_path):
    from scripts.audit_cluster_rows import audit
    p = tmp_path / "rows.jsonl"
    ids = list(range(22))
    rows = [{"kind": "tool", "pack_id": str(k), "new_tokens": 11, "input_ids": ids} for k in range(50)]
    rows += [rows[0], {"kind": "image", "images": ["ab"]}]
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    stats = audit(str(p), micro=8, every=3)["totals"]
    assert stats["images_skipped"] == stats["duplicate_pack_sample"] == stats["windows_in_both_splits"] == 1
    assert stats["train_rows"] == stats["cropped_to_bos_and_answer"] and stats["distinct_train_window_tokens"] == 8
    assert stats["kept_tokens"] == stats["train_rows"] * 8


def test_cuts_and_samples_share_a_split_across_stages(tmp_path):
    p = tmp_path / "rows.jsonl"
    rows = [{"primary_id": f"run{n}:cut{j}", "sample": 1 + j, "input_ids": [1, n, j] * 8}
            for n in range(120) for j in range(3)]
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    cfg = {"e2eqp": {"data": str(p), "holdout_every": 4}}
    families = lambda h: {ids[1] for _, ids, _ in e2eqp.rows(cfg, holdout=h)}
    train, ev = families(False), families(True)
    assert train and ev and not train & ev and len(train | ev) == 120
    picked = blockap.load_calibration(str(p), tokens=99999, max_len=32, seed=3,
                                      rank=0, world=1, holdout_every=4)[0]
    assert {ids[1] for ids in picked} == train


def test_long_windows_use_the_tail_skip_holdouts_and_repeat_deterministically(tmp_path):
    p = tmp_path / "long.jsonl"
    p.write_text(json.dumps({"input_ids": list(range(13))}) + "\n" +
                 json.dumps({"holdout": True, "input_ids": [42] * 10}) + "\n")
    wi = lambda start: [x for _, x in itertools.islice(e2eqp.long_windows(str(p), 6, start), 4)]
    assert wi(0) == [[0, 1, 2, 3, 4, 5], [0, 6, 7, 8, 9, 10], [0, 8, 9, 10, 11, 12], [0, 1, 2, 3, 4, 5]]
    assert wi(1)[:3] == wi(0)[1:]
    with pytest.raises(ValueError):
        next(e2eqp.rows({"e2eqp": {"long_data": str(p), "long_share": 1}}, holdout=False))


def test_long_probe_rejects_wrong_visible_answers_and_short_contexts(monkeypatch, tmp_path):
    p = tmp_path / "doc"
    p.write_text("body\n" * 1000)
    responses = iter([("wrong", 100), ("1234567", 100), ("123456", 30), ("123456", 99)])
    def reply(url, body):
        if url.endswith("/tokenize"):
            return {"tokens": list(range(1000))}
        text, count = next(responses)
        return {"choices": [{"message": {"content": text, "reasoning_content": "123456"}}],
                "usage": {"prompt_tokens": count}}
    monkeypatch.setattr(long_probe, "post", reply)
    monkeypatch.setattr(long_probe, "needle", lambda rng: ("fact", "question", "123456"))
    out = io.StringIO()
    got = long_probe.run("dummy", [str(p)], [100], [.1, .2, .3, .4], max_new=5, effort="low", seed=1, out=out)
    assert got == {"100@0.1": 0.0, "100@0.2": 0.0, "100@0.4": 1.0}
    assert [json.loads(x)["pass"] for x in out.getvalue().splitlines()] == [False, False, None, True]


def test_b_flushes_partial_chunks_and_rejects_another_parent(tmp_path):
    teacher = str(tmp_path / "teacher")
    make_tiny(teacher)
    p = tmp_path / "rows.jsonl"
    write_rows(p, n=16)
    cfg = Path(cluster_cfg(tmp_path, teacher, epochs=1))
    conf = yaml.safe_load(cfg.read_text())
    conf["e2eqp"] = {"data": str(p), "tokens": 1000000, "grad_accum": 100,
                     "chunk_tokens": 10000, "holdout_every": 3, "micro_tokens": 128}
    cfg.write_text(yaml.safe_dump(conf))
    args = ["--config", str(cfg)]
    assert blockap.main(args) == 0
    assert e2eqp.main(args) == 0
    state = tmp_path / "state"
    ck = torch.load(state / "e2e" / "e2eqp.pt", weights_only=True)
    total = sum(len(ids) for _, ids, _ in e2eqp.rows(conf, holdout=False))
    assert ck["meta"]["step"] == 1 and ck["meta"]["tokens"] == total
    layer = state / "layer_000.pt"
    st = torch.load(layer, weights_only=True)
    st["input_layernorm.weight"] += 1
    torch.save(st, layer)
    with pytest.raises(SystemExit, match="parent weights"):
        e2eqp.main(args)


def test_c_rejects_missing_b_and_foreign_cursor(tmp_path):
    teacher = str(tmp_path / "teacher")
    make_tiny(teacher)
    p = tmp_path / "rows.jsonl"
    write_rows(p, n=40)
    cfg = Path(cluster_cfg(tmp_path, teacher))
    conf = yaml.safe_load(cfg.read_text())
    conf["pipeline"] = {"data": str(p), "init": "e2e", "holdout_every": 5, "micro_tokens": 128, "micro_batches": 2}
    cfg.write_text(yaml.safe_dump(conf))
    args = ["--config", str(cfg), "--max-steps", "1"]
    with pytest.raises(SystemExit, match="stage B layers"):
        pipeline.main(args)
    args += ["--set", "pipeline.init=teacher"]
    with pytest.raises(SystemExit, match="no trained stage C"):
        pipeline.main(args + ["--gather"])
    assert pipeline.main(args) == 0
    with pytest.raises(SystemExit, match="checkpoint input settings"):
        pipeline.main(args + ["--set", "seed=99"])


def test_the_audit_counts_answers_cut_at_their_cap_and_loops(tmp_path):
    import random

    from scripts import audit_cluster_rows as audit_rows
    rng = random.Random(0)
    prose = [rng.randrange(1000, 90000) for _ in range(900)]
    loop = [7, 8, 9, 10, 11] * 200
    assert not audit_rows.looping(prose) and audit_rows.looping(prose[:300] + loop)
    assert not audit_rows.looping(loop[:200])  # too short to say
    rows = [{"input_ids": [1, 2, 3] + prose, "new_tokens": 900, "effort": "low", "finish": "stop"},
            {"input_ids": [1, 2, 4] + prose[:100] + loop, "new_tokens": 1100, "effort": "low", "finish": "length"}]
    path = tmp_path / "rows.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    got = audit_rows.audit(str(path), every=10 ** 9)
    low = got["training_groups"]["effort"]["low"]
    assert (low["cut_at_cap"], low["looping"], got["totals"]["looping"]) == (1, 1, 1)
