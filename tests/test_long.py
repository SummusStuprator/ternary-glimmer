"""Long sequences in the cluster pipeline: the piecewise layer forward, the host-memory checkpoint,
the chunked block loss and the long-text rows of both stages (tiny random model, CPU)."""

from __future__ import annotations

import json

import pytest
import torch
import yaml

from tests.test_cluster import cluster_cfg, make_tiny, write_rows
from tg import blockap, e2eqp
from tg.stream import Stack, host_checkpoint, layer_forward


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny_long")
    make_tiny(str(path), seed=4)
    return str(path)


def write_long(path, n=6, length=300, holdout=(), seed=0):
    g = torch.Generator().manual_seed(seed)
    with open(path, "w", encoding="utf-8") as f:
        for j in range(n):
            ids = [1] + torch.randint(3, 256, (length - 1,), generator=g).tolist()
            f.write(json.dumps({"id": f"doc{j}", "kind": "long_code", "input_ids": ids,
                                "holdout": j in holdout}) + "\n")


def close(a, b, msg="", rel=1e-5):
    """Equal up to summation order, relative to the largest entry."""
    assert (a - b).abs().max() <= rel * b.abs().max() + 1e-6, msg


def batch(stack, n=2, s=40, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, s, stack.config.hidden_size, generator=g)
    mask = torch.ones(n, s, dtype=torch.long)
    mask[1, s - 7:] = 0  # one padded row
    return x, blockap.batch_context(stack, x, mask)


@pytest.mark.parametrize("layer_index", [0, 3])  # a sliding layer and a global one
def test_layer_forward_matches_the_layer_with_and_without_gradients(tiny, layer_index):
    stack = Stack(tiny, "cpu", dtype=torch.float32)
    params = {k: v.clone().requires_grad_(True) for k, v in stack.teacher_params(layer_index).items()}
    x, ctx = batch(stack)
    kw = stack.layer_kwargs(layer_index, ctx)
    x1 = x.clone().requires_grad_(True)
    ref = torch.func.functional_call(stack.layers[layer_index], params, (x1,), kw, strict=True)
    ref.square().sum().backward()
    ref_grads = {k: v.grad.clone() for k, v in params.items()}
    for v in params.values():
        v.grad = None
    x2 = x.clone().requires_grad_(True)
    out = layer_forward(stack.layers[layer_index], x2, kw, params=params, chunk=16)  # 8 tokens a piece
    out.square().sum().backward()
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)
    close(x2.grad, x1.grad)
    for k, v in params.items():
        close(v.grad, ref_grads[k], k)
    with torch.no_grad():  # and Stack.run takes this path past long_tokens
        stack.long_tokens = 10
        torch.testing.assert_close(stack.run(layer_index, params, x, ctx), ref.detach(), rtol=1e-5, atol=1e-5)


def test_layer_forward_on_a_module_with_its_own_weights(tiny):
    """Stage A calls it on the student layer itself (no params dict)."""
    from transformers.models.muse_glimmer import modeling_muse_glimmer as M
    stack = Stack(tiny, "cpu", dtype=torch.float32)
    layer = M.MuseGlimmerTextDecoderLayer(stack.config, 3)
    layer.load_state_dict(stack.weights.layer(3))
    x, ctx = batch(stack, seed=1)
    kw = stack.layer_kwargs(3, ctx)
    ref = layer(x, **kw)
    ref.sum().backward()
    want = {n: p.grad.clone() for n, p in layer.named_parameters()}
    layer.zero_grad()
    out = layer_forward(layer, x, kw, chunk=24)
    out.sum().backward()
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)
    for n, p in layer.named_parameters():
        close(p.grad, want[n], n)


def test_host_checkpoint_gives_the_gradients_of_the_plain_graph():
    w = torch.randn(8, 8, requires_grad=True)
    b = torch.randn(8, requires_grad=True)
    x = torch.randn(3, 8)  # like the first layer's input: no gradient of its own

    def fn(h):
        return torch.tanh(h @ w + b)

    (fn(fn(x)) ** 2).sum().backward()
    want = w.grad.clone(), b.grad.clone()
    w.grad = b.grad = None
    y = host_checkpoint(fn, host_checkpoint(fn, x, [w, b]), [w, b])
    (y ** 2).sum().backward()
    torch.testing.assert_close(w.grad, want[0])
    torch.testing.assert_close(b.grad, want[1])


def test_block_loss_matches_the_direct_formula():
    g = torch.Generator().manual_seed(2)
    out = torch.randn(2, 30, 16, generator=g, requires_grad=True)
    target, x = torch.randn(2, 30, 16, generator=g), torch.randn(2, 30, 16, generator=g)
    mask = torch.ones(2, 30, dtype=torch.long)
    mask[0, 25:] = 0
    real = mask.bool()
    o, t, xs = out[real], target[real], x[real]
    sse = ((o - t) ** 2).sum()
    cos = torch.nn.functional.cosine_similarity(o - xs, t - xs, dim=-1).mean()
    (sse + cos).backward()
    want = out.grad.clone()
    out.grad = None
    sse2, cos2 = blockap.block_loss(out, target, x, mask, chunk=7)
    (sse2 + cos2).backward()
    torch.testing.assert_close(sse2, sse)
    torch.testing.assert_close(cos2, cos)
    torch.testing.assert_close(out.grad, want)


def test_load_long_cuts_prefixes_in_turn_and_skips_held_out_rows(tmp_path):
    write_long(tmp_path / "long-00.jsonl", n=6, length=300, holdout={2})
    seqs, kinds, digest, have = blockap.load_long(str(tmp_path / "long-*.jsonl"), tokens=10_000,
                                                  lengths=[100, 200], rank=0, world=1)
    assert [len(s) for s in seqs] == [100, 200, 100, 200, 100]  # five training rows, row 2 held out
    assert have == 700 and set(kinds) == {"long_code"}
    rows = [json.loads(line) for line in (tmp_path / "long-00.jsonl").read_text().splitlines()]
    assert seqs[2] == rows[3]["input_ids"][:100]  # row 3 is the third training row
    half = blockap.load_long(str(tmp_path / "long-*.jsonl"), tokens=250, lengths=[100, 200], rank=1, world=2)
    assert [len(s) for s in half[0]] == [200] and half[2] != digest
    held = list(blockap.long_rows(str(tmp_path / "long-*.jsonl"), holdout=True))
    assert len(held) == 1 and held[0][1] == rows[2]["input_ids"]


def test_stage_b_rows_take_long_text_for_their_share_and_repeat_it(tmp_path):
    write_rows(tmp_path / "rows-00.jsonl", n=200)
    write_long(tmp_path / "long-00.jsonl", n=3, length=300, holdout={0})
    cfg = {"e2eqp": {"data": str(tmp_path / "rows-*.jsonl"), "max_len": 64, "micro_tokens": 64,
                     "holdout_every": 0, "long_data": str(tmp_path / "long-*.jsonl"), "long_share": 0.25,
                     "long_max_len": 120}}
    rows = list(e2eqp.rows(cfg, holdout=False))
    long = [ids for kind, ids, answer in rows if kind == "long_code" and answer == 0]
    short = [ids for kind, ids, _ in rows if kind != "long_code"]
    assert len(short) == 200 and all(len(ids) == 120 for ids in long)
    n_long = sum(map(len, long))
    assert 0.2 < n_long / (n_long + sum(map(len, short))) < 0.3
    assert len(long) > 2  # two training rows, used again when they run out
    held = list(e2eqp.rows(cfg, holdout=True))  # evaluation rows stay the generated ones
    assert all(kind != "long_code" for kind, _, _ in held)
    cfg["e2eqp"]["long_data"] = str(tmp_path / "none-*.jsonl")
    write_long(tmp_path / "none-00.jsonl", n=1, holdout={0})  # no training rows at all
    assert len(list(e2eqp.rows(cfg, holdout=False))) == 200


@pytest.mark.parametrize("share", [0.25, 0.04])
def test_stage_b_chunks_pair_long_rows_across_ranks_and_balance_the_rest(tmp_path, share):
    import collections
    write_rows(tmp_path / "rows-00.jsonl", n=300)
    write_long(tmp_path / "long-00.jsonl", n=7, length=300, holdout={0})
    cfg = {"e2eqp": {"data": str(tmp_path / "rows-*.jsonl"), "max_len": 64, "micro_tokens": 64,
                     "holdout_every": 0, "long_data": str(tmp_path / "long-*.jsonl"), "long_share": share,
                     "long_max_len": 120, "chunk_tokens": 500}}
    every = list(e2eqp.rows(cfg, holdout=False))
    ranks = [list(e2eqp.chunks(cfg, r, 2, 0)) for r in range(2)]
    assert len(ranks[0]) == len(ranks[1]) > 3
    seen, mixed = [], 0
    for a, b in zip(*ranks, strict=True):
        assert a[2] == b[2]  # the same cursor on both ranks
        long_a, long_b = (sum(len(x) > 64 for x in r[0]) for r in (a, b))
        assert long_a == long_b  # as many long rows on each rank
        mixed += long_a > 0 and len(a[0]) > long_a
        assert abs(sum(map(len, a[0])) - sum(map(len, b[0]))) <= 64  # within a row of each other
        if share > 0.1:  # chunk_tokens per rank, past it by a row at most (rare long rows: more)
            assert sum(map(len, a[0] + b[0])) < 2 * 500 + 120
        seen += a[0] + b[0]
    assert mixed  # long rows share chunks with the short ones
    rows_once, got = collections.Counter(tuple(ids) for _k, ids, _a in every), collections.Counter(map(tuple, seen))
    assert not got - rows_once and sum((rows_once - got).values()) <= 1  # each row once, but one unpaired
    # resumed at a chunk's cursor: exactly the rows from there on, none twice
    mid = ranks[0][2][2]
    resumed = [x for r in range(2) for c in e2eqp.chunks(cfg, r, 2, mid) for x in c[0]]
    later = collections.Counter(tuple(ids) for k, (_kind, ids, _a) in enumerate(every) if k >= mid)
    got = collections.Counter(map(tuple, resumed))
    assert not got - later and sum((later - got).values()) <= 1
    # nothing from before the cursor comes again (short rows are unique; long text repeats)
    before = {tuple(x) for c in ranks[0][:2] + ranks[1][:2] for x in c[0] if len(x) <= 64}
    assert before and not before & set(got)


def test_position_buckets():
    assert e2eqp.position_buckets(100_000, [4096, 32768, 131072]) == [(0, 4096), (4096, 32768), (32768, 100_000)]
    assert e2eqp.position_buckets(1000, [4096]) == [(0, 1000)]


def test_both_stages_train_on_long_text_and_report_far_positions(tiny, tmp_path, monkeypatch):
    for k in range(2):
        write_rows(tmp_path / f"rows-{k:02d}.jsonl", n=40, seed=k)
    write_long(tmp_path / "long-00.jsonl", n=8, length=400, holdout={0, 1})
    cfg_path = cluster_cfg(tmp_path, tiny, epochs=1, long_data=str(tmp_path / "long-*.jsonl"),
                           long_share=0.3, long_lengths=[150, 300])
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    # long_tokens 128: the long rows take the piecewise path and the host checkpoint
    cfg["stack"] = {"attention": "sdpa", "long_tokens": 128, "chunk_tokens": 64}
    cfg["e2eqp"] = {"data": str(tmp_path / "rows*.jsonl"), "max_len": 64, "micro_tokens": 128,
                    "chunk_tokens": 800, "tokens": 5000, "lr": 3e-3, "holdout_every": 5, "eval_rows": 6,
                    "codes_on_gpu": True, "log_every": 1, "grad_accum": 2,
                    "long_data": str(tmp_path / "long-*.jsonl"), "long_share": 0.25, "long_max_len": 200,
                    "long_eval_len": 400, "long_eval_rows": 2}
    with open(cfg_path, "w") as f:
        f.write(yaml.safe_dump(cfg))
    assert blockap.main(["--config", cfg_path]) == 0
    meta = json.loads((tmp_path / "state" / "layer_000.json").read_text())
    assert "+" in meta["calibration"]  # generated and long-text calibration, both hashed
    # "long" is also a generated kind in real runs. It must survive the position report.
    monkeypatch.setattr(e2eqp, "eval_rows", lambda cfg: [("long", [3, 4, 5, 6]), ("chat", [7, 8, 9])])
    assert e2eqp.main(["--config", cfg_path]) == 0
    res = json.loads((tmp_path / "state" / "e2e" / "eval.json").read_text())
    assert res["long"] and all(v["tokens"] > 0 for v in res["long"].values())
    assert sum(v["tokens"] for v in res["long"].values()) == 2 * 399
    assert e2eqp.main(["--config", cfg_path, "--probe", "groups"]) == 0
    base = json.loads((tmp_path / "state" / "e2e" / "probe_groups.json").read_text())["base"]
    for result in (res, base):
        assert result["generated_long"]["tokens"] == 3
        assert result["all"]["tokens"] == result["chat"]["tokens"] + result["generated_long"]["tokens"]
        assert sum(v["tokens"] for v in result["long"].values()) == 2 * 399


def test_student_gradients_match_on_the_long_path(tiny, tmp_path):
    """Student.forward on a long batch (host checkpoints, piecewise layers) gives the gradients
    of the short path (activation checkpoints, whole layers)."""
    write_rows(tmp_path / "rows-00.jsonl")
    cfg_path = cluster_cfg(tmp_path, tiny, epochs=1)
    assert blockap.main(["--config", cfg_path, "--layers", "8"]) == 0
    stack = Stack(tiny, "cpu", dtype=torch.float32)
    student = e2eqp.Student(stack, str(tmp_path / "state"), torch.device("cpu"))
    g = torch.Generator().manual_seed(5)
    ids = torch.randint(3, 256, (2, 48), generator=g)
    attn = torch.ones_like(ids)
    attn[1, 40:] = 0
    grads = []
    for long_tokens in (10_000, 16):
        stack.long_tokens, stack.mlp_chunk = long_tokens, 32
        for p in student.params():
            p.grad = None
        out = student.forward(ids, attn)
        (out.square() * attn[..., None]).sum().backward()
        grads.append([p.grad.clone() for p in student.params()])
    for a, b in zip(*grads, strict=True):
        close(a, b, rel=4e-3)  # the scales act through bf16 dequantised weights


def test_long_paths_start_at_long_tokens_and_past_the_micro_batch(tiny, tmp_path, monkeypatch):
    """A batch of exactly long_tokens runs in pieces; in stage B every row longer than a
    micro-batch keeps its layer inputs in host memory, whatever long_tokens is."""
    from tg import stream
    write_rows(tmp_path / "rows-00.jsonl")
    assert blockap.main(["--config", cluster_cfg(tmp_path, tiny, epochs=1), "--layers", "8"]) == 0
    stack = Stack(tiny, "cpu", dtype=torch.float32)
    pieces, hosts = [], []
    real_lf, real_hc = stream.layer_forward, e2eqp.host_checkpoint
    monkeypatch.setattr(stream, "layer_forward", lambda *a, **k: pieces.append(1) or real_lf(*a, **k))
    monkeypatch.setattr(e2eqp, "host_checkpoint", lambda *a, **k: hosts.append(1) or real_hc(*a, **k))
    student = e2eqp.Student(stack, str(tmp_path / "state"), torch.device("cpu"), host_tokens=40)
    stack.long_tokens = 48
    ids = torch.randint(3, 256, (1, 48))
    student.forward(ids, torch.ones_like(ids)).sum().backward()
    assert len(pieces) >= stack.n_layers and len(hosts) == stack.n_layers  # 48 >= 48, and 48 > 40
    pieces.clear(), hosts.clear()
    stack.long_tokens = 49
    ids = torch.randint(3, 256, (1, 40))
    student.forward(ids, torch.ones_like(ids)).sum().backward()
    assert not pieces and not hosts  # a micro-batch's worth: activation checkpoints on the GPU


def test_token_weights_mark_the_positions_that_predict_the_answer():
    mask = torch.tensor([[1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 0, 0]])
    w = e2eqp.token_weights(mask, [6, 4], [2, 0], 3.0)
    assert w.tolist() == [[1, 1, 1, 3, 3, 1], [1, 1, 1, 1, 0, 0]]
    assert torch.equal(e2eqp.token_weights(mask, [6, 4], [2, 0], 1.0), mask.float())


def test_kd_kl_takes_weights_and_reads_a_0_1_float_mask_as_a_mask():
    from tg import losses
    g = torch.Generator().manual_seed(0)
    s, t = torch.randn(2, 5, 11, generator=g), torch.randn(2, 5, 11, generator=g)
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]])
    torch.testing.assert_close(losses.kd_kl(s, t, mask=mask.float()), losses.kd_kl(s, t, mask=mask))
    w = mask.float()
    w[1, 4] = 3.0
    per = (torch.log_softmax(t, -1).exp() * (torch.log_softmax(t, -1) - torch.log_softmax(s, -1))).sum(-1)
    torch.testing.assert_close(losses.kd_kl(s, t, mask=w), (per * w).sum() / w.sum())


def test_overrides_set_dotted_keys_with_yaml_values():
    cfg = blockap.apply_overrides({"blockap": {"lr_weights": 2e-5}}, ["blockap.lr_weights=1e-4",
                                                                       "e2eqp.long_lengths=[1, 2]", "seed=7"])
    assert cfg == {"blockap": {"lr_weights": 1e-4}, "e2eqp": {"long_lengths": [1, 2]}, "seed": 7}
    with pytest.raises(SystemExit):
        blockap.apply_overrides({}, ["no_value"])


def test_stage_b_can_train_k_and_v_and_weight_answers(tiny, tmp_path):
    for k in range(2):
        write_rows(tmp_path / f"rows-{k:02d}.jsonl", n=40, seed=k)
    with open(tmp_path / "rows-00.jsonl", encoding="utf-8") as f:  # give the rows answers
        lines = [json.loads(line) for line in f]
    with open(tmp_path / "rows-00.jsonl", "w", encoding="utf-8") as f:
        for r in lines:
            if "input_ids" in r:
                r["new_tokens"] = len(r["input_ids"]) // 3
            f.write(json.dumps(r) + "\n")
    cfg_path = cluster_cfg(tmp_path, tiny, epochs=1)
    assert blockap.main(["--config", cfg_path]) == 0
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    cfg["e2eqp"] = {"data": str(tmp_path / "rows*.jsonl"), "max_len": 64, "micro_tokens": 256,
                    "chunk_tokens": 800, "tokens": 3000, "lr": 3e-3, "holdout_every": 5, "eval_rows": 4,
                    "log_every": 1, "grad_accum": 2}
    with open(cfg_path, "w") as f:
        f.write(yaml.safe_dump(cfg))
    assert e2eqp.main(["--config", cfg_path, "--set", "e2eqp.train_kv=true", "--set", "e2eqp.lr_kv=1e-3",
                       "--set", "e2eqp.answer_weight=2.0"]) == 0
    before = torch.load(tmp_path / "state" / "layer_002.pt", weights_only=True)
    after = torch.load(tmp_path / "state" / "e2e" / "layer_002.pt", weights_only=True)
    for n in e2eqp.KV:
        assert after[f"{n}.weight"].dtype == torch.bfloat16
        assert not torch.equal(after[f"{n}.weight"], before[f"{n}.weight"]), n
    ck = torch.load(tmp_path / "state" / "e2e" / "e2eqp.pt", weights_only=True)
    assert len(ck["kv"]) == 2 * 8


def test_gen_max_len_preserves_long_generated_rows_and_pairs_matched_lengths(tmp_path):
    """PROFILE=long generated rows stay intact up to gen_max_len instead of being chopped to
    micro_tokens, and chunks() pairs matched lengths across ranks."""
    g = torch.Generator().manual_seed(11)
    with open(tmp_path / "rows-00.jsonl", "w", encoding="utf-8") as f:
        for length in (260, 250, 140, 130):
            ids = [1] + torch.randint(3, 256, (length - 1,), generator=g).tolist()
            f.write(json.dumps({"kind": "agent", "input_ids": ids, "new_tokens": 20}) + "\n")
        for _ in range(20):
            ids = [1] + torch.randint(3, 256, (40,), generator=g).tolist()
            f.write(json.dumps({"kind": "chat", "input_ids": ids, "new_tokens": 10}) + "\n")
    cfg = {"e2eqp": {"data": str(tmp_path / "rows*.jsonl"), "max_len": 64, "gen_max_len": 300,
                     "micro_tokens": 64, "chunk_tokens": 1000, "holdout_every": 0}}
    r0 = list(e2eqp.chunks(cfg, 0, 2, 0))
    r1 = list(e2eqp.chunks(cfg, 1, 2, 0))
    l0 = sorted([len(x) for x in r0[0][0] if len(x) > 64], reverse=True)
    l1 = sorted([len(x) for x in r1[0][0] if len(x) > 64], reverse=True)
    # Longest-first pairing gives rank 0 (260, 140) and rank 1 (250, 130) instead of (260, 130) vs (250, 140)
    assert l0 == [260, 140] and l1 == [250, 130]
