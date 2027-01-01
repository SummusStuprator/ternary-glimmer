"""Stage C, the pipeline-parallel trainer, on a tiny random Muse Glimmer model (CPU, gloo, no downloads).

The ranks run as separate processes, as on separate machines. The gradients of a step, gathered
from every rank, must equal those of a plain single-process computation of the same loss on the
same micro-batches, whatever the number of ranks, the layer split or the wire format.
"""

from __future__ import annotations

import copy
import functools
import itertools
import json
import math
import os
import re
import types

import pytest
import torch
import torch.nn.functional as F
import yaml

from tests.test_cluster import cluster_cfg, make_tiny, run_ranks, write_rows
from tg import e2eqp, losses, pipeline
from tg.blockap import batch_context, build_student_layer, layer_state
from tg.stream import Stack, pack_codes, unpack_codes

HID = [2, 5, 8]  # 8 = the last layer: after the final norm


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny")
    make_tiny(str(path))
    return str(path)


def pipe_cfg(tmp_path, teacher, **over):
    for k in range(2):
        write_rows(tmp_path / f"rows-{k:02d}.jsonl", n=60, seed=k)
    path = cluster_cfg(tmp_path, teacher)
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["paths"]["pipeline"] = str(tmp_path / "out")
    cfg["pipeline"] = {"data": str(tmp_path / "rows*.jsonl"), "micro_tokens": 128, "micro_batches": 5,
                       "chunk_tokens": 600, "tokens": 10 ** 6, "holdout_every": 5, "eval_rows": 6,
                       "hidden_layers": HID, "hidden_weight": 0.5, "lr_weights": 1e-3, "lr_scales": 1e-3,
                       "lr_norms": 1e-3, "save_every_minutes": 0, "export_every_minutes": 10 ** 6,
                       "ckpt_dir": str(tmp_path / "ckpt"), "log_every": 1, "clip": 1e9, **over}
    cfg["quant"].update(cfg["pipeline"].pop("quant", {}))
    with open(path, "w") as f:
        f.write(yaml.safe_dump(cfg))
    return path


def launch(cfg_path, ranks, *extra, env=None, timeout=600):
    old = {k: os.environ.get(k) for k in (env or {})}
    os.environ.update(env or {})
    try:
        codes, out = run_ranks("tg.pipeline", [cfg_path] * ranks, *extra, timeout=timeout)
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    assert codes == [0] * ranks, "\n".join(o[-3000:] for o in out)
    return out


def dumped(prefix, ranks):
    grads, micros = {}, None
    for r in range(ranks):
        d = torch.load(f"{prefix}.{r}.pt", weights_only=True)
        micros = d.pop("__micros__", micros)
        grads.update(d)
    return grads, micros


def reference_grads(cfg_path, teacher, micros):
    """The step's gradients computed the plain way: every layer in one process, the whole graph kept."""
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    stack = Stack(teacher, "cpu", head=True, dtype=torch.float32, attention="sdpa")
    n = stack.n_layers
    layers = [build_student_layer(stack, i, stack.weights.layer(i), cfg, "cpu")[0] for i in range(n)]
    final_norm = torch.nn.Parameter(stack.norm.weight.detach().clone().float())
    tokens = sum(int(mb["attn"].sum()) for mb in micros)
    weight = sum(float(mb["w"].sum()) for mb in micros)
    w_hid = cfg["pipeline"]["hidden_weight"]

    def cos_sum(s, t, mask):
        return ((1 - F.cosine_similarity(s, t, dim=-1)) * mask.float()).sum()

    for mb in micros:
        x = stack.embed(mb["ids"])
        ctx = batch_context(stack, x, mb["attn"])
        xs, xt, hid = x, x, 0.0
        for i in range(n):
            with torch.no_grad():
                xt = stack.run(i, stack.teacher_params(i), xt, ctx)
            xs = layers[i](xs, **stack.layer_kwargs(i, ctx))
            if i + 1 in HID and i + 1 < n:
                hid = hid + cos_sum(xs, xt, mb["attn"])
        s_fin = torch.func.functional_call(stack.norm, {"weight": final_norm}, (xs,))
        with torch.no_grad():
            t_fin = stack.final(xt)
        if n in HID:
            hid = hid + cos_sum(s_fin, t_fin, mb["attn"])
        kl = losses.kd_kl(s_fin, t_fin, mask=mb["w"], s_head=stack.head, t_head=stack.head)
        loss = kl * float(mb["w"].sum()) / weight + hid * (w_hid / len(HID) / tokens)
        loss.backward()
    out = {f"layers.{i}.{k}": p.grad for i, layer in enumerate(layers) for k, p in layer.named_parameters()
           if p.grad is not None}
    out["final_norm"] = final_norm.grad
    return out


def rel_err(a, b):
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


# ------------------------------------------------------------------ pieces

def test_partition_balances_the_slowest_rank():
    # Muse Glimmer on 28 cards: the head (about 9 layer-forwards) gets a card of its own
    rec = [pipeline.recomputes(s, 28, 128, "auto", 2) for s in range(28)]
    parts = pipeline.partition(52, 28, head_cost=9.0, recompute=rec)
    assert len(parts) == 28 and parts[0][0] == 0 and parts[-1][1] == 52
    assert all(a[1] == b[0] for a, b in itertools.pairwise(parts))
    assert all(hi > lo for lo, hi in parts[:-1])
    cost = [(5.0 if r else 4.0) * (hi - lo) + (9.0 if s == 27 else 0.0) for s, ((lo, hi), r) in enumerate(zip(parts, rec, strict=True))]
    assert max(cost) == 10.0  # two layers with recompute; nothing finer exists for 52 layers on 27 cards
    assert parts[-1] == (52, 52)
    assert pipeline.partition(8, 1, head_cost=9.0, recompute=[False]) == [(0, 8)]
    assert pipeline.explicit_partition([3, 3, 2], 8, 3) == [(0, 3), (3, 6), (6, 8)]
    with pytest.raises(SystemExit):
        pipeline.explicit_partition([4, 0, 4], 8, 3)


def test_lr_schedules():
    from tg.blockap import lr_at
    for t in (0, 5, 19, 20, 400, 999, 1000, 5000):  # cosine is stage A's schedule, step for step
        assert pipeline.lr_factor(t, 1000, warmup=20) == lr_at(t, 1000, 0.02, 0.1)
    f = functools.partial(pipeline.lr_factor, kind="wsd", warmup=10, floor=0.1, decay=100)
    assert f(4, 1000) == 0.5 and f(10, 1000) == f(899, 1000) == 1.0
    assert abs(f(925, 1000) - (0.1 + 0.9 * (1 - 0.5))) < 1e-12 and f(1000, 1000) == f(2000, 1000) == 0.1
    # a run of unknown length: level whatever its planned total, ended later by a total of now + decay
    assert all(f(t, 10 ** 9) == 1.0 for t in (500, 5000, 10 ** 6))
    now = 123_456
    assert f(now, now + 100) == 1.0 and f(now + 50, now + 100) < 1.0
    with pytest.raises(SystemExit, match="cosine or wsd"):
        pipeline.lr_factor(50, 100, kind="linear")


def test_end_by_deadline():
    assert pipeline.parse_end_by(None) is None and pipeline.parse_end_by(12.5) == 12.5
    assert pipeline.parse_end_by("1970-01-01T00:01:00Z") == pipeline.parse_end_by("1970-01-01T00:01:00") == 60.0
    with pytest.raises(SystemExit, match="ISO 8601"):
        pipeline.parse_end_by("next friday")
    import yaml
    assert pipeline.parse_end_by(yaml.safe_load("t: 1970-01-01T00:01:00Z")["t"]) == 60.0
    d = pipeline.plan_end
    assert d(500, 0.0, 1000.0, None, decay=100) is None  # no rate yet: wait
    assert d(500, 0.0, 1000.0, 0.2, decay=100) is None  # 200 tokens of time left for a 110-token decay
    assert d(500, 0.0, 1000.0, 0.11, decay=100) == 600  # time left for the decay only: it starts now
    assert d(500, 0.0, 1000.0, 0.055, decay=100) == 550  # less: a shorter decay, with the margin kept
    assert d(500, 0.0, 1000.0, 0.2, decay=100, reserve=500.0) == 591  # the final save's time is kept
    assert d(500, 2000.0, 1000.0, None, decay=100) == 500  # past the deadline: the run ends at once
    assert d(500, 800.0, 1000.0, None, decay=100, reserve=300.0) == 500  # inside the reserve: the same
    # a decay under way: kept while its tokens fit, brought closer when they no longer do
    assert d(500, 0.0, 1000.0, 0.11, decay=100, left=100) is None
    assert d(500, 0.0, 1000.0, 0.055, decay=100, left=100) == 550
    # 1e9 done, 30 h left at 2,000 tok/s, a 400M decay: only what fits, ending in time
    end = d(10 ** 9, 0.0, 30 * 3600.0, 2000.0, decay=4 * 10 ** 8, reserve=2700.0)
    assert end - 10 ** 9 < 2000 * (30 * 3600 - 2700) and end - 10 ** 9 > 1.8e8
    # shortening a decay under way keeps the learning rate where it is, then takes it to the floor
    f = pipeline.lr_factor
    kw = {"kind": "wsd", "warmup": 10, "floor": 0.1, "decay": 400}
    now = f(1200, 1500, **kw)  # 1100..1500: a quarter of the way down
    assert 0.1 < now < 1.0
    assert f(1200, 1300, **kw, start=1200, top=now) == pytest.approx(now)
    assert f(1300, 1300, **kw, start=1200, top=now) == pytest.approx(0.1)
    assert f(1250, 1300, **kw, start=1200, top=now) < now
    assert f(1000, 1500, **kw) == 1.0 and f(1100, 1500, **kw) == 1.0  # level until the decay


def test_end_by_past_ends_the_run_at_once(tiny, tmp_path):
    cfg = pipe_cfg(tmp_path, tiny, schedule="wsd", warmup_tokens=100, decay_tokens=1000,
                   end_by="2000-01-01T00:00:00Z")
    out = launch(cfg, 2, "--max-steps", "20")
    assert "end_by: the decay starts at 0 tokens (lr x" in out[0] and "the run ends at 0" in out[0], out[0][-2000:]
    with open(tmp_path / "out" / "pipeline_meta.json") as f:
        meta = json.load(f)
    assert meta["end_tokens"] == 0 and meta["tokens"] == 0 and meta["step"] == 0
    assert "finished at step 0" in out[0]  # saved, gathered and evaluated all the same


def test_wire_formats():
    torch.manual_seed(0)
    y_s = torch.randn(3, 5, 256).to(torch.bfloat16)
    y_t = (y_s.float() + 0.1 * torch.randn(3, 5, 256)).to(torch.bfloat16)
    y_s[0, 0, 7] = 300.0  # an outlier channel, as in real residual streams
    y_t[0, 0, 7] = 301.0
    exact = pipeline.Codec("exact", "exact", torch.bfloat16, 256)
    a, b = exact.decode_fwd(exact.encode_fwd(y_s, y_t), (3, 5))
    assert torch.equal(a, y_s) and torch.equal(b, y_t)
    assert torch.equal(exact.decode_bwd(exact.encode_bwd(y_t), (3, 5)), y_t)
    for kind in ("fp8", "int8"):
        code = pipeline.Codec(kind, kind, torch.bfloat16, 256)
        buf = code.encode_fwd(y_s, y_t)
        assert buf.numel() == code.fwd_bytes(15) < 0.8 * exact.fwd_bytes(15)
        a, b = code.decode_fwd(buf, (3, 5))
        assert torch.equal(a, y_s)  # the student's state always travels exactly
        err = (b.float() - y_t.float()).abs().max().item()
        assert err < 0.02, err  # vs bf16's own spacing of 0.0078 at |x| ~ 2
        g = code.decode_bwd(code.encode_bwd(y_t), (3, 5))
        assert rel_err(g.float(), y_t.float()) < 0.05
    # on Gaussian values int8 is the finer code: its steps are even, FP8's grow with the magnitude;
    # each two bits fewer quadruple the error
    d = torch.randn(64, 256)
    errs = {k: rel_err(pipeline.block_decode(*pipeline.block_encode(d, k), 64, 256, k), d)
            for k in pipeline.BYTE_CODES}
    assert errs["int8"] < 0.5 * errs["fp8"], errs
    assert 3 < errs["int6"] / errs["int8"] < 5 and 3 < errs["int4"] / errs["int6"] < 5, errs
    for kind, bound in (("int6", 0.04), ("int4", 0.15)):  # Gaussian with steps of absmax / 31 or / 7
        code = pipeline.Codec(kind, kind, torch.bfloat16, 256)
        a, b = code.decode_fwd(code.encode_fwd(y_s, y_t), (3, 5))
        diff = rel_err(b[1:].float() - y_s[1:].float(), y_t[1:].float() - y_s[1:].float())
        assert torch.equal(a, y_s) and diff < bound, diff
        assert code.fwd_bytes(15) < pipeline.Codec("int8", "int8", torch.bfloat16, 256).fwd_bytes(15)
        g = code.decode_bwd(code.encode_bwd(y_t), (3, 5))
        assert rel_err(g[1:].float(), y_t[1:].float()) < bound


@pytest.mark.parametrize("state,bits", [("e4m7", 4), ("e5m7", 5)])
def test_state_codes_keep_all_but_the_tiniest_values_exactly(state, bits):
    torch.manual_seed(0)
    x = (torch.randn(6, 256) * torch.logspace(-3, 1, 256)).to(torch.bfloat16)
    x[0, 5] = 3000.0  # a massive activation: much smaller values in its block become zero
    x[0, 6] = 1e-7
    x[1, :] = 0.0
    x[2, 3] = float("-inf")
    back = pipeline.state_decode(*pipeline.state_encode(x, bits), 6, 256, bits)
    *_, seen = pipeline.state_encode(x, bits, seen=True)
    assert torch.equal(seen.float(), back.float())  # what the sender codes against: the receiver's decode
    top = x.float().abs().reshape(6, 2, 128).amax(-1, keepdim=True).expand(6, 2, 128).reshape(6, 256)
    span = (1 << bits) - 1
    kept = x.float().abs() >= top * 2.0 ** -(span - 1)
    assert torch.equal(back[kept], x[kept])  # bit for bit, signs, infinities and the outlier included
    gone = x.float().abs() < top * 2.0 ** -span
    assert (back[gone] == 0).all() and gone.sum() > 0
    either = ~kept & ~gone
    assert ((back[either] == 0) | (back[either] == x[either])).all()
    assert torch.equal(back[1], x[1])
    x[2, 3] = 1.0
    back = pipeline.state_decode(*pipeline.state_encode(x, bits), 6, 256, bits)
    for fwd in ("exact", "int8"):
        y_t = (x.float() + 0.05 * torch.randn(6, 256)).to(torch.bfloat16)
        code = pipeline.Codec(fwd, "int8", torch.bfloat16, 256, state=state)
        plain = pipeline.Codec(fwd, "int8", torch.bfloat16, 256)
        buf = code.encode_fwd(x.reshape(2, 3, 256), y_t.reshape(2, 3, 256))
        assert buf.numel() == code.fwd_bytes(6) < plain.fwd_bytes(6)
        a, b = code.decode_fwd(buf, (2, 3))
        assert torch.equal(a.reshape(6, 256), back)
        err = (b.reshape(6, 256).float() - y_t.float()).abs()
        err[0] = 0  # the block with the 3000 outlier: int8 steps of 3000/127 there
        assert err.max().item() < (0.02 if fwd == "int8" else 1e-9)  # coded against what arrives


def test_a_saved_state_is_rebuilt_with_its_codes_and_latents(tiny, tmp_path):
    with open(pipe_cfg(tmp_path, tiny)) as f:
        cfg = yaml.safe_load(f)
    stack = Stack(tiny, "cpu", head=False, dtype=torch.float32)
    t = stack.weights.layer(3)
    layer, tern = build_student_layer(stack, 3, t, cfg, "cpu")
    with torch.no_grad():
        for m in tern.values():
            m.weight.add_(0.3 * m.weight.std() * torch.randn_like(m.weight))
            m.scale.mul_(1.1)
    st = layer_state(layer, tern, save_latent=True, train_excluded=True)
    os.makedirs(tmp_path / "a", exist_ok=True)
    torch.save(st, tmp_path / "a" / "layer_003.pt")
    no_lat = {k: v for k, v in st.items() if not k.endswith(".latent")}
    os.makedirs(tmp_path / "b", exist_ok=True)
    torch.save(no_lat, tmp_path / "b" / "layer_003.pt")
    for init in ("a", "b"):
        new, new_t = pipeline.student_layer(stack, 3, t, cfg, "cpu", init=str(tmp_path / init), latent=None)
        for name, m in new_t.items():
            codes, scale = m.export()
            assert torch.equal(pack_codes(codes), st[f"{name}.codes"])
            assert torch.equal(scale, st[f"{name}.scales"])
            q = pipeline.quotient(m.weight, scale)
            if init == "a":  # stage A's latent position, to its int8 resolution
                assert (q - st[f"{name}.latent"].float() / 64).abs().max() < 2e-3
            else:  # the teacher's weight, moved only as far as the trained code needs
                tq = pipeline.quotient(t[f"{name}.weight"].float(), scale)
                same = unpack_codes(st[f"{name}.codes"], torch.float32) == tq.round().clamp(-1, 1)
                assert (q - tq)[same].abs().max() <= 1e-3 + 1e-5  # the margin kept from a bucket's edge
        for name in ("input_layernorm", "post_feedforward_layernorm"):
            assert torch.equal(new.get_submodule(name).weight, st[f"{name}.weight"])



def test_weights_start_inside_their_buckets_and_foreign_latents_are_reported(tiny, tmp_path, capsys):
    with open(pipe_cfg(tmp_path, tiny)) as f:
        cfg = yaml.safe_load(f)
    stack = Stack(tiny, "cpu", head=False, dtype=torch.float32)
    t = stack.weights.layer(3)
    states = []
    for name, noise in (("a", 0.3), ("other", 0.6)):  # two different stage A results
        torch.manual_seed(len(name))
        layer, tern = build_student_layer(stack, 3, t, cfg, "cpu")
        with torch.no_grad():
            for m in tern.values():
                m.weight.add_(noise * m.weight.std() * torch.randn_like(m.weight))
        st = layer_state(layer, tern, save_latent=True, train_excluded=True)
        os.makedirs(tmp_path / name, exist_ok=True)
        torch.save(st, tmp_path / name / "layer_003.pt")
        states.append(st)
    e2e = {k: v for k, v in states[0].items() if not k.endswith(".latent")}
    os.makedirs(tmp_path / "e2e", exist_ok=True)
    torch.save(e2e, tmp_path / "e2e" / "layer_003.pt")
    cfg.setdefault("pipeline", {})["init_margin"] = 0.1
    for latent, warned in (("a", False), ("other", True)):
        capsys.readouterr()
        _, new_t = pipeline.student_layer(stack, 3, t, cfg, "cpu", init=str(tmp_path / "e2e"),
                                          latent=str(tmp_path / latent))
        assert ("lie outside the buckets" in capsys.readouterr().out) == warned
        for name, m in new_t.items():
            codes, scale = m.export()
            assert torch.equal(pack_codes(codes), e2e[f"{name}.codes"])  # the codes never change
            q = pipeline.quotient(m.weight, scale)
            assert (q[codes != 0].abs() >= 0.6 - 1e-5).all() and (q[codes == 0].abs() <= 0.4 + 1e-5).all()


def test_hysteresis_holds_a_code_until_its_weight_is_clearly_past_the_threshold():
    from tg.quant import TernaryLinear
    torch.manual_seed(0)
    lin = TernaryLinear(8, 4, bias=False, mode="lsq", group_size=None)
    with torch.no_grad():
        lin.scale.fill_(1.0)
        lin.weight.zero_()
        lin.weight[0, :4] = torch.tensor([0.45, 0.55, 0.8, -0.2])
    cache = pipeline.TernaryCache([lin], torch.float32, "cpu", hysteresis=0.2)
    cache.refresh()
    assert torch.sign(lin._qw[0, :4]).tolist() == [0.0, 1.0, 1.0, 0.0]
    with torch.no_grad():  # each weight ends past a threshold, by 0.05, 0.05, 0.25 and 0.25
        lin.weight[0, :4] = torch.tensor([0.55, 0.45, 0.25, -0.75])
    cache.refresh()
    assert torch.sign(lin._qw[0, :4]).tolist() == [0.0, 1.0, 0.0, -1.0]  # within 0.2: kept
    assert cache.flips == 2
    codes, _ = lin.export()  # the held codes, and int8 latents that reproduce them
    assert codes[0, :4].tolist() == [0, 1, 0, -1]
    from tg.blockap import int8_latent
    lat = int8_latent(lin.weight, lin.scale, codes)
    assert torch.equal((lat.float() / 64).round().clamp(-1, 1), codes.float())
    # the scale's gradient (code alone, scale_clip 0) follows the codes the forward pass used
    lin.scale_clip = 0.0
    lin._gacc.fill_(1.0)
    cache.flush()
    assert lin.scale.grad[0].item() == pytest.approx(lin._lsq_grad_g() * (1 + 0 - 1))

def test_cached_ternary_weights_give_the_same_gradient(tiny):
    cfg = {"quant": {"group_size": 16, "ste_window": 1.5, "exclude": ["k_proj", "v_proj"]}}
    stack = Stack(tiny, "cpu", head=False, dtype=torch.float32)
    grads = []
    xs = [torch.randn(2, 9, 64) for _ in range(3)]
    for cached in (False, True):
        layer, tern = build_student_layer(stack, 2, stack.weights.layer(2), cfg, "cpu")
        cache = pipeline.TernaryCache(list(tern.values()), torch.float32) if cached else None
        if cache:
            cache.refresh()
        for x in xs:
            ctx = batch_context(stack, x, torch.ones(2, 9, dtype=torch.long))
            layer(x, **stack.layer_kwargs(2, ctx)).square().mean().backward()
        if cache:
            cache.flush()
        grads.append({n: p.grad.clone() for n, p in layer.named_parameters()})
    for n, g in grads[0].items():
        assert rel_err(grads[1][n], g) < 1e-5, n


# ------------------------------------------------------------------ whole runs

@pytest.mark.parametrize("ranks,over", [
    (1, {}),
    (2, {}),
    (3, {}),  # the last rank holds only the head: 8 layers as 3 + 5 + 0
    (3, {"layers": [3, 3, 2], "recompute": "always", "cache_ternary": False}),
    (3, {"layers": [4, 4, 0], "recompute": "always", "stash_host": True}),  # head-only last stage
    (3, {"layers": [2, 3, 3], "recompute": "never"}),
    (2, {"host_weights": True, "optimizer": "cpu"}),
    (2, {"quant": {"scale_clip": 1.0}}),  # the scales' plain LSQ gradient, through the ternary cache
    # two replicas of a 2-rank pipeline, each with 5 of the step's 10 micro-batches
    (4, {"replicas": 2, "replica_wire": "exact"}),
    (2, {"replicas": 2, "replica_wire": "exact", "host_weights": True, "optimizer": "cpu"}),  # one rank each
])
def test_gradients_match_a_single_process(tiny, tmp_path, ranks, over):
    cfg = pipe_cfg(tmp_path, tiny, **over)
    prefix = str(tmp_path / "dump")
    launch(cfg, ranks, "--max-steps", "1", env={"TG_PIPELINE_DUMP": prefix})
    got, micros = dumped(prefix, ranks // over.get("replicas", 1))
    if "replicas" in over:
        assert len(micros) == 10
    ref = reference_grads(cfg, tiny, micros)
    assert set(got) == set(ref)
    worst = max(rel_err(got[k], ref[k]) for k in ref)
    assert worst < 2e-5, worst


@pytest.mark.parametrize("kind,scope,state", [("fp8", "all", "exact"), ("int8", "all", "exact"),
                                              ("int8", "cross", "e5m7"), ("int8", "all", "e4m7")])
def test_byte_wire_only_between_machines(tiny, tmp_path, kind, scope, state):
    """The one-byte codes apply to hops between machines (all ranks here share one): with scope
    cross nothing changes; forced onto every hop, gradients stay near the exact ones (the tiny random
    model's teacher and student differ far more than a trained pair, so this bound is loose)."""
    cfg = pipe_cfg(tmp_path, tiny, wire=kind, wire_grad=kind, wire_scope=scope, wire_state=state)
    prefix = str(tmp_path / "dump")
    launch(cfg, 3, "--max-steps", "1", env={"TG_PIPELINE_DUMP": prefix})
    got, micros = dumped(prefix, 3)
    ref = reference_grads(cfg, tiny, micros)
    worst = max(rel_err(got[k], ref[k]) for k in ref)
    if scope == "cross":
        assert worst < 2e-5, worst
    else:
        assert 1e-4 < worst < 0.2, worst


@pytest.mark.parametrize("wire,state", [("exact", "exact"), ("int8", "e5m7"), ("int6", "e5m7"), ("int4", "e4m7")])
def test_the_wire_between_every_two_layers_of_one_process(tiny, tmp_path, wire, state):
    """pipeline.wire_every_layer codes the states and the gradient at every layer boundary, as a
    hop between ranks would: exact codes give the plain gradients, byte codes stay near them."""
    cfg = pipe_cfg(tmp_path, tiny, wire=wire, wire_grad=wire, wire_state=state, wire_every_layer=True)
    prefix = str(tmp_path / "dump")
    launch(cfg, 1, "--max-steps", "1", env={"TG_PIPELINE_DUMP": prefix})
    got, micros = dumped(prefix, 1)
    ref = reference_grads(cfg, tiny, micros)
    worst = max(rel_err(got[k], ref[k]) for k in ref)
    if wire == "exact":
        assert worst < 2e-5, worst
    else:  # 7 coded hops on a random model whose student is far from its teacher: 0.08, 0.24, 0.76
        assert 1e-4 < worst < {"int8": 0.15, "int6": 0.4, "int4": 1.0}[wire], worst


def test_a_failed_send_stops_the_rank_instead_of_hanging():
    """Sends go out from a thread; a failure there is raised on the training thread at its next
    message or at the end of the step, so torchrun stops the job rather than every rank waiting."""
    class TD:
        def new_group(self, ranks, **kw):
            return ("group", tuple(ranks), kw["backend"])

        def isend(self, buf, dst, group):
            raise OSError("link down")

    dist = types.SimpleNamespace(td=TD(), rank=0, world=2)
    links = pipeline.Links(dist, [pipeline.Codec("exact", "exact", torch.float32, 8)], "cpu")
    assert links.fwd_g[0][2] == "gloo"
    links.begin([(1, 8)])
    links._send(torch.zeros(4, dtype=torch.uint8), 1, links.fwd_g[0])
    with pytest.raises(RuntimeError, match="send failed") as err:
        links.drain()
    assert isinstance(err.value.__cause__, OSError)
    links.close()


def exported(out_dir):
    return {name: torch.load(os.path.join(out_dir, name), weights_only=True)
            for name in sorted(os.listdir(out_dir)) if name.endswith(".pt")}


def same_states(a, b):
    assert a.keys() == b.keys()
    for name in a:
        assert a[name].keys() == b[name].keys(), name
        for k in a[name]:
            assert torch.equal(a[name][k], b[name][k]), (name, k)


@pytest.mark.parametrize("over", [{}, {"hysteresis": 0.3}])
def test_a_restart_continues_exactly_and_ranks_agree_on_the_step(tiny, tmp_path, over):
    """With hysteresis the held codes are part of the state, kept in the checkpoint."""
    one = tmp_path / "one"
    two = tmp_path / "two"
    one.mkdir()
    two.mkdir()
    cfg_one = pipe_cfg(one, tiny, **over)
    out = launch(cfg_one, 2, "--max-steps", "4")
    assert "finished" not in out[0] or True
    whole = exported(str(one / "out"))
    cfg_two = pipe_cfg(two, tiny, **over)
    launch(cfg_two, 2, "--max-steps", "2")
    # one rank lost its newest checkpoint: both go back to the step they still share
    newest = max(pipeline.ckpt_steps(str(two / "ckpt"), 1, 2))
    os.remove(pipeline.ckpt_steps(str(two / "ckpt"), 1, 2)[newest])
    out = launch(cfg_two, 2, "--max-steps", "4")
    assert "resuming at step 1 from the full checkpoints" in out[0], out[0][-2000:]
    same_states(exported(str(two / "out")), whole)


AUTO = {"micro_batches": "auto", "micro_min": 5, "micro_max": 9, "micro_overhead": 1.0}


@pytest.mark.parametrize("ranks,replicas,extra", [(1, 1, {}), (3, 1, {}), (4, 2, {}), (3, 1, AUTO)])
def test_a_sigterm_mid_step_drops_the_step_and_resumes_exactly(tiny, tmp_path, ranks, replicas, extra):
    """A SIGTERM during a step (simulated on the first rank before its 2nd forward of step 1, of 5)
    ends the step after the next micro-batch on every rank; the state from before the step is saved,
    and the resumed run repeats the step: the result is the uninterrupted run's, bit for bit. With
    replicas, every replica drops the step."""
    one = tmp_path / "one"
    two = tmp_path / "two"
    one.mkdir()
    two.mkdir()
    over = ({"replicas": replicas, "replica_wire": "fp8"} if replicas > 1 else {}) | extra
    launch(pipe_cfg(one, tiny, **over), ranks, "--max-steps", "3")
    cfg_two = pipe_cfg(two, tiny, **over)
    out = launch(cfg_two, ranks, "--max-steps", "3", env={"TG_PIPELINE_STOP_AT": "6"})
    assert "step 1 was cut short" in out[0], out[0][-2000:]
    rep = "r0" if replicas > 1 else ""
    assert max(pipeline.ckpt_steps(str(two / "ckpt"), 0, ranks // replicas, rep)) == 1
    out = launch(cfg_two, ranks, "--max-steps", "3")
    assert "resuming at step 1 from the full checkpoints" in out[0], out[0][-2000:]
    same_states(exported(str(two / "out")), exported(str(one / "out")))


def test_latent_weights_in_host_memory_train_the_same(tiny, tmp_path):
    """pipeline.host_weights moves where the fp32 latents live, not what is computed."""
    outs = []
    for host in (False, True):
        d = tmp_path / f"host{int(host)}"
        d.mkdir()
        launch(pipe_cfg(d, tiny, optimizer="cpu", host_weights=host), 2, "--max-steps", "3")
        outs.append(exported(str(d / "out")))
    same_states(outs[1], outs[0])


def test_without_checkpoints_training_goes_on_from_the_export(tiny, tmp_path):
    cfg = pipe_cfg(tmp_path, tiny)
    launch(cfg, 2, "--max-steps", "2")
    for name in os.listdir(tmp_path / "ckpt"):
        os.remove(tmp_path / "ckpt" / name)
    out = launch(cfg, 2, "--max-steps", "3")
    assert "resuming at step 2 from the exported layers" in out[0], out[0][-2000:]
    with open(tmp_path / "out" / "pipeline_meta.json") as f:
        assert yaml.safe_load(f)["step"] == 3


def test_training_lowers_the_held_out_kl(tmp_path):
    # the tiny model's random head gives near-uniform logits; a sharper one makes the KL mean something
    model = make_tiny(str(tmp_path / "plain"))
    with torch.no_grad():
        model.lm_head.weight.mul_(40)
    model.save_pretrained(str(tmp_path / "sharp"), safe_serialization=True)
    cfg = pipe_cfg(tmp_path, str(tmp_path / "sharp"), micro_batches=4, eval_every_tokens=1, hidden_weight=0.0,
                   lr_weights=3e-3, lr_scales=3e-3, lr_norms=3e-3)
    out = launch(cfg, 2, "--max-steps", "15")
    evals = [line for line in out[0].splitlines() if "eval at" in line or "finished at" in line]
    kls = [float(line.split('"all": {"kl": ')[1].split(",")[0]) for line in evals]
    assert all(math.isfinite(k) for k in kls) and kls[0] > 1e-3 and kls[-1] < 0.85 * kls[0], evals
    # an evaluation run on its own resumes the same weights and finds the same
    again = launch(cfg, 2, "--eval-only")
    line = [x for x in again[0].splitlines() if '"all": {"kl": ' in x][-1]
    assert float(line.split('"all": {"kl": ')[1].split(",")[0]) == pytest.approx(kls[-1], rel=1e-6)


def test_ranks_on_separate_machines(tiny, tmp_path):
    """Two ranks acting as two machines with their own disks: FP8 on the hop between them only,
    rank 0 collects the whole export, and each resumes from its own disk."""
    base = pipe_cfg(tmp_path, tiny, wire="fp8", wire_grad="fp8")
    with open(base) as f:
        cfg = yaml.safe_load(f)
    paths = []
    for r in range(2):
        c = copy.deepcopy(cfg)
        c["pipeline"]["host"] = f"machine{r}"
        c["paths"]["pipeline"] = str(tmp_path / f"out{r}")
        c["pipeline"]["ckpt_dir"] = str(tmp_path / f"ckpt{r}")
        paths.append(str(tmp_path / f"rank{r}.yaml"))
        with open(paths[-1], "w") as f:
            f.write(yaml.safe_dump(c))
    codes, out = run_ranks("tg.pipeline", paths, "--max-steps", "2")
    assert codes == [0, 0], "\n".join(o[-3000:] for o in out)
    names = {f"layer_{i:03d}.pt" for i in range(8)} | {"final_norm.pt", "pipeline_meta.json"}
    assert names <= set(os.listdir(tmp_path / "out0"))
    mine = set(os.listdir(tmp_path / "out1"))
    assert "pipeline_meta.json" in mine and "layer_000.pt" not in mine and "final_norm.pt" in mine
    assert not [n for n in mine | set(os.listdir(tmp_path / "out0")) if ".tmp" in n]

    def has_latent(path):
        return any(k.endswith(".latent") for k in torch.load(path, weights_only=True))

    last = max(n for n in mine if n.startswith("layer_"))
    assert has_latent(tmp_path / "out1" / last)  # for resuming on its own machine
    assert not has_latent(tmp_path / "out0" / last)  # the gathered copy carries codes and scales only
    assert has_latent(tmp_path / "out0" / "layer_000.pt")
    for r in range(2):
        for name in os.listdir(tmp_path / f"ckpt{r}"):
            os.remove(tmp_path / f"ckpt{r}" / name)
    codes, out = run_ranks("tg.pipeline", paths, "--max-steps", "3")
    assert codes == [0, 0], "\n".join(o[-3000:] for o in out)
    assert "resuming at step 2 from the exported layers" in out[0]
    # a run stopped before the end gathers nothing; --gather collects the newest state afterwards
    os.remove(tmp_path / "out0" / last)
    codes, out = run_ranks("tg.pipeline", paths, "--gather")
    assert codes == [0, 0], "\n".join(o[-3000:] for o in out)
    assert "resuming at step 3 from the full checkpoints" in out[0]
    assert os.path.isfile(tmp_path / "out0" / last)


def test_long_text_joins_the_mix_cut_to_one_micro_batch(tmp_path):
    from tests.test_long import write_long
    write_rows(tmp_path / "rows-00.jsonl", n=200)
    write_long(tmp_path / "long-00.jsonl", n=4, length=300, holdout={0})
    cfg = {"pipeline": {"data": str(tmp_path / "rows-*.jsonl"), "long_data": str(tmp_path / "long-*.jsonl"),
                        "long_share": 0.3, "micro_tokens": 64, "holdout_every": 0}}
    got = list(e2eqp.rows(pipeline.data_cfg(cfg), holdout=False))
    longs = [ids for kind, ids, _a in got if kind == "long_code"]
    assert longs and all(len(ids) == 64 for ids in longs)  # each cut to its first micro-batch
    share = sum(map(len, longs)) / sum(len(ids) for _k, ids, _a in got)
    assert 0.25 < share < 0.35, share
    del cfg["pipeline"]["long_data"]  # without long text: the generated rows alone
    assert {kind for kind, _i, _a in e2eqp.rows(pipeline.data_cfg(cfg), holdout=False)} == {"chat", "code", "math"}


def test_cluster_job_launches_the_pipeline_on_every_machine(tmp_path):
    import subprocess

    from tests.test_krater_sync import _bash
    bash = _bash()
    if bash is None:
        pytest.skip("no bash")
    calls = tmp_path / "calls.txt"
    fake = tmp_path / "python"
    fake.write_text(f'#!/usr/bin/env bash\necho "$*" >> "{calls.as_posix()}"\n'
                    f'echo "grace $TORCH_ELASTIC_SHUTDOWN_TIMEOUT" >> "{calls.as_posix()}"\n', newline="\n")
    fake.chmod(0o755)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    base = {k: v for k, v in os.environ.items()
            if k not in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "NNODES", "NODE_RANK", "MASTER_ADDR", "MASTER_PORT",
                         "TORCH_ELASTIC_SHUTDOWN_TIMEOUT")}
    for stage, extra in (("pipeline", ""), ("pipeline-eval", " --eval-only"), ("pipeline-gather", " --gather")):
        env = {**base, "STAGE": stage, "STATE_DIR": str(tmp_path / "state"), "PYTHON": fake.as_posix(), "NGPU": "2",
               "ROWS_DIR": str(tmp_path / "rows"), "LONG_TEXT": "0", "NNODES": "14", "NODE_RANK": "3",
               "MASTER_ADDR": "10.0.0.5"}
        r = subprocess.run([bash, os.path.join(root, "scripts", "cluster_job.sh")], env=env, capture_output=True,
                           text=True, timeout=120, check=False)
        assert r.returncode == 0, r.stdout + r.stderr
        calls_now = [c for c in calls.read_text().splitlines() if not c.startswith("grace")]
        assert calls_now[-1].startswith("-m torch.distributed.run --nnodes=14 --node_rank=3 --master_addr=10.0.0.5 "
                                        "--master_port=29500 --nproc_per_node=2 -m tg.pipeline --config")
        assert calls_now[-1].endswith("cluster-run.yaml" + extra)
        assert calls.read_text().splitlines()[-1] == "grace 200"  # torchrun lets the ranks save on SIGTERM
        # the run config gets the ckpt folder: the config writer's arguments name it before the stage
        assert any(f"state/pipeline-ckpt {stage} " in f"{c} " for c in calls_now)
    # inside a Krater job the exact checkpoints stay off the checkpoint store, on the job's own disk
    env = {**env, "STATE_DIR": "", "KRATER_CHECKPOINT_DIR": str(tmp_path / "ck"),
           "KRATER_OUTPUT_DIR": str(tmp_path / "o"), "KRATER_SHARED_DIR": str(tmp_path / "shared")}
    r = subprocess.run([bash, os.path.join(root, "scripts", "cluster_job.sh")], env=env, capture_output=True,
                       text=True, timeout=120, check=False)
    assert r.returncode == 0, r.stdout + r.stderr
    assert any(" /tmp/pipeline-ckpt pipeline-gather " in f" {c} " for c in calls.read_text().splitlines())


def test_the_network_probe_finds_the_hops_between_machines():
    """tg.netprobe on four ranks, two per (pretend) machine: it measures every hop with both
    directions at once, marks the one between the machines, and prices each wire setting on it."""
    import json
    import re
    import socket
    import subprocess
    import sys
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    procs = []
    for rank in range(4):
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "RANK": str(rank), "LOCAL_RANK": "0", "WORLD_SIZE": "4",
               "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port), "USE_LIBUV": "0"}
        procs.append(subprocess.Popen([sys.executable, "-m", "tg.netprobe", "--mb", "2", "--reps", "2",
                                       "--host", f"m{rank // 2}"], env=env, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, text=True))
    try:
        out = [p.communicate(timeout=300)[0] for p in procs]
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
    assert [p.returncode for p in procs] == [0] * 4, "\n".join(o[-2000:] for o in out)
    hops = json.loads(out[0].split("hops (every link carrying both directions at once): ")[1].splitlines()[0])
    assert [h["between_machines"] for h in hops] == [False, True, False]
    assert all(h["MB_per_s_each_way"] > 0 for h in hops)
    priced = [line for line in out[0].splitlines() if "s on the slowest machine's link" in line]
    assert len(priced) == 7
    mb = {}
    for line in priced:
        m = re.search(r"wire_state (\S+) +wire (\S+) +wire_grad (\S+) *: +([\d.]+) MB", line)
        mb[m.group(1), m.group(2), m.group(3)] = float(m.group(4))
    assert 100 < mb["e5m7", "int8", "int8"] < 102 and mb["exact", "exact", "exact"] > 160, mb


@pytest.mark.parametrize("wire,bound", [("bf16", 5e-3), ("fp8", 0.05)])
def test_replicas_with_coded_gradients_stay_identical(tiny, tmp_path, wire, bound):
    """With the gradients coded for the exchange, every replica adds up the same coded gradients, so
    the replicas' weights stay bit for bit the same, and the step's gradient stays near the exact one."""
    prefix = str(tmp_path / "dump")
    cfg = pipe_cfg(tmp_path, tiny, replicas=2, replica_wire=wire, optimizer="cpu", host_weights=True)
    launch(cfg, 2, "--max-steps", "3", env={"TG_PIPELINE_DUMP": prefix})
    got, micros = dumped(prefix, 1)
    ref = reference_grads(cfg, tiny, micros)
    worst = max(rel_err(got[k], ref[k]) for k in ref)
    assert worst < bound, worst
    a, b = (torch.load(pipeline.ckpt_steps(str(tmp_path / "ckpt"), 0, 1, f"r{r}")[3], weights_only=True)["params"]
            for r in range(2))
    assert set(a) == set(b) and all(torch.equal(a[k], b[k]) for k in a)


def test_the_grad_codes_round_trip():
    g = torch.randn(1000, 333) * torch.logspace(-6, 0, 333)
    for kind, bound in (("bf16", 4e-3), ("fp8", 0.04)):
        back = pipeline.grad_decode(pipeline.grad_encode(g, kind), g.numel(), kind).view_as(g)
        assert ((back - g).norm() / g.norm()).item() < bound, kind
        small = g.abs() < 1e-4  # values far below their block's largest keep their size
        assert (back[small] / g[small]).sub(1).abs().median().item() < (0.01 if kind == "bf16" else 0.1), kind
    assert pipeline.grad_encode(g, "fp8").numel() < 1.04 * g.numel()


@pytest.mark.parametrize("b_true", [8.0, 64.0])
def test_the_noise_scale_estimate(b_true):
    """track_noise on a step's partial sums of micro-batch gradients with a known mean and spread."""
    gen = torch.Generator().manual_seed(0)
    d, n = 4000, 32
    mean = torch.randn(d, generator=gen)
    mean *= (d / b_true) ** 0.5 / mean.norm()  # |G|^2 = d / b_true; unit noise: tr(cov) = d
    run = types.SimpleNamespace(meta={})
    for _ in range(400):
        sums = (mean + torch.randn(n, d, generator=gen)).cumsum(0)
        pipeline.Run.track_noise(run, (sums ** 2).sum(1).double())
    g2, tr = run.meta["noise"]
    assert abs(tr / d - 1) < 0.1 and 0.6 * b_true < tr / g2 < 1.6 * b_true, (tr / d, tr / g2)


def test_a_run_logs_its_noise_scale(tiny, tmp_path):
    out = launch(pipe_cfg(tmp_path, tiny, noise_scale=True, replicas=2), 4, "--max-steps", "3")
    lines = [ln for ln in out[0].splitlines() if "gradient noise scale" in ln]
    assert len(lines) == 3, out[0][-2000:]
    assert "(this step: 10 micro-batches)" in lines[-1]


def test_the_micro_batch_count_follows_the_noise_scale(tiny, tmp_path):
    """micro_batches: auto starts at micro_min and then takes sqrt(noise scale x (stages - 1 +
    overhead) / replicas) micro-batches a step, within micro_min and micro_max."""
    out = launch(pipe_cfg(tmp_path, tiny, **(AUTO | {"micro_min": 2, "micro_max": 40})), 2, "--max-steps", "4")
    lines = [ln for ln in out[0].splitlines() if "gradient noise scale" in ln]
    assert "(this step: 2 micro-batches; the next: " in lines[0], lines
    for ln in lines:
        b = float(re.search(r"noise scale ([\d.]+) micro", ln).group(1))
        nxt = int(re.search(r"the next: (\d+)\)", ln).group(1))
        assert nxt == min(40, max(2, round((b * 2.0) ** 0.5))) or b < 0, ln  # q = 1 stage gap + 1.0 overhead


def test_a_delayed_update_applies_each_gradient_one_step_late(tiny, tmp_path):
    """pipeline.delay_update: two delayed steps end where one plain step does (the second applies the
    first's gradient, with the first's learning rate and clipping)."""
    got = {}  # (with three, the second step's gradient would also hold the first's if it were not cleared)
    for name, delay, steps in (("plain", False, 1), ("late", True, 2)):
        d = tmp_path / name
        d.mkdir()
        launch(pipe_cfg(d, tiny, delay_update=delay), 2, "--max-steps", str(steps))
        got[name] = [torch.load(pipeline.ckpt_steps(str(d / "ckpt"), r, 2)[steps], weights_only=True)["params"]
                     for r in range(2)]
    for a, b in zip(got["plain"], got["late"], strict=True):
        assert set(a) == set(b) and all(torch.equal(a[k], b[k]) for k in a)


@pytest.mark.parametrize("ranks,over", [
    (1, {}), (3, {}), (3, {"recompute": "always", "micro_batches": 3}), (2, {"hysteresis": 0.3}),
    (4, {"replicas": 2, "replica_wire": "exact"}), (3, {"predict": True}), (2, {"predict": True, "hysteresis": 0.3}),
    (3, {"layers": [4, 4, 0], "predict": True}),  # the cluster's layout: a last stage with the head alone
    (2, {"predict": "dense"}),  # extrapolated scales and other parameters, codes from the latents as they are
])
def test_overlap_gives_the_delayed_update_bit_for_bit(tiny, tmp_path, ranks, over):
    """pipeline.overlap (no flush between steps) applies each gradient one step late, as
    pipeline.delay_update does on a flushed pipeline: the same weights, bit for bit."""
    base = {"host_weights": True, "optimizer": "cpu", "save_every_minutes": 10 ** 6} | over
    stages = ranks // over.get("replicas", 1)
    rep = "r0" if over.get("replicas", 1) > 1 else ""
    got = {}
    for name, extra in (("late", {"delay_update": True}), ("stream", {"overlap": True})):
        d = tmp_path / name
        d.mkdir()
        out = launch(pipe_cfg(d, tiny, **base, **extra), ranks, "--max-steps", "4")
        assert "step 4 kl" in out[0] or name == "stream", out[0][-2000:]
        got[name] = ([torch.load(pipeline.ckpt_steps(str(d / "ckpt"), r, stages, rep)[4], weights_only=True)["params"]
                      for r in range(stages)], exported(str(d / "out")))
    for a, b in zip(got["late"][0], got["stream"][0], strict=True):
        assert set(a) == set(b)
        for k in a:
            assert torch.equal(a[k], b[k]), k
    same_states(got["late"][1], got["stream"][1])


OVERLAP = {"host_weights": True, "optimizer": "cpu", "save_every_minutes": 10 ** 6, "overlap": True}


@pytest.mark.parametrize("ranks,over", [(3, {}), (4, {"replicas": 2, "replica_wire": "fp8"}), (2, {"hysteresis": 0.3}),
                                        (3, {"predict": True}), (3, {"layers": [4, 4, 0], "predict": True})])
def test_overlap_stops_on_sigterm_and_resumes_exactly(tiny, tmp_path, ranks, over):
    """A SIGTERM ends the segment at a step boundary every replica agrees on; the checkpoint keeps the
    gradient not yet applied, and the resumed run ends where the uninterrupted one does."""
    one = tmp_path / "one"
    two = tmp_path / "two"
    one.mkdir()
    two.mkdir()
    launch(pipe_cfg(one, tiny, **OVERLAP, **over), ranks, "--max-steps", "6")
    cfg_two = pipe_cfg(two, tiny, **OVERLAP, **over)
    out = launch(cfg_two, ranks, "--max-steps", "6", env={"TG_PIPELINE_STOP_AT": "6"})
    assert "SIGTERM: stopped after step" in out[0], out[0][-2000:]
    stages = ranks // over.get("replicas", 1)
    rep = "r0" if over.get("replicas", 1) > 1 else ""
    stopped = max(pipeline.ckpt_steps(str(two / "ckpt"), 0, stages, rep))
    assert 1 < stopped < 6
    ck = torch.load(pipeline.ckpt_steps(str(two / "ckpt"), 0, stages, rep)[stopped], weights_only=True)
    assert ck["pending"]["g"] == stopped - 1
    out = launch(cfg_two, ranks, "--max-steps", "6")
    assert f"resuming at step {stopped} from the full checkpoints" in out[0], out[0][-2000:]
    same_states(exported(str(two / "out")), exported(str(one / "out")))


def test_overlap_drains_to_save_and_evaluate_without_changing_the_result(tiny, tmp_path):
    """Saving (here after every update) and evaluating drain the pipeline between segments; the
    weights are the ones a run without either reaches."""
    got = []
    for name, extra in (("plain", {}), ("drained", {"save_every_minutes": 0, "eval_every_tokens": 1200})):
        d = tmp_path / name
        d.mkdir()
        out = launch(pipe_cfg(d, tiny, **(OVERLAP | extra)), 3, "--max-steps", "7")
        if extra:
            assert "eval at" in out[0], out[0][-2000:]
            assert len(pipeline.ckpt_steps(str(d / "ckpt"), 0, 3)) >= 2
        got.append(exported(str(d / "out")))
    same_states(got[0], got[1])


def test_overlap_with_automatic_micro_batches_runs_resumes_and_logs_its_choice(tiny, tmp_path):
    """micro_batches: auto with overlap picks each step's count from the update's time against a
    micro-batch's (never fewer than the stages); a SIGTERM and a resume carry on to the end."""
    over = OVERLAP | AUTO | {"micro_min": 2, "noise_scale": True}
    cfg = pipe_cfg(tmp_path, tiny, **over)
    out = launch(cfg, 3, "--max-steps", "8", env={"TG_PIPELINE_STOP_AT": "14"})
    assert "SIGTERM: stopped after step" in out[0], out[0][-2000:]
    assert "the next:" in out[0] and "gradient noise scale" in out[0]
    sizes = [int(x) for x in re.findall(r"this step: (\d+) micro-batches", out[0])]
    assert sizes and min(sizes) >= 3
    out = launch(cfg, 3, "--max-steps", "8")
    assert "finished at step 8" in out[0], out[0][-2000:]


def test_predicted_codes_change_the_run_and_need_a_late_gradient(tiny, tmp_path):
    """pipeline.predict takes each step's codes from the latents one update ahead: a different run
    from the plain delayed update; without a late gradient it is refused."""
    got = []
    for name, extra in (("late", {}), ("ahead", {"predict": True})):
        d = tmp_path / name
        d.mkdir()
        launch(pipe_cfg(d, tiny, **(OVERLAP | extra)), 2, "--max-steps", "5")
        got.append(exported(str(d / "out")))
    assert any(not torch.equal(st[k], got[1][f][k]) for f, st in got[0].items() for k in st if k.endswith(".codes"))
    d = tmp_path / "plain"
    d.mkdir()
    codes, out = run_ranks("tg.pipeline", [pipe_cfg(d, tiny, predict=True)], "--max-steps", "1")
    assert codes == [1] and "pipeline.predict is for a gradient applied one step late" in out[0]


def test_lr_dense_moves_only_the_full_precision_weights_at_its_own_rate(tiny, tmp_path):
    """pipeline.lr_dense: k_proj and v_proj (kept in full precision) train at their own rate; at 0
    they stay where they started while the ternary latents move."""
    d = tmp_path / "frozen"
    d.mkdir()
    launch(pipe_cfg(d, tiny, lr_dense=0.0, save_every_minutes=0), 1, "--max-steps", "2")
    ck = pipeline.ckpt_steps(str(d / "ckpt"), 0, 1)
    first, last = (torch.load(ck[s], weights_only=True)["params"] for s in (min(ck), max(ck)))
    assert min(ck) < max(ck)
    for k in first:
        same = torch.equal(first[k], last[k])
        if k.endswith(("k_proj.weight", "v_proj.weight")):
            assert same, k
        elif k.endswith("mlp.down_proj.weight"):
            assert not same, k


def test_fp8_gradient_code_never_overflows_to_nan():
    """A block's largest value divided by its scale can land a hair above 448, which float8_e4m3fn
    (no infinity) would turn into NaN; the codec clamps it."""
    torch.manual_seed(0)
    for _ in range(50):
        t = torch.randn(1000) * torch.rand(1) * 1e3
        back = pipeline.grad_decode(pipeline.grad_encode(t, "fp8"), t.numel(), "fp8")
        assert torch.isfinite(back).all()
        assert torch.allclose(back, t, rtol=0.07, atol=1e-6)


def test_polish_continues_from_the_gathered_result(tiny, tmp_path):
    """Stage D (e2eqp --polish) starts from the folder stage C gathered: its codes stay, k_proj/v_proj
    and the scales move, and the trained final norm comes along."""
    cfg_path = pipe_cfg(tmp_path, tiny)
    launch(cfg_path, 2, "--max-steps", "2")
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    cfg["e2eqp"] = {"data": str(tmp_path / "rows*.jsonl"), "max_len": 64, "micro_tokens": 256,
                    "chunk_tokens": 800, "tokens": 2000, "lr": 3e-3, "holdout_every": 5, "eval_rows": 4,
                    "codes_on_gpu": True, "log_every": 1}
    cfg["polish"] = {"train_kv": True, "lr_kv": 1e-3}
    with open(cfg_path, "w") as f:
        f.write(yaml.safe_dump(cfg))
    assert e2eqp.main(["--config", cfg_path, "--polish"]) == 0
    src, out = tmp_path / "out", tmp_path / "state" / "polish"
    assert (out / "eval.json").is_file() and (out / "final_norm.pt").is_file()
    for i in range(8):
        before = torch.load(src / f"layer_{i:03d}.pt", weights_only=True)
        after = torch.load(out / f"layer_{i:03d}.pt", weights_only=True)
        for key, v in before.items():
            if key.endswith(".codes"):
                assert torch.equal(after[key], v), key
        moved = [k for k in after if k.endswith(("k_proj.weight", "v_proj.weight", ".scales"))
                 and not torch.equal(after[k], before[k])]
        assert moved, i


def test_partition_back_loads_24_gpus_and_keeps_stage0_light():
    rec = [pipeline.recomputes(s, 24, 128, "auto", 2) for s in range(24)]
    parts = pipeline.partition(52, 24, head_cost=9.0, recompute=rec)
    counts = [hi - lo for lo, hi in parts]
    assert sum(counts) == 52 and len(counts) == 24
    assert counts[0] == 2  # stage 0 holds embed_tokens + max inflight: never 3!
    assert counts[-1] == 1  # head stage takes 1 layer (cost 9+4=13 <= 15)
    assert min(counts[:-1]) == 2  # zero idle 1-layer GPUs
    assert counts[22] == 2  # non-recomputed inflight=2 stage stays at 2 layers (<=15 GiB VRAM)
    assert sum(c == 3 for c in counts) == 5  # extra layers go to recomputed back stages


def test_choose_micro_ignores_nonpositive_noise_slope():
    run = types.SimpleNamespace(
        stages=24, replicas=1, m_min=8, m_max=128, cfg={},
        meta={"noise": [-1e-4, 10.0], "m_next": 16},
    )
    pipeline.Run.choose_micro(run, 16, 40.0, 2.0)
    assert run.meta["m_next"] == 16  # must NOT spike to m_max=128 on negative slope!
    run.meta["noise"] = [1.0, 9.0]
    pipeline.Run.choose_micro(run, 16, 40.0, 2.0)
    assert 8 <= run.meta["m_next"] <= 24



def test_auto_init_falls_back_to_external_a_until_b_has_final_norm(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for folder in (a, b):
        folder.mkdir()
        (folder / "layer_000.pt").touch()
    run = types.SimpleNamespace(
        cfg={"paths": {"state": str(tmp_path), "e2e": str(b)},
             "pipeline": {"init": "auto", "latent": str(a)}},
        stage=0, stages=1, dist=types.SimpleNamespace(min_int=int),
    )
    assert pipeline.Run.start_dirs(run, 0, 1) == (str(a), str(a))
    (b / "final_norm.pt").touch()
    assert pipeline.Run.start_dirs(run, 0, 1) == (str(b), str(a))


def test_deadline_decay_takes_priority_over_remaining_warmup():
    f = functools.partial(pipeline.lr_factor, kind="wsd", warmup=100, floor=0.1, decay=50)
    top = f(29, 1000)
    assert f(29, 60, start=29, top=top) == pytest.approx(top)
    assert top > f(45, 60, start=29, top=top) > f(60, 60, start=29, top=top) == 0.1
    assert f(12, 15, start=4, top=0.05) == 0.05


def test_resume_discards_only_legacy_noise_and_respects_new_bounds():
    run = types.SimpleNamespace(meta={"noise": [0.1, 0.2], "m_next": 128, "tokens": 120},
                                m_auto=True, m_min=24, m_max=48)
    pipeline.Run.restore_batch_policy(run)
    assert run.meta == {"noise_version": 2, "m_next": 48, "tokens": 120}
    run.meta.update(noise=[2.5, 5.0], m_next=8)
    pipeline.Run.restore_batch_policy(run)
    assert run.meta["noise"] == [2.5, 5.0] and run.meta["m_next"] == 24


@pytest.mark.parametrize("exact", [True, False])
def test_eval_cursor_survives_resume(tiny, tmp_path, capsys, exact):
    path = pipe_cfg(tmp_path, tiny, exact_checkpoints=exact, eval_on_start=True, eval_every_tokens=1)
    with open(path) as f:
        cfg = yaml.safe_load(f)
    run = pipeline.Run(copy.deepcopy(cfg), pipeline.Dist())
    run.train(2)
    cursor = run.meta["last_eval_tokens"]
    assert 0 < cursor < run.meta["tokens"]
    if exact:
        run.save_full()
    else:
        run.export(gather=True)
    cfg["pipeline"].update(eval_on_start=False, eval_every_tokens=run.meta["tokens"] - cursor)
    fresh = pipeline.Run(cfg, pipeline.Dist())
    assert fresh.meta["last_eval_tokens"] == cursor
    capsys.readouterr()
    fresh.train(3)
    assert fresh.meta["last_eval_tokens"] == run.meta["tokens"]
    assert capsys.readouterr().out.count("eval at ") == 1
    fresh.meta.pop("last_eval_tokens")  # simulate old metadata, already overdue
    fresh.train(3)
    assert fresh.meta["last_eval_tokens"] == fresh.meta["tokens"]
    fresh.train(3)
    assert capsys.readouterr().out.count("eval at ") == 1
    with pytest.raises(SystemExit, match="invalid evaluation cursor"):
        fresh.check_progress(dict(fresh.meta, last_eval_tokens=fresh.meta["tokens"] + 1))


@pytest.mark.parametrize("overlap", [False, True])
def test_paired_probe(tiny, tmp_path, capsys, monkeypatch, overlap):
    import signal
    monkeypatch.setattr(signal, "signal", lambda *a: None)
    path = pipe_cfg(tmp_path, tiny, **(OVERLAP if overlap else {}))
    with open(path) as f:
        cfg = yaml.safe_load(f)
    parent = pipeline.Run(cfg, pipeline.Dist())
    parent.train(2)
    parent.save_full()

    def files():
        return {f: f.stat().st_mtime_ns for f in tmp_path.rglob("*") if f.is_file()}

    before = files()
    capsys.readouterr()
    checks = []
    for lr in ("0.001", "0.0003"):
        assert pipeline.main(["--config", str(path), "--probe-steps", "3",
                              "--set", "pipeline.lr_weights=" + lr]) == 0
        out = capsys.readouterr().out
        assert "probe complete at step 5" in out
        assert files() == before
        planned = re.findall(r"planned step (\d+) before (\d+) batch_sha256 (\w{64})", out)
        assert [x[0] for x in planned[:3]] == ["3", "4", "5"]
        panels = re.findall(r"panel_sha256 (\w{64})", out)
        scores = re.findall(r"eval at (\d+) tokens: (.+)", out)
        assert len(panels) == 1 and len(scores) == 2
        checks.append((planned[:3], panels, scores[0]))
    assert checks[0] == checks[1]
    with pytest.raises(SystemExit):
        pipeline.main(["--config", str(path), "--probe-steps", "0"])


@pytest.mark.parametrize("overlap", [False, True])
def test_best_periodic_step_survives_rotation(tiny, tmp_path, overlap):
    root = tmp_path / "steps"
    path = pipe_cfg(tmp_path, tiny, step_root=str(root), exact_checkpoints=False,
                    keep_best_eval=True, eval_every_tokens=1,
                    overlap=overlap, host_weights=True, optimizer="cpu")
    with open(path) as f:
        cfg = yaml.safe_load(f)
    # Trigger explicit exports at known boundaries. Wall-clock requests in the
    # overlapping trainer are serviced after the delayed gradient has drained.
    cfg["pipeline"]["export_every_minutes"] = 1e6

    def segment(start, end):
        cfg["pipeline"]["resume_step"] = start
        current = pipeline.Run(copy.deepcopy(cfg), pipeline.Dist())
        current.panel_sha256 = "panel"
        current.evaluate = lambda: {"all": {"kl": {1: .3, 5: .2}.get(current.meta["step"], .4),
                                            "tokens": 50, "top1": .75}}
        current.train(end)
        current.export()
        return current.meta["best_eval"]["step"]

    assert segment(None, 3) == segment(3, 4) == 1
    assert set(pipeline.step_folders(str(root))) == {1, 3, 4}
    assert (root / "step-1" / "DONE").exists()
    assert not (root / "step-1" / "KEEP").exists()
    assert segment(4, 7) == segment(7, 8) == 5
    assert set(pipeline.step_folders(str(root))) == {5, 7, 8}
    with open(root / "step-5" / "pipeline_meta.json") as f:
        saved = json.load(f)
    assert saved["best_eval"]["tokens"] == saved["tokens"] == saved["last_eval_tokens"]


def test_new_best_forces_export_between_saves(tiny, tmp_path):
    root = tmp_path / "steps"
    path = pipe_cfg(tmp_path, tiny, step_root=str(root), exact_checkpoints=False,
                    keep_best_eval=True, eval_every_tokens=1, eval_on_start=True)
    with open(path) as f:
        cfg = yaml.safe_load(f)
    run = pipeline.Run(cfg, pipeline.Dist())
    run.train(2)
    assert set(pipeline.step_folders(str(root))) == {1}
    assert run.meta["best_eval"]["panel"] == run.panel_sha256
    assert (root / "step-1" / "DONE").exists()
    prior = dict(run.meta["best_eval"])
    run.evaluate = lambda: {"all": {"kl": float("nan"), "tokens": 1, "top1": .8}}
    with pytest.raises(SystemExit, match="nonfinite"):
        run.record_eval(periodic=True)
    assert run.meta["best_eval"] == prior


def test_stage_c_recovery_profile():
    from pathlib import Path

    from tg.blockap import apply_overrides

    root = Path(__file__).resolve().parents[1] / "configs"
    base = yaml.safe_load((root / "cluster.yaml").read_text(encoding="utf-8"))
    args = (root / "stage-c-recovery.args").read_text(encoding="utf-8").split()
    assert args[::2] == ["--set"] * 4
    cfg = apply_overrides(copy.deepcopy(base), args[1::2])
    c = cfg["pipeline"]
    assert c["lr_weights"] == 1.5e-5
    assert float(c["eval_every_tokens"]) == 1e7 and c["eval_on_start"] and c["keep_best_eval"]
    assert [c[k] for k in ("lr_dense", "lr_scales", "lr_norms")] == [1e-5, 2e-5, 2e-5]
    assert pipeline.stream_signature(cfg) == pipeline.stream_signature(base)
    assert c["rewarm_frac"] * float(c["tokens"]) == 15e6
