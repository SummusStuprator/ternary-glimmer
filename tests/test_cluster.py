"""The single-machine cluster pipeline on a tiny random Muse Glimmer model (CPU, no downloads)."""

from __future__ import annotations

import copy
import json
import os

import pytest
import torch
import yaml

from tg import blockap
from tg.stream import (
    Stack,
    dequant,
    pack_codes,
    padded_batch,
    student_params,
    unpack_codes,
)

TEXT = {"vocab_size": 256, "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 8,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "sliding_window": 8,
        "bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 0}
VISION = {"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1, "num_attention_heads": 2}


def make_tiny(path, seed=0):
    from transformers.models.muse_glimmer import configuration_muse_glimmer as C
    from transformers.models.muse_glimmer import modeling_muse_glimmer as M
    torch.manual_seed(seed)
    cfg = C.MuseGlimmerConfig(text_config=TEXT, vision_config=VISION)
    model = M.MuseGlimmerForConditionalGeneration(cfg).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name and p.dim() == 1:
                p.normal_(0, 0.1)  # non-trivial norms, so a wrong norm path shows
    model.save_pretrained(path, safe_serialization=True)
    return model


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny")
    model = make_tiny(str(path))
    return str(path), model


def test_pack_roundtrip():
    codes = torch.randint(-1, 2, (6, 32), dtype=torch.int8)
    packed = pack_codes(codes)
    assert packed.dtype == torch.uint8 and packed.shape == (6, 8)
    assert torch.equal(unpack_codes(packed, torch.int8), codes)


def test_streamed_teacher_matches_hf(tiny):
    path, model = tiny
    stack = Stack(path, "cpu", dtype=torch.float32)
    seqs = [[5, 9, 33, 7, 100, 3, 4, 8, 9, 10, 11, 12], [17, 4, 2, 99, 1]]
    ids, attn, pos = padded_batch(seqs)
    x = stack.embed(ids)
    ctx = stack.context(x, attn, pos)
    for i in range(stack.n_layers):
        x = stack.run(i, stack.teacher_params(i), x, ctx)
    logits = stack.head(stack.final(x))
    with torch.no_grad():
        ref = model(input_ids=ids, attention_mask=attn).logits
    real = attn.bool()
    torch.testing.assert_close(logits[real], ref[real], atol=1e-4, rtol=1e-4)


def test_exact_ternary_student_matches_teacher(tmp_path):
    # a teacher whose linears are exactly codes x bf16 group scales: the student reproduces it
    model = make_tiny(str(tmp_path / "t"), seed=1)
    sd = model.state_dict()
    states = {}
    with torch.no_grad():
        for i in range(TEXT["num_hidden_layers"]):
            state = {}
            for name in blockap.LINEARS:
                key = f"model.language_model.layers.{i}.{name}.weight"
                w = sd[key]
                codes = torch.randint(-1, 2, w.shape, dtype=torch.int8)
                scales = (torch.rand(w.shape[0], w.shape[1] // 16) * 0.1 + 0.01).bfloat16().float()
                sd[key].copy_(dequant(codes, scales).float())
                state[f"{name}.codes"] = pack_codes(codes)
                state[f"{name}.scales"] = scales
            for name in blockap.NORMS:
                state[f"{name}.weight"] = sd[f"model.language_model.layers.{i}.{name}.weight"].float()
            states[i] = state
    model.save_pretrained(str(tmp_path / "t"), safe_serialization=True)
    stack = Stack(str(tmp_path / "t"), "cpu", dtype=torch.float32)
    ids, attn, pos = padded_batch([[3, 4, 5, 6, 7, 8, 9, 10, 11], [12, 13, 14]])
    xt = xs = stack.embed(ids)
    ctx = stack.context(xt, attn, pos)
    for i in range(stack.n_layers):
        xt = stack.run(i, stack.teacher_params(i), xt, ctx)
        xs = stack.run(i, student_params(states[i], "cpu", dtype=torch.float32), xs, ctx)
    torch.testing.assert_close(xs[attn.bool()], xt[attn.bool()], atol=1e-5, rtol=1e-5)


def test_int8_latent_reproduces_codes():
    torch.manual_seed(0)
    w = torch.randn(16, 64)
    scale = torch.rand(16, 4) + 0.2
    from tg.quant import quotient, ternary_codes
    # put weights right at the rounding boundaries
    w[0, :16] = 0.5 * scale[0, 0] + torch.linspace(-1e-3, 1e-3, 16)
    codes = ternary_codes(w, scale)
    lat = blockap.int8_latent(w, scale, codes)
    assert lat.dtype == torch.int8
    assert torch.equal((lat.float() / 64).round().clamp(-1, 1), codes.float())
    q = quotient(w, scale) * 64
    inside = q.abs() <= 127  # beyond 127/64 the latent saturates (the code stays +-1)
    assert (q - lat.float())[inside].abs().max() <= 1.5


def write_rows(path, n=24, seed=0):
    g = torch.Generator().manual_seed(seed)
    with open(path, "w", encoding="utf-8") as f:
        for j in range(n):
            ids = torch.randint(3, 256, (int(torch.randint(20, 60, (1,), generator=g)),), generator=g).tolist()
            f.write(json.dumps({"kind": ["chat", "code", "math"][j % 3], "input_ids": ids}) + "\n")
        f.write(json.dumps({"kind": "image", "prompt": "x", "answer": "y", "images": ["ab"]}) + "\n")


def cluster_cfg(tmp_path, teacher, **blockap_over):
    cfg = {"seed": 3, "paths": {"teacher": teacher, "state": str(tmp_path / "state")},
           "quant": {"group_size": 16, "ste_window": 1.5, "scale_init": "fitted", "exclude": ["k_proj", "v_proj"]},
           "blockap": {"data": str(tmp_path / "rows*.jsonl"), "calib_tokens": 600, "max_len": 64,
                       "micro_tokens": 256, "epochs": 2, "lr_weights": 1e-3, "lr_scales": 1e-3,
                       "lr_norms": 1e-3, "save_latent": "int8", "fp32": True, **blockap_over}}
    path = tmp_path / "cluster.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return str(path)


def test_blockap_trains_and_resumes(tiny, tmp_path):
    path, _ = tiny
    write_rows(tmp_path / "rows-00.jsonl")
    cfg = cluster_cfg(tmp_path, path)
    assert blockap.main(["--config", cfg, "--layers", "2"]) == 0
    metas = [json.loads((tmp_path / "state" / f"layer_{i:03d}.json").read_text()) for i in range(2)]
    for m in metas:
        assert m["metrics"]["loss_after"] < m["metrics"]["loss_before"]
    state1 = torch.load(tmp_path / "state" / "layer_001.pt", weights_only=True)
    assert "self_attn.k_proj.codes" not in state1 and "self_attn.k_proj.weight" in state1
    lat, scales = state1["mlp.down_proj.latent"], state1["mlp.down_proj.scales"]
    assert scales.shape == (64, 128 // 16)
    codes = unpack_codes(state1["mlp.down_proj.codes"], torch.int8)
    assert torch.equal((lat.float() / 64).round().clamp(-1, 1).to(torch.int8), codes)

    # a stop after layer 2, then a resume to layer 3, equals an uninterrupted run to layer 3
    assert blockap.main(["--config", cfg, "--layers", "3"]) == 0
    resumed = torch.load(tmp_path / "state" / "layer_002.pt", weights_only=True)
    fresh_dir = tmp_path / "fresh"
    fresh_dir.mkdir()
    write_rows(fresh_dir / "rows-00.jsonl")
    cfg2 = cluster_cfg(fresh_dir, path)
    assert blockap.main(["--config", cfg2, "--layers", "3"]) == 0
    straight = torch.load(fresh_dir / "state" / "layer_002.pt", weights_only=True)
    for k in straight:
        torch.testing.assert_close(resumed[k], straight[k], atol=0, rtol=0)



def test_blockap_dead_zone_residual_trains_and_leaves_ternary_layers(tiny, tmp_path):
    """blockap.deadzone changes the training (the zero codes' latents act while it lasts) and the
    saved layer is the usual one: codes, scales and a latent that reproduces the codes."""
    path, _ = tiny
    got = {}
    for dz in (0.0, 0.3):
        d = tmp_path / f"dz{dz}"
        d.mkdir()
        write_rows(d / "rows-00.jsonl")
        assert blockap.main(["--config", cluster_cfg(d, path, deadzone=dz, deadzone_anneal_frac=0.5),
                             "--layers", "1"]) == 0
        meta = json.loads((d / "state" / "layer_000.json").read_text())
        assert meta["metrics"]["loss_after"] < meta["metrics"]["loss_before"]
        got[dz] = torch.load(d / "state" / "layer_000.pt", weights_only=True)
    st = got[0.3]
    codes = unpack_codes(st["mlp.down_proj.codes"], torch.int8)
    assert torch.equal((st["mlp.down_proj.latent"].float() / 64).round().clamp(-1, 1).to(torch.int8), codes)
    assert not torch.equal(got[0.0]["mlp.down_proj.latent"], st["mlp.down_proj.latent"])

def test_blockap_refuses_a_changed_config(tiny, tmp_path):
    path, _ = tiny
    write_rows(tmp_path / "rows-00.jsonl")
    assert blockap.main(["--config", cluster_cfg(tmp_path, path), "--layers", "1"]) == 0
    with pytest.raises(SystemExit, match="another config"):
        blockap.main(["--config", cluster_cfg(tmp_path, path, epochs=3), "--layers", "2"])


@pytest.mark.skipif(os.name == "nt", reason="gloo process groups need a POSIX launcher here")
def test_blockap_two_ranks_match_one(tiny, tmp_path):
    import subprocess
    import sys
    path, _ = tiny
    write_rows(tmp_path / "rows-00.jsonl")
    cfg = cluster_cfg(tmp_path, path)
    r = subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2",
                        "-m", "tg.blockap", "--config", cfg, "--layers", "1"],
                       capture_output=True, text=True, timeout=600, check=False,
                       env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    assert r.returncode == 0, r.stdout + r.stderr
    meta = json.loads((tmp_path / "state" / "layer_000.json").read_text())
    assert meta["metrics"]["loss_after"] < meta["metrics"]["loss_before"]


def test_blockap_exclude_patterns_see_layer_index_and_kind(tiny, tmp_path):
    path, _ = tiny
    write_rows(tmp_path / "rows-00.jsonl")
    cfg = cluster_cfg(tmp_path, path, epochs=1)
    with open(cfg) as f:
        c = yaml.safe_load(f)
    c["quant"]["exclude"] = ["global.self_attn.k_proj", "1.mlp.down_proj"]  # layer 3 is the first global one
    with open(cfg, "w") as f:
        f.write(yaml.safe_dump(c))
    assert blockap.main(["--config", cfg, "--layers", "4"]) == 0
    st = [torch.load(tmp_path / "state" / f"layer_{i:03d}.pt", weights_only=True) for i in range(4)]
    assert "self_attn.k_proj.codes" in st[0] and "self_attn.k_proj.codes" in st[2]
    assert "self_attn.k_proj.codes" not in st[3] and "self_attn.k_proj.weight" in st[3]
    assert "mlp.down_proj.codes" not in st[1] and "mlp.down_proj.codes" in st[0]


def test_blockap_refuses_exclude_patterns_that_match_nothing(tiny, tmp_path):
    path, _ = tiny
    write_rows(tmp_path / "rows-00.jsonl")
    cfg = cluster_cfg(tmp_path, path)
    with open(cfg) as f:
        c = yaml.safe_load(f)
    c["quant"]["exclude"] = ["k_proj", "glbal.self_attn.v_proj"]
    with open(cfg, "w") as f:
        f.write(yaml.safe_dump(c))
    with pytest.raises(SystemExit, match="glbal"):
        blockap.main(["--config", cfg, "--layers", "1"])


def test_fit_window_keeps_the_first_token_and_the_end():
    ids = list(range(100))
    assert blockap.fit_window(ids, 200) == ids
    w = blockap.fit_window(ids, 10)
    assert w == [0, *range(91, 100)] and len(w) == 10


def test_held_out_rows_are_disjoint_and_evaluation_spreads_over_files_and_kinds(tmp_path):
    from tg import e2eqp
    write_rows(tmp_path / "rows-00.jsonl", n=60, seed=1)
    g = torch.Generator().manual_seed(2)
    with open(tmp_path / "rows-zz-long.jsonl", "w", encoding="utf-8") as f:  # sorts last, like selfgen-long
        f.writelines(json.dumps({"kind": "agent", "input_ids": torch.randint(3, 256, (300,), generator=g).tolist()}) + "\n" for _ in range(30))
    cfg = {"e2eqp": {"data": str(tmp_path / "rows*.jsonl"), "max_len": 128, "micro_tokens": 64,
                     "holdout_every": 3, "eval_rows": 8}}
    train = [ids for _k, ids, _a in e2eqp.rows(cfg, holdout=False)]
    held = [ids for _k, ids, _a in e2eqp.rows(cfg, holdout=True)]
    assert train and held and len(train) + len(held) == 90
    assert not {tuple(x) for x in train} & {tuple(x) for x in held}
    assert max(len(x) for x in train + held) == 64  # capped at the micro-batch, not max_len
    ev = e2eqp.eval_rows(cfg)
    assert len(ev) == 8 and {k for k, _ in ev} == {"agent", "chat", "code", "math"}
    assert [ids for _k, ids in ev] == [ids for _k, ids in e2eqp.eval_rows(cfg)]  # every rank picks the same
    chunked = [ids for buf, _a, _c in e2eqp.chunks({"e2eqp": {**cfg["e2eqp"], "chunk_tokens": 100}}, 0, 1, 0)
               for ids in buf]
    assert chunked == train
    # stage A skips the held-out rows and reads only a few times the tokens it needs
    read = []
    real = blockap.interleaved_lines

    def counting(files):
        for line in real(files):
            read.append(line)
            yield line
    blockap.interleaved_lines = counting
    try:
        seqs, _kinds, _h, _have = blockap.load_calibration(str(tmp_path / "rows*.jsonl"), tokens=200, max_len=64,
                                                           seed=0, rank=0, world=1, holdout_every=3)
    finally:
        blockap.interleaved_lines = real
    assert not {tuple(x) for x in seqs} & {tuple(x) for x in held}
    assert len(read) < 90


@pytest.mark.skipif(os.name == "nt", reason="gloo process groups need a POSIX launcher here")
@pytest.mark.parametrize("long", [False, True])
def test_e2eqp_two_ranks_with_uneven_rows_finish_together(tiny, tmp_path, long):
    import subprocess
    import sys
    path, _ = tiny
    for k in range(2):
        write_rows(tmp_path / f"rows-{k:02d}.jsonl", n=40, seed=k)
    cfg_path = cluster_cfg(tmp_path, path, epochs=1)
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    # rows of 20-60 tokens split over two ranks: their token counts differ at every step
    cfg["e2eqp"] = {"data": str(tmp_path / "rows*.jsonl"), "max_len": 64, "micro_tokens": 128,
                    "chunk_tokens": 400, "tokens": 3000, "lr": 3e-3, "holdout_every": 5, "eval_rows": 6,
                    "codes_on_gpu": True, "log_every": 1, "grad_accum": 2}
    if long:  # long rows paired across the ranks, on the piecewise path with host checkpoints
        g = torch.Generator().manual_seed(5)
        with open(tmp_path / "long-00.jsonl", "w", encoding="utf-8") as f:
            for j in range(6):
                ids = [1] + torch.randint(3, 256, (299,), generator=g).tolist()
                f.write(json.dumps({"id": f"doc{j}", "kind": "long_code", "input_ids": ids, "holdout": j == 0}) + "\n")
        cfg["stack"] = {"attention": "sdpa", "long_tokens": 128, "chunk_tokens": 64}
        cfg["e2eqp"].update({"long_data": str(tmp_path / "long-*.jsonl"), "long_share": 0.25, "long_max_len": 200,
                             "long_eval_len": 300, "long_eval_rows": 1, "tokens": 4000})
    with open(cfg_path, "w") as f:
        f.write(yaml.safe_dump(cfg))
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    for mod in ("tg.blockap", "tg.e2eqp"):
        r = subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2",
                            "-m", mod, "--config", cfg_path], capture_output=True, text=True, timeout=900,
                           check=False, env=env)
        assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]
    res = json.loads((tmp_path / "state" / "e2e" / "eval.json").read_text())
    assert res["all"]["tokens"] > 0
    assert bool(res.get("long")) == long


def test_e2eqp_lowers_kl_and_only_tunes_scales_and_norms(tiny, tmp_path, capsys):
    from tg import e2eqp
    path, _ = tiny
    for k in range(2):
        write_rows(tmp_path / f"rows-{k:02d}.jsonl", n=40, seed=k)
    cfg_path = cluster_cfg(tmp_path, path, epochs=1)
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    cfg["e2eqp"] = {"data": str(tmp_path / "rows*.jsonl"), "max_len": 64, "micro_tokens": 256,
                    "chunk_tokens": 800, "tokens": 6000, "lr": 3e-3, "holdout_every": 5, "eval_rows": 8,
                    "codes_on_gpu": True, "log_every": 1, "grad_accum": 2}
    with open(cfg_path, "w") as f:
        f.write(yaml.safe_dump(cfg))
    assert blockap.main(["--config", cfg_path]) == 0
    before = torch.load(tmp_path / "state" / "layer_000.pt", weights_only=True)
    dist = blockap.Dist()  # picks the GPU when there is one, like main() does
    stack = Stack(path, dist.device, dtype=torch.float32)
    k0 = e2eqp.evaluate(stack, e2eqp.Student(stack, str(tmp_path / "state"), dist.device), cfg, dist)
    assert e2eqp.main(["--config", cfg_path]) == 0
    k1 = json.loads((tmp_path / "state" / "e2e" / "eval.json").read_text())
    assert k1["all"]["kl"] < k0["all"]["kl"]
    after = torch.load(tmp_path / "state" / "e2e" / "layer_000.pt", weights_only=True)
    for key, v in before.items():
        if key.endswith(".codes") or key.endswith(".weight") and "proj" in key:
            assert torch.equal(after[key], v), key  # codes and kept linears never change
    assert any(not torch.equal(after[k], before[k]) for k in after if k.endswith(".scales"))
    # without its optimizer checkpoint, an evaluation of stage B measures B's exported layers, not A's
    os.replace(tmp_path / "state" / "e2e" / "e2eqp.pt", tmp_path / "e2eqp.pt.away")
    capsys.readouterr()
    assert e2eqp.main(["--config", cfg_path, "--eval-only"]) == 0
    line = [x for x in capsys.readouterr().out.splitlines() if '"evaluated"' in x][-1]
    kb = json.loads(line[line.index("{"):])
    assert "no e2eqp.pt" in kb["evaluated"]
    assert kb["all"]["kl"] == pytest.approx(k1["all"]["kl"], rel=0.05) and kb["all"]["kl"] < k0["all"]["kl"]


def test_cluster_export_matches_streamed_student(tiny, tmp_path):
    import importlib.util

    from safetensors.torch import load_file
    from transformers.models.muse_glimmer import modeling_muse_glimmer as M
    path, _ = tiny
    write_rows(tmp_path / "rows-00.jsonl")
    assert blockap.main(["--config", cluster_cfg(tmp_path, path, epochs=1)]) == 0
    spec = importlib.util.spec_from_file_location("cluster_export", os.path.join(
        os.path.dirname(os.path.dirname(__file__)), "scripts", "cluster_export.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    meta = mod.write_final(path, str(tmp_path / "state"), str(tmp_path / "run"))
    assert len(meta["ternary"]) == TEXT["num_hidden_layers"] * 6  # k_proj and v_proj stay full precision
    model = M.MuseGlimmerForConditionalGeneration.from_pretrained(path).eval()
    own = model.state_dict()
    with torch.no_grad():
        for fname in sorted(set(meta["weight_map"].values())):
            for k, v in load_file(str(tmp_path / "run" / "final" / fname)).items():
                assert own[k].shape == v.shape, k
                own[k].copy_(v.float())
    stack = Stack(path, "cpu", dtype=torch.float32)
    ids, attn, pos = padded_batch([[3, 4, 5, 6, 7, 8, 9, 10, 11]])
    x = stack.embed(ids)
    ctx = stack.context(x, attn, pos)
    for i in range(stack.n_layers):
        st = torch.load(tmp_path / "state" / f"layer_{i:03d}.pt", weights_only=True)
        x = stack.run(i, student_params(st, "cpu", teacher_layer=stack.weights.layer(i), dtype=torch.float32), x, ctx)
    with torch.no_grad():
        ref = model(input_ids=ids, attention_mask=attn).logits
    torch.testing.assert_close(stack.head(stack.final(x)), ref, atol=1e-3, rtol=1e-3)


def test_cluster_job_export_copies_the_student(tmp_path):
    import subprocess
    import sys

    from tests.test_krater_sync import _bash
    bash = _bash()
    if bash is None:
        pytest.skip("no bash")
    state = tmp_path / "ckpt" / "state"
    (state / "e2e").mkdir(parents=True)
    for name in ("layer_000.pt", "layer_001.pt", "final_norm.pt", "eval.json"):
        (state / "e2e" / name).write_text("x")
    (state / "layer_000.json").write_text("{}")
    (tmp_path / "ckpt" / "long").mkdir()
    (tmp_path / "ckpt" / "long" / "long-00.jsonl").write_text("{}\n")  # long text built by an earlier stage
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = {**os.environ, "STAGE": "export", "EXPECTED_LAYERS": "2", "KRATER_CHECKPOINT_DIR": str(tmp_path / "ckpt"),
           "KRATER_OUTPUT_DIR": str(tmp_path / "out"), "PYTHON": sys.executable, "NGPU": "1",
           "ROWS_DIR": str(tmp_path / "rows")}
    r = subprocess.run([bash, os.path.join(root, "scripts", "cluster_job.sh")], env=env, capture_output=True,
                       text=True, timeout=120, check=False)
    assert r.returncode == 0, r.stdout + r.stderr
    got = sorted(os.listdir(tmp_path / "out" / "student"))
    assert got == ["cluster-run.yaml", "eval.json", "final_norm.pt", "layer_000.json", "layer_000.pt", "layer_001.pt"]
    with open(tmp_path / "out" / "student" / "cluster-run.yaml") as f:
        run = yaml.safe_load(f)
    assert os.path.normpath(run["paths"]["state"]) == os.path.normpath(state)
    assert run["blockap"]["data"].endswith("/**/*.jsonl")
    for stage in ("blockap", "e2eqp"):
        assert run[stage]["long_data"].replace("\\", "/").endswith("ckpt/long/long-*.jsonl")


@pytest.mark.parametrize("env,want", [
    ({}, "-m torch.distributed.run --standalone --nproc_per_node=2 -m tg.e2eqp --config"),
    ({"NNODES": "3", "NODE_RANK": "1", "MASTER_ADDR": "10.0.0.5"},
     ("-m torch.distributed.run --nnodes=3 --node_rank=1 --master_addr=10.0.0.5 --master_port=29500 "
      "--nproc_per_node=2 -m tg.e2eqp --config")),
    ({"RANK": "5", "LOCAL_RANK": "1", "WORLD_SIZE": "6", "MASTER_ADDR": "10.0.0.5", "MASTER_PORT": "1"},
     "-m tg.e2eqp --config"),
])
def test_cluster_job_launches_one_machine_or_several(tmp_path, env, want):
    import subprocess

    from tests.test_krater_sync import _bash
    bash = _bash()
    if bash is None:
        pytest.skip("no bash")
    calls = tmp_path / "calls.txt"
    fake = tmp_path / "python"
    fake.write_text(f'#!/usr/bin/env bash\necho "$*" >> "{calls.as_posix()}"\n', newline="\n")
    fake.chmod(0o755)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    base = {k: v for k, v in os.environ.items()
            if k not in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "NNODES", "NODE_RANK", "MASTER_ADDR", "MASTER_PORT")}
    run_env = {**base, "STAGE": "e2eqp", "STATE_DIR": str(tmp_path / "state"), "PYTHON": fake.as_posix(),
               "NGPU": "2", "ROWS_DIR": str(tmp_path / "rows"), "LONG_TEXT": "0", **env}
    r = subprocess.run([bash, os.path.join(root, "scripts", "cluster_job.sh")], env=run_env, capture_output=True,
                       text=True, timeout=120, check=False)
    assert r.returncode == 0, r.stdout + r.stderr
    last = calls.read_text().splitlines()[-1]
    assert last.startswith(want), last
    assert last.endswith("cluster-run.yaml") and "state" in last  # the run config sits in the state folder


def test_available_ram_counts_the_page_cache(tmp_path):
    info = tmp_path / "meminfo"
    info.write_text("MemTotal:       131072000 kB\nMemFree:          2048000 kB\n"
                    "MemAvailable:   100000000 kB\nBuffers:            1024 kB\n")
    assert blockap.available_ram(str(info)) == 100000000 * 1024  # not the 2 GB of free pages
    assert blockap.available_ram(str(tmp_path / "missing")) is None or os.name != "nt"


def test_e2eqp_scales_stay_positive_and_export_exactly(tiny, tmp_path):
    from tg import e2eqp
    from tg.quant import EPS
    path, _ = tiny
    write_rows(tmp_path / "rows-00.jsonl", n=24)
    cfg_path = cluster_cfg(tmp_path, path, epochs=1)
    assert blockap.main(["--config", cfg_path]) == 0
    stack = Stack(path, torch.device("cpu"), dtype=torch.float32)
    student = e2eqp.Student(stack, str(tmp_path / "state"), torch.device("cpu"))
    name = student.layout[0][0]
    with torch.no_grad():
        p = student.scales[student._scale_at[0]]
        want = p.detach().clone()
        p.neg_()  # an optimizer step that crossed zero
        p[0] = 1e-9  # and one that nearly reached it
    weight = student.layer_params(0)[f"{name}.weight"]
    st = torch.load(tmp_path / "state" / "layer_000.pt", weights_only=True)
    codes = unpack_codes(st[f"{name}.codes"])
    want[0] = EPS
    assert torch.equal(weight, dequant(codes, want).to(stack.dtype))
    student.save_states(str(tmp_path / "state"), str(tmp_path / "out"))
    saved = torch.load(tmp_path / "out" / "layer_000.pt", weights_only=True)[f"{name}.scales"]
    assert (saved >= EPS).all() and torch.equal(saved, want)
    # every saved scale, rounded to bf16 as the export does, is exact as an fp16 block scale
    b = saved.to(torch.bfloat16)
    assert torch.equal(b.to(torch.float16).float(), b.float())


@pytest.mark.skipif(os.name == "nt", reason="gloo process groups need a POSIX launcher here")
def test_e2eqp_stops_on_every_rank_when_one_is_signalled(tiny, tmp_path):
    import subprocess
    import sys
    path, _ = tiny
    for k in range(2):
        write_rows(tmp_path / f"rows-{k:02d}.jsonl", n=40, seed=k)
    cfg_path = cluster_cfg(tmp_path, path, epochs=1)
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    cfg["e2eqp"] = {"data": str(tmp_path / "rows*.jsonl"), "max_len": 64, "micro_tokens": 128,
                    "chunk_tokens": 400, "tokens": 30000, "lr": 3e-3, "holdout_every": 5, "eval_rows": 6,
                    "codes_on_gpu": True, "log_every": 1}
    with open(cfg_path, "w") as f:
        f.write(yaml.safe_dump(cfg))
    # rank 0 alone "receives SIGTERM" after two steps
    runner = tmp_path / "stop_rank0.py"
    runner.write_text(
        "import os, sys\nfrom tg import e2eqp\nreal = e2eqp.lr_at\n"
        "def lr_at(step, total):\n"
        "    if step >= 2 and os.environ['RANK'] == '0':\n        e2eqp.STOP['flag'] = True\n"
        "    return real(step, total)\n"
        "e2eqp.lr_at = lr_at\nsys.exit(e2eqp.main(sys.argv[1:]))\n")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": os.getcwd()}
    for cmd in (["-m", "tg.blockap"], [str(runner)]):
        r = subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2",
                            *cmd, "--config", cfg_path], capture_output=True, text=True, timeout=600,
                           check=False, env=env)
        assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]
    e2e = tmp_path / "state" / "e2e"
    assert not (e2e / "eval.json").exists()  # neither rank went on to the final evaluation
    assert any(e2e.iterdir())  # the checkpoint to resume from was written


def test_blockap_resumes_when_new_shards_arrive(tiny, tmp_path):
    """Persisting calib.pt lets stage A resume cleanly even after new generation shards land in ROWS_DIR."""
    path, _ = tiny
    write_rows(tmp_path / "rows-00.jsonl", n=24, seed=0)
    cfg = cluster_cfg(tmp_path, path, epochs=1)
    assert blockap.main(["--config", cfg, "--layers", "1"]) == 0
    assert (tmp_path / "state" / "calib.pt").is_file()
    # A new shard arrives before resume; without calib.pt this used to fail with a calibration hash mismatch.
    write_rows(tmp_path / "rows-01.jsonl", n=24, seed=99)
    assert blockap.main(["--config", cfg, "--layers", "2"]) == 0
    m0 = json.loads((tmp_path / "state" / "layer_000.json").read_text())
    m1 = json.loads((tmp_path / "state" / "layer_001.json").read_text())
    assert m0["calibration"] == m1["calibration"]


def test_blockap_gptq_warmstart_lowers_mse_and_runs_end_to_end(tiny, tmp_path):
    """GPTQ-ternary warm-start reproduces exact ternary codes, lowers correlated-activation MSE,
    and runs cleanly through blockap.main."""
    from tg.quant import dequantize, fitted_scale, ternary_codes
    torch.manual_seed(0)
    u = torch.randn(64, 12) / (12 ** 0.5)
    x = torch.randn(512, 12) @ u.T + 0.25 * torch.randn(512, 64)
    x[:, [1, 17, 45]] *= 10.0
    w = torch.randn(32, 64) * 0.02
    ref = x @ w.T
    s_plain = fitted_scale(w, group_size=16)
    mse_plain = ((x @ dequantize(ternary_codes(w, s_plain), s_plain).T) - ref).square().mean().item()
    H = (x.T @ x) / x.shape[0]
    w_lat, s_gptq = blockap.gptq_ternary_linear(w, H, group_size=16)
    mse_gptq = ((x @ dequantize(ternary_codes(w_lat, s_gptq), s_gptq).T) - ref).square().mean().item()
    assert mse_gptq < 0.5 * mse_plain
    # Every scale is bf16-exact (and therefore fp16-exact for GGUF export)
    assert torch.equal(s_gptq.to(torch.bfloat16).float(), s_gptq)

    path, _ = tiny
    write_rows(tmp_path / "rows-00.jsonl", n=24, seed=1)
    cfg = cluster_cfg(tmp_path, path, epochs=1, init="gptq", gptq_tokens=512)
    assert blockap.main(["--config", cfg, "--layers", "2"]) == 0
    st = torch.load(tmp_path / "state" / "layer_001.pt", weights_only=True)
    assert "mlp.down_proj.codes" in st and "self_attn.k_proj.codes" not in st


def test_e2eqp_mid_chunk_resume_and_new_shards_and_probe(tiny, tmp_path):
    """Stage B resumes mid-chunk without replaying completed batches, picks up newly arrived
    shards, and runs --probe sensitivity analysis."""
    from tg import e2eqp
    path, _ = tiny
    write_rows(tmp_path / "rows-00.jsonl", n=30, seed=1)
    cfg_path = cluster_cfg(tmp_path, path, epochs=1)
    assert blockap.main(["--config", cfg_path]) == 0
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    cfg["e2eqp"] = {"data": str(tmp_path / "rows*.jsonl"), "max_len": 64, "micro_tokens": 128,
                    "chunk_tokens": 2000, "tokens": 5000, "lr": 3e-3, "holdout_every": 5, "eval_rows": 4,
                    "codes_on_gpu": True, "log_every": 1, "grad_accum": 1}
    with open(cfg_path, "w") as f:
        f.write(yaml.safe_dump(cfg))
    # Stop mid-chunk after 2 steps
    assert e2eqp.main(["--config", cfg_path, "--max-steps", "2"]) == 0
    ck1 = torch.load(tmp_path / "state" / "e2e" / "e2eqp.pt", weights_only=True)
    assert ck1["meta"]["step"] == 2 and ck1["meta"]["chunk_done"] == 2 and ck1["meta"]["cursor"] == 0
    # A new shard arrives before resume; frozen files keep cursor valid and new shard is picked up after.
    write_rows(tmp_path / "rows-01.jsonl", n=30, seed=2)
    assert e2eqp.main(["--config", cfg_path, "--max-steps", "4"]) == 0
    ck2 = torch.load(tmp_path / "state" / "e2e" / "e2eqp.pt", weights_only=True)
    assert ck2["meta"]["step"] == 4 and ck2["meta"]["tokens"] > ck1["meta"]["tokens"]
    # Run sensitivity probe (groups)
    assert e2eqp.main(["--config", cfg_path, "--probe", "groups"]) == 0
    probe = json.loads((tmp_path / "state" / "e2e" / "probe_groups.json").read_text())
    assert probe["base"]["all"]["kl"] > 0 and len(probe["candidates"]) == 12
    assert any(c["name"] == "global.self_attn.q_proj" for c in probe["candidates"])


def run_ranks(mod, cfg_paths, *extra, timeout=600):
    """One process per rank without torchrun, each with its own config: ranks on separate machines,
    each with its own state folder. CPU and gloo, so it also runs where torchrun cannot."""
    import socket
    import subprocess
    import sys
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    procs = []
    for rank, cfg in enumerate(cfg_paths):
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "RANK": str(rank), "LOCAL_RANK": "0",
               "WORLD_SIZE": str(len(cfg_paths)), "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port),
               "USE_LIBUV": "0"}
        procs.append(subprocess.Popen([sys.executable, "-m", mod, "--config", cfg, *extra], env=env,
                                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True))
    try:
        out = [p.communicate(timeout=timeout)[0] for p in procs]
    finally:
        for p in procs:  # ranks waiting for one that failed would wait for the collective timeout
            if p.poll() is None:
                p.kill()
    return [p.returncode for p in procs], out


def test_e2eqp_ranks_on_machines_without_the_checkpoint_resume_alike(tiny, tmp_path):
    """Rank 0 writes stage B's checkpoint into its own machine's folder. After a restart the other
    machines, or rank 0 itself on another machine, may lack it: the newest one is sent to every
    rank, and training goes on exactly as if all had loaded it."""
    import shutil
    path, _ = tiny
    for k in range(2):
        write_rows(tmp_path / f"rows-{k:02d}.jsonl", n=40, seed=k)
    cfg_path = cluster_cfg(tmp_path, path, epochs=1)
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    cfg["e2eqp"] = {"data": str(tmp_path / "rows*.jsonl"), "max_len": 64, "micro_tokens": 128,
                    "chunk_tokens": 400, "tokens": 10 ** 6, "lr": 3e-3, "holdout_every": 5, "eval_rows": 4,
                    "codes_on_gpu": True, "log_every": 1, "grad_accum": 2}
    with open(cfg_path, "w") as f:
        f.write(yaml.safe_dump(cfg))
    assert blockap.main(["--config", cfg_path]) == 0
    base = tmp_path / "state"

    def folder(name, ckpt=True, layers=True):
        d = tmp_path / name
        shutil.copytree(base, d)
        if not ckpt:
            os.remove(d / "e2e" / "e2eqp.pt")
        if not layers:
            for f in d.glob("layer_*.pt"):
                os.remove(f)
        c = dict(cfg, paths={"teacher": path, "state": str(d)})
        p = tmp_path / f"{name}.yaml"
        p.write_text(yaml.safe_dump(c))
        return str(p)

    codes, out = run_ranks("tg.e2eqp", [cfg_path, cfg_path], "--max-steps", "2")
    assert codes == [0, 0], "\n".join(out)[-4000:]
    finals = {}
    for case, ranks in {"shared": [folder("a"), None], "rank1_lacks": [folder("b"), folder("c", ckpt=False)],
                        "rank0_lacks": [folder("d", ckpt=False), folder("e")]}.items():
        ranks[1] = ranks[1] or ranks[0]
        codes, out = run_ranks("tg.e2eqp", ranks, "--max-steps", "4")
        assert codes == [0, 0], case + "\n" + "\n".join(out)[-4000:]
        assert "resumed at step 2" in out[0], case  # rank 0 logs; the equal results below cover the rest
        with open(ranks[0]) as f:
            ck = torch.load(os.path.join(yaml.safe_load(f)["paths"]["state"], "e2e", "e2eqp.pt"), weights_only=True)
        assert ck["meta"]["step"] == 4
        finals[case] = ck
    for case in ("rank1_lacks", "rank0_lacks"):
        for key in ("scales", "norms"):
            for a, b in zip(finals["shared"][key], finals[case][key], strict=True):
                assert torch.equal(a, b), (case, key)
        assert torch.equal(finals["shared"]["final_norm"], finals[case]["final_norm"]), case
    # a machine without stage A's layers stops every rank at once instead of leaving them waiting
    codes, out = run_ranks("tg.e2eqp", [folder("f"), folder("g", layers=False)], "--max-steps", "6", timeout=300)
    assert codes[0] != 0 and codes[1] != 0
    assert "missing" in out[0] and "on another machine" in out[0] and "here" in out[1]


def test_cluster_job_runs_the_network_probe_without_downloads(tmp_path):
    import subprocess

    from tests.test_krater_sync import _bash
    bash = _bash()
    if bash is None:
        pytest.skip("no bash")
    calls = tmp_path / "calls.txt"
    fake = tmp_path / "python"
    fake.write_text(f'#!/usr/bin/env bash\necho "$*" >> "{calls.as_posix()}"\n', newline="\n")
    fake.chmod(0o755)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    base = {k: v for k, v in os.environ.items()
            if k not in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "NNODES", "NODE_RANK", "MASTER_ADDR", "MASTER_PORT")}
    run_env = {**base, "STAGE": "netprobe", "STATE_DIR": str(tmp_path / "state"), "PYTHON": fake.as_posix(),
               "NGPU": "2", "ROWS_DIR": str(tmp_path / "rows"), "LONG_TEXT": "1", "NNODES": "15", "NODE_RANK": "0",
               "MASTER_ADDR": "10.0.0.5"}
    r = subprocess.run([bash, os.path.join(root, "scripts", "cluster_job.sh")], env=run_env, capture_output=True,
                       text=True, timeout=120, check=False)
    assert r.returncode == 0, r.stdout + r.stderr
    lines = calls.read_text().splitlines()
    assert not any("Muse-Glimmer" in ln or "tg.longtext" in ln for ln in lines), lines  # no downloads
    assert lines[-1].endswith("--nproc_per_node=2 -m tg.netprobe"), lines[-1]


def test_polish_starts_from_stage_c_and_tunes_kv_with_codes_frozen(tiny, tmp_path):
    """Stage D (e2eqp --polish): from paths.pipeline (here stage B's result standing in for stage C's)
    to paths.polish, with the polish: section over e2eqp's settings; k_proj/v_proj train, codes stay,
    and the trained final norm is where it starts."""
    from tg import e2eqp
    path, _ = tiny
    for k in range(2):
        write_rows(tmp_path / f"rows-{k:02d}.jsonl", n=40, seed=k)
    cfg_path = cluster_cfg(tmp_path, path, epochs=1)
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    cfg["e2eqp"] = {"data": str(tmp_path / "rows*.jsonl"), "max_len": 64, "micro_tokens": 256,
                    "chunk_tokens": 800, "tokens": 4000, "lr": 3e-3, "holdout_every": 5, "eval_rows": 8,
                    "codes_on_gpu": True, "log_every": 1, "grad_accum": 2}
    cfg["paths"]["pipeline"] = str(tmp_path / "state" / "e2e")
    cfg["polish"] = {"tokens": 4000, "train_kv": True, "lr_kv": 1e-3}
    with open(cfg_path, "w") as f:
        f.write(yaml.safe_dump(cfg))
    assert blockap.main(["--config", cfg_path]) == 0
    assert e2eqp.main(["--config", cfg_path]) == 0
    src = tmp_path / "state" / "e2e"
    k0 = json.loads((src / "eval.json").read_text())
    assert e2eqp.main(["--config", cfg_path, "--polish"]) == 0
    out = tmp_path / "state" / "polish"
    k1 = json.loads((out / "eval.json").read_text())
    assert k1["all"]["kl"] < k0["all"]["kl"]
    before = torch.load(src / "layer_000.pt", weights_only=True)
    after = torch.load(out / "layer_000.pt", weights_only=True)
    for key, v in before.items():
        if key.endswith(".codes"):
            assert torch.equal(after[key], v), key
    assert any(not torch.equal(after[k], before[k]) for k in after if k.endswith(("k_proj.weight", "v_proj.weight")))
    assert (out / "final_norm.pt").is_file()


def test_polish_takes_e2eqp_overrides_over_its_section():
    """--set e2eqp.* wins over polish: in stage D as it wins over the file; --set polish.* changes stage D."""
    from tg import e2eqp
    raw = {"paths": {"state": "/S"}, "e2eqp": {"tokens": 8, "lr": 1e-5, "max_len": 4096},
           "polish": {"tokens": 16, "lr": 2e-5, "lr_kv": 5e-6}}
    sets = ["e2eqp.tokens=123", "polish.lr_kv=1e-4", "paths.polish=/P"]
    cfg = e2eqp.polish_config(e2eqp.apply_overrides(copy.deepcopy(raw), sets), sets)
    assert cfg["e2eqp"]["tokens"] == 123 and cfg["e2eqp"]["lr_kv"] == 1e-4
    assert cfg["e2eqp"]["lr"] == 2e-5 and cfg["e2eqp"]["max_len"] == 4096
    assert os.path.normpath(cfg["paths"]["e2e"]) == os.path.normpath("/P")
    plain = e2eqp.polish_config(copy.deepcopy(raw))
    assert plain["e2eqp"]["tokens"] == 16 and plain["e2eqp"]["lr"] == 2e-5


def test_cluster_job_export_from_takes_that_folder_exactly(tmp_path):
    import subprocess
    import sys

    from tests.test_krater_sync import _bash
    bash = _bash()
    if bash is None:
        pytest.skip("no bash")
    state = tmp_path / "ckpt" / "state"
    (state / "e2e").mkdir(parents=True)
    for name in ("layer_000.pt", "final_norm.pt"):
        (state / "e2e" / name).write_text("B")
    (state / "layer_000.pt").write_text("A")  # stage A's result: no final norm
    (tmp_path / "empty").mkdir()
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = {**os.environ, "STAGE": "export", "EXPECTED_LAYERS": "1", "KRATER_CHECKPOINT_DIR": str(tmp_path / "ckpt"),
           "KRATER_OUTPUT_DIR": str(tmp_path / "out"), "PYTHON": sys.executable, "NGPU": "1",
           "ROWS_DIR": str(tmp_path / "rows"), "EXPORT_FROM": str(state)}

    def job(**over):
        return subprocess.run([bash, os.path.join(root, "scripts", "cluster_job.sh")], env={**env, **over},
                              capture_output=True, text=True, timeout=120, check=False)
    r = job()
    assert r.returncode == 0, r.stdout + r.stderr
    student = tmp_path / "out" / "student"
    assert (student / "layer_000.pt").read_text() == "A" and not (student / "final_norm.pt").exists()
    r = job(EXPORT_FROM=str(state / "e2e"))
    assert r.returncode == 2 and "already exists" in r.stdout + r.stderr
    assert (student / "layer_000.pt").read_text() == "A" and not (student / "final_norm.pt").exists()
    r = job(EXPECTED_LAYERS="2", KRATER_OUTPUT_DIR=str(tmp_path / "incomplete"))
    assert r.returncode == 2 and "layer_001.pt" in r.stdout + r.stderr
    assert not (tmp_path / "incomplete" / "student").exists()
    r = job(EXPORT_FROM=str(tmp_path / "empty"), KRATER_OUTPUT_DIR=str(tmp_path / "out2"))
    assert r.returncode == 2 and "holds no layer_000.pt" in r.stdout + r.stderr
