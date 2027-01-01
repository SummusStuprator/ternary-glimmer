"""Krater jobs: earlier stages' results among a job's inputs, the launcher's settings, and stage C's
step folders on a cluster (written with DONE last, kept two deep, resumed from KRATER_RESUME_STEP)."""

import copy
import json
import os
import subprocess
import sys

import pytest
import yaml

from tests.test_cluster import run_ranks
from tests.test_pipeline import pipe_cfg, tiny  # noqa: F401 (fixture)
from tg import krater, pipeline

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def touch(path, text=""):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def gathered(folder, step, *, done=True, writing=False, gathered=True):
    touch(os.path.join(folder, "final_norm.pt"), "x")
    touch(os.path.join(folder, "pipeline_meta.json"), json.dumps({"step": step, "writing": writing,
                                                                  "gathered": gathered}))
    if done:
        touch(os.path.join(folder, "DONE"))


def test_inputs_of_earlier_jobs_are_found(tmp_path):
    jobs = tmp_path / "jobs"
    touch(str(jobs / "a" / "checkpoints" / "state" / "layer_000.pt"))
    touch(str(jobs / "a" / "checkpoints" / "state" / "cluster-run.yaml"))
    touch(str(jobs / "b" / "checkpoints" / "state" / "e2e" / "layer_000.pt"))
    touch(str(jobs / "b" / "checkpoints" / "state" / "cluster-run.yaml"))
    touch(str(jobs / "e" / "checkpoints" / "state" / "polish" / "layer_000.pt"))  # unfinished: no final norm
    c = jobs / "c" / "checkpoints"
    gathered(str(c / "step-3"), 3)
    gathered(str(c / "step-5"), 5, done=False)  # not finished
    gathered(str(c / "step-6"), 6, writing=True)
    gathered(str(c / "step-7"), 7, gathered=False)  # a local snapshot, not the whole model
    found = krater.find_inputs(str(tmp_path))
    assert found == {"latent": str(jobs / "a" / "checkpoints" / "state"),
                     "e2e": str(jobs / "b" / "checkpoints" / "state" / "e2e")}
    assert krater.find_pipeline(str(tmp_path), str(tmp_path / "x"))[0] is None  # no layers in these folders
    for name in ("layer_000.pt", "layer_001.pt"):
        touch(str(c / "step-3" / name), "x")
    assert krater.find_pipeline(str(tmp_path), str(tmp_path / "x")) == (str(c / "step-3"), True)
    touch(str(jobs / "e" / "checkpoints" / "state" / "polish" / "final_norm.pt"), "x")
    assert krater.find_inputs(str(tmp_path))["polish"] == str(jobs / "e" / "checkpoints" / "state" / "polish")
    touch(str(jobs / "d" / "checkpoints" / "state" / "e2e" / "layer_000.pt"))
    with pytest.raises(SystemExit, match="several inputs hold e2e"):
        krater.find_inputs(str(tmp_path))
    assert "e2e" not in krater.find_inputs(str(tmp_path), skip={"e2e"})
    assert krater.find_inputs(str(tmp_path / "nothing")) == {}


def _bash():
    from tests.test_krater_sync import _bash as find
    bash = find()
    if bash is None:
        pytest.skip("no bash")
    return bash


def _launcher(tmp_path, env, *, real_python, ok=True):
    """scripts/cluster_job.sh with a python that records its arguments; with real_python, the script's
    own inline programs (python -) run for real, so the run config is written."""
    calls = tmp_path / "calls.txt"
    fake = tmp_path / "python"
    real = sys.executable.replace("\\", "/")
    run = f'if [ "$1" = - ]; then exec "{real}" "$@"; fi\n' if real_python else ""
    fake.write_text(f'#!/usr/bin/env bash\n{run}echo "$*" >> "{calls.as_posix()}"\n', newline="\n")
    fake.chmod(0o755)
    base = {k: v for k, v in os.environ.items()
            if not k.startswith("KRATER_") and k not in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "NNODES", "NODE_RANK",
                                                          "MASTER_ADDR", "MASTER_PORT", "MODEL_DIR", "PIPE_CKPT_DIR")}
    full = {**base, "PYTHON": fake.as_posix(), "NGPU": "2", "LONG_TEXT": "0", "ROWS_DIR": str(tmp_path / "rows"),
            "KRATER_CHECKPOINT_DIR": str(tmp_path / "ck"), "KRATER_OUTPUT_DIR": str(tmp_path / "o"), **env}
    r = subprocess.run([_bash(), os.path.join(ROOT, "scripts", "cluster_job.sh")], env=full, capture_output=True,
                       text=True, timeout=180, check=False)
    assert (r.returncode == 0) == ok, r.stdout + r.stderr
    return (calls.read_text().splitlines() if calls.exists() else []), r.stderr


def test_the_teacher_goes_to_shared_storage_only_where_it_fits(tmp_path):
    shared = str(tmp_path / "shared")
    for gb, where in (("50", "/tmp/teacher"), ("80", f"{shared}/teacher"), ("", "/tmp/teacher")):
        calls, _ = _launcher(tmp_path, {"STAGE": "pipeline", "KRATER_SHARED_DIR": shared, "KRATER_SHARED_GB": gb},
                             real_python=False)
        download = [c for c in calls if c.startswith("- unsloth/Muse-Glimmer-1.5-30B ")][-1]
        assert download.split()[2] == where
        assert any(" /tmp/pipeline-ckpt " in f" {c} " for c in calls)  # exact checkpoints on the job's disk


def test_a_krater_cluster_job_gets_its_machine_number_step_folders_and_inputs(tmp_path):
    model = tmp_path / "model"
    touch(str(model / "config.json"), "{}")
    jobs = tmp_path / "in" / "jobs"
    touch(str(jobs / "a1" / "checkpoints" / "state" / "layer_000.pt"))
    touch(str(jobs / "b2" / "checkpoints" / "state" / "e2e" / "layer_000.pt"))
    env = {"STAGE": "pipeline", "KRATER_NODE_COUNT": "13", "KRATER_NODE_RANK": "4", "MASTER_ADDR": "10.0.0.5",
           "MASTER_PORT": "29411", "KRATER_RESUME_STEP": "7", "END_BY": "2027-01-09T12:00:00Z", "KRATER_MODEL_DIR": str(model),
           "KRATER_INPUT_DIR": str(tmp_path / "in"), "KRATER_SHARED_DIR": str(tmp_path / "shared"),
           "KRATER_SHARED_GB": "500"}
    calls, err = _launcher(tmp_path, env, real_python=True)
    assert not [c for c in calls if "snapshot_download" in c or "Muse-Glimmer" in c]  # nothing downloaded
    assert calls[-1].startswith("-m torch.distributed.run --nnodes=13 --node_rank=4 --master_addr=10.0.0.5 "
                                "--master_port=29411 --nproc_per_node=2 -m tg.pipeline --config")
    with open(tmp_path / "ck" / "state" / "cluster-run.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    same = os.path.samefile
    assert same(cfg["paths"]["teacher"], model)
    assert same(cfg["pipeline"]["step_root"], tmp_path / "ck") and cfg["pipeline"]["resume_step"] == 7
    assert cfg["pipeline"]["end_by"] == "2027-01-09T12:00:00Z"
    assert cfg["pipeline"]["ckpt_dir"].replace("\\", "/").endswith("pipeline-ckpt")
    assert "shared" not in cfg["pipeline"]["ckpt_dir"]
    assert same(cfg["pipeline"]["latent"], jobs / "a1" / "checkpoints" / "state")
    assert same(cfg["paths"]["e2e"], jobs / "b2" / "checkpoints" / "state" / "e2e")
    assert "e2e from" in err
    # a cluster that has never finished a step starts from stage B
    env.pop("KRATER_RESUME_STEP")
    _launcher(tmp_path, env, real_python=True)
    with open(tmp_path / "ck" / "state" / "cluster-run.yaml", encoding="utf-8") as f:
        assert yaml.safe_load(f)["pipeline"]["resume_step"] is None


def _machines(tmp_path, cfg_path, **over):
    """One config per rank, each rank a machine of its own: own step folders, own exact checkpoints."""
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    paths = []
    for r in range(2):
        c = copy.deepcopy(cfg)
        c["pipeline"].update(host=f"machine{r}", step_root=str(tmp_path / f"ck{r}"),
                             ckpt_dir=str(tmp_path / f"full{r}"), **over)
        paths.append(str(tmp_path / f"rank{r}.yaml"))
        with open(paths[-1], "w") as f:
            f.write(yaml.safe_dump(c))
    return paths


def _run(paths, *extra):
    codes, out = run_ranks("tg.pipeline", paths, *extra)
    assert codes == [0, 0], "\n".join(o[-3000:] for o in out)
    return out


def _run_env(paths, env, *extra):
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        return _run(paths, *extra)
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _clear(folder):
    for name in os.listdir(folder):
        os.remove(os.path.join(folder, name))


def test_stage_c_on_a_krater_cluster_writes_step_folders_and_resumes_from_them(tiny, tmp_path):  # noqa: F811
    base = pipe_cfg(tmp_path, tiny, export_every_minutes=0, save_every_minutes=10 ** 6)
    paths = _machines(tmp_path, base)
    _run(paths, "--max-steps", "2")
    for r in range(2):
        steps = pipeline.step_folders(str(tmp_path / f"ck{r}"))
        assert sorted(steps) == [1, 2]
        for folder in steps.values():
            assert os.path.isfile(os.path.join(folder, "DONE"))
            with open(os.path.join(folder, "pipeline_meta.json")) as f:
                assert not json.load(f)["writing"]
        assert not os.path.exists(tmp_path / f"ck{r}" / "state")
    last0, last1 = tmp_path / "ck0" / "step-2", tmp_path / "ck1" / "step-2"
    assert {f"layer_{i:03d}.pt" for i in range(8)} | {"final_norm.pt", "eval.json"} <= set(os.listdir(last0))
    assert "layer_000.pt" not in os.listdir(last1)  # the other machine keeps its own layers
    with open(last0 / "pipeline_meta.json") as f:
        assert json.load(f)["gathered"]
    with open(last0 / "eval.json") as f:
        assert json.load(f)["pipeline_step"] == 2
    assert krater.gathered_step(str(last0)) == 2

    # the same machines again: exact, from the full checkpoints
    paths = _machines(tmp_path, base, resume_step=2)
    out = _run(paths, "--eval-only")
    assert "resuming at step 2 from the full checkpoints" in out[0], out[0][-2000:]

    # machine 1 replaced: no full checkpoints there, so both go on from step-2's compact layers
    _clear(tmp_path / "full1")
    out = _run(paths, "--max-steps", "4")
    assert "resuming at step 2 from step-2" in out[0], out[0][-2000:]
    for r in range(2):
        assert sorted(pipeline.step_folders(str(tmp_path / f"ck{r}"))) == [3, 4]  # the newest two

    # stopped during the first step after a resume: nothing new, so step-4 is left as it is
    done = tmp_path / "ck0" / "step-4" / "DONE"
    before = done.stat().st_mtime_ns
    paths = _machines(tmp_path, base, resume_step=4)
    out = _run_env(paths, {"TG_PIPELINE_STOP_AT": "2"}, "--max-steps", "6")
    assert "was cut short" in out[0], out[0][-2000:]
    assert done.stat().st_mtime_ns == before
    assert sorted(pipeline.step_folders(str(tmp_path / "ck0"))) == [3, 4]

    # a round given up: Krater removed step-4 everywhere and goes on from step-3; the full checkpoint of
    # step 4 left on machine 0 belongs to the abandoned run and goes too
    for r in range(2):
        pipeline.shutil.rmtree(tmp_path / f"ck{r}" / "step-4")
    _clear(tmp_path / "full1")
    assert 4 in pipeline.ckpt_steps(str(tmp_path / "full0"), 0, 2)
    paths = _machines(tmp_path, base, resume_step=3)
    out = _run(paths, "--eval-only")
    assert "resuming at step 3 from step-3" in out[0], out[0][-2000:]
    assert 4 not in pipeline.ckpt_steps(str(tmp_path / "full0"), 0, 2)

    # a step folder without DONE is refused rather than half used
    os.remove(tmp_path / "ck1" / "step-3" / "DONE")
    codes, out = run_ranks("tg.pipeline", paths, "--eval-only")
    assert codes != [0, 0] and "lacks DONE" in "".join(out)


def test_without_exact_checkpoints_a_cluster_keeps_the_step_before_the_decay(tiny, tmp_path):  # noqa: F811
    base = pipe_cfg(tmp_path, tiny, export_every_minutes=0, save_every_minutes=0, exact_checkpoints=False,
                    keep_predecay=True, schedule="wsd", warmup_tokens=10, decay_tokens=10 ** 5)
    _run(_machines(tmp_path, base), "--max-steps", "2")
    for r in range(2):
        assert sorted(pipeline.step_folders(str(tmp_path / f"ck{r}"))) == [1, 2]
        full = tmp_path / f"full{r}"
        assert not full.exists() or not os.listdir(full)  # no fp32 weights or moments on the job's disk
    # the deadline has come: step-2 is kept as it was before the decay, then the run ends
    out = _run(_machines(tmp_path, base, resume_step=2, end_by="2000-01-01T00:00:00Z"))
    assert "step-2 kept before the decay" in out[0], out[0][-2000:]
    for r in range(2):
        assert (tmp_path / f"ck{r}" / "step-2" / pipeline.KEEP).is_file()
    # A missing marker on one host must not silently give ranks different schedules.
    marker = tmp_path / "ck1" / "step-2" / pipeline.KEEP
    marker.unlink()
    codes, msgs = run_ranks("tg.pipeline", _machines(tmp_path, base, resume_step=2), "--eval-only")
    assert all(codes) and "disagree on KEEP" in "".join(msgs)
    marker.touch()
    # a later run with more time goes on from the kept step at the level rate, and pruning leaves it
    out = _run(_machines(tmp_path, base, resume_step=2), "--max-steps", "5")
    assert "resuming at step 2 from step-2; the optimizer starts afresh" in out[0], out[0][-2000:]
    for r in range(2):
        assert sorted(pipeline.step_folders(str(tmp_path / f"ck{r}"))) == [2, 4, 5]


def test_fresh_cluster_imports_kept_shards(tiny, tmp_path):  # noqa: F811
    import shutil
    base = pipe_cfg(tmp_path, tiny, exact_checkpoints=False, keep_predecay=True,
                    schedule="wsd", warmup_tokens=10, decay_tokens=100000)
    _run(_machines(tmp_path, base), "--max-steps", "2")
    _run(_machines(tmp_path, base, resume_step=2, end_by="2000-01-01T00:00:00Z"))
    inputs = tmp_path / "inputs"
    for r in range(2):
        source = tmp_path / f"ck{r}" / "step-2"
        shutil.copytree(source, inputs / "jobs" / f"j{r}" / "checkpoints" / "step-2")
    old_meta, files = krater.kept_step(str(inputs), 2, 8)
    assert files["layer_007.pt"].endswith(os.path.join("j1", "checkpoints", "step-2"))
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    paths = _machines(fresh, base, init="e2e", carry_step=2, carry_inputs=str(inputs), layers=[4, 4])
    out = _run(paths, "--max-steps", "3")
    assert "importing KEEP step 2" in out[0]
    for r in range(2):
        m = json.loads((fresh / f"ck{r}" / "step-3" / "pipeline_meta.json").read_text())
        assert m["tokens"] > m["rewarm_from"] == old_meta["tokens"]
        assert "end_tokens" not in m
        assert (inputs / "jobs" / f"j{r}" / "checkpoints" / "step-2" / "KEEP").exists()


def test_moved_run_goes_on_from_its_newest_whole_step_on_another_partition(tiny, tmp_path):  # noqa: F811
    import shutil
    base = pipe_cfg(tmp_path, tiny, exact_checkpoints=False, schedule="wsd", warmup_tokens=10, decay_tokens=100000)
    _run(_machines(tmp_path, base), "--max-steps", "2")
    inputs = tmp_path / "inputs"
    for r in range(2):
        shutil.copytree(tmp_path / f"ck{r}" / "step-2", inputs / "jobs" / f"j{r}" / "checkpoints" / "step-2")
    assert not list(inputs.glob("jobs/*/checkpoints/step-2/KEEP"))
    old_meta, _ = krater.kept_step(str(inputs), 2, 8, keep=False)
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    out = _run(_machines(fresh, base, init="e2e", carry_step="latest", carry_inputs=str(inputs), layers=[3, 5]),
               "--max-steps", "3")
    assert "importing step 2" in out[0]
    for r in range(2):
        m = json.loads((fresh / f"ck{r}" / "step-3" / "pipeline_meta.json").read_text())
        assert m["tokens"] > m["rewarm_from"] == old_meta["tokens"]


def test_newest_whole_step_passes_over_one_a_lost_machine_left_unfinished(tmp_path):
    jobs = tmp_path / "jobs"
    for step, done in ((3, True), (4, False)):
        c_step(str(jobs / "a" / "checkpoints" / f"step-{step}"), step, [0])
        c_step(str(jobs / "b" / "checkpoints" / f"step-{step}"), step, [1], final=True, done=done)
    for folder in jobs.glob("*/checkpoints/step-*"):
        path = folder / "pipeline_meta.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), "files": ["row-0.jsonl"]}))
    step, meta, files, kept = krater.newest_step(str(tmp_path), 2)
    assert (step, meta["tokens"], kept) == (3, 300, False)
    assert set(files) == {"layer_000.pt", "layer_001.pt", "final_norm.pt"}
    for folder in jobs.glob("*/checkpoints/step-3"):
        (folder / "KEEP").touch()
    assert krater.newest_step(str(tmp_path), 2)[3] is True
    with pytest.raises(SystemExit, match="no whole saved"):
        krater.newest_step(str(tmp_path), 3)


def test_mixed_keep_or_decay_cannot_reset_a_moved_run(tmp_path):
    folders = [tmp_path / "jobs" / name / "checkpoints" / "step-8" for name in ("a", "b")]
    for i, folder in enumerate(folders):
        c_step(str(folder), 8, [i], final=i == 1)
        path = folder / "pipeline_meta.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), "files": ["row-0.jsonl"],
                                    "decay_from": 600, "end_tokens": 900}))
    assert krater.newest_step(str(tmp_path), 2)[1]["decay_from"] == 600
    mark = folders[0] / "KEEP"
    mark.touch()
    with pytest.raises(SystemExit, match="disagree on KEEP"):
        krater.newest_step(str(tmp_path), 2)
    mark.unlink()
    path.write_text(json.dumps({**json.loads(path.read_text()), "end_tokens": 950}))
    with pytest.raises(SystemExit, match="different progress"):
        krater.newest_step(str(tmp_path), 2)


def test_carry_requires_a_complete_and_matching_saved_step(tmp_path):
    a, b = [tmp_path / "jobs" / name / "checkpoints" / "step-8" for name in ("a", "b")]
    for i, folder in enumerate((a, b)):
        c_step(str(folder), 8, [i], final=i == 1)
        path = folder / "pipeline_meta.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), "files": ["row-0.jsonl"]}))
    with pytest.raises(SystemExit, match="KEEP"):
        krater.kept_step(str(tmp_path), 8, 2)
    for folder in (a, b):
        (folder / "KEEP").touch()
    with pytest.raises(SystemExit, match="missing continuation"):
        krater.kept_step(str(tmp_path), 8, 3)
    meta = b / "pipeline_meta.json"
    meta.write_text(json.dumps({**json.loads(meta.read_text()), "files": ["other.jsonl"]}))
    with pytest.raises(SystemExit, match="different progress"):
        krater.kept_step(str(tmp_path), 8, 2)


def test_step_folder_names_have_no_leading_zeros(tmp_path):
    for name in ("step-7", "step-007", "step-x", "step-", "other"):
        os.makedirs(tmp_path / name)
    assert pipeline.step_folders(str(tmp_path)) == {7: str(tmp_path / "step-7")}
    assert pipeline.step_dir("/c", 12) == os.path.join("/c", "step-12")


def test_export_takes_stage_c_from_the_inputs(tmp_path):
    step = tmp_path / "in" / "jobs" / "c9" / "checkpoints" / "step-3"
    for name in ("layer_000.pt", "layer_001.pt", "final_norm.pt"):
        touch(str(step / name), "x")
    touch(str(step / "eval.json"), json.dumps({"pipeline_step": 3}))
    gathered(str(step), 3)
    _launcher(tmp_path, {"STAGE": "export", "EXPECTED_LAYERS": "2", "KRATER_INPUT_DIR": str(tmp_path / "in")},
              real_python=True)
    student = tmp_path / "o" / "student"
    assert {"layer_000.pt", "layer_001.pt", "final_norm.pt", "eval.json", "pipeline_meta.json"} <= set(
        os.listdir(student))
    assert "DONE" not in os.listdir(student)
    # with stage D's job among the inputs too, its result is the one exported
    polish = tmp_path / "in" / "jobs" / "d4" / "checkpoints" / "state" / "polish"
    for name in ("layer_000.pt", "layer_001.pt", "final_norm.pt"):
        touch(str(polish / name), "d")
    _launcher(tmp_path, {"STAGE": "export", "EXPECTED_LAYERS": "2", "KRATER_INPUT_DIR": str(tmp_path / "in"),
                         "KRATER_OUTPUT_DIR": str(tmp_path / "o2")}, real_python=True)
    assert (tmp_path / "o2" / "student" / "final_norm.pt").read_text() == "d"


GEN_STUB = r'''
import os, sys
a = sys.argv[1:]
out, shard = a[a.index("--out-dir") + 1], int(a[a.index("--shard") + 1])
with open(os.path.join(out, "selfgen-%02d.jsonl" % shard), "ab") as f:
    f.write(b'{"row":0}\n')
'''


@pytest.mark.parametrize("gguf,proj", [("Muse-Glimmer-1.5-30B-Q8_0.gguf", "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf"),
                                       ("teacher.gguf", "mmproj-teacher.gguf")])  # renamed: the one there
def test_gen_node_uses_the_jobs_model_folder(tmp_path, gguf, proj):
    import shutil
    fwd = lambda p: str(p).replace("\\", "/")
    tg = tmp_path / "tg"
    (tg / "scripts").mkdir(parents=True)
    shutil.copy(os.path.join(ROOT, "scripts", "krater_sync.py"), tg / "scripts")
    (tg / "scripts" / "generate_selfdata.py").write_text(GEN_STUB)
    server = tmp_path / "llama-server"
    server.write_text(f'#!/bin/sh\necho "$*" > "{fwd(tmp_path / "server.txt")}"\nexec sleep 30\n', newline="\n")
    server.chmod(0o755)
    model = tmp_path / "model"
    touch(str(model / gguf), "GGUF")
    touch(str(model / proj), "GGUF")
    (tmp_path / "packs").mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("KRATER_", "SHARD", "NUM_SHARDS", "GGUF"))}
    env.update(KRATER_CHECKPOINT_DIR=fwd(tmp_path / "ck"), KRATER_OUTPUT_DIR=fwd(tmp_path / "o"),
               KRATER_MODEL_DIR=fwd(model), OUT_DIR=fwd(tmp_path / "local"), CACHE_DIR=fwd(tmp_path / "cache"),
               PACKS_DIR=fwd(tmp_path / "packs"), TG_DIR=fwd(tg), LLAMA_SERVER=fwd(server),
               PYTHON=fwd(sys.executable), PATH=os.environ["PATH"], HF_HUB_OFFLINE="1")
    env.pop("CUDA_VISIBLE_DEVICES", None)
    r = subprocess.run([_bash(), fwd(os.path.join(ROOT, "scripts", "gen_node.sh")), "--shard", "0",
                        "--num-shards", "13", "--config", "x.yaml"], env=env, capture_output=True, text=True,
                       timeout=60, check=False)
    assert r.returncode == 0, r.stdout + r.stderr
    args = (tmp_path / "server.txt").read_text()
    assert f"-m {fwd(model)}/{gguf} " in args
    assert f"--mmproj {fwd(model)}/{proj} " in args
    assert "fetching" not in r.stdout + r.stderr
    assert not (tmp_path / "cache" / "models" / "Muse-Glimmer-1.5-30B-Q8_0.gguf").exists()


def test_stage_b_and_eval_take_stage_a_from_the_inputs(tmp_path):
    jobs = tmp_path / "in" / "jobs"
    touch(str(jobs / "a1" / "checkpoints" / "state" / "layer_000.pt"))
    touch(str(jobs / "b2" / "checkpoints" / "state" / "e2e" / "layer_000.pt"))
    model = tmp_path / "model"
    touch(str(model / "config.json"), "{}")
    for stage, e2e in (("e2eqp", tmp_path / "ck" / "state" / "e2e"), ("eval", jobs / "b2" / "checkpoints" / "state" / "e2e")):
        calls, _ = _launcher(tmp_path, {"STAGE": stage, "KRATER_INPUT_DIR": str(tmp_path / "in"),
                                        "KRATER_MODEL_DIR": str(model)}, real_python=True)
        assert calls[-1].startswith("-m torch.distributed.run --standalone --nproc_per_node=2 -m tg.e2eqp")
        with open(tmp_path / "ck" / "state" / "cluster-run.yaml", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        assert os.path.samefile(cfg["paths"]["state"], jobs / "a1" / "checkpoints" / "state")
        assert os.path.normpath(cfg["paths"]["e2e"]) == os.path.normpath(e2e)  # stage B writes only its own


def test_rows_come_from_the_generation_jobs_and_long_text_among_them_stops(tmp_path):
    from tg import blockap, e2eqp
    jobs = tmp_path / "in" / "jobs"
    model = tmp_path / "model"
    touch(str(model / "config.json"), "{}")
    _launcher(tmp_path, {"STAGE": "e2eqp", "KRATER_INPUT_DIR": str(tmp_path / "in"), "KRATER_MODEL_DIR": str(model),
                         "ROWS_DIR": ""}, real_python=True)
    with open(tmp_path / "ck" / "state" / "cluster-run.yaml", encoding="utf-8") as f:
        pattern = yaml.safe_load(f)["e2eqp"]["data"]
    assert pattern.replace("\\", "/").endswith("/jobs/*/outputs/**/*.jsonl")
    touch(str(jobs / "g1" / "outputs" / "selfgen-00.jsonl"), json.dumps({"input_ids": [1, 2, 3], "new_tokens": 1}) + "\n")
    touch(str(jobs / "a1" / "checkpoints" / "long" / "long-00.jsonl"), json.dumps({"input_ids": [1, 2], "holdout": True}))
    assert len(blockap.row_files(pattern)) == 1  # a stage's checkpoints are not rows
    wrong = str(jobs / "**" / "*.jsonl")
    with pytest.raises(SystemExit, match="long-text rows"):
        list(e2eqp.generated_rows({"e2eqp": {"data": wrong, "holdout_every": 0}}, holdout=False))
    with pytest.raises(SystemExit, match="long-text rows"):
        blockap.load_calibration(wrong, tokens=10, max_len=64, seed=0, rank=0, world=1, min_len=2)


def test_eval_takes_stage_b_from_the_inputs_beside_its_own_stage_a(tmp_path):
    touch(str(tmp_path / "ck" / "state" / "layer_000.pt"))  # this job ran stage A itself
    b = tmp_path / "in" / "jobs" / "b2" / "checkpoints" / "state" / "e2e"
    touch(str(b / "layer_000.pt"))
    model = tmp_path / "model"
    touch(str(model / "config.json"), "{}")
    _launcher(tmp_path, {"STAGE": "eval", "KRATER_INPUT_DIR": str(tmp_path / "in"), "KRATER_MODEL_DIR": str(model)},
              real_python=True)
    with open(tmp_path / "ck" / "state" / "cluster-run.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    assert os.path.samefile(cfg["paths"]["e2e"], b)
    assert os.path.samefile(cfg["paths"]["state"], tmp_path / "ck" / "state")


def c_step(folder, step, layers, *, final=False, tokens=None, key="k", done=True, gathered_=False, text="c"):
    """One machine's step folder of a stage C run: its layers, the run's progress, DONE last."""
    for i in layers:
        touch(os.path.join(folder, f"layer_{i:03d}.pt"), text)
    if final:
        touch(os.path.join(folder, "final_norm.pt"), text)
    meta = {"stream_key": key, "step": step, "tokens": tokens if tokens is not None else 100 * step, "epoch": 0,
            "cursor": step, "chunk_done": 0, "writing": False, "gathered": gathered_}
    touch(os.path.join(folder, "pipeline_meta.json"), json.dumps(meta))
    if done:
        touch(os.path.join(folder, "DONE"))


def test_a_stopped_cluster_runs_last_step_is_put_together_from_every_machine(tmp_path):
    jobs = tmp_path / "in" / "jobs"
    m0, m1 = jobs / "c9" / "checkpoints", jobs / "c10" / "checkpoints"  # machine 1's and machine 2's
    c_step(str(m0 / "step-3"), 3, [0, 1])
    c_step(str(m1 / "step-3"), 3, [2, 3], final=True)
    c_step(str(m0 / "step-4"), 4, [0, 1])  # machine 2's step 4 never finished
    c_step(str(m1 / "step-4"), 4, [2, 3], final=True, done=False)
    folder, any_c = krater.find_pipeline(str(tmp_path / "in"), str(tmp_path / "asm"), expected=4)
    assert any_c and folder == str(tmp_path / "asm" / "step-3")
    assert sorted(os.listdir(folder)) == ["DONE", "final_norm.pt", "layer_000.pt", "layer_001.pt", "layer_002.pt",
                                          "layer_003.pt", "pipeline_meta.json"]
    assert krater.gathered_step(folder) == 3
    from tg.stream import check_gather
    assert check_gather(folder, required=True)["step"] == 3
    # a layer count short of the model's is no model
    assert krater.find_pipeline(str(tmp_path / "in"), str(tmp_path / "asm"), expected=52) == (None, True)
    # the export takes it (and copies files, not links)
    _launcher(tmp_path, {"STAGE": "export", "EXPECTED_LAYERS": "4", "KRATER_INPUT_DIR": str(tmp_path / "in")},
              real_python=True)
    student = tmp_path / "o" / "student"
    assert {f"layer_{i:03d}.pt" for i in range(4)} | {"final_norm.pt"} <= set(os.listdir(student))
    assert not any(os.path.islink(student / n) for n in os.listdir(student))
    # steps of two different runs: which one is meant must be said
    c_step(str(jobs / "c11" / "checkpoints" / "step-9"), 9, [0, 1, 2, 3], final=True, key="other")
    with pytest.raises(SystemExit, match="different runs"):
        krater.find_pipeline(str(tmp_path / "in"), str(tmp_path / "asm"), expected=4)


def test_c_assembly_refuses_unrelated_shards_or_duplicate_owners(tmp_path):
    root = tmp_path / "in"
    a, b = [root / "jobs" / name / "checkpoints" / "step-2" for name in ("a", "b")]
    c_step(str(a), 2, [0])
    c_step(str(b), 2, [1], final=True)
    for folder, files in [(a, ["x", "y"]), (b, ["y", "x"])]:
        path = folder / "pipeline_meta.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), "files": files}))
    with pytest.raises(SystemExit, match="generated files"):
        krater.find_pipeline(str(root), str(tmp_path / "asm"), 2)
    c_step(str(a), 2, [0, 1])
    c_step(str(b), 2, [1], final=True)
    with pytest.raises(SystemExit, match="multiple partial"):
        krater.find_pipeline(str(root), str(tmp_path / "asm"), 2)
    c_step(str(a), 2, [0, 1], final=True, gathered_=True)
    assert krater.find_pipeline(str(root), str(tmp_path / "asm"), 2) == (str(a), True)


def test_a_one_machine_stage_c_is_found(tmp_path):
    one = tmp_path / "in" / "jobs" / "c1" / "checkpoints" / "state" / "pipeline"
    c_step(str(one), 6, [0, 1], final=True, done=False, gathered_=True)
    assert krater.find_pipeline(str(tmp_path / "in"), str(tmp_path / "asm"), expected=2) == (str(one), True)
    # stopped before its end: whole but not gathered, so it is put together as a copy marked whole
    c_step(str(one), 6, [0, 1], final=True, done=False, gathered_=False)
    folder, _ = krater.find_pipeline(str(tmp_path / "in"), str(tmp_path / "asm"), expected=2)
    assert folder == str(tmp_path / "asm" / "step-6") and krater.gathered_step(folder) == 6


def test_export_refuses_a_stage_c_input_without_a_whole_model(tmp_path):
    e2e = tmp_path / "in" / "jobs" / "b2" / "checkpoints" / "state" / "e2e"
    for name in ("layer_000.pt", "layer_001.pt"):
        touch(str(e2e / name), "b")
    c_step(str(tmp_path / "in" / "jobs" / "c9" / "checkpoints" / "step-5"), 5, [0])  # machine 2's folder missing
    _, err = _launcher(tmp_path, {"STAGE": "export", "EXPECTED_LAYERS": "2", "KRATER_INPUT_DIR": str(tmp_path / "in")},
                       real_python=True, ok=False)
    assert "no whole model" in err and "is incomplete" in err
    assert not (tmp_path / "o" / "student").exists()
    # stage D's result beside it is exported all the same, found or named
    polish = tmp_path / "in" / "jobs" / "d4" / "checkpoints" / "state" / "polish"
    for name in ("layer_000.pt", "layer_001.pt", "final_norm.pt"):
        touch(str(polish / name), "d")
    _launcher(tmp_path, {"STAGE": "export", "EXPECTED_LAYERS": "2", "KRATER_INPUT_DIR": str(tmp_path / "in")},
              real_python=True)
    assert (tmp_path / "o" / "student" / "final_norm.pt").read_text() == "d"
    _launcher(tmp_path, {"STAGE": "export", "EXPECTED_LAYERS": "2", "KRATER_INPUT_DIR": str(tmp_path / "in"),
                         "EXPORT_FROM": str(polish), "KRATER_OUTPUT_DIR": str(tmp_path / "o2")}, real_python=True)
    assert (tmp_path / "o2" / "student" / "final_norm.pt").read_text() == "d"


def test_export_from_is_honoured_among_two_stage_b_inputs(tmp_path):
    for job, text in (("b1", "one"), ("b2", "two")):
        for name in ("layer_000.pt", "layer_001.pt", "final_norm.pt"):
            touch(str(tmp_path / "in" / "jobs" / job / "checkpoints" / "state" / "e2e" / name), text)
    src = tmp_path / "in" / "jobs" / "b2" / "checkpoints" / "state" / "e2e"
    _launcher(tmp_path, {"STAGE": "export", "EXPECTED_LAYERS": "2", "KRATER_INPUT_DIR": str(tmp_path / "in"),
                         "EXPORT_FROM": str(src)}, real_python=True)
    assert (tmp_path / "o" / "student" / "final_norm.pt").read_text() == "two"


def test_a_named_step_folder_without_done_is_refused(tmp_path):
    step = tmp_path / "in" / "jobs" / "c9" / "checkpoints" / "step-5"
    c_step(str(step), 5, [0, 1], final=True, done=False, gathered_=True)
    _, err = _launcher(tmp_path, {"STAGE": "export", "EXPECTED_LAYERS": "2", "PIPELINE_DIR": str(step)},
                       real_python=True, ok=False)
    assert "without DONE" in err


def test_long_text_is_taken_from_the_first_job(tmp_path):
    jobs = tmp_path / "in" / "jobs"
    for job in ("a1", "b2"):  # the same rows passed on twice
        touch(str(jobs / job / "checkpoints" / "long" / "long-00.jsonl"), '{"input_ids": [1, 2]}\n')
    assert krater.find_inputs(str(tmp_path / "in"))["long"] == str(jobs / "a1" / "checkpoints" / "long")
    model = tmp_path / "model"
    touch(str(model / "config.json"), "{}")
    calls, _ = _launcher(tmp_path, {"STAGE": "e2eqp", "KRATER_INPUT_DIR": str(tmp_path / "in"), "LONG_TEXT": "1",
                                      "KRATER_MODEL_DIR": str(model)}, real_python=True)
    assert not [c for c in calls if "tg.longtext" in c]  # not built again
    with open(tmp_path / "ck" / "state" / "cluster-run.yaml", encoding="utf-8") as f:
        long_data = yaml.safe_load(f)["e2eqp"]["long_data"]
    assert os.path.samefile(os.path.dirname(long_data), jobs / "a1" / "checkpoints" / "long")
    touch(str(jobs / "b2" / "checkpoints" / "long" / "long-00.jsonl"), '{"input_ids": [3]}\n')  # rebuilt, different
    with pytest.raises(SystemExit, match="several inputs hold long"):
        krater.find_inputs(str(tmp_path / "in"))


def test_the_long_text_digest_tells_corpora_apart(tmp_path):
    from tg.blockap import content_digest
    touch(str(tmp_path / "a" / "long-00.jsonl"), "x")
    touch(str(tmp_path / "b" / "long-00.jsonl"), "x")
    same = content_digest(str(tmp_path / "a" / "long-*.jsonl"))
    assert same == content_digest(str(tmp_path / "b" / "long-*.jsonl")) and content_digest(None) is None
    touch(str(tmp_path / "b" / "long-00.jsonl"), "y")
    assert content_digest(str(tmp_path / "b" / "long-*.jsonl")) != same


def test_a_score_that_cannot_be_written_leaves_the_step_finished(tmp_path, monkeypatch):
    run = pipeline.Run.__new__(pipeline.Run)
    run.out_dir, run.step_root = str(tmp_path), str(tmp_path)
    run.dist = type("D", (), {"rank": 0})()
    touch(str(tmp_path / "DONE"))
    real_open = open

    def full(path, *a, **k):
        if str(path).endswith(".tmp"):
            raise OSError(28, "No space left on device")
        return real_open(path, *a, **k)

    monkeypatch.setattr("builtins.open", full)
    run.write_eval({"kl": 1.0})
    monkeypatch.undo()
    assert (tmp_path / "DONE").exists() and not (tmp_path / "eval.json").exists()
    run.write_eval({"kl": 1.0, "pipeline_step": 3})
    assert json.loads((tmp_path / "eval.json").read_text())["pipeline_step"] == 3 and (tmp_path / "DONE").exists()


def test_periodic_best_on_separate_hosts(tiny, tmp_path):  # noqa: F811
    base = pipe_cfg(tmp_path, tiny, exact_checkpoints=False, keep_best_eval=True, eval_on_start=True,
                    eval_every_tokens=1, export_every_minutes=0)
    _run(_machines(tmp_path, base), "--max-steps", "4")
    _run(_machines(tmp_path, base, resume_step=4), "--max-steps", "6")
    winners = []
    for r in range(2):
        root = tmp_path / f"ck{r}"
        with open(root / "step-6" / "pipeline_meta.json") as f:
            saved = json.load(f)
        best = saved["best_eval"]
        winners.append(best)
        assert 1 <= best["step"] < 6
        step = root / f"step-{best['step']}"
        assert (step / "DONE").exists() and not (step / "KEEP").exists()
        with open(step / "pipeline_meta.json") as f:
            assert json.load(f)["best_eval"] == best
        assert set(pipeline.step_folders(str(root))) == {5, 6, best["step"]}
    assert winners[0] == winners[1]
