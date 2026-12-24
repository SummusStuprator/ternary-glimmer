"""Exercise the GGUF inventory and value checks without a llama.cpp checkout."""

import sys
from enum import Enum
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.to_gguf import export_info, kept_matrices, quantize_command, verify


def test_stale_and_interrupted_hf_export(tmp_path):
    dest = tmp_path / "export"
    dest.mkdir()
    (tmp_path / "ckpt").mkdir()
    (tmp_path / "ckpt/meta.json").write_text('{"step": 42}')
    for data in ("{}", '{"step": 41}'):
        (dest / "ternary_info.json").write_text(data)
        with pytest.raises(SystemExit, match="stale"):
            export_info(dest, tmp_path)
    (dest / "ternary_info.json").write_text('{"step": 42}')
    assert export_info(dest, tmp_path)["step"] == 42
    (dest / "ternary_info.json.tmp").touch()
    with pytest.raises(SystemExit, match="incomplete"):
        export_info(dest)


class Kind(Enum):
    BF16 = 0
    TQ1_0 = 1
    TQ2_0 = 2
    Q6_K = 3
    Q8_0 = 4


def _tensor(name, kind):
    return SimpleNamespace(name=name, tensor_type=kind, shape=(256, 2), n_elements=512,
                           data=np.ones((2, 256), dtype=np.float32))


@pytest.fixture()
def files(monkeypatch):
    names = ("blk.0.attn_q.weight", "blk.0.attn_gate.weight", "token_embd.weight", "output.weight")
    models = {"reference": [_tensor(n, Kind.BF16) for n in names]}
    for kind in (Kind.TQ1_0, Kind.TQ2_0):
        models[kind.name] = [_tensor(n, kind if n.startswith("blk.") else Kind.Q6_K) for n in names]
    monkeypatch.setitem(sys.modules, "gguf", SimpleNamespace(
        GGMLQuantizationType=Kind, GGUFReader=lambda path: SimpleNamespace(tensors=models[path])))
    monkeypatch.setitem(sys.modules, "gguf.quants", SimpleNamespace(dequantize=lambda data, kind: data))
    monkeypatch.setattr(sys, "path", sys.path.copy())
    return models


def _check(count=2, params=1024):
    verify("checkout", "reference", {"TQ1_0": "TQ1_0", "TQ2_0": "TQ2_0"},
           expected_count=count, expected_params=params)


def test_all_matrices_and_export_counts(files):
    _check()
    with pytest.raises(SystemExit, match="expected 3"):
        _check(count=3)
    with pytest.raises(SystemExit, match="parameter count"):
        _check(params=2048)


@pytest.mark.parametrize("problem", ["missing", "fallback", "changed", "shape", "wrong_table"])
def test_reject_partial_or_inexact_gguf(files, problem):
    part = files["TQ1_0"]
    if problem == "missing":
        del part[1]
    elif problem == "fallback":
        part[1].tensor_type = Kind.Q8_0
    elif problem == "changed":
        part[1].data[0, 3] = 0
    elif problem == "shape":
        part[1].data = part[1].data[:1]
    else:
        part[-1].tensor_type = Kind.Q8_0
    with pytest.raises(SystemExit, match="TQ1_0 .*" + ("output" if problem == "wrong_table" else "attn_gate")):
        _check()


def test_kept_matrices_keep_their_own_type(files):
    for kind in ("TQ1_0", "TQ2_0"):
        files[kind][1].tensor_type = Kind.Q8_0
    kept = {"blk.0.attn_gate.weight": "q8_0"}
    verify("checkout", "reference", {"TQ1_0": "TQ1_0", "TQ2_0": "TQ2_0"},
           expected_count=1, expected_params=512, kept=kept)
    files["TQ2_0"][1].tensor_type = Kind.TQ2_0
    with pytest.raises(SystemExit, match="TQ2_0 blk.0.attn_gate.weight: kept matrix expected Q8_0"):
        verify("checkout", "reference", {"TQ1_0": "TQ1_0", "TQ2_0": "TQ2_0"}, kept=kept)
    with pytest.raises(SystemExit, match="not in the model"):
        verify("checkout", "reference", {"TQ1_0": "TQ1_0"}, kept={"blk.9.ffn_up.weight": "q8_0"})


def test_find_kept_matrices(files):
    files["reference"][1].data = np.arange(512, dtype=np.float32).reshape(2, 256)
    files["reference"][0].data[1] = [0.5, -0.5, 0.0, 0.5] * 64  # ternary with another scale
    assert kept_matrices("checkout", "reference") == ["blk.0.attn_gate.weight"]



def test_grouped_scales_count_as_ternary(files):
    # one row of 512 inputs with a different scale in each 256-weight block (quant.group_size 256)
    files["reference"][0].data = np.array([[0.5, -0.5, 0.0, 0.5] * 64 + [0.25, 0.0, -0.25, 0.25] * 64],
                                          dtype=np.float32)  # one 512-wide row
    files["reference"][1].data = np.array([[0.1, 0.0, -0.1, 0.1] * 64 + [0.3, -0.3, 0.0, 0.0] * 64],
                                          dtype=np.float32)  # one 512-wide row
    assert kept_matrices("checkout", "reference") == []


def test_quantize_command(tmp_path):
    pure = quantize_command("q", "in", "out", "TQ1_0", embed_type="q6_K", output_type="q6_K")
    assert pure == ["q", "--pure", "--token-embedding-type", "q6_K", "--output-tensor-type", "q6_K",
                    "in", "out", "TQ1_0"]
    names = ["blk.0.attn_q.weight", "blk.0.attn_k.weight"]
    path = tmp_path / "types.txt"
    cmd = quantize_command("q", "in", "out", "TQ1_0", embed_type="q6_K", output_type="q6_K",
                           matrices=names, kept={"blk.0.attn_k.weight": "Q8_0"}, type_file=str(path))
    assert "--pure" not in cmd and cmd[1:3] == ["--tensor-type-file", str(path)]
    lines = path.read_text(encoding="utf-8").split()
    assert lines == [r"^blk\.0\.attn_q\.weight$=tq1_0", r"^blk\.0\.attn_k\.weight$=q8_0"]
