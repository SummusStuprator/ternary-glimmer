"""Two-GPU FSDP runs of the smoke config (skipped without two CUDA devices)."""

import json
import os
import subprocess
import sys

import pytest
import torch

transformers = pytest.importorskip("transformers")
pytestmark = pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs 2 GPUs")

ROOT = os.path.join(os.path.dirname(__file__), "..")


def _tiny(kind: str, path):
    torch.manual_seed(0)
    if kind == "llama":
        cfg = transformers.LlamaConfig(vocab_size=256, hidden_size=256, intermediate_size=512,
                                       num_hidden_layers=4, num_attention_heads=4,
                                       num_key_value_heads=2, head_dim=64, eos_token_id=0)
        transformers.LlamaForCausalLM(cfg).save_pretrained(path)
        return 4 * 7, []
    # Muse Glimmer: gated attention, frozen vision tower and separate vocab tables as FSDP units.
    cfg = transformers.MuseGlimmerConfig(
        text_config={"vocab_size": 256, "hidden_size": 256, "intermediate_size": 512, "num_hidden_layers": 4,
                     "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64, "sliding_window": 16,
                     "bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 0},
        vision_config={"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1, "num_attention_heads": 2},
        out_hidden_size=128, projector_hidden_size=64,
    )
    transformers.MuseGlimmerForConditionalGeneration(cfg).save_pretrained(path)
    return 4 * 8, ["--override", "quant.rotate_vo=false"]


@pytest.mark.parametrize("kind", ["llama", "muse"])
def test_fsdp_two_gpus(kind, tmp_path):
    model_dir = tmp_path / "tiny"
    n_ternary, extra = _tiny(kind, model_dir)
    runs = tmp_path / "runs"
    base = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2",
            "-m", "tg.train", "--config", "configs/smoke.yaml",
            "--override", f"model.teacher={model_dir}", "--override", f"save.root={runs}",
            "--override", "quant.mode=lsq", *extra]
    subprocess.run(base + ["--override", "train.tokens=1024"], cwd=ROOT, check=True)
    subprocess.run(base + ["--override", "train.tokens=2048"], cwd=ROOT, check=True)  # resume
    run = runs / "smoke"
    assert json.loads((run / "ckpt" / "meta.json").read_text())["step"] == 8
    index = json.loads((run / "final" / "trained_index.json").read_text())
    assert len(index["ternary"]) == n_ternary
    assert 0.2 < index["zero_fraction"] < 0.6
    if kind == "llama":  # a multimodal export also needs the base model's processor files
        subprocess.run([sys.executable, "-m", "tg.export", "--base", str(model_dir), "--run", str(run),
                        "--out", str(tmp_path / "export")], cwd=ROOT, check=True)
