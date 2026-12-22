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
    if kind == "muse":
        extra += ["--override", "loss.hidden_weight=0.5", "--override", "loss.hidden_layers=[2,4]"]
    base = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2",
            "-m", "tg.train", "--config", "configs/smoke.yaml",
            "--override", f"model.teacher={model_dir}", "--override", f"save.root={runs}",
            "--override", "quant.mode=lsq", *extra]
    subprocess.run(base + ["--override", "train.tokens=1024"], cwd=ROOT, check=True)
    # Resume at twice the sequence length; tokens per step stay the same.
    longer = ["--override", "train.seq_len=128", "--override", "train.micro_batch=1"]
    subprocess.run(base + longer + ["--override", "train.tokens=2048"], cwd=ROOT, check=True)
    if kind == "llama":  # a different number of tokens per step is refused
        bad = subprocess.run(base + ["--override", "train.seq_len=256", "--override", "train.tokens=4096"],
                             cwd=ROOT, capture_output=True, text=True, check=False)
        assert bad.returncode and "tokens per step changed" in bad.stderr
    run = runs / "smoke"
    assert json.loads((run / "ckpt" / "meta.json").read_text())["step"] == 8
    index = json.loads((run / "final" / "trained_index.json").read_text())
    assert len(index["ternary"]) == n_ternary
    assert 0.2 < index["zero_fraction"] < 0.6
    if kind == "llama":  # a multimodal export also needs the base model's processor files
        subprocess.run([sys.executable, "-m", "tg.export", "--base", str(model_dir), "--run", str(run),
                        "--out", str(tmp_path / "export")], cwd=ROOT, check=True)


def test_fsdp_rope_fp32_and_long_seq_agreement(tmp_path):
    """FSDP must keep RoPE inv_freq in fp32 so unquantized student matches teacher at 2K context."""
    model_dir = tmp_path / "muse_rope"
    torch.manual_seed(0)
    cfg = transformers.MuseGlimmerConfig(
        text_config={"vocab_size": 256, "hidden_size": 256, "intermediate_size": 512, "num_hidden_layers": 4,
                     "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 128, "sliding_window": 2048,
                     "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
                     "bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 0},
        vision_config={"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1, "num_attention_heads": 2},
        out_hidden_size=128, projector_hidden_size=64,
    )
    transformers.MuseGlimmerForConditionalGeneration(cfg).save_pretrained(model_dir)
    probe = tmp_path / "probe.py"
    probe.write_text(
        "import os, sys, torch\n"
        "sys.path.insert(0, os.getcwd())\n"
        "from tg import losses\n"
        "from tg.model import build, unwrap\n"
        "from tg.quant import quant_disabled\n"
        "from tg.utils import Dist\n"
        "path = sys.argv[1]\n"
        "cfg = {'model': {'teacher': path}, 'quant': {'mode': 'lsq', 'rotate_vo': False},\n"
        "       'train': {'gradient_checkpointing': False}}\n"
        "dist = Dist()\n"
        "teacher, _ = build(path, cfg, dist, student=False)\n"
        "student, _ = build(path, cfg, dist, student=True)\n"
        "inner = unwrap(student)\n"
        "assert sum(p.numel() for p in inner.model.vision_tower.parameters()) == 0\n"
        "assert next(inner.get_input_embeddings().parameters()).dtype == torch.bfloat16\n"
        "assert next(inner.lm_head.parameters()).dtype == torch.bfloat16\n"
        "torch.manual_seed(42)\n"
        "ids = torch.randint(0, 256, (1, 2048), device=dist.device)\n"
        "student.eval()\n"
        "with torch.no_grad(), quant_disabled(student):\n"
        "    s_logits = student(input_ids=ids).logits\n"
        "    t_logits = teacher(input_ids=ids).logits\n"
        "inv_freq = inner.model.language_model.rotary_emb.inv_freq\n"
        "assert inv_freq.dtype == torch.float32, f'got {inv_freq.dtype}'\n"
        "st = losses.agreement_stats(s_logits, t_logits, ids, chunk=256)\n"
        "kl = st['kl'] / st['n']\n"
        "top1 = st['top1'] / st['n']\n"
        "assert kl < 1e-3 and top1 > 0.98, f'kl={kl}, top1={top1}'\n"
        "dist.close()\n",
        encoding="utf-8",
    )
    subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2",
                    str(probe), str(model_dir)], cwd=ROOT, check=True)
