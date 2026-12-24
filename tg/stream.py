"""Layer-streaming engine: run the 30B teacher and the ternary student one decoder layer at a time.

Nothing here ever holds a whole model on a GPU. The teacher's tensors are read by name from its
safetensors shards (memory-mapped, so the page cache is shared by every rank on the machine); the
text model skeleton is built once on the meta device, and any decoder layer runs with
`torch.func.functional_call` on a dict of real tensors. Embedding lookups happen on the CPU; the
rotary embedding, the attention masks, the final norm and the logit head (output multiplier and
softcap) reuse the Hugging Face modules, so the streamed forward pass is the model's own.

A student layer is stored as 2-bit packed codes (code + 1, four per byte), fp32 scales of shape
[out, in / group] and fp32 norms. It runs with weights `codes * scales.to(bf16)`, which is exactly
the bf16 tensor the export writes and the GGUF files store.
"""

from __future__ import annotations

import json
import os

import torch
import torch.nn.functional as F
from torch import nn

LINEARS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
           "self_attn.gate_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
NORMS = ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm",
         "post_feedforward_layernorm")


def text_config_of(config):
    return getattr(config, "text_config", None) or config


class TeacherWeights:
    """Tensors of a safetensors checkpoint by name, opened lazily and memory-mapped."""

    def __init__(self, model_dir: str):
        from safetensors import safe_open
        self.dir = model_dir
        index = os.path.join(model_dir, "model.safetensors.index.json")
        if os.path.isfile(index):
            with open(index, encoding="utf-8") as f:
                self.where = json.load(f)["weight_map"]
        else:
            path = os.path.join(model_dir, "model.safetensors")
            with safe_open(path, framework="pt") as f:
                self.where = dict.fromkeys(f.keys(), "model.safetensors")
        self._open = {}
        self._safe_open = safe_open
        tail = "layers.0.input_layernorm.weight"
        hits = [k for k in self.where if k.endswith(tail)]
        if len(hits) != 1:
            raise ValueError(f"cannot find the decoder layers in {model_dir}")
        self.prefix = hits[0][: -len(tail)]  # e.g. "model.language_model."
        self.head_key = "lm_head.weight" if "lm_head.weight" in self.where else self.prefix + "embed_tokens.weight"

    def get(self, name: str) -> torch.Tensor:
        fname = self.where[name]
        if fname not in self._open:
            self._open[fname] = self._safe_open(os.path.join(self.dir, fname), framework="pt")
        return self._open[fname].get_tensor(name)

    def text(self, local: str) -> torch.Tensor:
        return self.get(self.prefix + local)

    def layer(self, i: int) -> dict[str, torch.Tensor]:
        """Layer i's tensors on the CPU, keyed by their names inside the decoder layer."""
        p = f"{self.prefix}layers.{i}."
        return {k[len(p):]: self.get(k) for k in self.where if k.startswith(p)}


def pack_codes(codes: torch.Tensor) -> torch.Tensor:
    """int8 codes in {-1, 0, 1} -> uint8, four per byte (value + 1 in two bits)."""
    c = (codes.to(torch.int16) + 1).to(torch.uint8).reshape(codes.shape[0], -1, 4)
    return (c[..., 0] | (c[..., 1] << 2) | (c[..., 2] << 4) | (c[..., 3] << 6)).contiguous()


def unpack_codes(packed: torch.Tensor, dtype=torch.bfloat16) -> torch.Tensor:
    """Inverse of pack_codes, as `dtype` codes in {-1, 0, 1} (on packed's device)."""
    parts = [((packed >> s) & 3) for s in (0, 2, 4, 6)]
    return (torch.stack(parts, -1).reshape(packed.shape[0], -1).to(torch.int8) - 1).to(dtype)


def dequant(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """codes * scales in bf16 for per-row ([out, 1]) or grouped ([out, in / g]) scales."""
    s = scales.to(torch.bfloat16)
    c = codes.to(torch.bfloat16)
    if s.shape[1] == 1:
        return c * s
    return (c.unflatten(1, (s.shape[1], -1)) * s.unsqueeze(-1)).reshape(c.shape)


def student_params(state: dict, device, *, teacher_layer: dict | None = None,
                   dtype=torch.bfloat16) -> dict[str, torch.Tensor]:
    """functional_call parameters of a saved student layer: dequantised ternary weights,
    the teacher's bf16 weights for linears kept in full precision, trained norms."""
    out = {}
    for name in LINEARS:
        if f"{name}.codes" in state:
            codes = unpack_codes(state[f"{name}.codes"].to(device, non_blocking=True))
            out[f"{name}.weight"] = dequant(codes, state[f"{name}.scales"].to(device)).to(dtype)
        elif f"{name}.weight" in state:  # kept in full precision and trained
            out[f"{name}.weight"] = state[f"{name}.weight"].to(device, dtype)
        else:
            if teacher_layer is None:
                raise ValueError(f"{name} is kept in full precision; pass the teacher layer")
            out[f"{name}.weight"] = teacher_layer[f"{name}.weight"].to(device, dtype)
    for name in NORMS:
        out[f"{name}.weight"] = state[f"{name}.weight"].to(device, torch.float32)
    return out


class Stack:
    """The text model's skeleton plus the small pieces that live on the GPU."""

    def __init__(self, model_dir: str, device, *, head: bool = True, dtype=torch.bfloat16):
        from transformers import AutoConfig
        from transformers.models.muse_glimmer import modeling_muse_glimmer as M

        from .losses import LogitHead
        self.device = torch.device(device)
        self.dtype = dtype  # of teacher weights and hidden states; bf16 except in parity tests
        self.weights = TeacherWeights(model_dir)
        tc = text_config_of(AutoConfig.from_pretrained(model_dir))
        tc._attn_implementation = "sdpa"
        self.config = tc
        with torch.device("meta"):
            self.layers = nn.ModuleList(M.MuseGlimmerTextDecoderLayer(tc, i) for i in range(tc.num_hidden_layers))
        for layer in self.layers:
            layer.eval()
        self.embed_norm = M.MuseGlimmerRMSNorm(eps=tc.rms_norm_eps, with_scale=False)
        self.rotary = M.MuseGlimmerTextRotaryEmbedding(tc).to(self.device)
        self.norm = M.MuseGlimmerRMSNorm(tc.hidden_size, eps=tc.rms_norm_eps).to(self.device)
        with torch.no_grad():
            self.norm.weight.copy_(self.weights.text("norm.weight"))
        self.embed_weight = self.weights.text("embed_tokens.weight")  # stays on the CPU
        self.head = None
        if head:
            self.head = LogitHead(self.weights.get(self.weights.head_key).to(self.device, dtype),
                                  multiplier=getattr(tc, "output_multiplier", None),
                                  softcap=getattr(tc, "final_logit_softcapping", None))

    @property
    def n_layers(self) -> int:
        return len(self.layers)

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        """Token ids (CPU) -> normalised embeddings on the device, bf16."""
        x = F.embedding(ids.cpu(), self.embed_weight).to(self.device, non_blocking=True)
        return self.embed_norm(x).to(self.dtype)

    def context(self, x: torch.Tensor, attn: torch.Tensor | None, pos: torch.Tensor) -> dict:
        """Masks and rotary embeddings shared by every layer of one batch."""
        from transformers.masking_utils import (
            create_causal_mask,
            create_sliding_window_causal_mask,
        )
        kw = {"config": self.config, "inputs_embeds": x, "attention_mask": attn, "cache": None,
              "position_ids": pos}
        return {"masks": {"full_attention": create_causal_mask(**kw),
                          "sliding_attention": create_sliding_window_causal_mask(**kw)},
                "rope": self.rotary(x, pos), "pos": pos}

    def run(self, i: int, params: dict, x: torch.Tensor, ctx: dict) -> torch.Tensor:
        """Decoder layer i with the given weights."""
        return torch.func.functional_call(
            self.layers[i], params, (x,),
            {"attention_mask": ctx["masks"][self.config.layer_types[i]],
             "position_embeddings": ctx["rope"] if self.config.layer_rope_theta[i] else None,
             "position_ids": ctx["pos"]}, strict=True)

    def teacher_params(self, i: int, *, cpu: dict | None = None) -> dict[str, torch.Tensor]:
        cpu = cpu if cpu is not None else self.weights.layer(i)
        return {k: v.to(self.device, self.dtype if v.dim() > 1 else torch.float32, non_blocking=True)
                for k, v in cpu.items()}

    def final(self, h: torch.Tensor) -> torch.Tensor:
        return self.norm(h)


def padded_batch(seqs: list[list[int]], pad_id: int = 0):
    """Right-padded ids [B, S], attention mask [B, S] (1 = real token) and positions."""
    n = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), n), pad_id, dtype=torch.long)
    attn = torch.zeros((len(seqs), n), dtype=torch.long)
    for b, s in enumerate(seqs):
        ids[b, : len(s)] = torch.tensor(s, dtype=torch.long)
        attn[b, : len(s)] = 1
    pos = torch.arange(n).unsqueeze(0).expand(len(seqs), n).contiguous()
    return ids, attn, pos


def length_batches(lengths: list[int], max_tokens: int) -> list[list[int]]:
    """Sequence indices grouped by similar length, each group's padded size within max_tokens."""
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    out, cur, cur_max = [], [], 0
    for i in order:
        m = max(cur_max, lengths[i])
        if cur and m * (len(cur) + 1) > max_tokens:
            out.append(cur)
            cur, m = [], lengths[i]
        cur.append(i)
        cur_max = m
    if cur:
        out.append(cur)
    return out
