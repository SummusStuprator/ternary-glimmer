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
from torch.utils.checkpoint import checkpoint

LINEARS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
           "self_attn.gate_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
NORMS = ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm",
         "post_feedforward_layernorm")


def check_gather(folder: str, *, required: bool = False) -> dict | None:
    """Reject partial rank-local exports even when files from an earlier gather still exist."""
    path = os.path.join(folder, "pipeline_meta.json")
    if not os.path.isfile(path):
        if required:
            raise SystemExit("stage C metadata is missing; run pipeline-gather and copy the metadata too")
        return None
    with open(path, encoding="utf-8") as f:
        state = json.load(f)
    if state.get("writing") or state.get("gathered") is not True or not state.get("step"):
        raise SystemExit("incomplete stage C snapshot; run pipeline-gather on the original ranks first")
    return state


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


_UNPACK_LUT: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}


def _unpack_lut(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (device, dtype)
    lut = _UNPACK_LUT.get(key)
    if lut is None:
        idx = torch.arange(256, dtype=torch.int16)
        lut = torch.stack([((idx >> s) & 3) - 1 for s in (0, 2, 4, 6)], dim=-1).to(device=device, dtype=dtype)
        _UNPACK_LUT[key] = lut
    return lut


def unpack_codes(packed: torch.Tensor, dtype=torch.bfloat16) -> torch.Tensor:
    """Inverse of pack_codes, as `dtype` codes in {-1, 0, 1} (on packed's device)."""
    return _unpack_lut(packed.device, dtype)[packed.int()].reshape(packed.shape[0], -1)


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

    def __init__(self, model_dir: str, device, *, head: bool = True, dtype=torch.bfloat16,
                 attention: str = "sdpa", long_tokens: int = 16384, mlp_chunk: int = 8192):
        from transformers import AutoConfig
        from transformers.models.muse_glimmer import modeling_muse_glimmer as M

        from .losses import LogitHead
        self.device = torch.device(device)
        self.dtype = dtype  # of teacher weights and hidden states; bf16 except in parity tests
        self.weights = TeacherWeights(model_dir)
        from .attention import register_varlen, resolve_attention
        tc = text_config_of(AutoConfig.from_pretrained(model_dir))
        # varlen: FlashAttention-2 over each row, memory linear in the length and no n x n mask, so
        # long sequences fit; sdpa builds dense masks (exact on CPU, for tests and short rows)
        tc._attn_implementation = resolve_attention(attention, self.device)
        if tc._attn_implementation == "varlen":
            register_varlen()
        self.config = tc
        # a batch of long_tokens tokens or more runs layer by layer in pieces (layer_forward)
        self.long_tokens, self.mlp_chunk = int(long_tokens), int(mlp_chunk)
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
        if self.config._attn_implementation == "varlen":
            # Rows are right-padded and attention is causal, so no real token ever sees a pad: the
            # kernel runs each row whole and needs no mask (pad positions are never read).
            masks = {"full_attention": None, "sliding_attention": None}
        else:
            kw = {"config": self.config, "inputs_embeds": x, "attention_mask": attn, "cache": None,
                  "position_ids": pos}
            masks = {"full_attention": create_causal_mask(**kw),
                     "sliding_attention": create_sliding_window_causal_mask(**kw)}
        return {"masks": masks, "rope": self.rotary(x, pos), "pos": pos}

    def layer_kwargs(self, i: int, ctx: dict) -> dict:
        return {"attention_mask": ctx["masks"][self.config.layer_types[i]],
                "position_embeddings": ctx["rope"] if self.config.layer_rope_theta[i] else None,
                "position_ids": ctx["pos"]}

    def run(self, i: int, params: dict, x: torch.Tensor, ctx: dict) -> torch.Tensor:
        """Decoder layer i with the given weights."""
        kw = self.layer_kwargs(i, ctx)
        if x.shape[0] * x.shape[1] >= self.long_tokens:
            return layer_forward(self.layers[i], x, kw, params=params, chunk=self.mlp_chunk)
        return torch.func.functional_call(self.layers[i], params, (x,), kw, strict=True)

    def teacher_params(self, i: int, *, cpu: dict | None = None) -> dict[str, torch.Tensor]:
        cpu = cpu if cpu is not None else self.weights.layer(i)
        return {k: v.to(self.device, self.dtype if v.dim() > 1 else torch.float32, non_blocking=True)
                for k, v in cpu.items()}

    def final(self, h: torch.Tensor) -> torch.Tensor:
        return self.norm(h)


BLOCKS = ("input_layernorm", "self_attn", "post_attention_layernorm", "pre_feedforward_layernorm", "mlp",
          "post_feedforward_layernorm")


def layer_forward(layer: nn.Module, x: torch.Tensor, attn_kw: dict, *, params: dict | None = None,
                  chunk: int = 8192) -> torch.Tensor:
    """layer(x, **attn_kw) for a long sequence: the same computation as the decoder layer's own
    forward, with the feed-forward block (position-wise) run over pieces of `chunk` tokens, and with
    gradients on, the attention block and every piece recomputed in the backward pass instead of
    kept. Peak memory then grows with the attention block only.

    With `params`, the layer's weights come from that dict (torch.func.functional_call, as in
    Stack.run). Each recomputed block receives the weights as an argument: functional_call swaps
    weights in only for its own duration, so a recompute in the backward pass would otherwise run
    on the module's placeholders."""
    def call(name, p, *args, **kw):
        mod = getattr(layer, name)
        return mod(*args, **kw) if p is None else torch.func.functional_call(mod, p, args, kw, strict=True)

    blocks = {n: None for n in BLOCKS} if params is None else \
        {n: {k[len(n) + 1:]: v for k, v in params.items() if k.startswith(n + ".")} for n in BLOCKS}

    n = x.shape[-2]
    step = n if chunk <= 0 else max(1, chunk // max(x.shape[0], 1))

    def pieces(fn, h):
        """fn over pieces of the sequence (fn is position-wise), joined again."""
        parts = [fn(h[..., s:s + step, :]) for s in range(0, n, step)]
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=-2)

    def attention(h, p):
        # the norms are position-wise too: in pieces, their fp32 intermediates stay small
        a = pieces(lambda c: call("input_layernorm", p["input_layernorm"], c), h)
        a, _ = call("self_attn", p["self_attn"], hidden_states=a, **attn_kw)
        return pieces(lambda c: call("post_attention_layernorm", p["post_attention_layernorm"], c), a)

    def feed_forward(h, p):
        m = call("pre_feedforward_layernorm", p["pre_feedforward_layernorm"], h)
        m = call("mlp", p["mlp"], m)
        return call("post_feedforward_layernorm", p["post_feedforward_layernorm"], m)

    def run(fn, *args):
        return checkpoint(fn, *args, use_reentrant=False) if torch.is_grad_enabled() else fn(*args)

    h = x + run(attention, x, blocks)
    parts = [run(feed_forward, h[..., s:s + step, :], blocks) for s in range(0, n, step)]
    return h + (parts[0] if len(parts) == 1 else torch.cat(parts, dim=-2))


class _HostCheckpoint(torch.autograd.Function):
    """y = fn(x), keeping only x for the backward pass, in pinned host memory: the backward pass
    copies it back, runs fn again with gradients and back-propagates through it. Gradients of the
    parameters fn uses reach their .grad directly (as with a reentrant checkpoint); `params` only
    tie y to them, so y needs a gradient even when x does not (the first layer's input)."""

    @staticmethod
    def forward(ctx, x, fn, *params):
        ctx.fn, ctx.device, ctx.x_grad = fn, x.device, x.requires_grad
        ctx.host = torch.empty(x.shape, dtype=x.dtype, pin_memory=x.is_cuda)
        ctx.host.copy_(x.detach(), non_blocking=True)  # stream-ordered: done before x's memory is reused
        with torch.no_grad():
            return fn(x.detach())

    @staticmethod
    def backward(ctx, grad):
        x = ctx.host.to(ctx.device, non_blocking=True).requires_grad_(ctx.x_grad)
        ctx.host = None
        with torch.enable_grad():
            y = ctx.fn(x)
        torch.autograd.backward(y, grad)
        return (x.grad if ctx.x_grad else None, None) + (None,) * (len(ctx.needs_input_grad) - 2)


def host_checkpoint(fn, x: torch.Tensor, params: list[torch.Tensor]) -> torch.Tensor:
    """fn(x) for a long sequence in training: like a checkpoint, but the saved input lives in
    pinned host memory, so a stack of long layers keeps no hidden states on the GPU."""
    return _HostCheckpoint.apply(x, fn, *params)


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
