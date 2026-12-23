"""Tensors taken from inside a forward pass with hooks.

* The final hidden state (the LM head's input), so the head can run in
  chunks inside the loss instead of the model building full [B, S, vocab]
  logits: 3.3 GB for teacher and student at 4K, 26 GB at 32K.
* Per chosen attention layer: the normalised queries and keys (qk_norm
  output, before RoPE) and the gated attention output (o_proj input), for
  the optional attention loss on the global layers.

Hooks keep the first value of each forward pass. Gradient checkpointing
re-runs layers during the backward pass, and those repeats are ignored.
"""

from __future__ import annotations

import contextlib

import torch
from torch import nn


class Capture:
    def __init__(self, model: nn.Module, *, final: bool = False, attn_layers=()):
        from .model import find_decoder_layers, unwrap

        inner = unwrap(model)
        name, layers = find_decoder_layers(inner)
        self.values: dict = {}
        self.handles = []
        self.final = final
        self.attn_on = True
        if final:
            parent = inner.get_submodule(name.rsplit(".", 1)[0]) if "." in name else inner
            norm = getattr(parent, "norm", None)
            if not isinstance(norm, nn.Module):
                raise ValueError("no final norm found next to the decoder layers")
            self.handles.append(norm.register_forward_hook(self._keep("final")))
        for i in attn_layers:
            attn = getattr(layers[i], "self_attn", None)
            qk, o = getattr(attn, "qk_norm", None), getattr(attn, "o_proj", None)
            if qk is None or o is None:
                raise ValueError(f"layer {i} has no qk_norm and o_proj to compare")
            self.handles.append(qk.register_forward_hook(self._keep_qk(i)))
            self.handles.append(o.register_forward_pre_hook(self._keep_input(("o", i))))

    def reset(self) -> None:
        self.values.clear()

    @contextlib.contextmanager
    def no_attention(self):
        """Skip the attention parts (e.g. during eval), keep the final state."""
        old, self.attn_on = self.attn_on, False
        try:
            yield
        finally:
            self.attn_on = old

    def remove(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()

    def _keep(self, key):
        def hook(_mod, _inp, out):
            self.values.setdefault(key, out)
        return hook

    def _keep_input(self, key):
        def hook(_mod, inp):
            if self.attn_on:
                self.values.setdefault(key, inp[0])
        return hook

    def _keep_qk(self, i):
        # qk_norm runs on the queries, then on the keys, once per forward pass.
        def hook(_mod, _inp, out):
            if not self.attn_on:
                return
            if ("q", i) not in self.values:
                self.values[("q", i)] = out
            else:
                self.values.setdefault(("k", i), out)
        return hook

    def attention(self, layers) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """[(q [B,H,S,D], k [B,Hkv,S,D], gated output [B,S,H*D])] per layer."""
        try:
            return [(self.values[("q", i)], self.values[("k", i)], self.values[("o", i)]) for i in layers]
        except KeyError as e:
            raise RuntimeError(f"attention capture missed {e}; was the layer run?") from None
