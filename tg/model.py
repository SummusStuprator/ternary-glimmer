"""Loading teacher and student models, ternary conversion and FSDP wrapping."""

from __future__ import annotations

import torch
from torch import nn

from .quant import TernaryLinear, convert_linears
from .rotate import rotate_vo
from .utils import Dist, get, log


def _auto_classes():
    import transformers as tf
    out = [tf.AutoModelForCausalLM]
    for name in ("AutoModelForImageTextToText", "AutoModelForVision2Seq"):
        if hasattr(tf, name):
            out.append(getattr(tf, name))
    return out


def text_config(config):
    return config.get_text_config() if hasattr(config, "get_text_config") else config


def load_pretrained(path: str, dtype: torch.dtype, trust_remote_code=False) -> nn.Module:
    last = None
    for cls in _auto_classes():
        try:
            return cls.from_pretrained(path, dtype=dtype, low_cpu_mem_usage=True,
                                       trust_remote_code=trust_remote_code)
        except (ValueError, KeyError) as e:  # architecture not mapped to this auto class
            last = e
    raise RuntimeError(f"could not load {path}: {last}")


def init_empty(path: str, dtype: torch.dtype, trust_remote_code=False) -> nn.Module:
    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(path, trust_remote_code=trust_remote_code)
    last = None
    for cls in _auto_classes():
        try:
            with torch.device("meta"):
                return cls.from_config(config, dtype=dtype, trust_remote_code=trust_remote_code)
        except (ValueError, KeyError) as e:
            last = e
    raise RuntimeError(f"could not build {path} on meta: {last}")


def find_decoder_layers(model: nn.Module) -> tuple[str, nn.ModuleList]:
    """Locate the text decoder's layer list, skipping any vision tower."""
    n = text_config(model.config).num_hidden_layers
    candidates = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.ModuleList) and len(mod) == n:
            if any(k in name for k in ("vision", "visual", "image", "audio")):
                continue
            if any(hasattr(m, "o_proj") for m in mod[0].modules()):
                candidates.append((name, mod))
    if not candidates:
        raise RuntimeError("no decoder layer list found")
    candidates.sort(key=lambda x: ("language" not in x[0], len(x[0])))
    return candidates[0]


def _strip_vision(model: nn.Module) -> int:
    """Drop unused vision modules during text-only distillation.

    Export reloads the untouched base checkpoint, so the vision weights are
    restored there without taking GPU memory during training.
    """
    inner = getattr(model, "model", None)
    if inner is None or getattr(model.config, "vision_config", None) is None:
        return 0
    dropped = 0
    for attr in ("vision_tower", "vision_adapter", "vision_projection", "perception_emb_norm"):
        mod = getattr(inner, attr, None)
        if isinstance(mod, nn.Module):
            dropped += sum(p.numel() for p in mod.parameters())
            setattr(inner, attr, nn.Module())
    return dropped


def _fsdp_units(model: nn.Module, layers: nn.ModuleList) -> set[nn.Module]:
    units: set[nn.Module] = set(layers)
    if model.config.model_type == "muse_glimmer":
        # Otherwise the root gathers both large vocab tables for every text forward.
        vt = getattr(getattr(model, "model", None), "vision_tower", None)
        if isinstance(vt, nn.Module) and next(vt.parameters(), None) is not None:
            units.add(vt)
        if model.get_input_embeddings().weight is not model.lm_head.weight:
            units.update((model.get_input_embeddings(), model.lm_head))
    return units


def _cast_frozen_units_bf16(model: nn.Module, units: set[nn.Module]) -> None:
    """Keep frozen FSDP units in bf16 instead of fp32 master weights.

    Every parameter inside a single FSDP unit shares one flat-parameter dtype,
    so only units whose parameters are all frozen are cast. Buffers (such as
    RoPE inv_freq) are left untouched in their original precision.
    """
    unit_param_ids: set[int] = set()
    for unit in units:
        ps = list(unit.parameters())
        unit_param_ids.update(id(p) for p in ps)
        if ps and all(not p.requires_grad for p in ps):
            for p in ps:
                if p.is_floating_point():
                    p.data = p.data.to(torch.bfloat16)
    root_ps = [p for p in model.parameters() if id(p) not in unit_param_ids]
    if root_ps and all(not p.requires_grad for p in root_ps):
        for p in root_ps:
            if p.is_floating_point():
                p.data = p.data.to(torch.bfloat16)


def attention_kind(layer: nn.Module) -> str | None:
    """Return "local" for sliding-window attention, "global" for full attention."""
    attn = getattr(layer, "self_attn", None)
    if attn is None:
        return None
    local = getattr(attn, "is_local_attention", None)
    if local is None:
        if not hasattr(attn, "sliding_window"):
            return None
        local = attn.sliding_window is not None
    return "local" if local else "global"


def set_trainable(model: nn.Module, layers: nn.ModuleList, *, train_norms: bool,
                  train_excluded: bool) -> list[str]:
    """Freeze everything, then unfreeze the student's decoder weights.

    Ternary linears always train. Decoder linears left out of the conversion
    train in full precision if train_excluded is set, so they can adapt to
    the ternary layers around them. Returns those linears' names."""
    for p in model.parameters():
        p.requires_grad_(False)
    kept = []
    for name, mod in layers.named_modules():
        if isinstance(mod, TernaryLinear):
            trainable = True
        elif type(mod) is nn.Linear:
            kept.append(name)
            trainable = train_excluded
        else:
            continue
        for p in mod.parameters(recurse=False):
            p.requires_grad_(trainable)
    if train_norms:
        for name, p in layers.named_parameters():
            if "norm" in name:
                p.requires_grad_(True)
    return kept


def build(path: str, cfg: dict, dist: Dist, *, student: bool,
          resume: bool = False) -> tuple[nn.Module, list[str]]:
    """On CUDA, rank 0 reads weights and FSDP fills the other ranks.
    CPU smoke runs load the same checkpoint locally on each rank.
    When resuming, the checkpoint supplies the learned scales, so the
    (slow) fitted scale initialisation is skipped."""
    trust = bool(get(cfg, "model.trust_remote_code", False))
    dtype = torch.float32 if student else torch.bfloat16
    if dist.enabled and not dist.main and dist.device.type == "cuda":
        model = init_empty(path, dtype, trust)
    else:
        model = load_pretrained(path, dtype, trust)
    model.config.use_cache = False
    dropped = _strip_vision(model)
    if dropped and student:
        log(f"dropped {dropped / 1e9:.2f}B unused vision params for text-only training", rank=dist.rank)
    _, layers = find_decoder_layers(model)
    tc = text_config(model.config)
    tc.use_cache = False

    converted: list[str] = []
    if student:
        on_meta = next(model.parameters()).device.type == "meta"
        rotate = get(cfg, "quant.rotate_vo", False)
        if rotate and any(hasattr(layer.self_attn, "gate_proj") for layer in layers
                          if hasattr(layer, "self_attn")):
            raise ValueError("gated attention cannot use V/O rotation. Set quant.rotate_vo=false")
        if rotate and not on_meta:
            n = rotate_vo(layers, head_dim=getattr(tc, "head_dim", tc.hidden_size // tc.num_attention_heads),
                          n_heads=tc.num_attention_heads, n_kv_heads=tc.num_key_value_heads,
                          seed=int(get(cfg, "seed", 0)))
            log(f"rotated V/O in {n}/{len(layers)} attention blocks", rank=dist.rank)
            if n != len(layers):
                raise ValueError("incompatible attention block. Set quant.rotate_vo=false")
        raw_exclude = get(cfg, "quant.exclude", [])
        if raw_exclude is None:
            exclude: tuple[str, ...] = ()
        elif isinstance(raw_exclude, (list, tuple)) and all(isinstance(x, str) for x in raw_exclude):
            exclude = tuple(raw_exclude)
        else:
            raise ValueError("quant.exclude must be a list of dotted pattern strings")
        kw = {"mode": get(cfg, "quant.mode", "absmean"),
              "scale_init": "absmean" if resume else get(cfg, "quant.scale_init", "absmean"),
              "act_bits": get(cfg, "quant.act_bits"),
              "sub_norm": bool(get(cfg, "quant.sub_norm", False)),
              "group_size": get(cfg, "quant.group_size"),
              "ste_window": float(get(cfg, "quant.ste_window", 1.0)),
              "scale_clip": get(cfg, "quant.scale_clip"),
              "fused": bool(get(cfg, "quant.fused", True))}
        matched_excludes: set[str] = set()
        for i, layer in enumerate(layers):
            kind = attention_kind(layer)
            names = convert_linears(layer, include=get(cfg, "quant.include"),
                                    exclude=exclude, matched=matched_excludes,
                                    prefixes=(f"{i}.",) + ((f"{kind}.",) if kind else ()), **kw)
            if rotate and not {"v_proj", "o_proj"}.issubset(x.split(".")[-1] for x in names):
                raise ValueError("both rotated projections must be included for export")
            converted += [f"{i}.{x}" for x in names]
        unmatched = [x for x in exclude if x not in matched_excludes]
        if unmatched:
            raise ValueError(f"quant.exclude pattern(s) matched no decoder linears: {unmatched}")
        if not converted:
            raise ValueError("no decoder linears selected for ternary conversion")
        kept = set_trainable(model, layers, train_norms=bool(get(cfg, "train.train_norms", True)),
                             train_excluded=bool(get(cfg, "quant.train_excluded", True)))
        log(f"converted {len(converted)} linears to ternary ({kw['mode']})"
            + (f"; {len(kept)} stay full precision" if kept else ""), rank=dist.rank)
    else:
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

    if student and get(cfg, "train.gradient_checkpointing", True):
        enable_checkpointing(model)

    if dist.enabled:
        model = wrap_fsdp(model, layers, dist, student=student)
    else:
        model = model.to(dist.device)
    return model, converted


def enable_checkpointing(model: nn.Module) -> None:
    """Non-reentrant activation checkpointing across transformers versions."""
    import inspect
    fn = getattr(model, "activation_checkpointing_enable", None) or model.gradient_checkpointing_enable
    params = inspect.signature(fn).parameters
    key = next((k for k in params if k.endswith("kwargs") and params[k].kind is not params[k].VAR_KEYWORD), None)
    fn(**({key: {"use_reentrant": False}} if key else {}))


def wrap_fsdp(model: nn.Module, layers: nn.ModuleList, dist: Dist, *, student: bool):
    from functools import partial

    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from torch.distributed.fsdp import MixedPrecision, ShardingStrategy
    from torch.distributed.fsdp.wrap import lambda_auto_wrap_policy

    units = _fsdp_units(model, layers)
    if student:
        _cast_frozen_units_bf16(model, units)
    # Keep float32 buffers (notably RoPE inv_freq) in full precision so the
    # student matches the teacher and exported model at long sequences.
    mp = MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.float32,
                        buffer_dtype=None) if student else None
    init_fn = None
    if not dist.main and dist.device.type == "cuda":
        def init_fn(m: nn.Module):
            m.to_empty(device=dist.device, recurse=False)
    return FSDP(
        model,
        auto_wrap_policy=partial(lambda_auto_wrap_policy, lambda_fn=units.__contains__),
        mixed_precision=mp,
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        device_id=dist.device,
        sync_module_states=dist.device.type == "cuda",
        param_init_fn=init_fn,
        use_orig_params=True,
        limit_all_gathers=True,
    )


def unwrap(model: nn.Module) -> nn.Module:
    return getattr(model, "module", model)


def clip_grad(model: nn.Module, max_norm: float) -> torch.Tensor:
    if hasattr(model, "clip_grad_norm_"):
        return model.clip_grad_norm_(max_norm)
    params = [p for p in model.parameters() if p.grad is not None]
    return torch.nn.utils.clip_grad_norm_(params, max_norm)


def param_groups(model: nn.Module, weight_decay: float):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (decay if name.endswith("weight") and "norm" not in name else no_decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0}]
