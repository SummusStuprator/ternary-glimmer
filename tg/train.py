"""Ternary quantization-aware distillation.

    torchrun --standalone --nproc_per_node 8 -m tg.train --config configs/pilot.yaml

The student starts as a copy of the teacher. Its decoder linears become
TernaryLinear modules with full-precision latent weights; embeddings, the LM
head and any vision tower stay frozen in their original precision. The loss
is KL(teacher || student) on logits, optionally plus next-token CE and a
hidden-state cosine term.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import queue
import shutil
import threading
import time

import torch
import yaml

from . import losses
from .attention import register_varlen, resolve_attention
from .capture import Capture
from .data import packed_batches
from .model import build, clip_grad, param_groups
from .quant import quant_disabled
from .utils import Dist, get, human, load_config, log


def _base_lr_at(step: int, total: int, cfg: dict) -> float:
    peak = float(get(cfg, "train.lr"))
    warm = int(get(cfg, "train.warmup_steps", 0))
    floor = peak * float(get(cfg, "train.min_lr_ratio", 0.1))
    if step < warm:
        return peak * (step + 1) / warm
    p = min(1.0, (step - warm) / max(1, total - warm))
    return floor + 0.5 * (peak - floor) * (1 + math.cos(math.pi * p))


def lr_at(step: int, total: int, cfg: dict, *, rewarm: tuple[int, int, float] | None = None) -> float:
    if rewarm is not None:
        start_step, rewarm_steps, from_lr = rewarm
        if rewarm_steps > 0 and start_step <= step < start_step + rewarm_steps:
            target = _base_lr_at(start_step + rewarm_steps, total, cfg)
            frac = (step - start_step + 1) / (rewarm_steps + 1)
            return from_lr + (target - from_lr) * frac
    return _base_lr_at(step, total, cfg)


class _Raised:
    def __init__(self, error: BaseException):
        self.error = error


def _prefetch(items, size: int):
    """Yield items produced on a daemon thread, up to `size` ahead, so
    reading and packing the next batch overlaps with the training step.
    Order and content are unchanged; a producer error is raised here."""
    q: queue.Queue = queue.Queue(maxsize=max(1, size))
    end = object()

    def work():
        try:
            for item in items:
                q.put(item)
        except BaseException as e:  # noqa: BLE001 - raised again in the consumer
            q.put(_Raised(e))
            return
        q.put(end)

    threading.Thread(target=work, daemon=True).start()
    while True:
        item = q.get()
        if item is end:
            return
        if isinstance(item, _Raised):
            raise item.error
        yield item


def _snapshot(obj):
    """Copy a (nested) dict without racing the prefetch thread that mutates it."""
    if isinstance(obj, dict):
        return {k: _snapshot(v) for k, v in list(obj.items())}
    return obj


def hidden_weight_at(step: int, total: int, w_hid: float, frac: float) -> float:
    """Hidden-state loss weight, annealed linearly to 0 at `frac` of the
    token budget (loss.hidden_anneal_frac, default 0.6)."""
    if w_hid <= 0:
        return 0.0
    return w_hid * max(0.0, 1.0 - (step / max(total, 1)) / frac)


def _gather(dist: Dist, obj):
    """All-gather a picklable object across ranks (single rank: [obj])."""
    if not dist.enabled:
        return [obj]
    import torch.distributed as tdist
    out = [None for _ in range(dist.world)]
    tdist.all_gather_object(out, obj)
    return out


def load_tokenizer(cfg: dict):
    if all(s.get("type") == "random" for s in get(cfg, "data.sources", [])):
        return None
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(get(cfg, "model.teacher"),
                                         trust_remote_code=bool(get(cfg, "model.trust_remote_code", False)))


def load_eval_batches(cfg: dict, tok, dist: Dist, *, varlen: bool = False) -> list:
    count = int(get(cfg, "eval.batches", 16))
    batches = list(packed_batches(get(cfg, "data.sources"), tok, seq_len=int(get(cfg, "train.seq_len")),
                                  batch_size=1, rank=dist.rank, world=dist.world,
                                  seed=int(get(cfg, "seed", 0)), holdout=True, max_batches=count,
                                  positions=True, return_mask=True, varlen=varlen))
    # FSDP forward passes are collective. Every rank must have the full set.
    ready = torch.tensor(int(len(batches) == count), device=dist.device)
    if dist.sum(ready).item() != dist.world:
        raise ValueError(f"insufficient held-out data for {count} batches on every rank")
    return batches


def _unpack_batch(batch, device, *, varlen: bool):
    """Move one collator batch to the device; with varlen also build the
    varlen attention kwargs (cu_seq_lens/max_lengths) for the model call."""
    if varlen:
        ids, pos, mask, cu_q, cu_k, max_q, max_k = batch
        vkw = {"cu_seq_lens_q": cu_q.to(device), "cu_seq_lens_k": cu_k.to(device),
               "max_length_q": max_q, "max_length_k": max_k}
        return ids.to(device), pos.to(device), mask.to(device), vkw
    if isinstance(batch, (tuple, list)) and len(batch) == 3:
        ids, pos, mask = batch
    elif isinstance(batch, (tuple, list)) and len(batch) == 2:
        ids, pos, mask = batch[0], batch[1], None
    else:
        ids, pos, mask = batch, None, None
    return (ids.to(device), None if pos is None else pos.to(device),
            None if mask is None else mask.to(device), None)


@torch.no_grad()
def evaluate(student, teacher, cfg, tok, dist: Dist, *, batches: list | None = None, heads=None,
             varlen: bool = False) -> dict:
    """heads: optional (student Capture, teacher Capture, student head, teacher head)
    for chunked logits, as in training."""
    sums = torch.zeros(6, dtype=torch.float64, device=dist.device)
    if batches is None:
        batches = load_eval_batches(cfg, tok, dist, varlen=varlen)
    loss_chunk = int(get(cfg, "loss.chunk_size", 512))
    was_training = student.training
    student.eval()
    for batch in batches:
        ids, pos, mask, vkw = _unpack_batch(batch, dist.device, varlen=varlen)
        if heads is None:
            st = losses.agreement_stats(_forward(student, ids, None, pos, varlen_kw=vkw).logits,
                                        _forward(teacher, ids, None, pos, varlen_kw=vkw).logits, ids,
                                        chunk=loss_chunk, pos=pos, mask=mask)
        else:
            s_cap, t_cap, s_head, t_head = heads
            with s_cap.no_attention(), t_cap.no_attention():
                _forward(teacher, ids, None, pos, t_cap, varlen_kw=vkw)
                t_x = t_cap.values["final"]
                _forward(student, ids, None, pos, s_cap, varlen_kw=vkw)
                st = losses.agreement_stats(s_cap.values["final"], t_x, ids, chunk=loss_chunk,
                                            pos=pos, mask=mask, s_head=s_head, t_head=t_head)
            s_cap.reset()
            t_cap.reset()
        sums += torch.tensor([st["kl"], st["top1"], st["nll_s"], st["nll_t"], st["n"], st["n_nll"]],
                             dtype=torch.float64, device=dist.device)
    dist.sum(sums)
    student.train(was_training)
    n, n_nll = sums[4].item(), sums[5].item()
    if n <= 0 or n_nll <= 0 or not torch.isfinite(sums).all():
        raise ValueError("evaluation requires finite metrics and at least one next-token prediction")
    return {"kl": sums[0].item() / n, "top1": sums[1].item() / n,
            "ppl_student": math.exp(sums[2].item() / n_nll), "ppl_teacher": math.exp(sums[3].item() / n_nll),
            "tokens": int(n)}


def _forward(model, ids: torch.Tensor, hid_layers: list[int] | None, pos: torch.Tensor | None = None,
             cap=None, varlen_kw: dict | None = None):
    """Run a model. With a Capture that records the final hidden state, the
    model computes logits for the last position only; the loss applies the
    head in chunks."""
    # Restarting position ids make transformers mask attention between packed
    # documents, but only when no KV cache is built.
    kw = {} if pos is None else {"position_ids": pos, "use_cache": False}
    if varlen_kw:
        kw.update(varlen_kw)
    if cap is not None:
        cap.reset()
        if cap.final:
            kw["logits_to_keep"] = 1
    if not hid_layers:
        return model(input_ids=ids, **kw)
    try:
        return model(input_ids=ids, output_hidden_states=hid_layers, **kw)
    except TypeError:
        return model(input_ids=ids, output_hidden_states=True, **kw)


def output_head(model) -> losses.LogitHead:
    """The model's LM head as a LogitHead with a full copy of its frozen weight.

    Under FSDP the head is its own unit, so it is gathered once here rather
    than for every chunk of every microbatch. The FSDP model must have run a
    forward pass first: gathering a unit before that makes FSDP take it for
    the root. Use chunked_head, which does both."""
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    from .model import unwrap
    inner = unwrap(model)
    head = inner.get_output_embeddings()
    if isinstance(head, FSDP) or isinstance(model, FSDP):
        # Untied heads are their own unit; a tied head lives in the root's.
        owner = head if isinstance(head, FSDP) else model
        with FSDP.summon_full_params(owner, recurse=False, writeback=False):
            w = head.weight.detach().clone()
            b = None if getattr(head, "bias", None) is None else head.bias.detach().clone()
    else:
        w, b = head.weight.detach(), None if head.bias is None else head.bias.detach()
    tc = getattr(inner.config, "text_config", inner.config)
    return losses.LogitHead(w, b, multiplier=getattr(tc, "output_multiplier", None),
                            softcap=getattr(tc, "final_logit_softcapping", None))


@torch.no_grad()
def chunked_head(model, cap, device, tokens: int = 64, head: losses.LogitHead | None = None) -> losses.LogitHead:
    """The model's LM head for chunked logits, checked against the model's
    own logits on random tokens; refuses to train if they differ."""
    from .model import text_config, unwrap
    vocab = int(text_config(unwrap(model).config).vocab_size)
    ids = torch.randint(min(3, vocab - 1), vocab, (1, tokens), device=device)
    cap.reset()
    full = model(input_ids=ids, use_cache=False).logits.float()
    head = head or output_head(model)
    got = head(cap.values["final"]).float()
    cap.reset()
    if got.shape != full.shape or not torch.allclose(got, full, rtol=2e-2, atol=2e-2):
        err = (got - full).abs().max().item() if got.shape == full.shape else float("nan")
        raise ValueError(f"chunked LM head differs from the model's logits (max {err:.3g}); "
                         "set loss.chunked_head=false for this model")
    return head


def attention_layers(model, spec) -> list[int]:
    """Decoder layer indices for the attention loss: "global", "local" or a list."""
    from .model import attention_kind, find_decoder_layers, unwrap
    _, layers = find_decoder_layers(unwrap(model))
    if isinstance(spec, str):
        out = [i for i, layer in enumerate(layers) if attention_kind(layer) == spec]
    else:
        out = [int(i) for i in spec or []]
    if not out or any(not 0 <= i < len(layers) for i in out):
        raise ValueError(f"loss.attn_layers {spec!r} selects no valid decoder layers")
    return out


def gate(result: dict, cfg: dict) -> bool | None:
    kl_max, top1_min = get(cfg, "eval.gate.kl_max"), get(cfg, "eval.gate.top1_min")
    if kl_max is None and top1_min is None:
        return None
    ok = True
    if kl_max is not None:
        ok &= result["kl"] <= float(kl_max)
    if top1_min is not None:
        ok &= result["top1"] >= float(top1_min)
    return bool(ok)


def _training_shape(cfg: dict) -> tuple[int, int, int]:
    seq_len = int(get(cfg, "train.seq_len"))
    micro = int(get(cfg, "train.micro_batch", 1))
    accum = int(get(cfg, "train.grad_accum", 1))
    if seq_len < 2 or min(micro, accum) < 1:
        raise ValueError("training requires seq_len >= 2 and positive micro_batch and grad_accum")
    return seq_len, micro, accum


TOKEN_SCHEDULE = (("train.warmup_steps", "train.warmup_tokens"),
                  ("train.resume_warmup_steps", "train.resume_warmup_tokens"),
                  ("eval.every", "eval.every_tokens"),
                  ("save.every", "save.every_tokens"))


def resolve_token_schedule(cfg: dict, tokens_per_step: int) -> None:
    """Turn *_tokens schedule settings into steps for this run's batch size,
    so warmup, eval and saves stay put when tokens per step change (8 GPUs
    vs. a 28-stage pipeline). A setting given in steps wins."""
    for steps_key, tokens_key in TOKEN_SCHEDULE:
        tokens = get(cfg, tokens_key)
        if get(cfg, steps_key) is not None or tokens is None:
            continue
        section, key = steps_key.split(".")
        tokens = float(tokens)
        if not math.isfinite(tokens) or tokens < 0:
            raise ValueError(f"{tokens_key} must be a nonnegative number of tokens")
        # 0 switches the interval off, as 0 steps does; otherwise at least one step.
        cfg.setdefault(section, {})[key] = max(1, round(tokens / tokens_per_step)) if tokens else 0


def _norm_quant(q: dict | None) -> dict:
    """The quant settings that must match to resume a run.

    scale_init only shapes step 0 (the checkpoint holds the learned scales),
    and train_excluded means nothing when no linear is excluded. Runs saved
    before train_excluded existed kept excluded linears frozen."""
    out = dict(q or {})
    out.pop("scale_init", None)
    if out.get("exclude"):
        out.setdefault("train_excluded", False)
    else:
        out.pop("train_excluded", None)
        out.pop("exclude", None)
    return out


def _check_resume_shape(prior: dict, old: dict, shape: tuple[int, int, int], world: int) -> None:
    # Older checkpoints only recorded the per-rank layout in config.yaml.
    # The configured GPU count can differ from the actual torchrun world size.
    per_rank = math.prod(shape)
    if (math.prod(_training_shape(old)) != per_rank
            or prior.get("tokens_per_step", per_rank * world) != per_rank * world):
        raise ValueError("tokens per step changed since checkpoint. Choose a new run name")


def _sd_options(**kw):
    from torch.distributed.checkpoint.state_dict import StateDictOptions
    return StateDictOptions(ignore_frozen_params=True, **kw)


def save_checkpoint(path, student, opt, meta, dist: Dist, *, clock=None):
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import get_state_dict
    msd, osd = get_state_dict(student, opt, options=_sd_options())
    tmp = path + ".tmp"
    if dist.main and os.path.exists(tmp):
        shutil.rmtree(tmp)
    dist.barrier()
    dcp.save({"model": msd, "optim": osd}, checkpoint_id=tmp)
    dist.barrier()
    if clock is not None:
        meta["gpu_hours"] = clock()
    if dist.main:
        with open(os.path.join(tmp, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
        previous = path + ".previous"
        if os.path.exists(path):
            if os.path.exists(previous):
                shutil.rmtree(previous)
            os.replace(path, previous)
        os.replace(tmp, path)
        if os.path.exists(previous):
            shutil.rmtree(previous)
    dist.barrier()


def load_checkpoint(path, student, opt) -> dict:
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
    msd, osd = get_state_dict(student, opt, options=_sd_options())
    state = {"model": msd, "optim": osd}
    dcp.load(state, checkpoint_id=path)
    set_state_dict(student, opt, model_state_dict=state["model"], optim_state_dict=state["optim"],
                   options=_sd_options(strict=False))
    with open(os.path.join(path, "meta.json")) as f:
        return json.load(f)


def save_final(path, student, converted_keys: set[str], cfg, dist: Dist, *, step: int, eval_fn=None):
    """Write trainable tensors in export form: ternary weights as bf16 codes*scale.

    Every rank runs `eval_fn` (validation) before any barrier. The weights are
    then written shard by shard, one decoder layer (FSDP unit) at a time, so
    rank 0 never materialises the full fp32 model."""
    from safetensors.torch import save_file
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    from .model import find_decoder_layers, unwrap
    from .quant import TernaryLinear, dequantize, export_from_tensors, resolve_group

    eval_res = eval_fn() if eval_fn is not None else None  # every rank, before any barrier
    inner = unwrap(student)
    layers_name, layers = find_decoder_layers(inner)
    layers_name = layers_name.replace("_fsdp_wrapped_module.", "")
    mode = get(cfg, "quant.mode", "absmean")
    group_size = next((m.group_size for m in inner.modules() if isinstance(m, TernaryLinear)), None)
    trainable = {n.replace("_fsdp_wrapped_module.", "") for n, p in inner.named_parameters()
                 if p.requires_grad}
    if not converted_keys or not converted_keys.issubset(trainable):
        raise ValueError("trained state is missing ternary weights")
    if dist.main:
        os.makedirs(path, exist_ok=True)
    shard, size, idx, index = {}, 0, 0, {}
    ternary, zeros, total = [], 0, 0

    def flush():
        nonlocal shard, size, idx
        if not shard:
            return
        fname = f"trained-{idx:05d}.safetensors"
        save_file(shard, os.path.join(path, fname))
        index.update({n: fname for n in shard})
        shard, size, idx = {}, 0, idx + 1

    def emit(params: dict[str, torch.Tensor]) -> None:
        """Export one group of full-precision params (state-dict name -> tensor)."""
        nonlocal size, zeros, total
        for k, w in params.items():
            if k.endswith(".scale") or k not in trainable:
                continue  # scales are exported inside the ternary weight as codes*scale
            if k in converted_keys:
                scale = params.get(k[: -len("weight")] + "scale")
                # FSDP gathers fp32 master weights, but the forward pass rounds
                # bf16 parameters. Round in the same order near code boundaries.
                if dist.enabled:
                    w = w.bfloat16()
                    if scale is not None:
                        scale = scale.bfloat16()
                # lsq: the stored scale's width gives the groups; absmean: the config, where it tiles
                q, s = export_from_tensors(w, scale, mode, group_size=resolve_group(w.shape[1], group_size))
                zeros += (q == 0).sum().item()
                total += q.numel()
                shard[k] = dequantize(q.float(), s).to(torch.bfloat16).contiguous()
                ternary.append(k)
            else:
                shard[k] = w.to(torch.bfloat16).contiguous()
            size += shard[k].numel() * 2
        if size > 4e9:
            flush()

    def unit_params(unit) -> dict[str, torch.Tensor]:
        mod = unit.module if isinstance(unit, FSDP) else unit
        return {n: p.detach() for n, p in mod.named_parameters()}

    layer_param_ids = {id(p) for layer in layers for p in layer.parameters()}
    if dist.enabled:
        # One FSDP unit at a time; every rank enters the summon (it is
        # collective), only rank 0 holds the full params and exports them.
        unit_names = {id(m): n.replace("_fsdp_wrapped_module.", "") for n, m in student.named_modules()}
        rest = [m for m in student.modules() if isinstance(m, FSDP) and m not in set(layers)]
        rest.sort(key=lambda m: m is student)  # the root unit (if any) last
        for i, layer in enumerate(layers):
            if isinstance(layer, FSDP):
                with FSDP.summon_full_params(layer, recurse=False, writeback=False,
                                             rank0_only=True, offload_to_cpu=True):
                    if dist.main:
                        emit({f"{layers_name}.{i}.{n}": p for n, p in unit_params(layer).items()})
            elif dist.main:
                emit({f"{layers_name}.{i}.{n}": p for n, p in unit_params(layer).items()})
        for unit in rest:
            with FSDP.summon_full_params(unit, recurse=False, writeback=False,
                                         rank0_only=True, offload_to_cpu=True):
                if dist.main:
                    prefix = unit_names[id(unit)]
                    emit({f"{prefix}.{n}" if prefix else n: p
                          for n, p in unit_params(unit).items()
                          if id(p) not in layer_param_ids})
    else:
        for i, layer in enumerate(layers):
            emit({f"{layers_name}.{i}.{n}": p for n, p in unit_params(layer).items()})
        emit({n.replace("_fsdp_wrapped_module.", ""): p for n, p in inner.named_parameters()
              if id(p) not in layer_param_ids})
    if dist.main:
        flush()
        with open(os.path.join(path, "trained_index.json"), "w") as f:
            json.dump({"weight_map": index, "ternary": ternary, "quant_mode": mode, "step": step,
                       "rotate_vo": bool(get(cfg, "quant.rotate_vo", False)),
                       "zero_fraction": zeros / max(total, 1), "ternary_params": total,
                       "eval": eval_res}, f, indent=2)
        log(f"final tensors written to {path} ({len(ternary)} ternary, zero fraction {zeros / max(total, 1):.3f})")
    dist.barrier()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--override", action="append", default=[], help="dotted.key=value")
    ap.add_argument("--run-name", default=None)
    args = ap.parse_args(argv)

    cfg = load_config(args.config, args.override)
    if not get(cfg, "model.teacher"):
        raise ValueError("model.teacher must identify a checkpoint")
    seq_len, micro, accum = shape = _training_shape(cfg)
    tokens = float(get(cfg, "train.tokens"))
    if not math.isfinite(tokens) or tokens <= 0:
        raise ValueError("train.tokens must be positive and finite")
    if int(get(cfg, "train.log_every", 10)) < 1:
        raise ValueError("train.log_every must be positive")
    if int(get(cfg, "train.prefetch_batches", 2)) < 1:
        raise ValueError("train.prefetch_batches must be positive")
    if str(get(cfg, "train.attention", "auto")).lower() not in ("auto", "varlen", "sdpa"):
        raise ValueError("train.attention must be auto|varlen|sdpa")
    temperature = float(get(cfg, "loss.temperature", 1.0))
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("loss.temperature must be positive and finite")
    hid_anneal_frac = float(get(cfg, "loss.hidden_anneal_frac", 0.6))
    if (float(get(cfg, "loss.hidden_weight", 0.0)) > 0
            and (not math.isfinite(hid_anneal_frac) or hid_anneal_frac <= 0)):
        raise ValueError("loss.hidden_anneal_frac must be positive when loss.hidden_weight > 0")
    for source in get(cfg, "data.sources", []):
        if source.get("type") == "jsonl" and not glob.glob(source["path"]):
            raise FileNotFoundError(f"no files match {source['path']}. Generate or locate the training shards first")
    start = time.monotonic()
    dist = Dist()
    torch.manual_seed(int(get(cfg, "seed", 0)) + dist.rank)
    run = args.run_name or get(cfg, "run_name") or os.path.splitext(os.path.basename(args.config))[0]
    run_dir = os.path.join(get(cfg, "save.root", "runs"), run)
    ckpt = os.path.join(run_dir, "ckpt")
    budget = float(get(cfg, "budget.max_gpu_hours", math.inf))
    session = float(get(cfg, "budget.max_session_hours", math.inf))
    if not (budget > 0 and session > 0):
        raise ValueError("budgets must be positive")
    if dist.main and not os.path.exists(ckpt) and os.path.exists(ckpt + ".previous"):
        os.replace(ckpt + ".previous", ckpt)
    dist.barrier()
    resume = os.path.exists(os.path.join(ckpt, "meta.json"))
    prior: dict = {}
    if resume:
        with open(os.path.join(ckpt, "meta.json")) as f:
            prior = json.load(f)
        if prior["gpu_hours"] >= budget:
            final_index = os.path.join(run_dir, "final", "trained_index.json")
            final_ok = prior["step"] == 0
            if not final_ok and os.path.exists(final_index):
                with open(final_index) as f:
                    final_ok = json.load(f).get("step") == prior["step"]
            if final_ok:
                log("GPU-hour budget already exhausted, leaving checkpoint unchanged", rank=dist.rank)
                dist.close()
                return
            log("GPU-hour budget already exhausted, writing final tensors from checkpoint", rank=dist.rank)
        old = load_config(os.path.join(run_dir, "config.yaml"))
        for key in ("model", "quant", "train.train_norms", "train.attention"):
            a, b = get(old, key), get(cfg, key)
            if key == "quant":
                a, b = _norm_quant(a), _norm_quant(b)
            if a != b:
                raise ValueError(f"{key} changed since checkpoint. Choose a new run name")
        # Longer sequences may replace accumulation steps, as long as each
        # optimizer step still sees the same number of tokens per rank.
        _check_resume_shape(prior, old, shape, dist.world)
        dist.barrier()
    if dist.main:
        os.makedirs(run_dir, exist_ok=True)
        with open(os.path.join(run_dir, "config.yaml"), "w") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)

    tok = load_tokenizer(cfg)
    teacher_path = get(cfg, "model.teacher")
    student_path = get(cfg, "model.student") or teacher_path
    log(f"world={dist.world} device={dist.device} teacher={teacher_path}", rank=dist.rank)
    teacher, _ = build(teacher_path, cfg, dist, student=False)
    student, converted = build(student_path, cfg, dist, student=True, resume=resume)

    # Map converted module names to state-dict keys ("<layers path>.<i>.<leaf>.weight").
    from .model import find_decoder_layers, text_config, unwrap
    layers_name, _ = find_decoder_layers(unwrap(student))
    layers_name = layers_name.replace("_fsdp_wrapped_module.", "")
    converted_keys = {f"{layers_name}.{c}.weight" for c in converted}

    # Packed batches use varlen attention on CUDA (dense SDPA masks otherwise).
    attn_mode = resolve_attention(get(cfg, "train.attention", "auto"), dist.device)
    if attn_mode == "varlen":
        register_varlen()
        for m in (teacher, student):
            text_config(unwrap(m).config)._attn_implementation = "varlen"
    log(f"attention: {attn_mode}", rank=dist.rank)

    tokens_per_step = seq_len * micro * accum * dist.world
    resolve_token_schedule(cfg, tokens_per_step)
    total_steps = max(1, int(tokens // tokens_per_step))
    sched_tokens = get(cfg, "train.schedule_tokens")
    schedule_steps = max(total_steps, int(float(sched_tokens) // tokens_per_step)) if sched_tokens else total_steps
    log(f"{human(tokens_per_step)} tokens/step, {total_steps} steps", rank=dist.rank)

    opt = torch.optim.AdamW(param_groups(student, float(get(cfg, "train.weight_decay", 0.0))),
                            lr=float(get(cfg, "train.lr")),
                            betas=tuple(get(cfg, "train.betas", [0.9, 0.95])),
                            fused=dist.device.type == "cuda")

    step, gpu_hours_before = 0, 0.0
    rewarm: tuple[int, int, float] | None = None
    last_lr = lr_at(0, schedule_steps, cfg)
    if resume:
        meta = load_checkpoint(ckpt, student, opt)
        step, gpu_hours_before = meta["step"], meta["gpu_hours"]
        prior_total = meta.get("total_steps")
        prior_lr = meta.get("lr")
        prior_rewarm = meta.get("rewarm")
        if prior_total is not None and schedule_steps > int(prior_total) and step > 0:
            rewarm_steps = int(get(cfg, "train.resume_warmup_steps", get(cfg, "train.warmup_steps", 0)))
            from_lr = float(prior_lr) if prior_lr is not None else lr_at(max(0, step - 1), int(prior_total), cfg)
            if rewarm_steps > 0:
                rewarm = (step, rewarm_steps, from_lr)
                log(f"re-warming lr from {from_lr:.3g} over {rewarm_steps} steps", rank=dist.rank)
        elif prior_rewarm and step < int(prior_rewarm[0]) + int(prior_rewarm[1]):
            rewarm = (int(prior_rewarm[0]), int(prior_rewarm[1]), float(prior_rewarm[2]))
        if prior_lr is not None:
            last_lr = float(prior_lr)
        log(f"resumed at step {step} ({gpu_hours_before:.1f} GPU-hours used)", rank=dist.rank)

    w_kl = float(get(cfg, "loss.kl_weight", 1.0))
    w_ce = float(get(cfg, "loss.ce_weight", 0.0))
    w_hid = float(get(cfg, "loss.hidden_weight", 0.0))
    hid_layers = list(get(cfg, "loss.hidden_layers", []) or [])
    if w_hid > 0 and not hid_layers:
        raise ValueError("loss.hidden_layers must be non-empty when loss.hidden_weight > 0")
    loss_chunk = int(get(cfg, "loss.chunk_size", 512))
    if loss_chunk < 1:
        raise ValueError("loss.chunk_size must be positive")
    w_attn = float(get(cfg, "loss.attn_weight", 0.0))
    attn_idx = attention_layers(student, get(cfg, "loss.attn_layers", "global")) if w_attn else []
    heads = None
    s_cap = t_cap = None
    if get(cfg, "loss.chunked_head", True) or w_attn:
        chunked = bool(get(cfg, "loss.chunked_head", True))
        s_cap = Capture(student, final=chunked, attn_layers=attn_idx)
        t_cap = Capture(teacher, final=chunked, attn_layers=attn_idx)
        if chunked:
            with s_cap.no_attention(), t_cap.no_attention():
                s_head = chunked_head(student, s_cap, dist.device)
                t_head = chunked_head(teacher, t_cap, dist.device)
                # The usual case under FSDP: the frozen head is stored in bf16 for
                # both models, so one copy serves both.
                shared = (s_head.weight.dtype == t_head.weight.dtype and s_head.weight.shape == t_head.weight.shape
                          and torch.equal(s_head.weight, t_head.weight))
                if shared:
                    t_head = chunked_head(teacher, t_cap, dist.device, head=s_head)
            log(f"chunked LM head in {str(s_head.weight.dtype).removeprefix('torch.')}, "
                f"{'one copy for' if shared else 'separate copies for'} student and teacher", rank=dist.rank)
            heads = (s_cap, t_cap, s_head, t_head)
    session_end = gpu_hours_before + session * dist.world
    limit = min(budget, session_end)

    def gpu_hours():
        return gpu_hours_before + dist.max_elapsed(start) * dist.world / 3600

    eval_every = int(get(cfg, "eval.every", 0) or 0)
    save_every = int(get(cfg, "save.every", 0) or 0)
    log_every = int(get(cfg, "train.log_every", 10))
    eval_batches: list[torch.Tensor] | None = None

    def run_eval() -> dict:
        nonlocal eval_batches
        if eval_batches is None:
            eval_batches = load_eval_batches(cfg, tok, dist, varlen=attn_mode == "varlen")
        return evaluate(student, teacher, cfg, tok, dist, batches=eval_batches, heads=heads,
                        varlen=attn_mode == "varlen")

    if step == 0 and get(cfg, "quant.rotate_vo", False) and get(cfg, "quant.preflight", True) and gpu_hours() < limit:
        with quant_disabled(student):
            pre = run_eval()
        log(f"preflight (rotation only, no ternary): KL={pre['kl']:.2e} top1={pre['top1']:.4f}", rank=dist.rank)
        if pre["kl"] > float(get(cfg, "quant.preflight_kl_max", 5e-3)):
            raise SystemExit("rotation changed the model's outputs; set quant.rotate_vo=false")
        if dist.main:
            with open(os.path.join(run_dir, "eval_preflight.json"), "w") as f:
                json.dump(pre, f, indent=2)

    if step == 0 and eval_every and gpu_hours() < limit:
        res = run_eval()  # untrained ternary rounding: the starting point
        res.update(step=0, gpu_hours=gpu_hours(), gate_pass=gate(res, cfg))
        log(f"eval step 0 (untrained ternary): KL={res['kl']:.4f} top1={res['top1']:.4f}", rank=dist.rank)
        if dist.main:
            with open(os.path.join(run_dir, "eval_step000000.json"), "w") as f:
                json.dump(res, f, indent=2)

    data_cursor: dict = {}
    data_counters: dict = {}
    if resume:
        # Continue mid-file instead of restarting every source at line 1.
        saved = (prior.get("data_cursors") or {}).get(str(dist.rank)) or {}
        data_cursor = _snapshot(saved)
        data_counters = dict((prior.get("data_counters") or {}).get(str(dist.rank)) or {})
    data = _prefetch(packed_batches(get(cfg, "data.sources"), tok, seq_len=seq_len, batch_size=micro,
                                    rank=dist.rank, world=dist.world, seed=int(get(cfg, "seed", 0)) + step,
                                    positions=True, return_mask=True,
                                    cursor=data_cursor, counters=data_counters,
                                    varlen=attn_mode == "varlen"),
                     size=int(get(cfg, "train.prefetch_batches", 2)))
    t_log, last_log = time.monotonic(), step
    hours = gpu_hours()
    student.train()
    # Losses accumulate on device across the whole log window; the only host
    # syncs in the loop happen when logging (or at eval/save decision points).
    win_keys = ["loss", "kl", "ce", "hid"] + (["attn"] if w_attn else [])
    wacc = {k: torch.zeros((), dtype=torch.float32, device=dist.device) for k in win_keys}
    wgnorm = torch.zeros((), dtype=torch.float32, device=dist.device)
    wsteps = 0

    while step < total_steps and hours < limit:
        last_lr = lr_at(step, schedule_steps, cfg, rewarm=rewarm)
        for g in opt.param_groups:
            g["lr"] = last_lr
        w_hid_step = hidden_weight_at(step, total_steps, w_hid, hid_anneal_frac)
        acc = {k: torch.zeros((), dtype=torch.float32, device=dist.device) for k in win_keys}
        for _ in range(accum):
            ids, pos, mask, vkw = _unpack_batch(next(data), dist.device, varlen=attn_mode == "varlen")
            with torch.no_grad():
                t_out = _forward(teacher, ids, hid_layers if w_hid > 0 else None, pos, t_cap, varlen_kw=vkw)
                t_logits = t_cap.values["final"] if heads else t_out.logits
                t_hid = {i: t_out.hidden_states[i].detach() for i in hid_layers} if w_hid else None
                t_attn = t_cap.attention(attn_idx) if w_attn else None
                del t_out
            s_out = _forward(student, ids, hid_layers if w_hid > 0 else None, pos, s_cap, varlen_kw=vkw)
            # With the chunked head these are final hidden states, not logits.
            s_logits = s_cap.values["final"] if heads else s_out.logits
            hk = {"s_head": heads[2], "t_head": heads[3]} if heads else {}
            kl = losses.kd_kl(s_logits, t_logits, temperature, chunk=loss_chunk, mask=mask, **hk)
            loss = w_kl * kl
            if heads:
                # FSDP closes each backward pass (waits for the gradient
                # reductions, resets its units) from a hook on the model's
                # output. The loss reads the final hidden state instead, so
                # tie the one-token output in with weight zero.
                loss = loss + 0.0 * s_out.logits.float().sum()
            acc["kl"] += kl.detach()
            if w_ce:
                ce = losses.next_token_ce(s_logits, ids, chunk=loss_chunk, pos=pos, mask=mask,
                                          head=heads[2] if heads else None)
                loss = loss + w_ce * ce
                acc["ce"] += ce.detach()
            if w_hid:
                hid = losses.hidden_cosine(s_out.hidden_states, t_hid, hid_layers, mask=mask)
                loss = loss + w_hid_step * hid
                acc["hid"] += hid.detach()
            if w_attn:
                att = losses.attention_cosine(s_cap.attention(attn_idx), t_attn, mask=mask)
                loss = loss + w_attn * att
                acc["attn"] += att.detach()
            del t_logits, t_hid, t_attn, s_out, s_logits
            (loss / accum).backward()
            acc["loss"] += loss.detach()
            del loss
            for cap in (s_cap, t_cap):
                if cap is not None:
                    cap.reset()
        gnorm = clip_grad(student, float(get(cfg, "train.max_grad_norm", 1.0)))
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        for k in win_keys:
            wacc[k] += acc[k] / accum
        wgnorm += gnorm.detach().float()
        wsteps += 1

        # Host syncs only at decision points; with distributed enabled every
        # rank evaluates these step-based conditions identically.
        if (not dist.enabled or step % log_every == 0 or step == total_steps
                or (eval_every and (step % eval_every == 0 or step == total_steps))
                or (save_every and step % save_every == 0)):
            hours = gpu_hours()
        if step % log_every == 0 or step == total_steps:
            n = max(wsteps, 1)
            vals = {k: wacc[k] / n for k in win_keys}
            gmean = wgnorm / n
            if dist.enabled:
                # All ranks contribute the same number of tokens to the step.
                t = torch.stack([*vals.values(), gmean]).to(torch.float64)
                totals = dist.sum(t) / dist.world
                vals = dict(zip(win_keys, totals[:-1].tolist(), strict=True))
                gmean_f = float(totals[-1].item())
            else:
                vals = {k: float(v.item()) for k, v in vals.items()}
                gmean_f = float(gmean.item())
            if not math.isfinite(gmean_f):
                raise FloatingPointError(f"non-finite gradient norm in the log window ending at step {step}")
            dt = time.monotonic() - t_log
            t_log = time.monotonic()
            rec = {"step": step, **vals, "grad_norm": gmean_f, "lr": opt.param_groups[0]["lr"],
                   "tok_per_s": tokens_per_step * (step - last_log) / max(dt, 1e-9), "gpu_hours": hours,
                   **data_counters}
            if w_hid:
                rec["hid_w"] = w_hid_step
            last_log = step
            log(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()),
                rank=dist.rank)
            if dist.main:
                with open(os.path.join(run_dir, "metrics.jsonl"), "a") as metrics_f:
                    metrics_f.write(json.dumps(rec) + "\n")
            wacc = {k: torch.zeros_like(v) for k, v in wacc.items()}
            wgnorm = torch.zeros_like(wgnorm)
            wsteps = 0

        if hours < limit and eval_every and (step % eval_every == 0 or step == total_steps):
            res = run_eval()
            hours = gpu_hours()
            res.update(step=step, gpu_hours=hours, gate_pass=gate(res, cfg))
            log(f"eval step {step}: KL={res['kl']:.4f} top1={res['top1']:.4f} "
                f"ppl {res['ppl_student']:.3f} vs {res['ppl_teacher']:.3f} gate={res['gate_pass']}",
                rank=dist.rank)
            if dist.main:
                with open(os.path.join(run_dir, f"eval_step{step:06d}.json"), "w") as f:
                    json.dump(res, f, indent=2)
        if (save_every and step % save_every == 0) or hours >= limit or step == total_steps:
            active_rewarm = list(rewarm) if rewarm and step < rewarm[0] + rewarm[1] else None
            meta = {"step": step, "total_steps": schedule_steps, "lr": last_lr, "rewarm": active_rewarm,
                    "tokens_per_step": tokens_per_step, "world_size": dist.world,
                    # Per-rank data cursors and drop counters, so a resume
                    # continues mid-file instead of restarting at line 1.
                    "data_cursors": {str(r): c for r, c in enumerate(_gather(dist, _snapshot(data_cursor)))},
                    "data_counters": {str(r): c for r, c in enumerate(_gather(dist, dict(data_counters)))}}
            save_checkpoint(ckpt, student, opt, meta, dist, clock=gpu_hours)
            hours = gpu_hours()

    stop_reason = "done" if step >= total_steps else "GPU-hour budget reached" if hours >= budget else "session limit reached"
    if step and (step >= total_steps or hours >= budget):
        save_final(os.path.join(run_dir, "final"), student, converted_keys, cfg, dist, step=step,
                   eval_fn=run_eval)
    log(f"finished at step {step}: {stop_reason}", rank=dist.rank)
    dist.close()


if __name__ == "__main__":
    from .utils import exit_now
    main()
    exit_now(0)
