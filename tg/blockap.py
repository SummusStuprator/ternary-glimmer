"""Stage A of the single-machine pipeline: sequential, student-forced block reconstruction.

    torchrun --standalone --nproc_per_node=2 -m tg.blockap --config configs/cluster.yaml

Each rank holds half of a calibration set of generated rows as two pinned CPU buffers of hidden
states: the teacher stream X_t and the student stream X_s, both starting at the embeddings. For each
decoder layer in turn the teacher layer maps X_t forward; a ternary copy of the layer (fitted
grouped scales, learned with a widened straight-through window) is trained so that, fed the
student's own input X_s, it reproduces the teacher's output; then X_s advances through the finished
ternary layer. Feeding the student its own drifted input is what lets each layer correct the error
of the layers before it (the asymmetric target of GPTAQ-style calibration), instead of learning on
clean teacher inputs it never sees at inference.

Every finished layer is written atomically into the state directory (packed codes, fp32 scales,
norms, an optional int8 latent that reproduces the codes exactly) and a restarted job replays the
streams through the finished layers and continues.
"""

from __future__ import annotations

import argparse
import contextlib
import glob
import hashlib
import json
import math
import os
import random
import signal
import time
import zlib

import torch
from torch.utils.checkpoint import checkpoint

from .stream import (
    LINEARS,
    NORMS,
    Stack,
    layer_forward,
    length_batches,
    pack_codes,
    student_params,
)

STOP = {"flag": False}


def log(msg: str, rank: int = 0) -> None:
    if rank == 0:
        print(f"[blockap {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def get(cfg: dict, key: str, default=None):
    node = cfg
    for part in key.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


def available_ram(meminfo: str = "/proc/meminfo") -> int | None:
    """Bytes the machine can still give without swapping: MemAvailable, which counts the
    page cache (the teacher's weights, just read) as free. Free pages alone do not."""
    try:
        with open(meminfo, encoding="ascii") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    try:
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, ValueError, OSError):
        return None


class Dist:
    def __init__(self):
        self.world = int(os.environ.get("WORLD_SIZE", "1"))
        self.rank = int(os.environ.get("RANK", "0"))
        local = int(os.environ.get("LOCAL_RANK", "0"))
        self.device = torch.device("cuda", local) if torch.cuda.is_available() else torch.device("cpu")
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
        self.enabled = self.world > 1
        if self.enabled:
            from datetime import timedelta

            import torch.distributed as td
            # rank 0 saves layers and evaluates while the other ranks wait at a barrier
            td.init_process_group("nccl" if self.device.type == "cuda" else "gloo", timeout=timedelta(hours=3))
            self.td = td

    def all_mean(self, tensors) -> None:
        if self.enabled:
            for t in tensors:
                self.td.all_reduce(t, op=self.td.ReduceOp.AVG if self.device.type == "cuda"
                                   else self.td.ReduceOp.SUM)
                if self.device.type != "cuda":
                    t.div_(self.world)

    def all_sum(self, t: torch.Tensor) -> torch.Tensor:
        if self.enabled:
            self.td.all_reduce(t, op=self.td.ReduceOp.SUM)
        return t

    def min_int(self, n: int) -> int:
        if not self.enabled:
            return n
        t = torch.tensor([n], device=self.device)
        self.td.all_reduce(t, op=self.td.ReduceOp.MIN)
        return int(t.item())

    def barrier(self):
        if self.enabled:
            self.td.barrier()


# ------------------------------------------------------------------ calibration data

def row_files(pattern: str) -> list[str]:
    files = sorted(glob.glob(pattern, recursive=True))
    if not files:
        raise SystemExit(f"no generated rows match {pattern}")
    return files


def interleaved_lines(files: list[str]):
    """The non-empty lines of all files, one file after another in turn, so any prefix of the
    stream samples every shard and both length bands (the long band's files sort last)."""
    with contextlib.ExitStack() as stack:
        live = [stack.enter_context(open(p, encoding="utf-8")) for p in files]
        while live:
            still = []
            for f in live:
                line = f.readline()
                while line and not line.strip():
                    line = f.readline()
                if line:
                    still.append(f)
                    yield line
            live = still


def is_holdout(line: str, every: int) -> bool:
    """Held out for evaluation, decided by the row's own bytes, so every reader agrees in any
    order and without parsing the row."""
    return every > 0 and zlib.crc32(line.strip().encode("utf-8")) % every == 0


def fit_window(ids: list[int], n: int) -> list[int]:
    """At most n tokens of a row: a longer one keeps its first token (the BOS the attention sink
    sits on) and its last n - 1, which end with the teacher's own answer. A row longer than the
    micro-batch would otherwise make a batch bigger than the memory plan allows."""
    return ids if len(ids) <= n else ids[:1] + ids[len(ids) - n + 1:]


CALIB_POOL = 4  # rows read for calibration: this many times the tokens needed, then stratified


def load_calibration(pattern: str, *, tokens: int, max_len: int, seed: int, rank: int, world: int,
                     min_len: int = 16, holdout_every: int = 0):
    """Token sequences from generated rows (`input_ids`), stratified by `kind`.

    Rows are read from all files in turn until CALIB_POOL times `tokens` are in hand (so a folder
    holding the whole generation is neither read nor kept in memory in full), skipping the rows
    stage B holds out for evaluation and rows without token ids (image rows). Kinds then take turns
    in a seeded order until `tokens` are collected for the whole machine. Sequence j goes to rank
    j % world. Returns this rank's sequences, their kinds and a hash of the whole selection
    (checked on resume)."""
    by_kind: dict[str, list[list[int]]] = {}
    pool = 0
    for line in interleaved_lines(row_files(pattern)):
        if is_holdout(line, holdout_every):
            continue
        row = json.loads(line)
        ids = row.get("input_ids")
        if not ids or len(ids) < min_len:
            continue
        seq = fit_window(ids, max_len)
        by_kind.setdefault(str(row.get("kind") or "chat"), []).append(seq)
        pool += len(seq)
        if pool >= CALIB_POOL * tokens:
            break
    rng = random.Random(seed)
    for rows in by_kind.values():
        rng.shuffle(rows)
    kinds = sorted(by_kind)
    picked, have = [], 0
    while have < tokens and any(by_kind.values()):
        for kind in kinds:
            if by_kind[kind] and have < tokens:
                seq = by_kind[kind].pop()
                picked.append((kind, seq))
                have += len(seq)
    digest = hashlib.sha256()
    for kind, seq in picked:
        digest.update(kind.encode())
        digest.update(torch.tensor(seq, dtype=torch.int64).numpy().tobytes())
    mine = picked[rank::world]
    return [s for _, s in mine], [k for k, _ in mine], digest.hexdigest()[:16], have


def long_rows(pattern: str, *, holdout: bool):
    """(kind, ids) of the long-text rows (tg.longtext), files in name order. Their own `holdout`
    flag, set when they were built, decides which are held out: there are too few of them for a
    hash to hold any out reliably."""
    for path in row_files(pattern):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                ids = row.get("input_ids")
                if ids and bool(row.get("holdout")) == holdout:
                    yield str(row.get("kind") or "long"), ids


def load_long(pattern: str, *, tokens: int, lengths: list[int], rank: int, world: int):
    """Long calibration sequences: the training rows of `pattern`, each cut to its first L tokens
    with L taking the values of `lengths` in turn, until `tokens` are collected for the machine
    (no row is used twice). Sequence j goes to rank j % world, as in load_calibration. Returns
    this rank's sequences, their kinds, a hash of the whole selection and the machine's tokens."""
    picked, have = [], 0
    for n, (kind, ids) in enumerate(long_rows(pattern, holdout=False)):
        if have >= tokens:
            break
        seq = ids[: lengths[n % len(lengths)]]
        picked.append((kind, seq))
        have += len(seq)
    digest = hashlib.sha256()
    for kind, seq in picked:
        digest.update(kind.encode())
        digest.update(torch.tensor(seq, dtype=torch.int64).numpy().tobytes())
    mine = picked[rank::world]
    return [s for _, s in mine], [k for k, _ in mine], digest.hexdigest()[:16], have


class Streams:
    """The teacher and student hidden-state streams of this rank's sequences (pinned bf16)."""

    def __init__(self, seqs: list[list[int]], hidden: int, pin: bool, dtype=torch.bfloat16,
                 student: bool = True):
        self.seqs = seqs
        self.lengths = [len(s) for s in seqs]
        self.offsets = [0]
        for n in self.lengths:
            self.offsets.append(self.offsets[-1] + n)
        n = self.offsets[-1]
        self.x_t = torch.empty((n, hidden), dtype=dtype, pin_memory=pin)
        self.x_s = torch.empty((n, hidden), dtype=dtype, pin_memory=pin) if student else None
        self.den = torch.zeros(n, dtype=torch.float32)  # per-token ||Y_t - X_t||^2 of the current layer

    def rows(self, batch: list[int]) -> list[tuple[int, int]]:
        return [(self.offsets[i], self.lengths[i]) for i in batch]

    def gather(self, buf: torch.Tensor, batch: list[int], device) -> tuple[torch.Tensor, torch.Tensor]:
        """[B, S, H] padded hidden states on `device` and the [B, S] real-token mask."""
        rows = self.rows(batch)
        s = max(n for _, n in rows)
        out = torch.zeros((len(rows), s, buf.shape[1]), dtype=buf.dtype, device=device)
        mask = torch.zeros((len(rows), s), dtype=torch.long, device=device)
        for b, (o, n) in enumerate(rows):
            out[b, :n].copy_(buf[o:o + n], non_blocking=True)
            mask[b, :n] = 1
        return out, mask

    def scatter(self, buf: torch.Tensor, batch: list[int], y: torch.Tensor) -> None:
        y = y.to("cpu", buf.dtype)
        for b, (o, n) in enumerate(self.rows(batch)):
            buf[o:o + n].copy_(y[b, :n])

    def gather_den(self, batch: list[int]) -> torch.Tensor:
        return torch.cat([self.den[o:o + n] for o, n in self.rows(batch)])


LOSS_CHUNK = 8192  # tokens per piece of the block loss


def _loss_piece(o, t, x, w):
    o, t, x = o.float(), t.float(), x.float()
    sse = torch.where(w, ((o - t) ** 2).sum(-1), 0.0).sum()
    cos = torch.where(w, torch.nn.functional.cosine_similarity(o - x, t - x, dim=-1), 0.0).sum()
    return torch.stack([sse, cos])


def block_loss(out: torch.Tensor, target: torch.Tensor, x: torch.Tensor, mask: torch.Tensor,
               chunk: int = LOSS_CHUNK) -> tuple[torch.Tensor, torch.Tensor]:
    """Sum over real tokens of ||out - target||^2, and the mean cosine between the residual
    updates (out - x) and (target - x). In pieces of `chunk` tokens, each recomputed in the
    backward pass, so no fp32 copy of a long batch is ever kept."""
    o, t, xs = (v.reshape(-1, v.shape[-1]) for v in (out, target, x))
    w = mask.reshape(-1).bool()
    total = None
    for s in range(0, o.shape[0], chunk):
        args = (o[s:s + chunk], t[s:s + chunk], xs[s:s + chunk], w[s:s + chunk])
        part = checkpoint(_loss_piece, *args, use_reentrant=False) if o.requires_grad else _loss_piece(*args)
        total = part if total is None else total + part
    return total[0], total[1] / w.sum().clamp_min(1)


def batch_context(stack: Stack, x: torch.Tensor, mask: torch.Tensor) -> dict:
    pos = torch.arange(x.shape[1], device=x.device).unsqueeze(0).expand(x.shape[0], -1)
    return stack.context(x, mask, pos)


# ------------------------------------------------------------------ student layer

def excludes(cfg: dict) -> list[str]:
    return list(get(cfg, "quant.exclude", ["k_proj", "v_proj"]) or ())


def layer_kind(stack: Stack, i: int) -> str:
    """"local" (sliding window) or "global" (full attention), as tg.model names them."""
    return "local" if stack.config.layer_types[i] == "sliding_attention" else "global"


def check_excludes(stack: Stack, cfg: dict) -> None:
    """Refuse quant.exclude patterns that match no linear of any layer (a typo would otherwise
    quantize what it meant to keep)."""
    from .quant import name_matches
    names = [p + n for i in range(stack.n_layers) for p in (f"{i}.", f"{layer_kind(stack, i)}.")
             for n in LINEARS]
    unmatched = [x for x in excludes(cfg) if not any(name_matches(n, x) for n in names)]
    if unmatched:
        raise SystemExit(f"quant.exclude pattern(s) matched no decoder linears: {unmatched}")


def build_student_layer(stack: Stack, i: int, teacher_cpu: dict, cfg: dict, device):
    """A trainable fp32 copy of decoder layer i with ternary linears (fitted grouped scales)."""
    from transformers.models.muse_glimmer import modeling_muse_glimmer as M

    from .quant import TernaryLinear, convert_linears
    layer = M.MuseGlimmerTextDecoderLayer(stack.config, i).to(device=device, dtype=torch.float32)
    layer.load_state_dict({k: v.float() for k, v in teacher_cpu.items()}, strict=True)
    convert_linears(layer, exclude=excludes(cfg), prefixes=(f"{i}.", f"{layer_kind(stack, i)}."),
                    mode="lsq", scale_init=get(cfg, "quant.scale_init", "fitted"),
                    group_size=get(cfg, "quant.group_size", 256),
                    ste_window=float(get(cfg, "quant.ste_window", 1.5)), fused=True)
    ternary = {n: m for n, m in layer.named_modules() if isinstance(m, TernaryLinear)}
    return layer, ternary


def int8_latent(w: torch.Tensor, scale: torch.Tensor, codes: torch.Tensor) -> torch.Tensor:
    """round(w / s * 64) in int8, nudged so that clamp(round(latent / 64), -1, 1) == codes."""
    from .quant import quotient
    lat = (quotient(w.float(), scale.float()) * 64).round().clamp(-127, 127)
    back = (lat / 64).round().clamp(-1, 1)
    for _ in range(3):
        bad = back != codes.float()
        if not bad.any():
            break
        lat = torch.where(bad, (lat + torch.sign(codes.float() - back)).clamp(-127, 127), lat)
        back = (lat / 64).round().clamp(-1, 1)
    if (back != codes.float()).any():
        raise AssertionError("int8 latent cannot reproduce the ternary codes")
    return lat.to(torch.int8)


def layer_state(layer, ternary: dict, *, save_latent: bool, train_excluded: bool) -> dict:
    state = {}
    with torch.no_grad():
        for name in LINEARS:
            mod = layer.get_submodule(name)
            if name in ternary:
                codes, scale = mod.export()
                state[f"{name}.codes"] = pack_codes(codes).cpu()
                state[f"{name}.scales"] = scale.float().cpu()
                if save_latent:
                    state[f"{name}.latent"] = int8_latent(mod.weight, scale, codes).cpu()
            elif train_excluded:
                state[f"{name}.weight"] = mod.weight.detach().to(torch.bfloat16).cpu()
        for name in NORMS:
            state[f"{name}.weight"] = layer.get_submodule(name).weight.detach().float().cpu()
    return state


def lr_at(step: int, total: int, warmup_frac: float = 0.05, floor: float = 0.1) -> float:
    warm = max(1, int(total * warmup_frac))
    if step < warm:
        return (step + 1) / warm
    t = (step - warm) / max(1, total - warm)
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(1.0, t)))


def train_layer(stack: Stack, i: int, streams: Streams, teacher_gpu: dict, teacher_cpu: dict,
                cfg: dict, dist: Dist) -> tuple[dict, dict]:
    dev = dist.device
    layer, ternary = build_student_layer(stack, i, teacher_cpu, cfg, dev)
    train_excluded = bool(get(cfg, "blockap.train_excluded", True))
    codes0 = {n: m.export()[0] for n, m in ternary.items()}
    w_params, s_params, n_params = [], [], []
    for name, p in layer.named_parameters():
        leaf = name.rsplit(".", 1)[0]
        if name.endswith(".scale"):
            s_params.append(p)
        elif any(name.startswith(n) for n in NORMS):
            n_params.append(p)
        elif leaf in ternary or train_excluded:
            w_params.append(p)
        else:
            p.requires_grad_(False)
    params = w_params + s_params + n_params
    opt = torch.optim.AdamW([
        {"params": w_params, "lr": float(get(cfg, "blockap.lr_weights", 2e-5))},
        {"params": s_params, "lr": float(get(cfg, "blockap.lr_scales", 2e-5))},
        {"params": n_params, "lr": float(get(cfg, "blockap.lr_norms", 2e-5))}],
        betas=(0.9, 0.95), weight_decay=0.0)
    base_lrs = [g["lr"] for g in opt.param_groups]
    batches = length_batches(streams.lengths, int(get(cfg, "blockap.micro_tokens", 8192)))
    steps_per_epoch = dist.min_int(len(batches))
    epochs = int(get(cfg, "blockap.epochs", 2))
    total = steps_per_epoch * epochs
    target_mode = str(get(cfg, "blockap.target", "asymmetric"))
    alpha = float(get(cfg, "blockap.alpha", 1.0))
    cos_w = float(get(cfg, "blockap.cos_weight", 0.1))
    seed = int(get(cfg, "seed", 0))
    amp = torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda")

    def loss_on(batch, *, grad: bool):
        x_s, mask = streams.gather(streams.x_s, batch, dev)
        ctx = batch_context(stack, x_s, mask)
        target, _ = streams.gather(streams.x_t, batch, dev)  # holds Y_t after the teacher pass
        if target_mode != "asymmetric":
            with torch.no_grad():
                t_on_s = stack.run(i, teacher_gpu, x_s, ctx)
            target = t_on_s if target_mode == "symmetric" else alpha * target.float() + (1 - alpha) * t_on_s.float()
        x_in, kw = x_s.float() if dev.type != "cuda" else x_s, stack.layer_kwargs(i, ctx)
        with amp, torch.set_grad_enabled(grad):
            if x_s.shape[0] * x_s.shape[1] >= stack.long_tokens:  # long: attention and FFN pieces recomputed
                out = layer_forward(layer, x_in, kw, chunk=stack.mlp_chunk)
            else:
                out = layer(x_in, **kw)
        den = streams.gather_den(batch).to(dev).sum().clamp_min(1e-6)
        sse, cos = block_loss(out, target, x_s, mask)
        mse = sse / den
        return mse + cos_w * (1 - cos), mse.detach()

    before = sum(loss_on(b, grad=False)[1].item() for b in batches[: min(4, len(batches))])
    step, t0, seen = 0, time.monotonic(), 0
    for epoch in range(epochs):
        order = list(range(len(batches)))
        random.Random(f"{seed}:{i}:{epoch}").shuffle(order)
        for k in order[:steps_per_epoch]:
            batch = batches[k]
            for g, base in zip(opt.param_groups, base_lrs, strict=True):
                g["lr"] = base * lr_at(step, total)
            loss, _ = loss_on(batch, grad=True)
            opt.zero_grad(set_to_none=False)
            loss.backward()
            dist.all_mean([p.grad for p in params if p.grad is not None])
            torch.nn.utils.clip_grad_norm_(params, float(get(cfg, "blockap.clip", 1.0)))
            opt.step()
            step += 1
            seen += sum(streams.lengths[j] for j in batch)
            if dist.min_int(0 if STOP["flag"] else 1) == 0:  # every rank stops at the same step
                raise KeyboardInterrupt("stopped during layer training")
    after = sum(loss_on(b, grad=False)[1].item() for b in batches[: min(4, len(batches))])
    state = layer_state(layer, ternary, save_latent=get(cfg, "blockap.save_latent", "int8") == "int8",
                        train_excluded=train_excluded)
    flips, zeros, total_w = 0, 0, 0
    for n, m in ternary.items():
        c = m.export()[0]
        flips += (c != codes0[n]).sum().item()
        zeros += (c == 0).sum().item()
        total_w += c.numel()
    metrics = {"loss_before": before, "loss_after": after, "flip_rate": flips / max(total_w, 1),
               "zero_fraction": zeros / max(total_w, 1), "steps": step,
               "tokens_per_s": seen * dist.world / max(time.monotonic() - t0, 1e-9)}
    return state, metrics


# ------------------------------------------------------------------ the pass

def advance(stack: Stack, i: int, streams: Streams, buf: torch.Tensor, params: dict, dev,
            micro_tokens: int, *, record_den: bool = False) -> None:
    """buf <- layer_i(buf) in place over every sequence (no grad)."""
    for batch in length_batches(streams.lengths, micro_tokens):
        x, mask = streams.gather(buf, batch, dev)
        with torch.no_grad():
            y = stack.run(i, params, x, batch_context(stack, x, mask))
        if record_den:  # in pieces: an fp32 copy of a long batch would not fit next to it
            d = torch.cat([((y[:, s:s + LOSS_CHUNK].float() - x[:, s:s + LOSS_CHUNK].float()) ** 2).sum(-1)
                           for s in range(0, y.shape[1], LOSS_CHUNK)], dim=1)
            for b, (o, n) in enumerate(streams.rows(batch)):
                streams.den[o:o + n].copy_(d[b, :n].cpu())
        streams.scatter(buf, batch, y)


def apply_overrides(cfg: dict, pairs: list[str]) -> dict:
    """cfg with KEY=VALUE overrides applied (dotted keys, YAML values), for sweeps without editing
    the config file: --set blockap.lr_weights=1e-4 --set blockap.epochs=3."""
    import yaml
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep or not key:
            raise SystemExit(f"--set needs KEY=VALUE, got {pair!r}")
        node = cfg
        *parents, last = key.split(".")
        for part in parents:
            node = node.setdefault(part, {})
            if not isinstance(node, dict):
                raise SystemExit(f"--set {key}: {part} is not a section")
        parsed = yaml.safe_load(value)
        if isinstance(parsed, str):  # YAML 1.1 reads 1e-4 (no dot) as a string
            try:
                parsed = float(parsed)
            except ValueError:
                pass
        node[last] = parsed
    return cfg


def stack_options(cfg: dict) -> dict:
    """Stack's attention implementation and long-sequence settings (configs: `stack:`)."""
    return {"attention": get(cfg, "stack.attention", "auto"),
            "long_tokens": int(get(cfg, "stack.long_tokens", 16384)),
            "mlp_chunk": int(get(cfg, "stack.chunk_tokens", 8192))}


def config_hash(cfg: dict) -> str:
    keys = {k: cfg.get(k) for k in ("quant", "blockap", "seed")}
    return hashlib.sha256(json.dumps(keys, sort_keys=True, default=str).encode()).hexdigest()[:16]


def save_layer(state_dir: str, i: int, state: dict, meta: dict) -> None:
    path = os.path.join(state_dir, f"layer_{i:03d}.pt")
    torch.save(state, path + ".tmp")
    os.replace(path + ".tmp", path)
    with open(os.path.join(state_dir, f"layer_{i:03d}.json.tmp"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    os.replace(os.path.join(state_dir, f"layer_{i:03d}.json.tmp"), os.path.join(state_dir, f"layer_{i:03d}.json"))


def finished_layers(state_dir: str, chash: str, calib: str) -> int:
    """How many leading layers are saved for this config and calibration set."""
    n = 0
    while True:
        meta = os.path.join(state_dir, f"layer_{n:03d}.json")
        if not (os.path.isfile(meta) and os.path.isfile(os.path.join(state_dir, f"layer_{n:03d}.pt"))):
            return n
        with open(meta, encoding="utf-8") as f:
            m = json.load(f)
        if m.get("config") != chash or m.get("calibration") != calib:
            raise SystemExit(f"{meta} was written with another config or calibration set; "
                             "use a fresh state directory")
        n += 1


def main(argv=None) -> int:
    import yaml
    ap = argparse.ArgumentParser(description="Block-AP stage of the single-machine pipeline")
    ap.add_argument("--config", required=True)
    ap.add_argument("--layers", type=int, default=0, help="stop after this many layers (tests, sweeps)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a config value, e.g. blockap.lr_weights=1e-4 (repeatable)")
    args = ap.parse_args(argv)
    with open(args.config, encoding="utf-8") as f:
        cfg = apply_overrides(yaml.safe_load(f), args.set)
    signal.signal(signal.SIGTERM, lambda *_: STOP.update(flag=True))
    dist = Dist()
    state_dir = get(cfg, "paths.state")
    os.makedirs(state_dir, exist_ok=True)
    stack = Stack(get(cfg, "paths.teacher"), dist.device, head=False,
                  dtype=torch.float32 if get(cfg, "blockap.fp32", False) else torch.bfloat16,
                  **stack_options(cfg))
    check_excludes(stack, cfg)
    hidden = stack.config.hidden_size
    tokens = int(get(cfg, "blockap.calib_tokens", 3_000_000))
    need = 2 * 2 * hidden * tokens  # two bf16 buffers per token, the whole machine
    avail = available_ram()
    if avail is not None and need > 0.8 * avail:
        fit = int(0.8 * avail / (4 * hidden))
        log(f"{need / 2**30:.0f} GiB of streams do not fit {avail / 2**30:.0f} GiB available; "
            f"using {fit} calibration tokens", dist.rank)
        tokens = fit
    # the ranks read the memory at different moments; they must split the same token count
    tokens = dist.min_int(tokens)
    micro = int(get(cfg, "blockap.micro_tokens", 8192))
    long_pattern = get(cfg, "blockap.long_data")
    long_tokens = int(tokens * float(get(cfg, "blockap.long_share", 0.2))) if long_pattern else 0
    seqs, kinds, calib, have = load_calibration(
        get(cfg, "blockap.data"), tokens=tokens - long_tokens,
        max_len=min(int(get(cfg, "blockap.max_len", 4096)), micro),
        seed=int(get(cfg, "seed", 0)), rank=dist.rank, world=dist.world,
        holdout_every=int(get(cfg, "e2eqp.holdout_every", 200)))
    if long_tokens:
        lseqs, lkinds, lcalib, lhave = load_long(
            long_pattern, tokens=long_tokens, rank=dist.rank, world=dist.world,
            lengths=[int(n) for n in get(cfg, "blockap.long_lengths", [16384, 32768, 65536])])
        if lhave < long_tokens // 2:
            log(f"only {lhave} long-text tokens for the {long_tokens} wanted", dist.rank)
        seqs, kinds, calib, have = seqs + lseqs, kinds + lkinds, f"{calib}+{lcalib}", have + lhave
    log(f"calibration {calib}: {have} tokens, {len(seqs)} sequences on rank 0 "
        f"({', '.join(f'{k} {kinds.count(k)}' for k in sorted(set(kinds)))})", dist.rank)
    streams = Streams(seqs, hidden, pin=dist.device.type == "cuda", dtype=stack.dtype)
    for batch in length_batches(streams.lengths, micro):
        rows = [streams.seqs[j] for j in batch]
        n = max(len(r) for r in rows)
        ids = torch.zeros((len(rows), n), dtype=torch.long)
        for b, r in enumerate(rows):
            ids[b, : len(r)] = torch.tensor(r)
        x = stack.embed(ids).cpu()
        streams.scatter(streams.x_t, batch, x)
        streams.scatter(streams.x_s, batch, x)
    chash = config_hash(cfg)
    start = finished_layers(state_dir, chash, calib)
    end = stack.n_layers if not args.layers else min(stack.n_layers, args.layers)
    if start:
        log(f"replaying {start} finished layers", dist.rank)
    for i in range(start):
        cpu = stack.weights.layer(i)
        advance(stack, i, streams, streams.x_t, stack.teacher_params(i, cpu=cpu), dist.device, micro)
        state = torch.load(os.path.join(state_dir, f"layer_{i:03d}.pt"), weights_only=True)
        advance(stack, i, streams, streams.x_s, student_params(state, dist.device, teacher_layer=cpu, dtype=stack.dtype),
                dist.device, micro)
    try:
        for i in range(start, end):
            t0 = time.monotonic()
            cpu = stack.weights.layer(i)
            teacher = stack.teacher_params(i, cpu=cpu)
            advance(stack, i, streams, streams.x_t, teacher, dist.device, micro, record_den=True)
            state, metrics = train_layer(stack, i, streams, teacher, cpu, cfg, dist)
            advance(stack, i, streams, streams.x_s, student_params(state, dist.device, teacher_layer=cpu, dtype=stack.dtype),
                    dist.device, micro)
            metrics["seconds"] = time.monotonic() - t0
            if dist.rank == 0:
                save_layer(state_dir, i, state, {"layer": i, "config": chash, "calibration": calib,
                                                 "metrics": metrics})
            dist.barrier()
            log(f"layer {i}: loss {metrics['loss_before']:.4f} -> {metrics['loss_after']:.4f}, "
                f"flips {metrics['flip_rate']:.3%}, zeros {metrics['zero_fraction']:.3f}, "
                f"{metrics['tokens_per_s']:.0f} tok/s, {metrics['seconds']:.0f} s", dist.rank)
            del teacher
            if dist.min_int(0 if STOP["flag"] else 1) == 0:
                log("stopped after a finished layer", dist.rank)
                return 0
    except KeyboardInterrupt:
        log("stopped; the unfinished layer restarts on resume", dist.rank)
        return 0
    log(f"done: {end} layers in {state_dir}", dist.rank)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
