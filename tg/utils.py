"""Config loading, distributed setup and logging helpers."""

from __future__ import annotations

import atexit
import copy
import os
import sys
import time
from typing import TYPE_CHECKING

import yaml

if TYPE_CHECKING:
    import torch

# ---------------------------------------------------------------- config


def _deep_merge(base: dict, extra: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _set_path(cfg: dict, dotted: str, value) -> None:
    node = cfg
    keys = dotted.split(".")
    for k in keys[:-1]:
        node = node[int(k)] if isinstance(node, list) else node.setdefault(k, {})
    node[int(keys[-1]) if isinstance(node, list) else keys[-1]] = value


def load_config(path: str, overrides: list[str] | tuple = ()) -> dict:
    """Load a YAML config. `inherit: other.yaml` pulls in a parent file and
    overrides are `dotted.key=value` strings parsed as YAML."""
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    parent = cfg.pop("inherit", None)
    if parent:
        cfg = _deep_merge(load_config(os.path.join(os.path.dirname(path), parent)), cfg)
    for item in overrides or ():
        key, sep, raw = item.partition("=")
        if not sep or not key.strip():
            raise ValueError(f"expected dotted.key=value, got {item!r}")
        _set_path(cfg, key.strip(), yaml.safe_load(raw))
    return cfg


def get(cfg: dict, dotted: str, default=None):
    node = cfg
    for k in dotted.split("."):
        if not isinstance(node, dict) or k not in node:
            return default
        node = node[k]
    return node


# ---------------------------------------------------------- distributed


class Dist:
    def __init__(self):
        import torch
        import torch.distributed as dist

        self.world = int(os.environ.get("WORLD_SIZE", "1"))
        self.rank = int(os.environ.get("RANK", "0"))
        self.local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        if torch.cuda.is_available():
            torch.cuda.set_device(self.local_rank)
            self.device = torch.device("cuda", self.local_rank)
        else:
            self.device = torch.device("cpu")
        if self.world > 1 and not dist.is_initialized():
            backend = "nccl" if self.device.type == "cuda" else "gloo"
            dist.init_process_group(backend)

    @property
    def enabled(self) -> bool:
        return self.world > 1

    @property
    def main(self) -> bool:
        return self.rank == 0

    def barrier(self):
        if self.enabled:
            import torch.distributed as dist
            dist.barrier()

    def sum(self, t: torch.Tensor) -> torch.Tensor:
        if self.enabled:
            import torch.distributed as dist
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
        return t

    def max_elapsed(self, start: float) -> float:
        """Use the same elapsed time on every rank for collective stop decisions."""
        seconds = time.monotonic() - start
        if not self.enabled:
            return seconds
        import torch
        import torch.distributed as dist
        value = torch.tensor(seconds, dtype=torch.float64, device=self.device)
        dist.all_reduce(value, op=dist.ReduceOp.MAX)
        return value.item()

    def close(self):
        if self.enabled:
            import torch.distributed as dist
            if dist.is_initialized():
                dist.destroy_process_group()


# -------------------------------------------------------------- logging

_T0 = time.time()


def log(msg: str, *, rank: int = 0) -> None:
    if rank == 0:
        stamp = time.strftime("%H:%M:%S")
        print(f"[{stamp} +{time.time() - _T0:7.0f}s] {msg}", flush=True, file=sys.stdout)


def exit_now(code: int = 0) -> None:
    """End a finished command without interpreter teardown.

    Streamed Hugging Face datasets leave reader threads behind. When the
    interpreter tears down, they can abort the process (SIGABRT) after all
    work is saved, so a finished run would be reported as failed. Exit
    handlers still run; only teardown is skipped."""
    atexit._run_exitfuncs()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


def human(n: float) -> str:
    for unit in ("", "K", "M", "B", "T"):
        if abs(n) < 1000:
            return f"{n:.1f}{unit}"
        n /= 1000
    return f"{n:.1f}P"
