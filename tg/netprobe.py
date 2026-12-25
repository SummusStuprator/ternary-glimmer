"""Bandwidth between neighbouring ranks, the way stage C's links use it: gloo from host memory, each
direction on a process group of its own, both directions at once. Rank 0 prints MB/s for every hop,
marks the hops between machines, and for each wire setting the seconds a 4K-token micro-batch
spends on the slowest of those hops, next to stage C's compute of about 0.6 s per micro-batch on a
24 GB GPU (A10G measurement).

    torchrun --nnodes N ... -m tg.netprobe [--mb 64] [--reps 3]
"""

from __future__ import annotations

import argparse
import json
import socket
import time
from datetime import timedelta

import torch

from .blockap import Dist, log

HIDDEN = 6656  # Muse Glimmer 1.5 30B
WIRES = [  # (state, teacher, gradient) codes, as pipeline.wire_state / wire / wire_grad
    ("exact", "exact", "exact"), ("exact", "int8", "int8"), ("e5m7", "int8", "int8"),
    ("e5m7", "int6", "int8"), ("e5m7", "int6", "int6"), ("e4m7", "int6", "int6"), ("e4m7", "int4", "int6"),
]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mb", type=float, default=64.0, help="message size in MB")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--tokens", type=int, default=4096)
    ap.add_argument("--hidden", type=int, default=HIDDEN)
    ap.add_argument("--host", default=None, help="stands in for the machine's name (tests)")
    args = ap.parse_args(argv)
    dist = Dist()
    if not dist.enabled:
        raise SystemExit("tg.netprobe needs two or more ranks")
    td, rank, world = dist.td, dist.rank, dist.world
    kw = {"backend": "gloo", "timeout": timedelta(minutes=30)}
    fwd = [td.new_group([j, j + 1], **kw) for j in range(world - 1)]
    bwd = [td.new_group([j, j + 1], **kw) for j in range(world - 1)]
    n = int(args.mb * 1e6)
    pin = torch.cuda.is_available()
    out_f, out_b = (torch.ones(n, dtype=torch.uint8, pin_memory=pin) for _ in range(2))
    in_f, in_b = (torch.empty(n, dtype=torch.uint8, pin_memory=pin) for _ in range(2))
    secs = []
    for rep in range(args.reps + 1):  # the first round opens the connections and is not counted
        td.barrier()
        t0 = time.perf_counter()
        works = []
        if rank + 1 < world:
            works += [td.isend(out_f, rank + 1, group=fwd[rank]), td.irecv(in_b, rank + 1, group=bwd[rank])]
        if rank > 0:
            works += [td.irecv(in_f, rank - 1, group=fwd[rank - 1]), td.isend(out_b, rank - 1, group=bwd[rank - 1])]
        for w in works:
            w.wait()
        if rep:
            secs.append(time.perf_counter() - t0)
    host = args.host or socket.gethostname()
    hosts = [None] * world
    td.all_gather_object(hosts, host)
    # what this rank sent between machines in each round: forward to the next, gradient to the previous
    mine = {"s": min(secs), "f": rank + 1 < world and hosts[rank + 1] != host,
            "b": rank > 0 and hosts[rank - 1] != host}
    box = [None] * world
    td.all_gather_object(box, mine)
    if rank == 0:
        hops = [{"hop": f"{j}->{j + 1}", "between_machines": hosts[j] != hosts[j + 1],
                 "MB_per_s_each_way": round(n / 1e6 / max(box[j]["s"], box[j + 1]["s"]), 1)}
                for j in range(world - 1)]
        log("hops (every link carrying both directions at once): " + json.dumps(hops))
        machines = {}
        for r, h in enumerate(hosts):
            m = machines.setdefault(h, {"f": 0, "b": 0, "s": 0.0})
            m["f"] += box[r]["f"]
            m["b"] += box[r]["b"]
            m["s"] = max(m["s"], box[r]["s"])
        sending = {h: m for h, m in machines.items() if m["f"] or m["b"]}
        if not sending:
            log("all ranks on one machine: nothing crosses the network")
        for state, teacher, grad in WIRES:
            from .pipeline import Codec
            c = Codec(teacher, grad, torch.bfloat16, args.hidden, state=state)
            fb, bb = c.fwd_bytes(args.tokens), c.bwd_bytes(args.tokens)
            # each machine's outbound rate as measured, n bytes per message: its seconds per micro-batch
            worst = max(((m["f"] * fb + m["b"] * bb) / ((m["f"] + m["b"]) * n / m["s"])
                         for m in sending.values()), default=0.0)
            log(f"wire_state {state:5s} wire {teacher:5s} wire_grad {grad:5s}: {(fb + bb) / 1e6:6.1f} MB per "
                f"micro-batch and machine, {worst:5.2f} s on the slowest machine's link (compute about 0.6 s)")
    dist.barrier()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
