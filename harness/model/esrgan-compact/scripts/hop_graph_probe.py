"""Capture the shipped int8 body into ONE CUDA graph: bit-exactness, then the dispatch it saves.

Why this exists: the frame budget leaves one non-hop item of any size - `model-call 1.60 ms` in the host timeline, the
Python and launch glue around `Int8Body.__call__` over 32 Triton launches - against `final-sync 30.71` of GPU work.
The corpus has carried "the 16-launch chain is bit-exact under one CUDA graph capture, with the fifth contract (the
capture runs on torch's stream) satisfied" since the graph was a lab probe, but it has **never been timed**. This is
that measurement, on the shipped classes rather than on the lab pipeline the old probe used.

Order is the point, and it is the same order the lab probe asked for:

  1. eager output vs graph output on the SAME input -> must be bit-exact (codes, not "close");
  2. host time of `body(x)` against host time of `g.replay()` - that difference IS the dispatch;
  3. device time of both, from events, so a dispatch saving is not confused with a kernel change.

Usage (under the GPU lock):
    flock -n /var/tmp/opencode/gpu.lock <install-python> harness/model/esrgan-compact/scripts/hop_graph_probe.py --rounds 3 --iters 20
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

import torch

APP = "/home/jorj/Загрузки/REAL-2/REAL-Video-Enhancer-RVE-2.4.2"
MODEL = f"{APP}/custom_models/2x-Futsuu-Anime(1).pth"

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(_HERE))))
for _p in (_ROOT, os.path.join(_ROOT, "backend"), _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cut_channels_naive import load  # noqa: E402
from tail_int8_emulation import CALIB, H, W, decode_yuv10  # noqa: E402

from src.pytorch.Int8Body import Int8Body  # noqa: E402
from src.pytorch.TorchUtils import TorchUtils  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame", type=int, default=169)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--out-file", default="")
    ap.add_argument("--allow-mismatch", action="store_true",
                    help="report a non-bit-exact graph instead of refusing (it must never be shipped then)")
    args = ap.parse_args(argv)

    dev = torch.device("cuda", 0)
    tu = TorchUtils(width=W, height=H, device_type="cuda", hdr_mode=True, gpu_id=0, high_bitdepth=True)
    stream = torch.cuda.Stream(device=dev)

    def frame(idx: int):
        return tu.yuv420p10_to_tensor(decode_yuv10(idx), stream, dev, torch.float16)

    model, _, _ = load(MODEL)
    model = model.eval().cuda().half()
    body = Int8Body(model)
    with torch.no_grad():
        body.calibrate([frame(i) for i in CALIB])
        body._build()
        x = body.head_conv(frame(args.frame).clamp(0.0, 1.0)).contiguous()
        eager = body(x).clone()
    torch.cuda.synchronize()

    # --- capture ---------------------------------------------------------------------------------------------
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            captured = body(x)
    except Exception as exc:                      # a capture that needs a bigger pool, or an allocation it cannot see
        print(json.dumps({"capture": "failed", "error": f"{type(exc).__name__}: {exc}"[:400]}, indent=1))
        return 2
    torch.cuda.synchronize()
    # THE BUFFER AS THE CAPTURE LEFT IT. A capture RECORDS, it does not compute, so this holds the capture pool's
    # uninitialised `torch.empty` - measured 2026-12-08 at 12,441,600 of 12,441,600 codes differing. This probe
    # compared the tensor only AFTER a replay, which is why the trap stayed invisible for two runs of the render.
    diff_before = int(torch.count_nonzero(captured != eager).item())
    graph.replay()
    torch.cuda.synchronize()
    replay = captured.clone()

    n_codes = int(replay.numel())
    n_diff = int(torch.count_nonzero(replay != eager).item())
    max_abs = int((replay.to(torch.int16) - eager.to(torch.int16)).abs().max().item()) if n_diff else 0
    print(json.dumps({"capture": "ok", "codes": n_codes, "codes_differ": n_diff, "max_abs_delta": max_abs,
                      "codes_differ_before_the_first_replay": diff_before}))
    if n_diff and not args.allow_mismatch:
        print("# REFUSING to time a graph that is not bit-exact")
        return 1

    # --- host dispatch: the number the frame budget leaves ----------------------------------------------
    def host_ms(fn) -> float:
        fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(args.iters):
            fn()
        wall = (time.perf_counter() - t0) / args.iters
        torch.cuda.synchronize()
        return wall * 1000.0

    def device_ms(fn) -> float:
        for _ in range(2):
            fn()
        torch.cuda.synchronize()
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record()
        for _ in range(args.iters):
            fn()
        b.record()
        torch.cuda.synchronize()
        return a.elapsed_time(b) / args.iters

    host = {"eager": [], "graph": []}
    dev_ms = {"eager": [], "graph": []}
    for _ in range(args.rounds):
        host["eager"].append(host_ms(lambda: body(x)))
        host["graph"].append(host_ms(lambda: graph.replay()))
        dev_ms["eager"].append(device_ms(lambda: body(x)))
        dev_ms["graph"].append(device_ms(lambda: graph.replay()))

    def med(v):
        return statistics.median(v[1:]) if len(v) > 1 else v[0]

    res = {
        "frame": args.frame, "codes": n_codes, "codes_differ": n_diff,
        "codes_differ_before_the_first_replay": diff_before,
        "host_ms": {k: round(med(v), 4) for k, v in host.items()},
        "device_ms": {k: round(med(v), 4) for k, v in dev_ms.items()},
        "host_saved_ms": round(med(host["eager"]) - med(host["graph"]), 4),
        "all_rounds": {"host": host, "device": dev_ms},
        "note": ("host_ms is the wall the render thread pays per body call (Python + 32 launches); device_ms is the "
                 "GPU work behind it. A dispatch win is a host_ms win with device_ms unchanged."),
    }
    print(json.dumps(res, indent=1))
    if args.out_file:
        os.makedirs(os.path.dirname(args.out_file), exist_ok=True)
        with open(args.out_file, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
