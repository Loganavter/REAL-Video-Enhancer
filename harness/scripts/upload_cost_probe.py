"""Where do the ~2 ms of the input upload go? PCIe, or the ops that follow it?

`UpscaleTorch` measures a per-frame "upload" span (~1.9-2.3 ms in the 2026-12-07 runs) that covers
`Frame.get_frame_tensor()`, and the code it calls is:

    torch.frombuffer(frame, uint8).to(device=device, non_blocking=True)      # 3.11 MB, PAGEABLE source
    .div(255).clamp(0,1).reshape(h,w,3).permute(2,0,1).unsqueeze(0).contiguous().to(fp16)
    sync_stream(stream)

`torch.frombuffer` is pageable, so `non_blocking=True` silently does nothing and the H2D is synchronous - the same
trap the output side had. This probe splits the cost, on the same card and in one session:

  pageable_h2d   the 3.11 MB yuv420p bytes -> device, as shipped
  pinned_h2d     the same transfer from a pinned source, with an explicit sync
  ops_chain      div/clamp/reshape/permute/contiguous/to(fp16) on an already-resident tensor (12.44 MB fp16 out)
  clone          the `self._tensor.clone()` that `get_frame_tensor` adds on every call

Usage (under the GPU lock):
    flock -n /var/tmp/opencode/gpu.lock <app-python> harness/scripts/upload_cost_probe.py --rounds 3 --iters 20
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

import torch

W, H = 1920, 1080
RAW = W * H * 3                # 6,220,800 B: the reader hands over rgb24 (`reshape(h, w, 3)` in frame_to_tensor)
FP16 = 3 * W * H * 2           # 12,441,600 B: what the model actually consumes


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--out-file", default="")
    args = ap.parse_args(argv)

    dev = torch.device("cuda", 0)
    raw = torch.arange(RAW, dtype=torch.int64).to(torch.uint8).numpy().tobytes()   # pageable bytes, as frombuffer gives
    pin = torch.frombuffer(bytearray(raw), dtype=torch.uint8).pin_memory()

    def pageable_h2d():
        t0 = time.perf_counter()
        tens = torch.frombuffer(raw, dtype=torch.uint8).to(device=dev, non_blocking=True)
        torch.cuda.synchronize()
        return time.perf_counter() - t0

    def pinned_h2d():
        t0 = time.perf_counter()
        tens = pin.to(device=dev, non_blocking=True)
        torch.cuda.synchronize()
        return time.perf_counter() - t0

    resident = torch.frombuffer(raw, dtype=torch.uint8).to(device=dev)

    def ops_chain():
        t0 = time.perf_counter()
        out = (resident.to(torch.float32).div(255.0).clamp(0.0, 1.0)
               .reshape(H, W, 3).permute(2, 0, 1).unsqueeze(0).contiguous().to(torch.float16))
        torch.cuda.synchronize()
        return time.perf_counter() - t0

    def clone_arm():
        t0 = time.perf_counter()
        _ = resident.to(torch.float16).unsqueeze(0).unsqueeze(0).contiguous().clone()
        torch.cuda.synchronize()
        return time.perf_counter() - t0

    arms = {"pageable_h2d": pageable_h2d, "pinned_h2d": pinned_h2d,
            "ops_chain": ops_chain, "clone": clone_arm}
    for fn in arms.values():
        for _ in range(3):
            fn()
    torch.cuda.synchronize()

    samples = {k: [] for k in arms}
    for _ in range(args.rounds):
        for k, fn in arms.items():
            samples[k].append(fn())
    med = {k: (statistics.median(v[1:]) if len(v) > 1 else v[0]) * 1000.0 for k, v in samples.items()}

    res = {"payload_bytes": RAW, "tensor_bytes": FP16, "rounds": args.rounds, "iters": args.iters,
           "median_ms": {k: round(v, 4) for k, v in med.items()},
           "all_rounds_ms": {k: [round(x * 1000.0, 4) for x in v] for k, v in samples.items()},
           "link_floor_ms_at_6_55GBs": round(RAW / 6.55e9 * 1000.0, 3)}
    print(json.dumps(res, indent=1))
    if args.out_file:
        os.makedirs(os.path.dirname(args.out_file), exist_ok=True)
        with open(args.out_file, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
