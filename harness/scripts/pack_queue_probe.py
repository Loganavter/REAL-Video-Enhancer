"""What does the shipped pack cost, now that the tail writes the payload itself?

The frame budget (`harness/docs/FRAME-BUDGET.md`, the `pack + queue` row) reads **pack + queue 3.77 ms** against a 1.9-2.4 ms copy
floor for a 12.44 MB 4K yuv420p payload at the measured 6.55 GB/s link. Two nulls already exist for this stage
(`int8-pack-ring.txt`, `frame-pipeline.txt`: a pinned ring buys nothing, a dedicated copy stream buys nothing) but
both were measured 2026-11-19, one day before the int8 tail started writing the payload itself
(`RVE_TAIL_YUV=1`, `backend/src/pytorch/compact/int8_body.py:219`) - at which point the stage stopped being a GPU
YCbCr conversion over 8.3 Mpx and became a plain copy (`backend/src/utils/frame.py:377-379`).

The shipped default takes the pageable blocking path: `RVE_PACK_RING` defaults to "0"
(`backend/src/render_video.py:753`), so `_uses_pooled_output()` is false and `_raw_payload_bytes()` is
`self._tensor.reshape(-1).cpu().numpy()` (`Frame.py:362`) - no pinned slot and no `non_blocking`, i.e. nothing the
scheduler could overlap.

So the question this probe answers is narrow and it does not need the model: **how long does the shipped call take
on a payload of exactly that size, and what do the two alternate mechanisms cost?** Four arms, one tensor of
12,441,600 B (3840x2160 yuv420p at 1.5 bytes/px):

  pageable_cpu       `t.cpu().numpy()`                                  the shipped call
  pinned_sync        `pin.copy_(t, non_blocking=True); synchronize()`   the ring's copy, serialised
  pinned_async_wall  `pin.copy_(t, non_blocking=True)` x N, sync once    does the host return early at all?
  sync_only          `torch.cuda.synchronize()` on an idle stream        the instrument's own floor

`pageable_cpu` is measured with `perf_counter` because a pageable D2H blocks the host inside the call; the pinned
arms report both a wall time and the device-side event elapsed, so an arm that only *looks* fast because the host
ran ahead is visible as wall << device.

Usage (under the GPU lock, one job at a time):

    flock -n /var/tmp/opencode/gpu.lock <app-python> harness/scripts/pack_queue_probe.py \
        --rounds 3 --iters 20 --out-file harness/docs/wsp/verified/logs/pack-queue/probe.json
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

import torch

# 2x upscale from 1920x1080, yuv420p = 1.5 bytes per output pixel.
W_OUT, H_OUT = 3840, 2160
PAYLOAD = W_OUT * H_OUT * 3 // 2
ARMS = ("pageable_cpu", "pinned_sync", "pinned_async_wall", "sync_only")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--out-file", default="")
    args = ap.parse_args(argv)

    dev = torch.device("cuda", 0)
    # non-constant content and a checked stride: a 0-stride expand would make every arm a different computation
    src = torch.arange(PAYLOAD, device=dev, dtype=torch.int32).to(torch.uint8)
    assert src.stride(0) == 1 and src.is_contiguous(), "the payload must be contiguous, as the tail writes it"
    pin = torch.empty(PAYLOAD, dtype=torch.uint8, pin_memory=True)

    def pageable_cpu():
        t0 = time.perf_counter()
        _ = src.cpu().numpy()          # exactly Frame._raw_payload_bytes
        return time.perf_counter() - t0, float("nan")

    def pinned_sync():
        t0 = time.perf_counter()
        pin.copy_(src, non_blocking=True)
        torch.cuda.synchronize()
        return time.perf_counter() - t0, float("nan")

    def pinned_async_wall():
        t0 = time.perf_counter()
        for _ in range(args.iters):
            pin.copy_(src, non_blocking=True)
        wall = time.perf_counter() - t0
        torch.cuda.synchronize()
        return wall / args.iters, float("nan")

    def sync_only():
        t0 = time.perf_counter()
        torch.cuda.synchronize()
        return time.perf_counter() - t0, float("nan")

    arms = {"pageable_cpu": pageable_cpu, "pinned_sync": pinned_sync,
            "pinned_async_wall": pinned_async_wall, "sync_only": sync_only}

    # CONTENT GATE before any timing: a copy arm that returns early and writes nothing would look fastest.
    ref = src.cpu().numpy().tobytes()
    pin.copy_(src, non_blocking=True)
    torch.cuda.synchronize()
    if pin.numpy().tobytes() != ref:
        print("REFUSING: the pinned arm's bytes differ from the pageable arm's - an arm is not copying")
        return 2

    for fn in arms.values():                     # warm-ups: first touch of pageable staging costs extra
        for _ in range(3):
            fn()
    torch.cuda.synchronize()

    # device-side duration of one pinned copy, measured on events so wall/device can be compared
    ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
    ev_samples = []
    for _ in range(args.iters):
        ev0.record()
        pin.copy_(src, non_blocking=True)
        ev1.record()
        torch.cuda.synchronize()
        ev_samples.append(ev0.elapsed_time(ev1))
    ev_med = statistics.median(ev_samples[2:])

    samples = {k: [] for k in ARMS}
    for _ in range(args.rounds):
        for k in ARMS:
            samples[k].append(arms[k]()[0])
    # every arm returns SECONDS; convert once here so the JSON's `_ms` keys are milliseconds
    med_s = {k: (statistics.median(v[1:]) if len(v) > 1 else v[0]) for k, v in samples.items()}
    med = {k: v * 1e3 for k, v in med_s.items()}

    gb = PAYLOAD / 1e9
    res = {
        "payload_bytes": PAYLOAD,
        "payload_mb": round(PAYLOAD / 1e6, 2),
        "rounds": args.rounds, "iters": args.iters,
        "samples_s": samples,
        "median_ms": med,
        "device_event_pinned_copy_ms": ev_med,
        "gb_per_s": {k: gb / (v / 1e3) for k, v in med.items() if v > 0},
        "ratio_vs_pageable": {k: med["pageable_cpu"] / v for k, v in med.items() if v > 0},
        "note": ("pageable_cpu is the shipped call (Frame.py:362, RVE_PACK_RING=0 by default); pinned_* is what the "
                 "ring would do if RVE_PACK_RING=1. The 4K yuv420p payload is 12,441,600 B; the recorded link is "
                 "6.55 GB/s round-trip, so a copy floor of 1.9-2.4 ms corresponds to 5.2-6.5 GB/s one way."),
    }
    print(json.dumps(res, indent=1))
    if args.out_file:
        os.makedirs(os.path.dirname(args.out_file), exist_ok=True)
        with open(args.out_file, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
