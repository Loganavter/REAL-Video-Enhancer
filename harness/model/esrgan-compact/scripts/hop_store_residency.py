"""Premise test: does an activation store stay out of DRAM when the band fits in L2?

Why this exists: the hop lane is closed on the kernel and on its schedule (occupancy, row reuse, tap reuse, batching,
persistent CTAs, `num_stages` 2-3, cache policy - every one measured, all negative or flat), and the corpus's own
conclusion is that 0.59 ms of every launch is a dependent gather the SM has too few warps to hide. But one number in the
decomposition is left unexplained as a *choice*: the store-only arm costs **0.485 ms** for 132.7 MB, i.e. 273.6 GB/s,
which is exactly this card's DRAM write roof. If that floor is really DRAM, then the sixteen kernels never need to pay
it - the intermediate activation is 132.7 MB per hop, but ONE BAND of it is small enough to live in the 32 MB L2, and a
band-major schedule (all 16 hops on band b before band b+1, ping-pong buffers) would keep the chain's writes in L2 and
dirty them in place. The corpus has never measured this: `int8-hop-cache.txt` swept eviction/cache-modifier hints *inside
one full-frame launch*, which is a different question.

This probe answers the premise only, with the shipped store pattern and no arithmetic: if a band-sized store does not
beat 274 GB/s, the store floor is not residency-limited and the whole idea is dead before anyone writes the scheduler.

Usage (under the GPU lock):
    flock -n /var/tmp/opencode/gpu.lock <install-python> harness/model/esrgan-compact/scripts/hop_store_residency.py --rounds 3 --iters 10
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys

import torch
import triton
import triton.language as tl

H, W, C = 1080, 1920, 64
BYTES_PER_FRAME = H * W * C                 # 132.7 MB of int8 codes


@triton.jit
def store_only(y_ptr, row0, W, C: tl.constexpr, BLOCK_M: tl.constexpr):
    """The hop's store, with no gathers: the same address pattern and the same 64-byte-per-pixel write."""
    pid = tl.program_id(0)
    rows = row0 + pid * BLOCK_M + tl.arange(0, BLOCK_M)
    lanes = tl.arange(0, C)
    dst = rows[:, None] * C + lanes[None, :]
    tl.store(y_ptr + dst, tl.zeros((BLOCK_M, C), dtype=tl.int8))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--block-m", type=int, default=128)
    ap.add_argument("--out-file", default="harness/model/esrgan-compact/logs/hop-store-residency/report.json")
    args = ap.parse_args(argv)
    dev = torch.device("cuda", 0)
    BM = args.block_m
    rows_total = H * W // W * W                 # 1080*1920 rows
    n_rows = H * W

    full = torch.empty(n_rows * C, dtype=torch.int8, device=dev)
    # a band buffer pair: each holds `band` rows of the same 64-channel codes
    def bands(band_rows):
        return (torch.empty(band_rows * W * C, dtype=torch.int8, device=dev),
                torch.empty(band_rows * W * C, dtype=torch.int8, device=dev))

    def run_full(buf):
        store_only[(n_rows // BM,)](buf, 0, W, C=C, BLOCK_M=BM)

    def make_band_runner(buf, band_rows):
        # n_bands is a count of ROW bands, not of pixels: 1080/64 = 17 launches, not 32 400 (which would measure
        # launch overhead and nothing else)
        n_bands = H // band_rows
        grid = (band_rows * W // BM,)
        def run():
            for _ in range(n_bands):
                store_only[grid](buf, 0, W, C=C, BLOCK_M=BM)   # same band addresses each time: the L2-resident case
        return run, n_bands

    def timed(fn, iters=None):
        iters = iters or args.iters
        fn()
        torch.cuda.synchronize()
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record()
        for _ in range(iters):
            fn()
        b.record()
        torch.cuda.synchronize()
        return a.elapsed_time(b) / iters

    arms = {"full frame (132.7 MB out of a 32 MB L2)": (lambda: run_full(full), 1)}
    for band_rows in (32, 64, 128, 256):
        buf, _ = bands(band_rows)
        runner, n_bands = make_band_runner(buf, band_rows)
        arms[f"band {band_rows} rows x {n_bands} ({band_rows * W * C / 2**20:.1f} MB, L2-resident)"] = (runner, n_bands)

    out = {}
    for name, (fn, n_bands) in arms.items():
        vals = [timed(fn) for _ in range(args.rounds)]
        ms = statistics.median(vals[1:]) if len(vals) > 1 else vals[0]
        gbps = BYTES_PER_FRAME / (ms / 1000.0) / 1e9
        out[name] = {"ms": round(ms, 4), "GB_per_s": round(gbps, 1), "rounds": [round(v, 4) for v in vals],
                     "launches": n_bands}
        print(f"{name:56s} {ms:7.3f} ms  {gbps:7.1f} GB/s  ({n_bands} launches)")

    base = out["full frame (132.7 MB out of a 32 MB L2)"]["GB_per_s"]
    verdict = {k: round(v["GB_per_s"] / base, 2) for k, v in out.items() if k != "full frame (132.7 MB out of a 32 MB L2)"}
    res = {"bytes_written_per_frame": BYTES_PER_FRAME, "block_m": BM, "rounds": args.rounds, "iters": args.iters,
           "arms": out, "speedup_vs_full_frame": verdict,
           "note": ("store-only, no arithmetic: the question is whether a band that fits in L2 writes faster than the "
                    "full frame that does not. A ratio near 1.0 kills the band-major schedule idea before it is built.")}
    print(json.dumps({"speedup_vs_full_frame": verdict}, indent=1))
    if args.out_file:
        os.makedirs(os.path.dirname(args.out_file), exist_ok=True)
        with open(args.out_file, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
