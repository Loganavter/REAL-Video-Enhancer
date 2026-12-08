"""The engine baseline the hop lane never had: torch's int8 tensor-core matmul at the hop's arithmetic shape.

Why this exists: a reviewer asked why the hop runs 1.55 ms when this card's DRAM roof for 265.4 MB is 0.92 ms and its
int8 tensor roof for 152.8 GOPS is 0.43 ms. Both those roofs assume the traffic is all DRAM and the arithmetic is all
that runs; the hop is L1/TEX-bound (77% measured in-process by ncu) and its reads hit L2 at 91%. The fair question is
whether a *stock engine* does the same arithmetic faster: 9 matmuls of (2,073,600 x 64) @ (64 x 64) int8 is exactly one
hop's 76.4 GMAC with no gather structure at all.

If `torch._int_mm` lands near the hop's 1.55 ms, the Triton kernel is at the engine's level for this shape and the gap is
the gathers, not Triton. If it is far below, the kernel is leaving arithmetic on the table and CUTLASS is worth a look.

Usage (under the GPU lock): <install-python> int8_mm_baseline.py [rounds] [iters]
"""
import json
import statistics
import sys

import torch

M, K, N = 2_073_600, 64, 64          # one tap of one hop at 1080p
TAPS = 9
GMAC = M * K * N * TAPS / 1e9


def main():
    rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    iters = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    dev = "cuda"
    a = torch.randint(-127, 127, (M, K), dtype=torch.int8, device=dev)
    b = torch.randint(-127, 127, (K, N), dtype=torch.int8, device=dev)

    def one_pass():
        for _ in range(TAPS):
            torch._int_mm(a, b)

    def timed(fn):
        fn()
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record()
        for _ in range(iters):
            fn()
        e1.record()
        torch.cuda.synchronize()
        return e0.elapsed_time(e1) / iters

    vals = [timed(one_pass) for _ in range(rounds)]
    ms = statistics.median(vals[1:]) if len(vals) > 1 else vals[0]
    out = {"shape": {"M": M, "K": K, "N": N, "taps": TAPS}, "GMAC": round(GMAC, 1), "ms": round(ms, 4),
           "TOPS": round(2 * GMAC / (ms / 1000.0) / 1000.0, 1), "rounds": [round(v, 4) for v in vals],
           "note": ("9 int8 matmuls (M x 64 @ 64 x 64) = one hop's arithmetic with no gather structure; compare with the "
                    "hop's 1.55 ms isolated / 1.72 ms in the same session as the band probe.")}
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
