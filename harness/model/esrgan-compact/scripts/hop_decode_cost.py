"""What a decompress PASS would cost - the measurement that decides whether the compressed intermediate can be unpacked.

Why this exists: `int8-hop-activation-entropy.txt` shows the intermediate compresses 5.6x, which is worth up to ~0.4 ms
per hop of store traffic. But there are only two ways to spend it: unpack the codes into a full buffer and let the hop read
it as today (a PASS), or make the hop read the compressed form inline (nine taps, so nine decodes). This probe prices the
pass, which needs no kernel-building: read the compressed stream, write the 132.7 MB of codes, and compare with the
0.485 ms the store costs today.

Arms, all writing the same 132,710,400 bytes:
  copy        int8 -> int8 (the floor: no decode at all)
  nibble      packed 4-bit -> int8 through a 16-entry palette (the cheapest possible "palette" decode)
  palette8    3-bit indices -> int8 through an 8-entry per-tile palette

If even `copy` exceeds the store it replaces, a pass is dead and only inline consumption remains.

Usage (under the GPU lock): <install-python> harness/model/esrgan-compact/scripts/hop_decode_cost.py [rounds] [iters]
"""
import json
import statistics
import sys

import torch
import triton
import triton.language as tl

N = 1920 * 1080 * 64          # one hop's codes
BLOCK = 4096


@triton.jit
def copy_kernel(src, dst, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    tl.store(dst + i, tl.load(src + i, mask=m), mask=m)


@triton.jit
def nibble_kernel(packed, pal, dst, n, BLOCK: tl.constexpr):
    """Two codes per byte, expanded through a 16-entry palette - the cheapest decode that still touches every output."""
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    byte = tl.load(packed + (i >> 1), mask=m, other=0)
    idx = tl.where((i & 1) == 0, byte & 15, (byte >> 4) & 15)
    tl.store(dst + i, tl.load(pal + idx, mask=m, other=0), mask=m)


@triton.jit
def palette8_kernel(packed, pal, dst, n, BLOCK: tl.constexpr):
    """Eight 3-bit indices per 3 bytes, through an 8-entry palette - the shape a per-tile palette would take."""
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    word = tl.load(packed + (i // 8) * 3 + ((i % 8) * 3) // 8, mask=m, other=0)
    shift = ((i % 8) * 3) % 8
    idx = (word >> shift) & 7
    tl.store(dst + i, tl.load(pal + idx, mask=m, other=0), mask=m)


def main():
    rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    iters = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    dev = "cuda"
    dst = torch.empty(N, dtype=torch.int8, device=dev)
    src = torch.randint(-127, 127, (N,), dtype=torch.int8, device=dev)
    pal16 = torch.randint(-127, 127, (16,), dtype=torch.int8, device=dev)
    pal8 = torch.randint(-127, 127, (8,), dtype=torch.int8, device=dev)
    packed4 = torch.randint(0, 255, (N // 2,), dtype=torch.uint8, device=dev)
    packed3 = torch.randint(0, 255, (N * 3 // 8,), dtype=torch.uint8, device=dev)
    grid = lambda n: ((n + BLOCK - 1) // BLOCK,)

    arms = {
        "copy int8->int8 (floor)": lambda: copy_kernel[grid(N)](src, dst, N, BLOCK=BLOCK),
        "nibble 4-bit -> int8 (16-entry palette)": lambda: nibble_kernel[grid(N)](packed4, pal16, dst, N, BLOCK=BLOCK),
        "palette8 3-bit -> int8 (8-entry palette)": lambda: palette8_kernel[grid(N)](packed3, pal8, dst, N, BLOCK=BLOCK),
    }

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

    out = {}
    for name, fn in arms.items():
        vals = [timed(fn) for _ in range(rounds)]
        ms = statistics.median(vals[1:]) if len(vals) > 1 else vals[0]
        out[name] = {"ms": round(ms, 4), "GB_per_s_out": round(N / (ms / 1000.0) / 1e9, 1),
                     "rounds": [round(v, 4) for v in vals]}
        print(f"{name:44s} {ms:8.3f} ms  {out[name]['GB_per_s_out']:7.1f} GB/s out")
    res = {"bytes_out": N, "block": BLOCK, "arms": out,
           "note": ("a decompress pass reads the compressed stream and writes all 132.7 MB again; the store it is supposed "
                    "to replace costs 0.485 ms, so any arm at or above that cannot pay for itself")}
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
