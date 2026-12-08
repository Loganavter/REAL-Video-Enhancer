"""Six unexplored levers, measured: L2 persistence window (1), payload store pollution (2), head-input persistence (6).

Why: `int8-hop-unexplored-levers.txt` lists six things the lane never touched. Three of them are one probe: run the
shipped sixteen-hop chain and vary what the L2 is told to do, and whether a payload-sized write competes with it.

Arms, interleaved, same session (the machine drifts 1.6x inside a session, so nothing is compared across runs):
  base        the shipped chain
  win         persisting window over one 120 MB intermediate buffer, reserve 22 MB, hitRatio 22/120
  pay         base + a 12.44 MB payload-sized store after every hop (does the payload evict the intermediate?)
  win+pay     both

Usage (under the GPU lock):
  <install-python> harness/model/esrgan-compact/scripts/hop_l2_probe.py [rounds] [iters]
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import statistics
import subprocess
import sys

import torch
import triton
import triton.language as tl

APP = "/home/jorj/Загрузки/REAL-2/REAL-Video-Enhancer-RVE-2.4.2"
MODEL = f"{APP}/custom_models/2x-Futsuu-Anime(1).pth"
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(_HERE))))
for _p in (_ROOT, os.path.join(_ROOT, "backend"), _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cut_channels_naive import load  # noqa: E402
from tail_int8_emulation import CALIB, H, W, decode_yuv10  # noqa: E402

from src.pytorch.Int8Body import Int8Body, SHIFT  # noqa: E402
from src.pytorch.Int8Kernels import hop_padded_kernel  # noqa: E402
from src.pytorch.TorchUtils import TorchUtils  # noqa: E402

RECEPTIVE = 16
PAYLOAD = 12441600          # a 4K yuv420p payload, what the tail writes per frame


@triton.jit
def store_only(dst, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(dst + i, tl.zeros((BLOCK,), dtype=tl.int8), mask=i < n)


def sm_clock():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=clocks.current.sm", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.strip()
        return int(out.splitlines()[0])
    except Exception:
        return -1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--out-file", default="harness/model/esrgan-compact/logs/hop-levers/l2.json")
    args = ap.parse_args(argv)

    so = os.path.join(_HERE, "l2_persist.so")
    l2 = ctypes.CDLL(os.path.join("harness/model/esrgan-compact/logs/hop-entropy", "l2_persist.so")) \
        if os.path.exists("harness/model/esrgan-compact/logs/hop-entropy/l2_persist.so") else None
    if l2 is not None:
        l2.l2_set_limit.argtypes = [ctypes.c_size_t]
        l2.l2_set_window.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_float]
        max_persist, max_window = l2.l2_max_persist(), l2.l2_max_window()
    else:
        max_persist = max_window = 0

    dev = torch.device("cuda", 0)
    tu = TorchUtils(width=W, height=H, device_type="cuda", hdr_mode=True, gpu_id=0, high_bitdepth=True)
    stream = torch.cuda.Stream(device=dev)
    model, _, _ = load(MODEL)
    model = model.eval().cuda().half()
    body = Int8Body(model)
    with torch.no_grad():
        body.calibrate([tu.yuv420p10_to_tensor(decode_yuv10(i), stream, dev, torch.float16) for i in CALIB])
        body._build()
        x = tu.yuv420p10_to_tensor(decode_yuv10(169), stream, dev, torch.float16)
        body(x)
    torch.cuda.synchronize()

    codes = body._buf.reshape(-1)
    cpad, BM, warps, fold = body.cpad, body.block_m, body.warps, body.fold
    launches = body._launches
    padsz = (H + 2) * (W + 2) * cpad
    a, b, c = (torch.zeros(padsz, dtype=torch.int8, device=dev) for _ in range(3))
    out_full = torch.empty(H * W * cpad, dtype=torch.int8, device=dev)
    pay = torch.empty(PAYLOAD, dtype=torch.int8, device=dev)
    grid = (H * W // BM,)
    pay_grid = ((PAYLOAD + 4095) // 4096,)

    def chain(payload: int = 0):   # 0 = none, 1 = after every hop, 2 = once at the end (the app's actual case)
        src = codes
        for k, launch in enumerate(launches):
            if k == 0:
                dst, rp, wp = a, 0, 1
            elif k == len(launches) - 1:
                dst, rp, wp = out_full, 1, 0
            else:
                dst, rp, wp = (a, b, c)[k % 3], 1, 1
            hop_padded_kernel[grid](src, launch["w"], launch["mn"], SHIFT, launch["vec"], launch["bias"],
                                    launch["slope"], launch["os"], dst, H, W, BLOCK_M=BM, C=cpad,
                                    READ_PADDED=rp, WRITE_PADDED=wp, FOLD=fold, num_warps=warps)
            src = dst
            if payload == 1:
                store_only[pay_grid](pay, PAYLOAD, BLOCK=4096)
        if payload == 2:
            store_only[pay_grid](pay, PAYLOAD, BLOCK=4096)

    def timed(fn):
        fn()
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record()
        for _ in range(args.iters):
            fn()
        e1.record()
        torch.cuda.synchronize()
        return e0.elapsed_time(e1) / args.iters

    arms = {
        "base": lambda: chain(0),
        "win": lambda: chain(0),
        "pay16": lambda: chain(1),
        "pay1": lambda: chain(2),
        "win+pay16": lambda: chain(1),
    }
    res = {"card": {"persistingL2CacheMaxSize_MB": max_persist >> 20, "accessPolicyMaxWindowSize_MB": max_window >> 20},
           "arms": {}, "rounds": args.rounds, "iters": args.iters, "clock_mhz_per_round": []}
    vals = {k: [] for k in arms}
    for r in range(args.rounds):
        for name, fn in arms.items():
            if l2 is not None:
                if name.startswith("win"):
                    l2.l2_set_limit(int(max_persist))
                    n = min(max_window, padsz - 1)
                    l2.l2_set_window(ctypes.c_void_p(a.data_ptr()), n, float(max_persist) / float(n))
                else:
                    l2.l2_clear_window()
                    l2.l2_set_limit(0)
            vals[name].append(timed(fn))
        res["clock_mhz_per_round"].append(sm_clock())
        print(json.dumps({"round": r + 1, **{k: round(v[-1], 3) for k, v in vals.items()},
                          "clock_mhz": res["clock_mhz_per_round"][-1]}))
    if l2 is not None:
        l2.l2_clear_window()
        l2.l2_set_limit(0)

    base = statistics.median(vals["base"][1:]) if len(vals["base"]) > 1 else vals["base"][0]
    for k, v in vals.items():
        m = statistics.median(v[1:]) if len(v) > 1 else v[0]
        res["arms"][k] = {"ms": round(m, 3), "vs_base": round(m / base, 4), "rounds": [round(t, 3) for t in v]}
    print(json.dumps({"summary": {k: v["vs_base"] for k, v in res["arms"].items()},
                      "clocks": res["clock_mhz_per_round"]}, indent=1))
    if args.out_file:
        os.makedirs(os.path.dirname(args.out_file), exist_ok=True)
        with open(args.out_file, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
