"""BLOCK_M x warps on the SHIPPED halo kernel: the occupancy family, re-run on the current build.

`int8-hop-occupancy.txt` measured 1.82 ms at BLOCK_M 256/4 warps on the 2026-11-19 kernel with plain masked
buffers; the shipped path now runs BLOCK_M 128/4 over zero-haloed buffers. The audit
(`RESEARCH-hop-speed-2026-12-07.md`) flags that every knob family was closed on the older build, so this re-runs
the cheapest family - the launch shape - on the kernel the product launches.

Arms: (64,4) (128,4) (256,4) (128,8) (256,8) (128,2). Codes are asserted identical to the first arm before any
timing, because a block size must not change the arithmetic.

Usage (under the GPU lock):
    flock -n /var/tmp/opencode/gpu.lock <install-python> harness/model/esrgan-compact/scripts/hop_tile_sweep_probe.py \
        --rounds 3 --iters 20 --out-file harness/model/esrgan-compact/logs/hop-tile-sweep/probe.json
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(_HERE))))
for _p in (_ROOT, os.path.join(_ROOT, "backend"), _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cut_channels_naive import load  # noqa: E402
from tail_int8_emulation import CALIB, CLIP, H, W, decode_yuv10  # noqa: E402

from src.pytorch.Int8Body import Int8Body, QB, SHIFT  # noqa: E402
from src.pytorch.Int8Kernels import hop_padded_kernel, quantise_nchw_to_nhwc_prelu  # noqa: E402
from src.pytorch.TorchUtils import TorchUtils  # noqa: E402

APP = "/home/jorj/Загрузки/REAL-2/REAL-Video-Enhancer-RVE-2.4.2"
MODEL = f"{APP}/custom_models/2x-Futsuu-Anime(1).pth"
ARMS = [(64, 4), (128, 4), (256, 4), (128, 8), (256, 8), (128, 2)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame", type=int, default=169)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--out-file", default="")
    args = ap.parse_args(argv)

    dev = torch.device("cuda", 0)
    tu = TorchUtils(width=W, height=H, device_type="cuda", hdr_mode=True, gpu_id=0, high_bitdepth=True)
    stream = torch.cuda.Stream(device=dev)

    def frame(idx: int) -> torch.Tensor:
        return tu.yuv420p10_to_tensor(decode_yuv10(idx), stream, dev, torch.float16)

    model, _, _ = load(MODEL)
    model = model.eval().cuda().half()
    body = Int8Body(model)
    with torch.no_grad():
        body.calibrate([frame(i) for i in CALIB])
        body._build()
        x = frame(args.frame)
        head = body.head_conv(x.clamp(0.0, 1.0))

    n_pix = H * W
    qgrid = ((n_pix + QB - 1) // QB,)
    codes_buf = torch.empty((1, H, W, body.feat), device=dev, dtype=torch.int8)
    quantise_nchw_to_nhwc_prelu[qgrid](head, body._s_t1, body._slope_half, codes_buf, n_pix, BLOCK=QB,
                                       C=body.feat, num_warps=4)
    src_pad = torch.zeros((H + 2) * (W + 2), body.feat, device=dev, dtype=torch.int8)
    src_pad.view(H + 2, W + 2, body.feat)[1:-1, 1:-1] = codes_buf.view(H, W, body.feat)

    L = body._launches[0]
    C = body.feat

    def make(bm_i: int, warps_i: int, dst):
        grid = ((n_pix + bm_i - 1) // bm_i,)

        def run():
            hop_padded_kernel[grid](src_pad, L["w"], L["mn"], SHIFT, L["vec"], L["bias"], L["slope"],
                                    L["os"], dst, H, W, BLOCK_M=bm_i, C=C, READ_PADDED=1,
                                    WRITE_PADDED=1, num_warps=warps_i)
            return dst
        return run

    kinds = [f"bm{bm}_w{w}" for bm, w in ARMS]
    outs = {k: torch.zeros_like(src_pad) for k in kinds}
    arms = {k: make(bm, w, outs[k]) for (bm, w), k in zip(ARMS, kinds)}

    ref, codes = None, {}
    for k in kinds:
        arms[k]()
        torch.cuda.synchronize()
        if ref is None:
            ref = outs[k].clone()
            codes[k] = 0
        else:
            codes[k] = int((outs[k] != ref).sum().item())
    print("codes differing from the first arm:", codes)
    if any(codes.values()):
        print("REFUSING: an arm changed the codes, so its time is a different computation")
        return 2

    def timeit(fn) -> float:
        for _ in range(2):
            fn()
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record()
        for _ in range(args.iters):
            fn()
        e1.record()
        torch.cuda.synchronize()
        return e0.elapsed_time(e1) / args.iters

    samples = {k: [] for k in kinds}
    for _ in range(args.rounds):
        for k in kinds:
            samples[k].append(timeit(arms[k]))
    med = {k: (statistics.median(v[1:]) if len(v) > 1 else v[0]) for k, v in samples.items()}
    res = {"frame": args.frame, "rounds": args.rounds, "iters": args.iters, "arms": kinds,
           "codes_vs_first": codes, "samples_ms": samples, "median_ms": med,
           "vs_bm64_w4": {k: med[kinds[0]] / v for k, v in med.items()}}
    print(json.dumps(res, indent=1))
    if args.out_file:
        os.makedirs(os.path.dirname(args.out_file), exist_ok=True)
        with open(args.out_file, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
