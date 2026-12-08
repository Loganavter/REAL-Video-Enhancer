"""How much would a layer pair gain if its intermediate stayed in L2? Measure it with the SHIPPED kernel.

A fused two-hop kernel would compute layer k for a band with a 1-px halo and run layer k+1 from that band, so
the intermediate never makes a full 133 MB round trip to DRAM. Before writing that kernel, this probe measures
the prize with no new kernel: run the SAME pair of shipped hops over the whole frame (1080 rows) and over
horizontal scopes of 540 / 270 / 135 rows, and compare the per-row cost.

Why a smaller H is the same mechanism: the intermediate per scope is H x 1920 x 64 B, so at 135 rows it is
16.6 MB - inside the 32 MiB L2 - while the full frame's 133 MB streams through DRAM. Each scope carries its own
1-px halo rows, so the border arithmetic differs by 2/H (1.5% at H=135), which the report prints rather than
hides. This is a TIMING ceiling, not a correctness test: the fused kernel will be validated by codes.

Usage (under the GPU lock):
    flock -n /var/tmp/opencode/gpu.lock <install-python> harness/model/esrgan-compact/scripts/hop_pair_scope_probe.py \
        --rounds 3 --iters 10 --out-file harness/model/esrgan-compact/logs/hop-pair-scope/probe.json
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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame", type=int, default=169)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--scopes", default="1080,540,270,135")
    ap.add_argument("--out-file", default="")
    args = ap.parse_args(argv)
    scopes = [int(v) for v in args.scopes.split(",") if v.strip()]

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
    codes = torch.empty((1, H, W, body.feat), device=dev, dtype=torch.int8)
    quantise_nchw_to_nhwc_prelu[qgrid](head, body._s_t1, body._slope_half, codes, n_pix, BLOCK=QB,
                                       C=body.feat, num_warps=4)
    codes = codes.view(H, W, body.feat)

    L0, L1 = body._launches[0], body._launches[1]
    bm, warps, C = body.block_m, body.warps, body.feat

    def padded(rows: int) -> torch.Tensor:
        return torch.zeros((rows + 2) * (W + 2) * C, device=dev, dtype=torch.int8)

    def run_scope(rows: int):
        """Two hops over a band of `rows` output rows, each with its own 1-px halo (its own padded buffer)."""
        a = padded(rows)
        b = padded(rows)
        c = padded(rows)
        # seed the first band from the codes: scope's rows start at 0 and the halo row above is zero
        a.view(rows + 2, W + 2, C)[1:rows + 1, 1:-1] = codes[:rows]
        n = rows * W
        grid = ((n + bm - 1) // bm,)

        def step():
            hop_padded_kernel[grid](a, L0["w"], L0["mn"], SHIFT, L0["vec"], L0["bias"], L0["slope"],
                                    L0["os"], b, rows, W, BLOCK_M=bm, C=C, READ_PADDED=1,
                                    WRITE_PADDED=1, num_warps=warps)
            hop_padded_kernel[grid](b, L1["w"], L1["mn"], SHIFT, L1["vec"], L1["bias"], L1["slope"],
                                    L1["os"], c, rows, W, BLOCK_M=bm, C=C, READ_PADDED=1,
                                    WRITE_PADDED=1, num_warps=warps)
            return c
        return step, 2 * n

    steps, cells = {}, {}
    for rows in scopes:
        steps[rows], cells[rows] = run_scope(rows)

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

    samples = {rows: [] for rows in scopes}
    for _ in range(args.rounds):
        for rows in scopes:
            samples[rows].append(timeit(steps[rows]))

    res = {"frame": args.frame, "rounds": args.rounds, "iters": args.iters, "scopes": scopes,
           "samples_ms": samples,
           "median_ms": {rows: (statistics.median(v[1:]) if len(v) > 1 else v[0]) for rows, v in samples.items()}}
    # normalise to a per-frame cost so scopes are comparable: a frame is 1080 rows
    res["ms_per_frame_equiv"] = {r: res["median_ms"][r] * (H / r) for r in scopes}
    base = res["ms_per_frame_equiv"][scopes[0]]
    res["vs_full"] = {r: base / res["ms_per_frame_equiv"][r] for r in scopes}
    print(json.dumps(res, indent=1))
    if args.out_file:
        os.makedirs(os.path.dirname(args.out_file), exist_ok=True)
        with open(args.out_file, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
