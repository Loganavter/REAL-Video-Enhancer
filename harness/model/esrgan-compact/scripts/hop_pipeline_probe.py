"""Does the hop's tap loop want the software pipeliner? `num_stages` was pinned to 1.

The shipped `hop_padded_kernel` runs `for tap in tl.range(0, 9, num_stages=1)`: load tap t, dot tap t, load tap
t+1 ... i.e. **software pipelining is disabled**. `int8-hop-prefetch.txt` tested two other shapes of "issue loads
early" - a fully unrolled `static_range` (-50.9%) and nine explicit loads held in registers before nine dots
(-101%, 72 KB of registers per CTA) - and both lost; it did NOT test Triton's own pipeliner, which stages the
loads through shared memory with double buffering instead of registers. That is the variant this probe runs.

Arms, over the same zero-haloed buffers (no bounds mask, exactly the shipped layout):
    ns1   the shipped body verbatim (num_stages=1)
    ns2   the same body with num_stages=2
    ns3   the same body with num_stages=3
    ns4   the same body with num_stages=4
Codes are asserted identical to ns1 before any timing is used: the pipeliner may not change the arithmetic.

Usage (under the GPU lock):
    flock -n /var/tmp/opencode/gpu.lock <install-python> harness/model/esrgan-compact/scripts/hop_pipeline_probe.py \
        --rounds 3 --iters 20 --out-file harness/model/esrgan-compact/logs/hop-pipeline/probe.json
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


@triton.jit
def hop_ns(x_ptr, w_ptr, m_next_ptr, shift, w_scale_ptr, bias_ptr, slope_ptr, out_scale_ptr,
           y_ptr, H, W, BLOCK_M: tl.constexpr, C: tl.constexpr, NS: tl.constexpr):
    """The shipped body with the tap loop's pipeline depth as a constexpr."""
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    h = rows // W
    w = rows % W
    lanes = tl.arange(0, C)
    acc = tl.zeros((BLOCK_M, C), dtype=tl.int32)
    for tap in tl.range(0, 9, num_stages=NS):
        dy = tap // 3 - 1
        dx = tap % 3 - 1
        src = ((h + 1 + dy) * (W + 2) + (w + 1 + dx))[:, None] * C + lanes[None, :]
        a = tl.load(x_ptr + src)
        b = tl.load(w_ptr + tap * C * C + lanes[:, None] * C + lanes[None, :])
        acc += tl.dot(a, b, out_dtype=tl.int32)
    v = acc.to(tl.float32) * tl.load(w_scale_ptr + lanes)[None, :] + tl.load(bias_ptr + lanes)[None, :]
    slope = tl.load(slope_ptr + lanes)[None, :]
    v = tl.where(v >= 0, v, v * slope)
    osc = tl.load(out_scale_ptr + lanes)[None, :]
    q = tl.floor(v / osc + 0.5)
    q = tl.minimum(tl.maximum(q, -127.0), 127.0).to(tl.int32)
    q = ((q * tl.load(m_next_ptr + lanes)[None, :]) + (1 << (shift - 1))) >> shift
    q = tl.minimum(tl.maximum(q, -127.0), 127.0)
    dst = ((h + 1) * (W + 2) + (w + 1))[:, None] * C + lanes[None, :]
    tl.store(y_ptr + dst, q.to(tl.int8))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame", type=int, default=169)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--depths", default="1,2,3,4")
    ap.add_argument("--out-file", default="")
    args = ap.parse_args(argv)
    depths = [int(v) for v in args.depths.split(",") if v.strip()]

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
    src_buf = torch.empty((1, H, W, body.feat), device=dev, dtype=torch.int8)
    quantise_nchw_to_nhwc_prelu[qgrid](head, body._s_t1, body._slope_half, src_buf, n_pix, BLOCK=QB,
                                       C=body.feat, num_warps=4)
    src_pad = torch.zeros((H + 2) * (W + 2), body.feat, device=dev, dtype=torch.int8)
    src_pad.view(H + 2, W + 2, body.feat)[1:-1, 1:-1] = src_buf.view(H, W, body.feat)

    L = body._launches[0]
    bm, warps = body.block_m, body.warps
    grid = ((n_pix + bm - 1) // bm,)

    def make_arm(depth, dst):
        if depth == 1:
            def run():
                hop_padded_kernel[grid](src_pad, L["w"], L["mn"], SHIFT, L["vec"], L["bias"], L["slope"],
                                        L["os"], dst, H, W, BLOCK_M=bm, C=body.feat, READ_PADDED=1,
                                        WRITE_PADDED=1, num_warps=warps)
                return dst
        else:
            def run():
                hop_ns[grid](src_pad, L["w"], L["mn"], SHIFT, L["vec"], L["bias"], L["slope"], L["os"],
                             dst, H, W, BLOCK_M=bm, C=body.feat, NS=depth, num_warps=warps)
                return dst
        return run

    kinds = [f"ns{d}" for d in depths]
    outs, arms = {}, {}
    for d, k in zip(depths, kinds):
        outs[k] = torch.zeros_like(src_pad)
        arms[k] = make_arm(d, outs[k])

    ref, codes = None, {}
    for k in kinds:
        arms[k]()
        torch.cuda.synchronize()
        buf = outs[k]
        if ref is None:
            ref = buf.clone()
            codes[k] = 0
        else:
            codes[k] = int((buf != ref).sum().item())
    print("codes differing from ns1:", codes)
    if any(codes.values()):
        print("REFUSING: an arm changed the codes, so its timing is a different computation")
        return 2

    def timeit(fn) -> float:
        for _ in range(3):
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
    res = {"frame": args.frame, "rounds": args.rounds, "iters": args.iters,
           "codes_vs_ns1": codes, "samples_ms": samples, "median_ms": med,
           "vs_ns1": {k: med["ns1"] / v for k, v in med.items()}}
    print(json.dumps(res, indent=1))
    if args.out_file:
        os.makedirs(os.path.dirname(args.out_file), exist_ok=True)
        with open(args.out_file, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
