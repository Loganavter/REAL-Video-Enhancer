"""Is the hop's 0.59 ms/launch constant the index arithmetic? Test it directly.

`int8-hop-roof.txt` decomposed the hop: store 0.485 ms (95% of its traffic roof), epilogue 0.12 ms, and a
~0.59 ms per-launch constant that does NOT scale with the tap count. Its own conclusion names the untried
lever: with `W` a runtime value every row pays `rows // W` and `rows % W` (two integer divisions per lane
block), plus the address multiply; making `W` a `tl.constexpr` turns those into compile-time shifts, and a
2-D tile (one CTA per row) removes the division altogether because `h` becomes a scalar.

This probe runs four arms over the SAME padded buffers the shipped kernel uses, so no arm carries a bounds
mask and the only difference is how the address is computed:

    shipped     the app's hop_padded_kernel, W runtime (the reference)
    const-W     the same body with W: tl.constexpr
    tile-2d     h = program_id(1), w = program_id(0)*BW + arange(BW), BW constexpr
    tile-2d-cw  tile-2d with W also constexpr

Every arm must produce IDENTICAL codes to the reference - the change is addressing, not arithmetic - and
that is asserted, not assumed.

Usage (under the GPU lock):
    flock -n /var/tmp/opencode/gpu.lock <install-python> harness/model/esrgan-compact/scripts/hop_index_probe.py \
        --rounds 3 --iters 20 --out-file harness/model/esrgan-compact/logs/hop-index/probe.json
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

from src.pytorch.Int8Body import Int8Body, QB, SHIFT  # noqa: E402  (shim -> compact/int8_body)
from src.pytorch.Int8Kernels import hop_padded_kernel, quantise_nchw_to_nhwc_prelu  # noqa: E402
from src.pytorch.TorchUtils import TorchUtils  # noqa: E402

APP = "/home/jorj/Загрузки/REAL-2/REAL-Video-Enhancer-RVE-2.4.2"
MODEL = f"{APP}/custom_models/2x-Futsuu-Anime(1).pth"


@triton.jit
def hop_const_w(x_ptr, w_ptr, m_next_ptr, shift, w_scale_ptr, bias_ptr, slope_ptr, out_scale_ptr,
                y_ptr, H, W: tl.constexpr, BLOCK_M: tl.constexpr, C: tl.constexpr,
                READ_PADDED: tl.constexpr, WRITE_PADDED: tl.constexpr = 1):
    """The shipped body, with W a compile-time constant: `rows // W` and `rows % W` become shifts."""
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    h = rows // W
    w = rows % W
    lanes = tl.arange(0, C)
    acc = tl.zeros((BLOCK_M, C), dtype=tl.int32)
    for tap in tl.range(0, 9, num_stages=1):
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


@triton.jit
def hop_tile2d(x_ptr, w_ptr, m_next_ptr, shift, w_scale_ptr, bias_ptr, slope_ptr, out_scale_ptr,
               y_ptr, H, W: tl.constexpr, BW: tl.constexpr, C: tl.constexpr):
    """One CTA per (row block, width block): `h` is a scalar, so there is no division at all."""
    pid_w = tl.program_id(0)
    h = tl.program_id(1)
    w = pid_w * BW + tl.arange(0, BW)
    lanes = tl.arange(0, C)
    acc = tl.zeros((BW, C), dtype=tl.int32)
    for tap in tl.range(0, 9, num_stages=1):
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
    ap.add_argument("--bw", type=int, default=128, help="tile-2d width block (rows are one per CTA)")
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
    src_buf = torch.empty((1, H, W, body.feat), device=dev, dtype=torch.int8)
    quantise_nchw_to_nhwc_prelu[qgrid](head, body._s_t1, body._slope_half, src_buf, n_pix, BLOCK=QB,
                                       C=body.feat, num_warps=4)

    # The same zero-haloed buffer the shipped path uses: one border zeroing, no masks anywhere.
    src_pad = torch.zeros((H + 2) * (W + 2), body.feat, device=dev, dtype=torch.int8)
    src_pad.view(H + 2, W + 2, body.feat)[1:-1, 1:-1] = src_buf.view(H, W, body.feat)

    L = body._launches[0]
    bm, warps = body.block_m, body.warps
    grid = ((n_pix + bm - 1) // bm,)
    bw = int(args.bw)
    grid2d = ((W + bw - 1) // bw, H)

    def make_arm(kind, dst):
        if kind == "shipped":
            def run():
                hop_padded_kernel[grid](src_pad, L["w"], L["mn"], SHIFT, L["vec"], L["bias"], L["slope"],
                                        L["os"], dst, H, W, BLOCK_M=bm, C=body.feat, READ_PADDED=1,
                                        WRITE_PADDED=1, num_warps=warps)
                return dst
        elif kind == "const-W":
            def run():
                hop_const_w[grid](src_pad, L["w"], L["mn"], SHIFT, L["vec"], L["bias"], L["slope"],
                                  L["os"], dst, H, W, BLOCK_M=bm, C=body.feat, READ_PADDED=1,
                                  num_warps=warps)
                return dst
        elif kind == "tile-2d":
            def run():
                hop_tile2d[grid2d](src_pad, L["w"], L["mn"], SHIFT, L["vec"], L["bias"], L["slope"],
                                   L["os"], dst, H, W, BW=bw, C=body.feat, num_warps=warps)
                return dst
        else:
            raise ValueError(kind)
        return run

    kinds = ("shipped", "const-W", "tile-2d")
    outs, arms = {}, {}
    for kind in kinds:
        outs[kind] = torch.zeros_like(src_pad)
        arms[kind] = make_arm(kind, outs[kind])

    # Correctness gate: identical codes, or the arm changed arithmetic and its timing is not comparable.
    ref, codes = None, {}
    for kind in kinds:
        arms[kind]()
        torch.cuda.synchronize()
        buf = outs[kind]
        if ref is None:
            ref = buf.clone()
        else:
            codes[kind] = int((buf != ref).sum().item())
    print("codes differing from shipped:", codes)
    if any(v for v in codes.values()):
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

    samples = {name: [] for name in arms}
    for r in range(args.rounds):
        for name, fn in arms.items():
            samples[name].append(timeit(fn))

    result = {"frame": args.frame, "bw": bw, "rounds": args.rounds, "iters": args.iters,
              "codes_vs_shipped": codes, "samples_ms": samples,
              "median_ms": {k: statistics.median(v[1:]) if len(v) > 1 else v[0] for k, v in samples.items()}}
    base = result["median_ms"]["shipped"]
    result["vs_shipped"] = {k: base / v for k, v in result["median_ms"].items()}
    print(json.dumps(result, indent=1))
    if args.out_file:
        os.makedirs(os.path.dirname(args.out_file), exist_ok=True)
        with open(args.out_file, "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
