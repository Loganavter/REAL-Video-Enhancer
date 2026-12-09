"""Compile, load, code-check and time the fused two-hop CUDA probe (`hop_fuse2_sass.cu`).

One CUDA launch computes layers k and k+1 for a 128x8 output tile, keeping layer k's codes
(plus their 1-px halo) in 83,200 B of shared memory instead of the 133 MB DRAM round trip.
The reference arm is two shipped Triton hops over the same padded band. Both arms are seeded
from frame 169 of 2x-Futsuu-Anime exactly as `hop_pair_scope_probe.py` seeds them, so the
comparison is on real body codes with the body's own epilogue constants read at launch time.

The codes are compared element-wise BEFORE any timing; a mismatch prints `codes differ: N`
and raises - no time or ratio is reported. Times are 3 rounds x N iterations with CUDA events,
medians of rounds 2+ (the first round is left in the sample set but dropped from the median).

Usage (supervisor's GPU host, under the GPU lock):
    <python> harness/model/esrgan-compact/scripts/hop_fuse2_launch.py --compile-only
    flock -n /var/tmp/opencode/gpu.lock <python> harness/model/esrgan-compact/scripts/hop_fuse2_launch.py --iters 10
    ncu --metrics l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,\
    dram__bytes_read.sum,dram__bytes_write.sum <python> harness/model/esrgan-compact/scripts/hop_fuse2_launch.py --iters 1
"""
from __future__ import annotations

import argparse
import ctypes

import torch
import os
import statistics
import subprocess
import sys

NVCC = "/opt/cuda/bin/nvcc"
CUDA = ctypes.CDLL("libcuda.so.1")
CUDA.cuLaunchKernel.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
                                ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
                                ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
CUDA.cuFuncSetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]

_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(_HERE))
for _p in (ROOT, os.path.join(ROOT, "backend"), _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

SRC = os.path.join(_HERE, "hop_fuse2_sass.cu")
CUBIN = "/tmp/opencode/sass/hop_fuse2.cubin"
C = 64
TILE_W = 128
ROWS = 8
BLOCK = 256
SMEM_BYTES = (ROWS + 2) * (TILE_W + 2) * C          # 83,200 B, opt-in on sm_89
MAX_DYNAMIC_SHARED_SIZE_BYTES = 8                    # CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
APP = "/home/jorj/Загрузки/REAL-2/REAL-Video-Enhancer-RVE-2.4.2"
MODEL = f"{APP}/custom_models/2x-Futsuu-Anime(1).pth"


def check(res: int, what: str) -> None:
    if res != 0:
        raise RuntimeError(f"{what} failed: {res}")


def load_fn(module, name: str):
    fn = ctypes.c_void_p()
    check(CUDA.cuModuleGetFunction(ctypes.byref(fn), module, name.encode()),
          f"cuModuleGetFunction {name}")
    return fn


def launch(fn, values, grid, smem: int = 0) -> None:
    """One cuLaunchKernel; `values` must stay alive for the duration of the call."""
    params = (ctypes.c_void_p * len(values))()
    for i, v in enumerate(values):
        params[i] = ctypes.cast(ctypes.byref(v), ctypes.c_void_p)
    check(CUDA.cuLaunchKernel(fn, grid[0], grid[1], 1, BLOCK, 1, 1, smem, None, params, None),
          "cuLaunchKernel")


def timeit(fn, iters: int) -> float:
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    e0.record()
    for _ in range(iters):
        fn()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / iters


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--compile-only", action="store_true")
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--rows", type=int, default=1080)
    ap.add_argument("--frame", type=int, default=169)
    args = ap.parse_args(argv)
    if args.rows % ROWS or 1920 % TILE_W:
        raise ValueError(f"rows must be a multiple of {ROWS} and W a multiple of {TILE_W}")

    os.makedirs(os.path.dirname(CUBIN), exist_ok=True)
    subprocess.run([NVCC, "-arch=sm_89", "-O3", "-cubin", "-o", CUBIN, SRC], check=True)
    print(f"# compiled {os.path.basename(SRC)} -> {CUBIN} ({SMEM_BYTES} B dynamic smem)")
    if args.compile_only:
        return 0

    import torch
    from cut_channels_naive import load
    from tail_int8_emulation import CALIB, W, decode_yuv10

    from src.pytorch.Int8Body import Int8Body, QB, SHIFT
    from src.pytorch.Int8Kernels import hop_padded_kernel, quantise_nchw_to_nhwc_prelu
    from src.pytorch.torch_utils import TorchUtils

    dev = torch.device("cuda", 0)
    tu = TorchUtils(width=W, height=args.rows, device_type="cuda", hdr_mode=True, gpu_id=0,
                    high_bitdepth=True)
    stream = torch.cuda.Stream(device=dev)

    def frame(idx: int):
        return tu.yuv420p10_to_tensor(decode_yuv10(idx), stream, dev, torch.float16)

    model, _, _ = load(MODEL)
    model = model.eval().cuda().half()
    body = Int8Body(model)
    with torch.no_grad():
        body.calibrate([frame(i) for i in CALIB])
        body._build()
        x = frame(args.frame)
        head = body.head_conv(x.clamp(0.0, 1.0))
    if body.feat != C or body.cpad != C:
        raise RuntimeError(f"probe is pinned to C={C}; model has feat={body.feat}, cpad={body.cpad}")
    if getattr(body, "fold", 0):
        raise RuntimeError("the fused epilogue is the unfolded one; RVE_INT8_FOLD must be off")

    rows, n_pix = args.rows, args.rows * W
    codes = torch.empty((1, rows, W, body.feat), device=dev, dtype=torch.int8)
    qgrid = ((n_pix + QB - 1) // QB,)
    with torch.no_grad():
        quantise_nchw_to_nhwc_prelu[qgrid](head, body._s_t1, body._slope_half, codes, n_pix,
                                           BLOCK=QB, C=body.feat, num_warps=4)
    codes = codes.view(rows, W, C)

    L0, L1 = body._launches[0], body._launches[1]
    bm, warps = body.block_m, body.warps

    # Real body codes in a zero-haloed band, exactly as hop_pair_scope_probe.py seeds them.
    def padded() -> torch.Tensor:
        return torch.zeros((rows + 2) * (W + 2) * C, device=dev, dtype=torch.int8)

    a = padded()
    a.view(rows + 2, W + 2, C)[1:rows + 1, 1:-1] = codes
    b_torch, b_cuda = padded(), padded()
    c_torch, c_fused, c_cuda = padded(), padded(), padded()

    grid_pair = (W // TILE_W, rows // ROWS, 1)
    grid_torch = ((n_pix + bm - 1) // bm,)

    def torch_pair():
        hop_padded_kernel[grid_torch](a, L0["w"], L0["mn"], SHIFT, L0["vec"], L0["bias"],
                                      L0["slope"], L0["os"], b_torch, rows, W, BLOCK_M=bm, C=C,
                                      READ_PADDED=1, WRITE_PADDED=1, num_warps=warps)
        hop_padded_kernel[grid_torch](b_torch, L1["w"], L1["mn"], SHIFT, L1["vec"], L1["bias"],
                                      L1["slope"], L1["os"], c_torch, rows, W, BLOCK_M=bm, C=C,
                                      READ_PADDED=1, WRITE_PADDED=1, num_warps=warps)

    torch.zeros(1, device="cuda")                # establish the context, then share it
    check(CUDA.cuInit(0), "cuInit")
    dev_id = ctypes.c_int()
    check(CUDA.cuDeviceGet(ctypes.byref(dev_id), 0), "cuDeviceGet")
    ctx = ctypes.c_void_p()
    check(CUDA.cuCtxGetCurrent(ctypes.byref(ctx)), "cuCtxGetCurrent")
    blob = open(CUBIN, "rb").read()
    module = ctypes.c_void_p()
    check(CUDA.cuModuleLoadData(ctypes.byref(module), blob), "cuModuleLoadData")
    fused_fn, shipped_fn = load_fn(module, "fuse2_band"), load_fn(module, "hop_pair_shipped")
    # 83,200 B > the default 48 KB: opt in on both entry points (shipped uses 0 at launch).
    for fn in (fused_fn, shipped_fn):
        check(CUDA.cuFuncSetAttribute(fn, MAX_DYNAMIC_SHARED_SIZE_BYTES, SMEM_BYTES),
              "cuFuncSetAttribute MAX_DYNAMIC_SHARED_SIZE_BYTES")

    def ep(l):
        return (l["vec"], l["bias"], l["slope"], l["os"], l["mn"])

    # Argument order is the .cu signature; ctypes.c_void_p / c_int values stay alive in launch().
    def common(out):
        v0, b0, s0, o0, m0 = ep(L0)
        v1, b1, s1, o1, m1 = ep(L1)
        return ([ctypes.c_void_p(a.data_ptr()), ctypes.c_void_p(w0_ptr()), ctypes.c_void_p(w1_ptr()),
                 ctypes.c_void_p(v0.data_ptr()), ctypes.c_void_p(b0.data_ptr()),
                 ctypes.c_void_p(s0.data_ptr()), ctypes.c_void_p(o0.data_ptr()),
                 ctypes.c_void_p(m0.data_ptr()), ctypes.c_void_p(v1.data_ptr()),
                 ctypes.c_void_p(b1.data_ptr()), ctypes.c_void_p(s1.data_ptr()),
                 ctypes.c_void_p(o1.data_ptr()), ctypes.c_void_p(m1.data_ptr()),
                 ctypes.c_int(SHIFT), ctypes.c_int(rows), ctypes.c_int(W)],
                out)

    def w0_ptr() -> int:
        return L0["w"].data_ptr()

    def w1_ptr() -> int:
        return L1["w"].data_ptr()

    def cuda_fused():
        vals, out = common(c_fused)
        values = [vals[0], ctypes.c_void_p(out.data_ptr())] + vals[1:]
        launch(fused_fn, values, grid_pair, SMEM_BYTES)

    def cuda_shipped():
        vals, out = common(c_cuda)
        values = [vals[0], ctypes.c_void_p(b_cuda.data_ptr()), ctypes.c_void_p(out.data_ptr())] + vals[1:]
        launch(shipped_fn, values, grid_pair, 0)

    with torch.no_grad():
        torch_pair()
        cuda_fused()
        cuda_shipped()
    torch.cuda.synchronize()
    diff = int((c_fused != c_torch).sum())
    diff_shipped = int((c_cuda != c_torch).sum())
    diff_pair = int((c_fused != c_cuda).sum())
    print(f"codes differ vs the Triton pair: {diff} (fused), {diff_shipped} (cuda shipped arm)")
    print(f"codes differ fused vs cuda shipped arm: {diff_pair}")
    # The gate is against the Triton pair, and it is strict. An earlier revision gated only the two CUDA
    # arms against EACH OTHER, which let a build whose codes were 90% wrong on both sides time itself: two
    # arms that agree on the wrong arithmetic isolate nothing. The measured consequence is recorded in
    # harness/model/esrgan-compact/pages/int8-hop-fuse2.txt (codes differ 119,263,713 of 132.7 M, 126x slower) - the
    # numbers of a defective build, kept as evidence that the gate is necessary.
    if diff or diff_shipped:
        raise RuntimeError(
            f"codes differ - refusing to report a time: {diff} (fused) / {diff_shipped} (cuda shipped arm) "
            f"against the Triton pair; {diff_pair} between the two CUDA arms")

    samples = {"shipped": [], "fused": []}
    for _ in range(args.rounds):
        with torch.no_grad():
            samples["shipped"].append(timeit(torch_pair, args.iters))
            samples["fused"].append(timeit(cuda_fused, args.iters))
    med = {k: (statistics.median(v[1:]) if len(v) > 1 else v[0]) for k, v in samples.items()}
    print(f"# rounds: {json_rounds(samples)}")
    print(f"two shipped Triton hops: {med['shipped']:.4f} ms")
    print(f"fused pair (one launch): {med['fused']:.4f} ms")
    print(f"ratio shipped/fused: {med['shipped'] / med['fused']:.4f} x")
    return 0


def json_rounds(samples):
    import json
    return json.dumps({k: [round(v, 4) for v in vals] for k, vals in samples.items()})


if __name__ == "__main__":
    raise SystemExit(main())
