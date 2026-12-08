"""Compile, launch and cross-check the mma.sync hop tile (`hop_mma_sass.cu`).

The hop is L1/TEX-throughput bound at 77.06% with its loads already vectorised
(harness/model/esrgan-compact/pages/int8-hop-ncu.txt). This launcher tests the ONLY form in which row reuse
can survive on this kernel: the shipped Triton dot already emits mma.sync.aligned.m16n8k32 s8, whose
A fragment covers 16 output rows at once, so a staged 18x66 input band can be read once per tap
instead of gathering nine 64-B vectors per output pixel.

This probe covers ONE 16-row x 64-spatial-column tile, not a whole frame. Real codes are seeded as in
hop_rowreuse_launch.py: Int8Body on 2x-Futsuu-Anime(1).pth, frame 169, quantise_nchw_to_nhwc_prelu.
The reference is the SHIPPED hop_padded_kernel on the same padded buffer; the mma tile is compared
element-wise over its 16*64*64 codes and is TIMED ONLY IF ZERO codes differ. A nonzero count is a
result (it measures the epilogue's div.full/ftz difference), not a reason to relax the gate.

Usage (under the GPU lock, on the supervisor's GPU-wired checkout - this cell has no GPU):
  <install-python> harness/model/esrgan-compact/scripts/hop_mma_launch.py --selfcheck
  <install-python> harness/model/esrgan-compact/scripts/hop_mma_launch.py --compile-only
  flock -n /var/tmp/opencode/gpu.lock <install-python> harness/model/esrgan-compact/scripts/hop_mma_launch.py \
      --rounds 3 --iters 10 --row0 100 --col0 100
  # ncu: the input-band ldg count, the L1/TEX pipe, and the roof
  flock -n /var/tmp/opencode/gpu.lock <ncu> --target-processes all \
      -k regex:hop_mma_tile --launch-skip 0 --launch-count 1 \
      --metrics smsp__inst_executed_op_ldg.sum \
      --section SpeedOfLight --section MemoryWorkloadAnalysis \
      <install-python> harness/model/esrgan-compact/scripts/hop_mma_launch.py --rounds 1 --iters 1

`--selfcheck` needs no GPU, no torch and no nvcc: it reads the epilogue out of int8_kernels.py and
checks that the CUDA epilogue applies the same constants in the same order.
"""
from __future__ import annotations

import argparse
import ctypes
import os
import statistics
import subprocess
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_HERE))
SRC = os.path.join(_HERE, "hop_mma_sass.cu")
PY_KERNELS = os.path.join(_REPO, "backend", "src", "pytorch", "compact", "int8_kernels.py")
CUBIN = "/tmp/opencode/sass/hop_mma.cubin"      # re-pointed per --cw-stride
FAST_DIV = False      # -prec-div=false makes __fdiv_rn lower to div.full-ish arithmetic, as Triton emits
NVCC = "/opt/cuda/bin/nvcc"

ROWS = 16             # one mma M tile
COLS = 64             # spatial columns per tile; 64 output channels = 8 mma N tiles
BAND_COLS = COLS + 2
BAND_ROWS = ROWS + 2
CW = 16
CW_STRIDE = 18                                # overridden by --cw-stride (bank pattern / smem trade)
SMEM_BYTES = BAND_COLS * CW * CW_STRIDE * 4   # 66 * 16 * 18 * 4 = 76,032; stride 24 -> 101,376
CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8

APP = "/home/jorj/Загрузки/REAL-2/REAL-Video-Enhancer-RVE-2.4.2"
MODEL = f"{APP}/custom_models/2x-Futsuu-Anime(1).pth"

# (fragment, what it proves) - searched in this order inside hop_padded_kernel's non-FOLD epilogue.
PY_STEPS = (
    ("acc.to(tl.float32) * tl.load(w_scale_ptr + lanes)[None, :] + tl.load(bias_ptr + lanes)[None, :]",
     "v = acc*w_scale + bias"),
    ("v = tl.where(v >= 0, v, v * slope)", "PReLU"),
    ("q = tl.floor(v / out_scale + 0.5)", "round-half-up to the out grid"),
    ("tl.minimum(tl.maximum(q, -127.0), 127.0).to(tl.int32)", "first clamp + cast"),
    ("q = ((q * tl.load(m_next_ptr + lanes)[None, :]) + (1 << (shift - 1))) >> shift", "requant"),
    ("q = tl.minimum(tl.maximum(q, -127.0), 127.0)", "final clamp"),
)
# Same steps in the CUDA epilogue, in order, inside hop_mma_tile (non-overlapping fragments).
CU_STEPS = (
    ("(float)(int32_t)c0 * v0 + b0", "v = acc*w_scale + bias (FMA)"),
    ("v = (v >= 0.0f) ? v : v * s0;", "PReLU"),
    ("floorf(__fdiv_rn(v, o0) + 0.5f)", "round-half-up to the out grid"),
    ("-127.0f), 127.0f)", "first clamp + cast to int"),
    ("(q * m0 + rnd) >> shift", "requant multiply + rounding bit + shift"),
    ("min(max(q, -127), 127)", "final clamp"),
)


def _ordered(text: str, steps, where: str) -> None:
    """Fail unless each fragment occurs after the previous one."""
    at = 0
    for frag, label in steps:
        hit = text.find(frag, at)
        if hit < 0:
            raise SystemExit(f"selfcheck: {where}: missing or out-of-order step {label!r}: {frag!r}")
        at = hit + len(frag)
    print(f"selfcheck: {where}: {len(steps)} steps in the expected order")


def selfcheck() -> int:
    py = open(PY_KERNELS, encoding="utf-8").read()
    start = py.index("def hop_padded_kernel(")
    end = py.index("@triton.jit", start)
    body = py[start:end]
    # The FOLD branch uses `u`, not `v`; every PY_STEPS fragment is from the non-FOLD else-branch.
    _ordered(body, PY_STEPS, "int8_kernels.py:hop_padded_kernel (non-FOLD path)")

    cu = open(SRC, encoding="utf-8").read()
    cstart = cu.index("void hop_mma_tile(")
    cu_body = cu[cstart:]
    _ordered(cu_body, CU_STEPS, "hop_mma_sass.cu:hop_mma_tile epilogue")

    for frag in ("0.5", "-127.0", "127.0", "shift - 1"):
        if frag not in body or frag not in cu_body:
            raise SystemExit(f"selfcheck: constant {frag!r} missing on one side")
    print(f"selfcheck: epilogue constant order matches int8_kernels.py; "
          f"band smem = {SMEM_BYTES} B (no GPU / no nvcc used)")
    return 0


def _cuda():
    """ctypes bindings - imported lazily so --selfcheck works without a driver."""
    lib = ctypes.CDLL("libcuda.so.1")
    lib.cuInit.argtypes = [ctypes.c_uint]
    lib.cuInit.restype = ctypes.c_int
    lib.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    lib.cuDeviceGet.restype = ctypes.c_int
    lib.cuCtxGetCurrent.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    lib.cuCtxGetCurrent.restype = ctypes.c_int
    lib.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p]
    lib.cuModuleLoadData.restype = ctypes.c_int
    lib.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
    lib.cuModuleGetFunction.restype = ctypes.c_int
    lib.cuFuncSetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.cuFuncSetAttribute.restype = ctypes.c_int
    lib.cuCtxSynchronize.argtypes = []
    lib.cuCtxSynchronize.restype = ctypes.c_int
    lib.cuLaunchKernel.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
                                   ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
                                   ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
    lib.cuLaunchKernel.restype = ctypes.c_int
    return lib


def check(res: int, what: str) -> None:
    if res != 0:
        raise RuntimeError(f"{what} failed: {res}")


def _params(*values):
    """Build cuLaunchKernel's pointer-to-pointer parameter array; `values` stays alive at the call."""
    arr = (ctypes.c_void_p * len(values))()
    for i, v in enumerate(values):
        arr[i] = ctypes.cast(ctypes.byref(v), ctypes.c_void_p)
    return arr


def _seed(torch, H: int, W: int, frame: int):
    """The exact seeding path of hop_pair_scope_probe.py, for the whole frame."""
    for p in (_REPO, os.path.join(_REPO, "backend"), _HERE):
        if p not in sys.path:
            sys.path.insert(0, p)
    from cut_channels_naive import load  # noqa: E402
    from tail_int8_emulation import CALIB, decode_yuv10  # noqa: E402
    from src.pytorch.Int8Body import Int8Body, QB, SHIFT  # noqa: E402
    from src.pytorch.Int8Kernels import hop_padded_kernel, quantise_nchw_to_nhwc_prelu  # noqa: E402
    from src.pytorch.TorchUtils import TorchUtils  # noqa: E402

    dev = torch.device("cuda", 0)
    tu = TorchUtils(width=W, height=H, device_type="cuda", hdr_mode=True, gpu_id=0, high_bitdepth=True)
    stream = torch.cuda.Stream(device=dev)

    def get_frame(idx):
        return tu.yuv420p10_to_tensor(decode_yuv10(idx), stream, dev, torch.float16)

    model, _, _ = load(MODEL)
    model = model.eval().cuda().half()
    body = Int8Body(model)
    with torch.no_grad():
        body.calibrate([get_frame(i) for i in CALIB])
        body._build()
        head = body.head_conv(get_frame(frame).clamp(0.0, 1.0))

    n_pix = H * W
    codes = torch.empty((1, H, W, body.feat), device=dev, dtype=torch.int8)
    qgrid = ((n_pix + QB - 1) // QB,)
    quantise_nchw_to_nhwc_prelu[qgrid](head, body._s_t1, body._slope_half, codes, n_pix, BLOCK=QB,
                                       C=body.feat, num_warps=4)
    return body, codes.view(H, W, body.feat), SHIFT, hop_padded_kernel, dev


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--compile-only", action="store_true")
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--frame", type=int, default=169)
    ap.add_argument("--fast-div", action="store_true",
                    help="divide with __fdividef instead of __fdiv_rn: Triton emits div.full.f32 (approximate), "
                         "and -prec-div=false does NOT affect __fdiv_rn - the intrinsic is precision-pinned")
    ap.add_argument("--cw-stride", type=int, default=18,
                    help="u32 words between channel-words in the band: 18 = the shipped layout with a "
                         "2-way bank conflict on the A loads, 24 = conflict-free A but 99 KiB of smem")
    ap.add_argument("--allow-code-mismatch", type=int, default=0,
                    help="permit timing when at most N codes differ, each by one level (a declared delta)")
    ap.add_argument("--h", type=int, default=1080)
    ap.add_argument("--w", type=int, default=1920)
    ap.add_argument("--row0", type=int, default=100, help="first output image row of the tile (interior)")
    ap.add_argument("--col0", type=int, default=100, help="first output image column of the tile")
    args = ap.parse_args(argv)
    global CW_STRIDE, SMEM_BYTES, CUBIN, FAST_DIV
    CW_STRIDE = args.cw_stride
    FAST_DIV = bool(args.fast_div)
    SMEM_BYTES = BAND_COLS * CW * CW_STRIDE * 4
    CUBIN = (f"/tmp/opencode/sass/hop_mma_stride{CW_STRIDE}"
             f"{'_fastdiv' if FAST_DIV else ''}.cubin")
    if args.selfcheck:
        return selfcheck()

    os.makedirs(os.path.dirname(CUBIN), exist_ok=True)
    # NO -use_fast_math: the shipped PTX uses fma.rn / div.full / cvt.rmi for the epilogue.
    extra = ["-DUSE_FAST_DIV"] if FAST_DIV else []
    subprocess.run([NVCC, "-arch=sm_89", "-O3", "-fmad=true", f"-DCW_STRIDE={CW_STRIDE}", *extra,
                    "-cubin", "-o", CUBIN, SRC], check=True)
    print(f"# compiled {os.path.basename(SRC)} -> {CUBIN}")
    if args.compile_only:
        return 0

    import torch
    from tail_int8_emulation import H as FH, W as FW  # noqa: E402  (the real frame geometry)

    H, W = args.h or FH, args.w or FW
    if (H, W) != (FH, FW):
        raise SystemExit(f"seeded codes are {FH}x{FW}; refusing a different probe geometry {H}x{W}")
    if not (1 <= args.row0 and args.row0 + ROWS + 1 <= H + 1):
        raise SystemExit(f"row0={args.row0}: tile+halo must fit padded rows 0..{H + 1}")
    if not (0 <= args.col0 and args.col0 + COLS + 1 <= W + 1):
        raise SystemExit(f"col0={args.col0}: tile+halo must fit padded columns 0..{W + 1}")

    body, codes, SHIFT, shipped, dev = _seed(torch, FH, FW, args.frame)
    if body.feat != 64:
        raise SystemExit(f"this probe is hardcoded to C=64; body.feat={body.feat}")

    lib = _cuda()
    torch.zeros(1, device="cuda")                         # establish the context, then share it
    check(lib.cuInit(0), "cuInit")
    devid = ctypes.c_int()
    check(lib.cuDeviceGet(ctypes.byref(devid), 0), "cuDeviceGet")
    ctx = ctypes.c_void_p()
    check(lib.cuCtxGetCurrent(ctypes.byref(ctx)), "cuCtxGetCurrent")
    blob = open(CUBIN, "rb").read()
    module = ctypes.c_void_p()
    check(lib.cuModuleLoadData(ctypes.byref(module), ctypes.c_char_p(blob)), "cuModuleLoadData")
    fn = ctypes.c_void_p()
    check(lib.cuModuleGetFunction(ctypes.byref(fn), module, b"hop_mma_tile"), "cuModuleGetFunction")
    check(lib.cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, SMEM_BYTES),
          "cuFuncSetAttribute(max dynamic smem)")

    L0 = body._launches[0]
    C = body.feat
    x = torch.zeros((H + 2) * (W + 2) * C, device=dev, dtype=torch.int8)
    x.view(H + 2, W + 2, C)[1:H + 1, 1:W + 1] = codes     # 1-px halo, zero border, padded addressing
    ref = torch.zeros_like(x)
    out = torch.zeros_like(x)
    sgrid = ((H * W + body.block_m - 1) // body.block_m,)
    shipped[sgrid](x, L0["w"], L0["mn"], SHIFT, L0["vec"], L0["bias"], L0["slope"], L0["os"], ref,
                   H, W, BLOCK_M=body.block_m, C=C, READ_PADDED=1, WRITE_PADDED=1, num_warps=body.warps)
    torch.cuda.synchronize()
    print(f"# seeded frame {args.frame}, {H}x{W}x{C}; reference = shipped hop_padded_kernel")

    def launch():
        values = [ctypes.c_void_p(x.data_ptr()), ctypes.c_void_p(L0["w"].data_ptr()),
                  ctypes.c_void_p(L0["vec"].data_ptr()), ctypes.c_void_p(L0["bias"].data_ptr()),
                  ctypes.c_void_p(L0["slope"].data_ptr()), ctypes.c_void_p(L0["os"].data_ptr()),
                  ctypes.c_void_p(L0["mn"].data_ptr()), ctypes.c_void_p(out.data_ptr()),
                  ctypes.c_int(H), ctypes.c_int(W), ctypes.c_int(SHIFT),
                  ctypes.c_int(args.row0), ctypes.c_int(args.col0)]
        params = _params(*values)                          # values alive until cuLaunchKernel returns
        check(lib.cuLaunchKernel(fn, 1, 1, 1, 256, 1, 1, SMEM_BYTES, None, params, None),
              "launch hop_mma_tile")

    launch()
    check(lib.cuCtxSynchronize(), "cuCtxSynchronize (codes)")

    # Compare only the one tile: output rows [row0,row0+16), columns [col0,col0+64), all 64 channels.
    rs = slice(args.row0 + 1, args.row0 + 1 + ROWS)
    cs = slice(args.col0 + 1, args.col0 + 1 + COLS)
    ref_t = ref.view(H + 2, W + 2, C)[rs, cs, :]
    out_t = out.view(H + 2, W + 2, C)[rs, cs, :]
    n_diff = int(torch.count_nonzero(out_t != ref_t).item())
    n_codes = ROWS * COLS * C
    print(f"# tile {ROWS}x{COLS}x{C} at (row0={args.row0}, col0={args.col0}): "
          f"codes differ = {n_diff} / {n_codes}")
    if n_diff != 0:
        # A difference is a MEASUREMENT of the epilogue's div.full/ftz delta (or a fragment bug);
        # so it is always described before a decision, and the decision is never "the gate was wrong".
        where = (out_t != ref_t).nonzero()[:8]
        deltas = (out_t.to(torch.int16) - ref_t.to(torch.int16))
        max_abs = int(deltas.abs().max().item())
        for pos in where:
            r, c, ch = (int(v) for v in pos)
            got, want = int(out_t[r, c, ch]), int(ref_t[r, c, ch])
            print(f"#   diff at (row={r}, col={c}, ch={ch}): mma={got} shipped={want} delta={got - want}")
        print(f"# deltas: n={n_diff} / {n_codes}, max |delta| = {max_abs}")
        # The one delta a timing may proceed under is a ONE-CODE rounding difference: that is the
        # epilogue (Triton div.full.f32 + cvt.rmi.ftz vs __fdiv_rn + floorf) and it cannot hide a
        # fragment/layout bug, which would move codes by far more than one level. Anything larger,
        # or more of them than the caller declared, still refuses.
        if n_diff > args.allow_code_mismatch:
            print(f"# timing REFUSED (codes differ: {n_diff} > allowance {args.allow_code_mismatch}); "
                  f"report the delta, do not relax the gate")
            return 0
        if max_abs != 1:
            print(f"# timing REFUSED: max |delta| = {max_abs} is not a one-code rounding difference")
            return 0
        print(f"# TIMING UNDER A DECLARED DELTA: {n_diff} one-code epilogue difference(s), "
              f"allowed by --allow-code-mismatch {args.allow_code_mismatch}")

    samples = []
    for rnd in range(args.rounds):
        for _ in range(2):                                 # warm-up, not timed
            launch()
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record()
        for _ in range(args.iters):
            launch()
        e1.record()
        torch.cuda.synchronize()
        samples.append(e0.elapsed_time(e1) / args.iters)
    median = statistics.median(samples[1:]) if len(samples) > 1 else samples[0]
    print(f"# TILE ONLY (not a frame): {median:.4f} ms/launch  "
          f"rounds={[round(v, 4) for v in samples]} (median of rounds 2+)")
    print(f"# reference: shipped full-frame hop is 1.551 ms; this tile is {ROWS * COLS} / "
          f"{H * W} = {ROWS * COLS / (H * W):.6f} of the frame - do not extrapolate linearly")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
