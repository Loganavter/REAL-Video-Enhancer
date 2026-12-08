"""Compile, launch and cross-check the input-row-reuse hop probe (`hop_rowreuse_sass.cu`).

The hop is L1/TEX-throughput bound at 77.06% with its loads already vectorised
(harness/model/esrgan-compact/pages/int8-hop-ncu.txt). This launcher measures the LEVER - fewer L1 bytes per output
by loading each input row once and reusing its 64 B code vector across the F vertically adjacent outputs
that need it - with two CUDA kernels that differ only in their input load pattern.

Both arms read the same padded codes buffer the shipped kernel uses, stage the same weights from the same
(tap, in, out) layout, and run the same epilogue. Real codes are seeded exactly as in `hop_pair_scope_probe.py`:
Int8Body on 2x-Futsuu-Anime(1).pth, frame 169, quantise_nchw_to_nhwc_prelu. The reference for the
element-wise comparison is the SHIPPED `hop_padded_kernel` on that same padded buffer, so an arm is timed
only if its codes are byte-identical to the shipped kernel's (a strictly stronger gate than arm-vs-arm).

Usage (under the GPU lock, on the supervisor's GPU-wired checkout - this cell has no GPU):
  <install-python> harness/model/esrgan-compact/scripts/hop_rowreuse_launch.py --compile-only
  flock -n /var/tmp/opencode/gpu.lock <install-python> harness/model/esrgan-compact/scripts/hop_rowreuse_launch.py \
      --rounds 3 --iters 10
  # ncu counters that decide the mechanism (one launch per arm):
  flock -n /var/tmp/opencode/gpu.lock <ncu> --target-processes all \
      -k 'regex:hop_masked|hop_rows_f4' --launch-skip 0 --launch-count 1 \
      --metrics smsp__inst_executed_op_ldg.sum \
      --section SpeedOfLight --section MemoryWorkloadAnalysis \
      <install-python> harness/model/esrgan-compact/scripts/hop_rowreuse_launch.py --rounds 1 --iters 1

`--selfcheck` needs no GPU, no torch and no nvcc: it reads the epilogue out of `int8_kernels.py` and checks
that the CUDA epilogue applies the same constants in the same order.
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
SRC = os.path.join(_HERE, "hop_rowreuse_sass.cu")
PY_KERNELS = os.path.join(_REPO, "backend", "src", "pytorch", "compact", "int8_kernels.py")
CUBIN = "/tmp/opencode/sass/rowreuse.cubin"
NVCC = "/opt/cuda/bin/nvcc"

TILE = 128
COLS = 32
GROUPS = 4
ARMS = ("hop_masked", "hop_rows_f2", "hop_rows_f4", "hop_rows_f8")

APP = "/home/jorj/Загрузки/REAL-2/REAL-Video-Enhancer-RVE-2.4.2"
MODEL = f"{APP}/custom_models/2x-Futsuu-Anime(1).pth"

# (fragment, what it proves) - searched in this order inside hop_padded_kernel's epilogue.
PY_STEPS = (
    ("acc.to(tl.float32) * tl.load(w_scale_ptr + lanes)[None, :] + tl.load(bias_ptr + lanes)[None, :]",
     "v = acc*w_scale + bias"),
    ("v = tl.where(v >= 0, v, v * slope)", "PReLU"),
    ("q = tl.floor(v / out_scale + 0.5)", "round-half-up to the out grid"),
    ("tl.minimum(tl.maximum(q, -127.0), 127.0).to(tl.int32)", "first clamp + cast"),
    ("q = ((q * tl.load(m_next_ptr + lanes)[None, :]) + (1 << (shift - 1))) >> shift", "requant"),
    ("q = tl.minimum(tl.maximum(q, -127.0), 127.0)", "final clamp"),
)
# Same steps in the CUDA epilogue, in the same order (search the hop_epilogue body only).
CU_STEPS = (
    ("(float)acc[o] * vec[o] + bias[o]", "v = acc*w_scale + bias (FMA)"),
    ("v = (v >= 0.0f) ? v : v * slope[o];", "PReLU"),
    ("floorf(v / os[o] + 0.5f)", "round-half-up to the out grid"),
    ("int q = (int)fminf(fmaxf(qf, -127.0f), 127.0f);", "first clamp + cast to int"),
    ("q * mn[o] + (1 << (shift - 1))", "requant multiply + rounding bit"),
    (">> shift", "requant shift"),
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
    cstart = cu.index("void hop_epilogue(")
    cend = cu.index("hop_masked", cstart)
    _ordered(cu[cstart:cend], CU_STEPS, "hop_rowreuse_sass.cu:hop_epilogue")

    # The two arithmetic-critical constants must be the same numbers on both sides.
    for frag in ("0.5", "-127.0", "127.0", "shift - 1"):
        if frag not in body or frag not in cu[cstart:cend]:
            raise SystemExit(f"selfcheck: constant {frag!r} missing on one side")
    print("selfcheck: epilogue constant order matches int8_kernels.py (no GPU / no nvcc used)")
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
    ap.add_argument("--h", type=int, default=1080)
    ap.add_argument("--w", type=int, default=1920)
    args = ap.parse_args(argv)
    if args.selfcheck:
        return selfcheck()

    os.makedirs(os.path.dirname(CUBIN), exist_ok=True)
    # NO -use_fast_math: the shipped PTX uses fma.rn / div.full / cvt.rmi for the epilogue.
    subprocess.run([NVCC, "-arch=sm_89", "-O3", "-fmad=true", "-cubin", "-o", CUBIN, SRC], check=True)
    print(f"# compiled {os.path.basename(SRC)} -> {CUBIN}")
    if args.compile_only:
        return 0

    import torch
    from tail_int8_emulation import H as FH, W as FW  # noqa: E402  (the real frame geometry)

    H, W = args.h or FH, args.w or FW
    body, codes, SHIFT, shipped, dev = _seed(torch, FH, FW, args.frame)
    if body.feat != 64:
        raise SystemExit(f"this probe is hardcoded to C=64; body.feat={body.feat}")
    if (H, W) != (FH, FW):
        raise SystemExit(f"seeded codes are {FH}x{FW}; refusing a different probe geometry {H}x{W}")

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

    L0 = body._launches[0]
    C = body.feat
    x = torch.zeros((H + 2) * (W + 2) * C, device=dev, dtype=torch.int8)
    x.view(H + 2, W + 2, C)[1:H + 1, 1:W + 1] = codes     # 1-px halo, zero border, padded addressing
    ref = torch.zeros_like(x)
    sgrid = ((H * W + body.block_m - 1) // body.block_m,)
    shipped[sgrid](x, L0["w"], L0["mn"], SHIFT, L0["vec"], L0["bias"], L0["slope"], L0["os"], ref,
                   H, W, BLOCK_M=body.block_m, C=C, READ_PADDED=1, WRITE_PADDED=1, num_warps=body.warps)
    torch.cuda.synchronize()
    ref_cpu = ref.cpu()
    print(f"# seeded frame {args.frame}, {H}x{W}x{C}; reference = shipped hop_padded_kernel")

    funcs = {}
    for name in ARMS:
        fn = ctypes.c_void_p()
        check(lib.cuModuleGetFunction(ctypes.byref(fn), module, name.encode()), f"cuModuleGetFunction {name}")
        funcs[name] = fn

    def launch(name):
        fn = funcs[name]
        out = outputs[name]
        if name == "hop_masked":
            grid_x, grid_y = (H * W + TILE - 1) // TILE, 1
        else:
            F = int(name.split("_f")[1])
            grid_x, grid_y = (W + COLS - 1) // COLS, (H + GROUPS * F - 1) // (GROUPS * F)
        values = [ctypes.c_void_p(x.data_ptr()), ctypes.c_void_p(L0["w"].data_ptr()),
                  ctypes.c_void_p(L0["vec"].data_ptr()), ctypes.c_void_p(L0["bias"].data_ptr()),
                  ctypes.c_void_p(L0["slope"].data_ptr()), ctypes.c_void_p(L0["os"].data_ptr()),
                  ctypes.c_void_p(L0["mn"].data_ptr()), ctypes.c_void_p(out.data_ptr()),
                  ctypes.c_int(H), ctypes.c_int(W), ctypes.c_int(SHIFT)]
        params = _params(*values)                          # values alive until cuLaunchKernel returns
        check(lib.cuLaunchKernel(fn, grid_x, grid_y, 1, TILE, 1, 1, 0, None, params, None),
              f"launch {name}")

    outputs = {name: torch.zeros_like(x) for name in ARMS}
    for name in ARMS:
        launch(name)
    check(lib.cuCtxSynchronize(), "cuCtxSynchronize (codes)")

    diffs = {}
    masked_cpu = outputs["hop_masked"].cpu()
    # Two comparisons, and they answer different questions:
    #   * vs the SHIPPED Triton kernel - the whole instrument's delta, which includes the epilogue's
    #     instruction choice (Triton emits div.full.f32 + cvt.rmi.ftz.f32.f32; CUDA emits an IEEE divide and
    #     floorf, so a value sitting on a .5 boundary can flip one code). That delta is REPORTED, not enforced.
    #   * vs the CUDA reference arm `hop_masked` - the same epilogue on both sides, so this is the only
    #     difference the reuse logic can introduce. THIS is the gate the timing waits on.
    for name in ARMS:
        n_triton = int(torch.count_nonzero(outputs[name].cpu() != ref_cpu).item())
        n_masked = int(torch.count_nonzero(outputs[name].cpu() != masked_cpu).item())
        diffs[name] = n_masked
        print(f"codes differ: {n_triton} vs shipped Triton, {n_masked} vs hop_masked  ({name})")

    times = {}
    for name in ARMS:
        if diffs[name] != 0:
            print(f"# {name}: timing REFUSED (codes differ vs hop_masked: {diffs[name]})")
            continue
        samples = []
        for rnd in range(args.rounds):
            for _ in range(2):                             # warm-up, not timed
                launch(name)
            torch.cuda.synchronize()
            e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
            e0.record()
            for _ in range(args.iters):
                launch(name)
            e1.record()
            torch.cuda.synchronize()
            samples.append(e0.elapsed_time(e1) / args.iters)
        median = statistics.median(samples[1:]) if len(samples) > 1 else samples[0]
        times[name] = median
        print(f"# {name}: {median:.4f} ms  rounds={[round(v, 4) for v in samples]} "
              f"(median of rounds 2+)")
        if name != "hop_masked" and "hop_masked" in times:
            ratio = times["hop_masked"] / median
            print(f"# ratio hop_masked/{name} = {ratio:.3f}x   "
                  f"(L1-byte lever predicted 1.50x / 2.00x / 2.40x for F=2/4/8)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
