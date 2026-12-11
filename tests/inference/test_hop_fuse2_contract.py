"""Static contract for the fused two-hop probe: no torch, no GPU, no nvcc.

The GPU host compiles and runs `hop_fuse2_sass.cu` / `hop_fuse2_launch.py`; this file pins the
parts that can rot silently in the clone: both entry points, one shared arithmetic body, the
epilogue constant order against the shipped Triton kernel, the shared-memory arithmetic, and
the launcher's refusal to time a code mismatch.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL_SCRIPTS = ROOT / "harness" / "model" / "esrgan-compact" / "scripts"
CU = MODEL_SCRIPTS / "hop_fuse2_sass.cu"
LAUNCHER = MODEL_SCRIPTS / "hop_fuse2_launch.py"
TRITON = ROOT / "backend" / "src" / "pytorch" / "compact" / "int8_kernels.py"

EPILOGUE_NAMES = ("w_scale", "bias", "slope", "out_scale", "m_next", "shift")


def _cu_source() -> str:
    return CU.read_text(encoding="utf-8")


def _launcher_source() -> str:
    return LAUNCHER.read_text(encoding="utf-8")


def _triton_epilogue_order() -> list[str]:
    """First-use order of the five constants + shift in hop_padded_kernel's epilogue."""
    src = TRITON.read_text(encoding="utf-8")
    start = src.index("def hop_padded_kernel")
    body = src[start:src.index("\n@triton.jit", start)]
    ep = body[body.index("v = acc.to(tl.float32)"):body.index("tl.store")]
    return sorted(EPILOGUE_NAMES, key=ep.index)


def _cu_epilogue() -> tuple[list[str], str]:
    src = _cu_source()
    match = re.search(r"__device__ __forceinline__ int8_t fuse2_epilogue\((.*?)\)\s*\{(.*?)\n\}",
                      src, re.S)
    assert match, "fuse2_epilogue device function is missing"
    params = [p.strip().split()[-1] for p in match.group(1).split(",")][2:]  # skip acc, lane
    return params, match.group(2)


def test_both_cuda_entry_points_exist() -> None:
    src = _cu_source()
    assert re.search(r'extern "C" __global__ void fuse2_band\(', src)
    assert re.search(r'extern "C" __global__ void hop_pair_shipped\(', src)
    assert "extern \"C\" __global__ void" in src and "int main" not in src


def test_both_entry_points_share_one_arithmetic_body() -> None:
    src = _cu_source()
    fused = src[src.index("void fuse2_band("):]
    fused = fused[:fused.index("extern \"C\" __global__ void hop_pair_shipped")]
    shipped = src[src.index("void hop_pair_shipped("):]
    assert "fuse2_pair<true>" in fused, "fused entry point must use the shared body"
    assert "fuse2_pair<false>" in shipped, "shipped reference must use the SAME shared body"
    assert "fuse2_conv3x3" in src and "__dp4a" in src


def test_epilogue_constants_match_shipped_order() -> None:
    expected = _triton_epilogue_order()
    params, body = _cu_epilogue()
    assert params == expected, f"epilogue parameter order {params} != shipped {expected}"
    used = sorted(EPILOGUE_NAMES, key=body.index)
    assert used == expected, f"epilogue use order {used} != shipped {expected}"
    for token in ("__fdiv_rn", "0.5f", "-127.0f", "127.0f", ">> shift"):
        assert token in body, f"epilogue step {token!r} is missing"


def test_tile_halo_and_shared_memory_budget() -> None:
    src = _cu_source()

    def define(name: str) -> int:
        m = re.search(rf"^#define {name} (\d+)$", src, re.M)
        assert m, f"#define {name} missing"
        return int(m.group(1))

    c, tile_w, rows, halo = (define(n) for n in ("C", "TILE_W", "ROWS", "HALO"))
    assert (c, tile_w, rows, halo) == (64, 128, 8, 1)
    smem = (rows + 2 * halo) * (tile_w + 2 * halo) * c
    assert smem == 83_200 and smem <= 100 * 1024
    # A full-width row band cannot hold even R=0: the header must say so, not hide it.
    assert 2 * (1920 + 2) * c > 100 * 1024
    assert re.search(r"\(R\+2\)\*1922\*64", src)
    # Both axes carry a halo; the shared body reads local rows r..r+2 and cols c..c+2.
    assert "(TILE_W + 2 * HALO) * C" in src
    assert re.search(r"r \+ 1, c \+ 1, mid_W", src)


def test_launcher_opt_in_compares_codes_and_refuses_before_timing() -> None:
    launch = _launcher_source()
    assert "-arch=sm_89" in launch and "-cubin" in launch
    assert 'load_fn(module, "fuse2_band")' in launch
    assert 'load_fn(module, "hop_pair_shipped")' in launch
    assert "MAX_DYNAMIC_SHARED_SIZE_BYTES" in launch and "cuFuncSetAttribute" in launch
    assert "codes differ:" in launch
    mismatch = launch.index("if diff or diff_shipped:")
    raise_at = launch.index("codes differ - refusing to report a time", mismatch)
    timing_at = launch.index("samples = {", mismatch)
    assert mismatch < raise_at < timing_at, "a code mismatch must raise before any timing"
    assert "torch.cuda.Event" in launch and "statistics.median(v[1:])" in launch
    # Constants come from the body at launch time, never hard-coded in the probe.
    for token in ('L0["vec"]', 'L0["bias"]', 'L0["slope"]', 'L0["os"]', 'L0["mn"]',
                  'L1["vec"]', 'L1["bias"]', 'L1["slope"]', 'L1["os"]', 'L1["mn"]', "SHIFT"):
        assert token in launch, f"epilogue constant {token} is not read from Int8Body"
