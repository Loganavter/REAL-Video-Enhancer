"""Driver for the cp.async staging bench: gather9 vs smem9 vs smem9_async, same sums.

Usage: python drive.py [rounds] [iters]
Builds nothing - compile first:
  nvcc -O3 -arch=sm_89 --std=c++17 -shared -Xcompiler -fPIC -o bench.so bench.cu
"""
import ctypes
import json
import statistics
import sys

import torch

HERE = "/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/logs/hop-staging-routes"
lib = ctypes.CDLL(f"{HERE}/bench.so")
H, W, C = 1080, 1920, 64
x = torch.randint(0, 127, (H * W, C), dtype=torch.int8, device="cuda")
out = torch.zeros(H * W, dtype=torch.int32, device="cuda")

lib.run_gather9.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_int] * 4
lib.run_smem9.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_int] * 5
lib.run_smem9_async.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_int] * 6


def timeit(fn, iters):
    fn(1)
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    e0.record()
    fn(iters)
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / iters


def main():
    rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    iters = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    arms = {
        "gather9": lambda n: lib.run_gather9(x.data_ptr(), out.data_ptr(), H, W, C, 256, n),
        "smem9 BM128": lambda n: lib.run_smem9(x.data_ptr(), out.data_ptr(), H, W, C, 128, 256, n),
        "async BM128 ctas136": lambda n: lib.run_smem9_async(x.data_ptr(), out.data_ptr(), H, W, C, 128, 256, 136, n),
        "async BM128 ctas544": lambda n: lib.run_smem9_async(x.data_ptr(), out.data_ptr(), H, W, C, 128, 256, 544, n),
        "async BM256 ctas136": lambda n: lib.run_smem9_async(x.data_ptr(), out.data_ptr(), H, W, C, 256, 256, 136, n),
    }
    res = {k: [] for k in arms}
    for _ in range(rounds):
        for k, fn in arms.items():
            res[k].append(timeit(fn, iters))
    # correctness: every arm must produce the same sums as gather9
    lib.run_gather9(x.data_ptr(), out.data_ptr(), H, W, C, 256, 1)
    torch.cuda.synchronize()
    ref = out.clone()
    same = {}
    lib.run_smem9(x.data_ptr(), out.data_ptr(), H, W, C, 128, 256, 1)
    torch.cuda.synchronize()
    same["smem9 BM128"] = bool((out == ref).all())
    for ctas in (136, 544):
        lib.run_smem9_async(x.data_ptr(), out.data_ptr(), H, W, C, 128, 256, ctas, 1)
        torch.cuda.synchronize()
        same[f"async BM128 ctas{ctas}"] = bool((out == ref).all())
    lib.run_smem9_async(x.data_ptr(), out.data_ptr(), H, W, C, 256, 256, 136, 1)
    torch.cuda.synchronize()
    same["async BM256 ctas136"] = bool((out == ref).all())

    base = statistics.median(res["gather9"][1:]) if len(res["gather9"]) > 1 else res["gather9"][0]
    print(f"{'arm':>22} {'ms':>9} {'vs gather9':>12} {'sums ok':>8}")
    table = {}
    for k, v in res.items():
        m = statistics.median(v[1:]) if len(v) > 1 else v[0]
        ok = same.get(k)
        print(f"{k:>22} {m:9.3f} {100 * (base - m) / base:+11.1f}% {str(ok):>8}")
        table[k] = {"ms": round(m, 3), "vs_gather9_pct": round(100 * (base - m) / base, 1), "sums_ok": ok,
                    "rounds": [round(t, 3) for t in v]}
    json.dump({"H": H, "W": W, "C": C, "rounds": rounds, "iters": iters, "arms": table},
              open(f"{HERE}/bench.json", "w"), indent=1)
    print(json.dumps({k: v["vs_gather9_pct"] for k, v in table.items()}))


if __name__ == "__main__":
    main()
