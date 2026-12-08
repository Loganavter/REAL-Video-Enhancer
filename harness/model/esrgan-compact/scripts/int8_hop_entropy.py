"""Per-hop entropy of the sixteen intermediate activations, over several frames.

Why this exists: `int8-hop-activation-entropy.txt` measured ONE hop's output (the last) and found 1.51 bits/byte with
zstd -19 at 5.6x. A codec has to be designed for the worst hop, not the best, and the early hops sit closer to the frame
input - they may carry far more detail and compress far less. This walks the shipped chain and reports, per hop and per
frame, the zero-order entropy of the interior codes (the border is zero padding and would flatter every number).

Usage (under the GPU lock):
    <install-python> harness/model/esrgan-compact/scripts/int8_hop_entropy.py --frames 40,169,330
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch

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
from src.pytorch.Int8Kernels import head_int8_kernel, hop_padded_kernel  # noqa: E402
from src.pytorch.TorchUtils import TorchUtils  # noqa: E402


def entropy_bits(t: torch.Tensor) -> float:
    hist = torch.bincount(t.view(torch.uint8).flatten().to(torch.int32), minlength=256).double()
    p = hist[hist > 0] / hist.sum()
    return float(-(p * torch.log2(p)).sum().item())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default="40,169,330")
    ap.add_argument("--out-file", default="harness/model/esrgan-compact/logs/hop-entropy/per-hop.json")
    args = ap.parse_args(argv)
    frames = [int(v) for v in args.frames.split(",") if v.strip()]

    dev = torch.device("cuda", 0)
    tu = TorchUtils(width=W, height=H, device_type="cuda", hdr_mode=True, gpu_id=0, high_bitdepth=True)
    stream = torch.cuda.Stream(device=dev)
    model, _, _ = load(MODEL)
    model = model.eval().cuda().half()
    body = Int8Body(model)
    with torch.no_grad():
        body.calibrate([tu.yuv420p10_to_tensor(decode_yuv10(i), stream, dev, torch.float16) for i in CALIB])
        body._build()
    torch.cuda.synchronize()

    cpad, BM = body.cpad, body.block_m
    padsz = (H + 2) * (W + 2) * cpad
    a, b, c = (torch.zeros(padsz, dtype=torch.int8, device=dev) for _ in range(3))
    launches = body._launches

    rows = []
    with torch.no_grad():
        for f in frames:
            x = tu.yuv420p10_to_tensor(decode_yuv10(f), stream, dev, torch.float16)
            body(x)                                  # fills the buffers; the head's codes are then rebuilt below
            # the chain must start from the HEAD's codes, not from what `body(x)` left in `_buf` (its final output)
            head_in = body._int8_buffers(x, H, W)[0]
            head_int8_kernel[(H * W // BM,)](x.clamp(0.0, 1.0), body._head_w32, body._head_bias,
                                             body._head_slope, body._s_t1, head_in, H, W,
                                             BLOCK_M=BM, C=cpad, K=32, CIN=3, num_warps=body.warps)
            src = head_in.reshape(-1)
            per_hop = []
            for k, launch in enumerate(launches):
                last = k == len(launches) - 1
                dst = body._buf.reshape(-1) if last else (a if k % 2 == 0 else b)
                hop_padded_kernel[(H * W // BM,)](src, launch["w"], launch["mn"], SHIFT, launch["vec"],
                                                  launch["bias"], launch["slope"], launch["os"], dst, H, W,
                                                  BLOCK_M=BM, C=cpad, READ_PADDED=0 if k == 0 else 1,
                                                  WRITE_PADDED=0 if last else 1, FOLD=body.fold,
                                                  num_warps=body.warps)
                src = dst
                if last:
                    interior = body._buf.reshape(H, W, cpad)      # plain, written by the last hop
                else:
                    interior = dst.view(H + 2, W + 2, cpad)[1:H + 1, 1:W + 1]
                per_hop.append({"hop": k + 1, "entropy_bits_per_byte": round(entropy_bits(interior), 4)})
            torch.cuda.synchronize()
            rows.append({"frame": f, "hops": per_hop})
            print(json.dumps({"frame": f, "min": min(h["entropy_bits_per_byte"] for h in per_hop),
                              "max": max(h["entropy_bits_per_byte"] for h in per_hop),
                              "first": per_hop[0]["entropy_bits_per_byte"],
                              "last": per_hop[-1]["entropy_bits_per_byte"]}))

    worst = max((h for r in rows for h in r["hops"]), key=lambda h: h["entropy_bits_per_byte"])
    res = {"frames": frames, "interior": f"{H}x{W}x{cpad} codes, zero border excluded", "per_frame": rows,
           "worst_hop": {"hop": worst["hop"], "entropy_bits_per_byte": worst["entropy_bits_per_byte"]},
           "note": ("zero-order entropy in bits per byte (of 8) is a ceiling for any cheap codec; the codec must be "
                    "designed for the worst hop, not the last one")}
    print(json.dumps({"worst": worst, "per_hop_across_frames": [
        {"hop": k + 1, "min": min(r["hops"][k]["entropy_bits_per_byte"] for r in rows),
         "max": max(r["hops"][k]["entropy_bits_per_byte"] for r in rows)} for k in range(len(launches))]}, indent=1))
    if args.out_file:
        os.makedirs(os.path.dirname(args.out_file), exist_ok=True)
        with open(args.out_file, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
