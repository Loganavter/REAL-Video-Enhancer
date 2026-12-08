"""Can the hop's intermediate activation be compressed at all? Measure the entropy before arguing about codecs.

Why this exists: the hop writes 132.7 MB of int8 codes per hop and the next hop reads them nine times, so "compress the
intermediate" is the natural idea - NVIDIA's neural texture compression (NTC, SIGGRAPH 2024) does exactly that for
textures. But two things decide it before any codec is written: how many bits per symbol the codes actually carry, and
what a *cheap* lossless codec gets. If the codes are near-uniform after the requant, there is nothing to compress and no
decoder can pay for itself; if they compress 2x losslessly, then the question becomes whether the decode fits in the pipe
that is already at 77% L1/TEX.

Method: run the shipped int8 body once, take a hop's output codes (the buffer the next hop reads), and measure
  * the empirical zero-order entropy per byte, in bits,
  * zstd -19 and zstd -3 ratios on the raw bytes,
  * the same per channel (some channels may be sparse where others are noise).

Usage (under the GPU lock): <install-python> int8_activation_entropy.py [--frame 169]
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np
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

from src.pytorch.Int8Body import Int8Body  # noqa: E402
from src.pytorch.TorchUtils import TorchUtils  # noqa: E402


def entropy_bits(a: np.ndarray) -> float:
    _, counts = np.unique(a, return_counts=True)
    p = counts.astype(np.float64) / a.size
    return float(-(p * np.log2(p)).sum())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame", type=int, default=169)
    ap.add_argument("--out-dir", default="/var/tmp/opencode/entropy")
    args = ap.parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)

    dev = torch.device("cuda", 0)
    tu = TorchUtils(width=W, height=H, device_type="cuda", hdr_mode=True, gpu_id=0, high_bitdepth=True)
    stream = torch.cuda.Stream(device=dev)
    model, _, _ = load(MODEL)
    model = model.eval().cuda().half()
    body = Int8Body(model)
    with torch.no_grad():
        body.calibrate([tu.yuv420p10_to_tensor(decode_yuv10(i), stream, dev, torch.float16) for i in CALIB])
        body._build()
        x = tu.yuv420p10_to_tensor(decode_yuv10(args.frame), stream, dev, torch.float16)
        body(x)
    torch.cuda.synchronize()

    codes = body._buf.detach().to("cpu").numpy().reshape(-1).view(np.uint8)
    raw = codes.tobytes()
    path = os.path.join(args.out_dir, "codes.raw")
    with open(path, "wb") as fh:
        fh.write(raw)

    res = {"frame": args.frame, "bytes": len(raw),
           "entropy_bits_per_byte": round(entropy_bits(codes), 4),
           "distinct_symbols": int(np.unique(codes).size)}
    for level in ("-3", "-19"):
        out = path + ".zst"
        subprocess.run(["zstd", level, "-f", "-q", path, "-o", out], check=True)
        res[f"zstd{level}_bytes"] = os.path.getsize(out)
        res[f"zstd{level}_ratio"] = round(len(raw) / os.path.getsize(out), 4)
        os.unlink(out)

    # per channel: some channels can be sparse while the aggregate looks like noise
    ch = body._buf.detach().to("cpu").numpy().reshape(-1, body.cpad)
    ents = [entropy_bits(ch[:, c].astype(np.uint8)) for c in range(body.cpad)]
    res["channel_entropy_bits"] = {"min": round(min(ents), 3), "median": round(float(np.median(ents)), 3),
                                   "max": round(max(ents), 3)}
    res["note"] = ("zero-order entropy is a ceiling for any cheap codec; zstd is what a lossless path would pay for. "
                   "A decoder that has to beat this also competes with the 77% L1/TEX pipe.")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
