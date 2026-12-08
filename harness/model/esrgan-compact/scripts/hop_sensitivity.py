"""How much does EACH hop contribute to the picture — i.e. could some of the 16 be dropped?

Why this exists: the hop lane is closed (each hop is co-limited at ~77% SM and ~77% L1/TEX, so the kernel cannot get
cheaper), which leaves exactly one way to reduce the hop COST: compute fewer hops. That is a model question, and the
literature that answers it (Layer Folding, arXiv:2106.09309; LayerMerge, arXiv:2406.12837) all needs retraining. The
cheap question that needs no retraining is the one this probe asks: **does the shipped checkpoint already contain blocks
whose removal is invisible?**

Method: the float model, 3 frames spread over the clip, and for each of the 16 body blocks (conv 3x3 64->64 + PReLU) the
block is replaced by identity (`nn.Identity`), the frame is forwarded again, and the 4K output is compared against the
reference in the project's decision statistic — share of pixels more than 8 levels off in any channel (bar 0.1%, worst
frame). The tail (conv to 12 + PixelShuffle) is untouched, so this is "the block does not exist", not "the block is
nearly linear".

Caveat, stated because it matters: this is the FLOAT model. In the int8 body every block owns its own quantisation scales,
so a skip there also needs the neighbouring scales to be re-derived. The ranking is what this probe is for; an int8
confirmation is a separate run.

Usage (under the GPU lock):
    flock -n /var/tmp/opencode/gpu.lock <install-python> harness/model/esrgan-compact/scripts/hop_sensitivity.py --frames 40,169,330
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
from tail_int8_emulation import H, W, decode_yuv10  # noqa: E402

from src.pytorch.TorchUtils import TorchUtils  # noqa: E402

BAR = 0.1                     # the project's acceptance bar, percent of pixels


def codes(t: torch.Tensor) -> torch.Tensor:
    """The pipeline's picture: clamp to [0,1] and round to 8-bit codes."""
    return (t.clamp(0.0, 1.0) * 255.0).round().to(torch.int16)


def stat(ref: torch.Tensor, got: torch.Tensor) -> dict:
    d = (got.to(torch.int32) - ref.to(torch.int32)).abs()
    worst = d.amax(dim=1)                       # per pixel, worst channel
    n = worst.numel()
    return {"pixels_over_8": round(100.0 * float((worst > 8).sum()) / n, 4),
            "pixels_over_2": round(100.0 * float((worst > 2).sum()) / n, 4),
            "pixels_changed": round(100.0 * float((worst > 0).sum()) / n, 4),
            "mean_abs": round(float(d.float().mean()), 4),
            "max_abs": int(d.max())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default="40,169,330")
    ap.add_argument("--out-file", default="harness/model/esrgan-compact/logs/hop-sensitivity/report.json")
    args = ap.parse_args(argv)
    frames = [int(x) for x in args.frames.split(",") if x.strip()]

    dev = torch.device("cuda", 0)
    tu = TorchUtils(width=W, height=H, device_type="cuda", hdr_mode=True, gpu_id=0, high_bitdepth=True)
    stream = torch.cuda.Stream(device=dev)
    model, _, _ = load(MODEL)
    model = model.eval().cuda().half()

    body = model.body
    pairs = [i for i in range(len(body) - 2) if isinstance(body[i], torch.nn.Conv2d) and i >= 2]
    print(json.dumps({"body_modules": len(body), "conv_indices": pairs}))

    def frame(idx: int):
        t = tu.yuv420p10_to_tensor(decode_yuv10(idx), stream, dev, torch.float16)
        return t

    with torch.no_grad():
        refs = {i: codes(model(frame(i))) for i in frames}

    rows = []
    with torch.no_grad():
        for k, ci in enumerate(pairs):
            saved = (body[ci], body[ci + 1])
            body[ci], body[ci + 1] = torch.nn.Identity(), torch.nn.Identity()
            per_frame = {i: stat(refs[i], codes(model(frame(i)))) for i in frames}
            body[ci], body[ci + 1] = saved
            worst = max(v["pixels_over_8"] for v in per_frame.values())
            rows.append({"block": k, "conv_index": ci, "worst_pixels_over_8": worst,
                         "per_frame": {str(i): v for i, v in per_frame.items()}})
            print(json.dumps({"block": k, "worst_over_8": worst,
                              "over_2": max(v["pixels_over_2"] for v in per_frame.values()),
                              "max_abs": max(v["max_abs"] for v in per_frame.values())}))

    ranking = sorted(rows, key=lambda r: r["worst_pixels_over_8"])
    res = {"frames": frames, "bar_percent": BAR, "blocks": rows,
           "lightest_first": [{"block": r["block"], "worst_pixels_over_8": r["worst_pixels_over_8"]}
                              for r in ranking],
           "note": ("float model, block replaced by identity, decision statistic = share of pixels with any channel more "
                    "than 8 levels off, worst of the sampled frames. A block under the 0.1% bar is a candidate for a "
                    "retrain-free skip; the int8 body owns per-block scales, so a skip there needs its own confirmation.")}
    print(json.dumps({"lightest_first": res["lightest_first"]}, indent=1))
    if args.out_file:
        os.makedirs(os.path.dirname(args.out_file), exist_ok=True)
        with open(args.out_file, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
