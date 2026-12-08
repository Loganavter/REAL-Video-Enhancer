"""Picture A/B for the opt-in smoothing: the int8 body against the model's own fp16 output.

`harness/model/esrgan-compact/scripts/tail_int8_emulation.py` predates the YUV tail: `Int8Body.__call__` now returns a flat yuv420p
payload (6 bytes per pixel), so its `body(x)` vs `model(x)` comparison dies on a shape mismatch. This probe is
the same measurement rebuilt for the current body: four held-out frames, reference = the torch fp16 model, the
shipped 8-level rule (share of pixels more than 8 levels off in any channel, and the peak), smoothing off
against smoothing on at one or more alphas.

Usage (under the GPU lock, from the repository root, app interpreter):
    flock -n /var/tmp/opencode/gpu.lock RVE_INT8_SMOOTH=1 RVE_INT8_SMOOTH_ALPHA=0.5 <install-python> \
        harness/model/esrgan-compact/scripts/int8_smooth_probe.py --frames 29,44,274,400 --out-file /tmp/opencode/smooth-on.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(_HERE))))
for _p in (_ROOT, os.path.join(_ROOT, "backend"), _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cut_channels_naive import load  # noqa: E402
from tail_int8_emulation import CALIB, CLIP, H, W, decode_yuv10  # noqa: E402

from src.pytorch.Int8Body import Int8Body  # noqa: E402
from src.pytorch.TorchUtils import TorchUtils  # noqa: E402

APP = "/home/jorj/Загрузки/REAL-2/REAL-Video-Enhancer-RVE-2.4.2"
MODEL = f"{APP}/custom_models/2x-Futsuu-Anime(1).pth"


def stat(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float, float]:
    d = (a - b).abs().amax(dim=1) * 255.0
    return float((d > 8).float().mean() * 100), float(d.max()), float(d.mean())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default="29,44,274,400")
    ap.add_argument("--out-file", default="")
    args = ap.parse_args(argv)

    smooth = str(os.environ.get("RVE_INT8_SMOOTH", "0")).lower() in ("1", "true", "yes")
    alpha = os.environ.get("RVE_INT8_SMOOTH_ALPHA", "0.5")

    dev = torch.device("cuda", 0)
    tu = TorchUtils(width=W, height=H, device_type="cuda", hdr_mode=True, gpu_id=0, high_bitdepth=True)
    stream = torch.cuda.Stream(device=dev)

    def frame(idx: int) -> torch.Tensor:
        return tu.yuv420p10_to_tensor(decode_yuv10(idx), stream, dev, torch.float16)

    model, _, _ = load(MODEL)
    model = model.eval().cuda().half()
    body = Int8Body(model)
    # The body's RGB tail, not the yuv payload: the reference is an RGB tensor and the comparison is per pixel.
    os.environ.setdefault("RVE_TAIL_YUV", "0")
    with torch.no_grad():
        body.calibrate([frame(i) for i in CALIB])
        body._build()

    rows = []
    for f in [int(v) for v in args.frames.split(",")]:
        x = frame(f)
        with torch.no_grad():
            ref = model(x).float()
            out = body(x).float()
            if out.shape != ref.shape:                     # (b, h, w, c) view from the shuffled tail
                out = out.permute(0, 3, 1, 2)
            share, peak, mean = stat(out, ref)
        rows.append({"frame": f, "share": share, "peak": peak, "mean": mean})
        print(f"  frame {f}: share {share:.5f}%  peak {peak:.0f}  mean {mean:.3f}")

    worst_share = max(r["share"] for r in rows)
    worst_peak = max(r["peak"] for r in rows)
    res = {"smooth": smooth, "alpha": alpha, "frames": rows,
           "worst_share": worst_share, "worst_peak": worst_peak,
           "bar_share": 0.1, "bar_peak": 20.0,
           "model": os.path.basename(MODEL), "clip": os.path.basename(CLIP)}
    print(f"smooth={smooth} alpha={alpha}: worst share {worst_share:.5f}% (bar 0.1) "
          f"peak {worst_peak:.0f} (bar 20)")
    if args.out_file:
        os.makedirs(os.path.dirname(args.out_file), exist_ok=True)
        with open(args.out_file, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
