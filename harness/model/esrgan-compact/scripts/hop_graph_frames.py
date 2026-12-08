"""Does `graph_call` hand back the RIGHT frame, frame after frame - or a frozen buffer?

Why this exists: the in-render lossless pair (`body_graph_identity.sh`) came out identical for the first four frames and
then repeated one picture for the rest, with the eager arm fine. Two very different mechanisms produce that, and the
cheap way to tell them apart is to ask the body alone: feed it N consecutive frames, compare `graph_call(f)` against
eager `body(f)` code for code, and print the per-frame verdict. If the body is right, the freeze is downstream (pack /
ring / writer); if it freezes here, it is the graph path.

Usage (under the GPU lock):
    flock -n /var/tmp/opencode/gpu.lock <install-python> harness/model/esrgan-compact/scripts/hop_graph_frames.py --frames 8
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

from src.pytorch.Int8Body import Int8Body  # noqa: E402
from src.pytorch.TorchUtils import TorchUtils  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--first", type=int, default=169)
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--out-file", default="")
    args = ap.parse_args(argv)

    dev = torch.device("cuda", 0)
    tu = TorchUtils(width=W, height=H, device_type="cuda", hdr_mode=True, gpu_id=0, high_bitdepth=True)
    stream = torch.cuda.Stream(device=dev)

    def frame(idx: int):
        return tu.yuv420p10_to_tensor(decode_yuv10(idx), stream, dev, torch.float16)

    model, _, _ = load(MODEL)
    model = model.eval().cuda().half()
    body = Int8Body(model)
    idxs = [args.first + i for i in range(args.frames)]
    with torch.no_grad():
        body.calibrate([frame(i) for i in CALIB])
        body._build()

    rows = []
    with torch.no_grad():
        for n, idx in enumerate(idxs):
            x = body.head_conv(frame(idx).clamp(0.0, 1.0)).contiguous()
            eager = body(x).clone()
            got = body.graph_call(x)
            torch.cuda.synchronize()
            got = got.clone()
            n_codes = int(eager.numel())
            differ = int(torch.count_nonzero(got != eager).item())
            rows.append({"frame": idx, "call": n, "codes": n_codes, "codes_differ": differ,
                         "graph_state": ("warm" if n == 0 else "capture" if n == 1 else "replay")})
            print(json.dumps(rows[-1]))

    # and the tell-tale of a frozen buffer: do the per-frame outputs even differ from EACH OTHER?
    outs = []
    with torch.no_grad():
        for idx in idxs:
            x = body.head_conv(frame(idx).clamp(0.0, 1.0)).contiguous()
            outs.append(body.graph_call(x).clone())
    torch.cuda.synchronize()
    dup = sum(1 for a, b in zip(outs, outs[1:]) if torch.equal(a, b))
    res = {"frames": idxs, "rows": rows,
           "graph_outputs_equal_to_their_neighbour": dup,
           "note": ("codes_differ is graph vs eager on the SAME frame; the neighbour count is a frozen-buffer detector, "
                    "it must be 0 for a moving clip")}
    print(json.dumps(res, indent=1))
    if args.out_file:
        os.makedirs(os.path.dirname(args.out_file), exist_ok=True)
        with open(args.out_file, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=1)
    return 0 if all(r["codes_differ"] == 0 for r in rows) and dup == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
