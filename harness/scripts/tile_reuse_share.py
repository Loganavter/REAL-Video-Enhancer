"""How much of a frame is UNCHANGED inside its receptive field - i.e. how much hop work a certificate could skip.

Why this exists: the report's open item says tile-level temporal reuse is the only bit-exact lever left that attacks the
86% the hops own. The corpus's history is against it but for the wrong reason: a *threshold-gated* tile reuse was killed
by seams at 0.287% of pixels, and the cone-budget page that scoped the region idea is `assumed`, not measured. An EXACT
gate is a different object - a tile may be skipped iff every source pixel in its 16-pixel receptive field is bit-identical
to the previous frame, and then the body is deterministic (proven by the lossless pairs in this corpus), so the codes are
identical by construction, not approximately.

Three things the probe reports, because each of them can make a share meaningless:
  * the tile-size sweep (32/64/128/256 px): small tiles dodge local animation but pay the 16-px halo around a small
    perimeter; large tiles pay little halo but one moving pixel invalidates a lot of still frame;
  * an EXACT gate and a `|diff| <= 1` gate side by side: if the exact share collapses while the soft one does not, the
    cause is grain or dither on a static background, not motion - and production still needs the exact one;
  * duplicate frames separated out: whole-frame duplicates are already reused by `temporalReuse`, so the number that
    matters is the ADDITIONAL share on the non-duplicate pairs.

Usage:
  <install-python> harness/scripts/tile_reuse_share.py --clip /tmp/opencode/bd_violet20s.mkv --tiles 32,64,128,256
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess

import torch

APP = "/home/jorj/Загрузки/REAL-2/REAL-Video-Enhancer-RVE-2.4.2"
H, W = 1080, 1920
RECEPTIVE = 16            # sixteen 3x3 hops = 16 px of context per side
HOPS_MS = 28.9            # the hops' share of the frame, from the int8 phases


def frames(path):
    """Decoded luma, one frame at a time, exactly as the pipeline sees it (no scaling, no threshold)."""
    cmd = [f"{APP}/bin/ffmpeg", "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    n = H * W
    try:
        while True:
            buf = proc.stdout.read(n)
            if len(buf) < n:
                break
            yield torch.frombuffer(bytearray(buf), dtype=torch.uint8).reshape(H, W)
    finally:
        proc.stdout.close()
        proc.wait()


def dilate_px(mask, radius):
    """Exact +/- radius dilation in PIXELS, separable: a horizontal max then a vertical one.

    The first version dilated on the TILE grid (ceil(16/tile) cells), which for a 64 px tile is +/-64 px - four times
    the receptive field - and reported 0% for every tile size. That was the instrument, not the material.
    """
    m = mask.float()[None, None]
    m = torch.nn.functional.max_pool2d(m, kernel_size=(1, 2 * radius + 1), stride=1, padding=(0, radius))
    m = torch.nn.functional.max_pool2d(m, kernel_size=(2 * radius + 1, 1), stride=1, padding=(radius, 0))
    return m[0, 0] > 0


def tile_shares(dilated, tiles):
    """Share of tiles with no changed pixel inside tile +/- receptive (the dilation is already applied)."""
    out = {}
    for t in tiles:
        hh, ww = H // t, W // t
        core = dilated[: hh * t, : ww * t].reshape(hh, t, ww, t).any(dim=(1, 3))
        out[t] = 1.0 - core.float().mean().item()
    return out


def stats(v):
    if not len(v):
        return {}
    t = torch.tensor(v)
    return {"mean": round(float(t.mean()), 4), "median": round(float(t.median()), 4),
            "p10": round(float(t.quantile(0.10)), 4), "p90": round(float(t.quantile(0.90)), 4),
            "min": round(float(t.min()), 4), "n": int(t.numel())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", default="/tmp/opencode/bd_violet20s.mkv")
    ap.add_argument("--tiles", default="32,64,128,256")
    ap.add_argument("--out-file", default="harness/model/esrgan-compact/logs/tile-reuse/share.json")
    args = ap.parse_args(argv)
    tiles = [int(t) for t in args.tiles.split(",") if t.strip()]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    exact_all = {t: [] for t in tiles}
    soft_all = {t: [] for t in tiles}
    exact_nondup = {t: [] for t in tiles}
    soft_nondup = {t: [] for t in tiles}
    dup_exact = dup_soft = n_pairs = n_frames = 0
    changed_px = []
    prev = None
    for f in frames(args.clip):
        cur = f.to(dev)
        n_frames += 1
        if prev is not None:
            n_pairs += 1
            d = (cur.to(torch.int16) - prev.to(torch.int16)).abs()
            exact = d > 0
            soft = d > 1                       # tolerates +-1: grain/dither, not motion
            n_exact = int(exact.sum().item())
            changed_px.append(n_exact)
            dup_e = n_exact == 0
            dup_s = int(soft.sum().item()) == 0
            dup_exact += int(dup_e)
            dup_soft += int(dup_s)
            se, ss = tile_shares(dilate_px(exact, RECEPTIVE), tiles), tile_shares(dilate_px(soft, RECEPTIVE), tiles)
            for t in tiles:
                exact_all[t].append(se[t])
                soft_all[t].append(ss[t])
                if not dup_e:                  # the ADDITIONAL share over the frame-level gate
                    exact_nondup[t].append(se[t])
                if not dup_s:
                    soft_nondup[t].append(ss[t])
        prev = cur
    if dev.type == "cuda":
        torch.cuda.synchronize()

    cp = torch.tensor(changed_px, dtype=torch.float)
    arms = {}
    for t in tiles:
        arms[f"tile {t}"] = {
            "tiles_per_frame": (H // t) * (W // t),
            "check_region_px": (t + 2 * RECEPTIVE) ** 2,
            "exact_all": stats(exact_all[t]),
            "soft_all": stats(soft_all[t]),
            "exact_nondup": stats(exact_nondup[t]),
            "soft_nondup": stats(soft_nondup[t]),
            "implied_saving_nondup_median_ms": round(stats(exact_nondup[t]).get("median", 0.0) * HOPS_MS, 3),
        }
    res = {"clip": os.path.basename(args.clip), "frames": n_frames, "pairs": n_pairs,
           "duplicate_frames_exact": dup_exact, "duplicate_frames_soft": dup_soft,
           "changed_pixels_per_pair": {"mean": round(float(cp.mean()), 1), "median": round(float(cp.median()), 1),
                                       "min": int(cp.min()), "max": int(cp.max())},
           "receptive_field_px": RECEPTIVE, "hops_ms": HOPS_MS, "arms": arms,
           "note": ("exact gate: a tile is skippable iff no source pixel changes inside tile +/- 16 px, so the codes are "
                    "identical by construction. `soft` tolerates +-1 level and is reported only to tell grain apart from "
                    "motion; production needs the exact gate. Dilation is applied on the tile grid (ceil(16/tile) cells), "
                    "which is conservative and under-states the share. `nondup` excludes whole-frame duplicates, which "
                    "`temporalReuse` already reuses.")}
    print(json.dumps(res, indent=1))
    if args.out_file:
        os.makedirs(os.path.dirname(args.out_file), exist_ok=True)
        with open(args.out_file, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
