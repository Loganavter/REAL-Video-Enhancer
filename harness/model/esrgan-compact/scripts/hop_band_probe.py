"""Band-major hop schedule: do the sixteen kernels pay DRAM for an intermediate that would fit in L2?

Premise (measured 2026-12-08, `int8-hop-store-residency.txt`): the hop's store floor is 0.485 ms for 132.7 MB, i.e. the
card's DRAM write roof, and a band of the activation that fits in L2 writes 3.36x faster (852 GB/s at 64 rows, 990 at
128, and back to 267 at 256 rows - the cache size). That ratio was measured on the store ALONE. This probe asks the only
question that matters for the schedule: **does the saving survive inside the real sixteen-hop chain**, where the store
competes with nine gathers per pixel?

Arms, same kernels, same weights, same codes, different launch order:

  shipped   16 launches over the whole 1080-row frame (intermediate: three 133 MB padded buffers)
  band R    for each band of R rows: the same 16 launches over a (R+2)-row padded slab, two slabs ping-ponging

Codes are compared over the band INTERIOR only, with a 16-row margin at each band edge excluded (the receptive field of
sixteen 3x3 hops is 16 rows per side, so the edges are the part a real schedule would have to compute twice). That
comparison is the honesty check: if the interiors do not match bit for bit, the arms are not doing the same arithmetic
and no timing from them means anything.

What it does NOT do: build the correct halo (a real band schedule computes R+32 rows per band), so the band arm's time
is the *lower bound* of the schedule. The report prints the halo-inflated estimate next to it, because that is what the
decision turns on.

Usage (under the GPU lock):
    flock -n /var/tmp/opencode/gpu.lock <install-python> harness/model/esrgan-compact/scripts/hop_band_probe.py --bands 64,128,256 --rounds 3
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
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

RECEPTIVE_FIELD = 16          # sixteen 3x3 hops = 16 rows of context per band edge


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame", type=int, default=169)
    ap.add_argument("--bands", default="64,128,256")
    ap.add_argument("--hops", type=int, default=0, help="run only the first N hops (0 = all)")
    ap.add_argument("--hops-sweep", default="", help="comma list: per N, run the first N hops in both orders and compare")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--out-file", default="harness/model/esrgan-compact/logs/hop-band-schedule/report.json")
    args = ap.parse_args(argv)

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
        body(x)                                  # the body's own chain: its final codes are the reference
        ref_body = body._buf.clone()
        # THE PROBE MUST FEED THE HEAD'S CODES, not the body's final output: rebuild them with the same kernel the
        # body's fused head runs, otherwise both arms are chains applied to an output, not the pipeline.
        hh, ww = x.shape[-2], x.shape[-1]
        codes_buf = body._int8_buffers(x, hh, ww)[0]
        head_int8_kernel[(hh * ww // body.block_m,)](
            x.clamp(0.0, 1.0), body._head_w32, body._head_bias, body._head_slope, body._s_t1,
            codes_buf, hh, ww, BLOCK_M=body.block_m, C=body.cpad, K=32, CIN=3, num_warps=body.warps)
    torch.cuda.synchronize()

    codes = codes_buf.reshape(-1)                # plain (H, W, C) int8 codes the hops read
    cpad = body.cpad
    BM = body.block_m
    warps = body.warps
    fold = body.fold
    launches = body._launches
    n_hops = len(launches)

    padsz = (H + 2) * (W + 2) * cpad
    # ZEROS, not empty: the shipped chain's halo border is zeroed once per frame (Int8Body._halo is torch.zeros), so
    # an uninitialised buffer here makes the REFERENCE wrong within sixteen rows of the frame's top and bottom - which
    # is exactly the 30 differing rows the first correct band run showed against it.
    pad_a, pad_b, pad_c = (torch.zeros(padsz, dtype=torch.int8, device=dev) for _ in range(3))
    out_full = torch.empty(H * W * cpad, dtype=torch.int8, device=dev)

    def hop(src, dst, launch, rp, wp, rows, grid):
        hop_padded_kernel[grid](src, launch["w"], launch["mn"], SHIFT, launch["vec"], launch["bias"],
                                launch["slope"], launch["os"], dst, rows, W, BLOCK_M=BM, C=cpad,
                                READ_PADDED=rp, WRITE_PADDED=wp, FOLD=fold, num_warps=warps)

    def shipped():
        grid = (H * W // BM,)
        src = codes
        used = launches[: args.hops] if args.hops else launches
        for k, launch in enumerate(used):
            if k == 0:
                dst, rp, wp = pad_a, 0, 1
            elif k == len(used) - 1:
                dst, rp, wp = out_full, 1, 0
            else:
                dst, rp, wp = (pad_a, pad_b, pad_c)[k % 3], 1, 1
            hop(src, dst, launch, rp, wp, H, grid)
            src = dst

    def make_band(R):
        """A correct band: compute R + 2*RECEPTIVE_FIELD rows, write the middle R.

        Sixteen 3x3 hops need 16 rows of context per side, so a band's chain must be run on a taller slab; that
        overhead is part of the schedule's cost and is included in the timing here (the first version of this probe
        omitted it and could only give a lower bound).
        """
        n_bands = H // R
        Bh = R + 2 * RECEPTIVE_FIELD                       # rows actually computed
        band_pad = (Bh + 2) * (W + 2) * cpad
        # ONE input slab PER BAND. A single shared slab is refilled for every band by build_inputs(), so by the time
        # the chain runs it holds the LAST band's rows and every other band computes from the wrong input - which is
        # what produced 25% "differing codes" in the earlier runs of this probe, not the halo.
        b_ins = [torch.zeros((Bh + 2) * (W + 2) * cpad, dtype=torch.int8, device=dev) for _ in range(n_bands)]
        b_p0 = torch.zeros(band_pad, dtype=torch.int8, device=dev)
        b_p1 = torch.zeros(band_pad, dtype=torch.int8, device=dev)
        b_out = torch.empty(Bh * W * cpad, dtype=torch.int8, device=dev)
        grid = (Bh * W // BM,)

        def build_inputs():
            src = codes.view(H, W, cpad)
            for b in range(n_bands):
                r0 = b * R
                slab = b_ins[b].view(Bh + 2, W + 2, cpad)
                slab.zero_()
                for j in range(Bh + 2):
                    r = r0 - RECEPTIVE_FIELD + j - 1
                    if 0 <= r < H:
                        slab[j, 1:W + 1].copy_(src[r])

        def run(sink=None):
            for b in range(n_bands):
                r0 = b * R
                src_a = b_ins[b]
                used = launches[: args.hops] if args.hops else launches
                # the band's out-of-frame rows are PADDING and must stay zero at every hop. The shipped chain never
                # computes them (its padded border is zeroed and the hops write only the interior); a band computes
                # them from inside-frame data instead, so each hop leaks one row of "computed padding" into the next
                # hop's boundary - which is exactly the N-1 differing rows per frame end that the --hops sweep shows.
                bad_top = max(0, RECEPTIVE_FIELD - r0)
                bad_bot = max(0, (r0 - RECEPTIVE_FIELD + Bh) - H)
                for k, launch in enumerate(used):
                    last = k == len(used) - 1
                    dst = b_out if last else (b_p0 if k % 2 == 0 else b_p1)
                    hop(src_a, dst, launch, 1, 0 if last else 1, Bh, grid)
                    if not last:
                        view = dst.view(Bh + 2, W + 2, cpad)
                        if bad_top:
                            view[1:1 + bad_top].zero_()
                        if bad_bot:
                            view[1 + Bh - bad_bot:1 + Bh].zero_()
                    src_a = dst
                if sink is not None:
                    sink.view(H, W, cpad)[r0:r0 + R].copy_(
                        b_out.view(Bh, W, cpad)[RECEPTIVE_FIELD:RECEPTIVE_FIELD + R])

        return run, build_inputs, n_bands

    def timed(fn):
        fn()
        torch.cuda.synchronize()
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record()
        for _ in range(args.iters):
            fn()
        b.record()
        torch.cuda.synchronize()
        return a.elapsed_time(b) / args.iters

    base_vals = [timed(shipped) for _ in range(args.rounds)]
    base = statistics.median(base_vals[1:]) if len(base_vals) > 1 else base_vals[0]
    shipped()
    torch.cuda.synchronize()
    ref = out_full.clone()
    body_diff = int((ref.view(H, W, cpad).to(torch.int16) != ref_body.view(H, W, cpad).to(torch.int16)).sum().item())
    body_rows = int((ref.view(H, W, cpad) != ref_body.view(H, W, cpad)).any(dim=-1).any(dim=-1).sum().item())
    print(json.dumps({"arm": "shipped", "vs_body_codes_differ": body_diff, "vs_body_rows_differ": body_rows,
                      "body_codes": int(ref_body.numel())}))
    print(json.dumps({"arm": "shipped", "ms_per_frame": round(base, 3), "rounds": [round(v, 3) for v in base_vals],
                      "hops": n_hops}))

    arms = {}
    for R in [int(v) for v in args.bands.split(",") if v.strip()]:
        if H % R:
            print(json.dumps({"band": R, "skipped": "1080 is not divisible by it"}))
            continue
        run, build_inputs, n_bands = make_band(R)
        build_inputs()
        torch.cuda.synchronize()
        vals = [timed(run) for _ in range(args.rounds)]
        ms = statistics.median(vals[1:]) if len(vals) > 1 else vals[0]
        got = torch.empty(H * W * cpad, dtype=torch.int8, device=dev)
        run(got)
        torch.cuda.synchronize()
        # the band carries its own halo, so the whole frame must match - no margin
        d_ref = ref.view(H, W, cpad).to(torch.int16)
        d_got = got.view(H, W, cpad).to(torch.int16)
        dmap = (d_ref != d_got).any(dim=-1)                          # (H, W): pixels with any differing channel
        per_row = dmap.any(dim=-1)                                   # rows with any differing code
        px_per_row = dmap.sum(dim=-1)
        worst_rows = sorted(((int(px_per_row[r]), r) for r in range(H) if per_row[r]), reverse=True)[:5]
        if worst_rows:
            r0w = worst_rows[0][1]
            cols = dmap[r0w].nonzero().flatten()
            print(json.dumps({"diff_profile": {"worst_rows": worst_rows,
                                               "worst_row_cols": [int(cols[0]), int(cols[-1])],
                                               "worst_row_n_cols": int(cols.numel()),
                                               "total_pixels": int(dmap.sum().item())}}))
        rows_bad = int(per_row.sum())
        idx = per_row.nonzero().flatten().tolist()
        diff = (d_ref != d_got).sum().item()
        total = d_ref.numel()
        halo_rows = 2 * RECEPTIVE_FIELD
        arm_body_diff = int((d_got != ref_body.view(H, W, cpad).to(torch.int16)).sum().item())
        arm_body_rows = int((d_got != ref_body.view(H, W, cpad).to(torch.int16)).any(dim=-1).any(dim=-1).sum().item())
        arms[f"band {R}"] = {
            "vs_body_codes_differ": arm_body_diff, "vs_body_rows_differ": arm_body_rows,
            "ms_per_frame": round(ms, 3), "rounds": [round(v, 3) for v in vals], "launches": n_bands * n_hops,
            "vs_shipped": round(ms / base, 3),
            "codes_differ": int(diff), "codes": int(total),
            "rows_with_any_diff": rows_bad,
            "row_index_range": [idx[0], idx[-1]] if idx else [],
            "band_boundaries": [b * R for b in range(1, n_bands)],
            "computed_rows_share": round(R / (R + halo_rows), 4),
            "halo_inflated_estimate_ms": round(ms * (R + halo_rows) / R, 3),
            "halo_inflated_vs_shipped": round(ms * (R + halo_rows) / R / base, 3),
        }
        print(json.dumps({"band": R, **arms[f"band {R}"]}))

    if args.hops_sweep:
        R = int([v for v in args.bands.split(",") if v.strip()][-1] if args.bands else 1080)
        run, build_inputs, _ = make_band(R)
        build_inputs()
        torch.cuda.synchronize()
        sweep = {}
        for nh in [int(v) for v in args.hops_sweep.split(",") if v.strip()]:
            args.hops = nh
            shipped()
            torch.cuda.synchronize()
            ref_nh = out_full.clone()
            got_nh = torch.empty(H * W * cpad, dtype=torch.int8, device=dev)
            run(got_nh)
            torch.cuda.synchronize()
            dmap = (ref_nh.view(H, W, cpad).to(torch.int16) != got_nh.view(H, W, cpad).to(torch.int16))
            rows = int(dmap.any(dim=-1).any(dim=-1).sum().item())
            per_row = dmap.any(dim=-1).sum(dim=-1)
            first_rows = [int(i) for i in per_row.nonzero().flatten()[:6].tolist()]
            sweep[nh] = {"codes_differ": int(dmap.sum().item()), "rows_differ": rows, "first_bad_rows": first_rows}
            print(json.dumps({"hops": nh, **sweep[nh]}))
        args.hops = 0
        res = {"frame": args.frame, "hops": n_hops, "hops_sweep": sweep, "width": W, "height": H, "channels": cpad,
               "shipped_ms": round(base, 3), "arms": arms,
               "note": "band arm computes R+32 rows per band; every arm must be 0 differing against the body"}
    else:
        res = {"frame": args.frame, "hops": n_hops, "width": W, "height": H, "channels": cpad,
               "shipped_ms": round(base, 3), "arms": arms,
               "note": ("band arm computes R+32 rows per band (the halo is included in the timing) and keeps the "
                        "out-of-frame padding rows zero at every hop; every arm must be 0 differing against the body")}
    print(json.dumps({"summary": {k: {"vs": v["vs_shipped"], "halo_inflated": v["halo_inflated_vs_shipped"],
                                      "codes_differ": v["codes_differ"]} for k, v in arms.items()}}, indent=1))
    if args.out_file:
        os.makedirs(os.path.dirname(args.out_file), exist_ok=True)
        with open(args.out_file, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
