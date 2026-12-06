#!/usr/bin/env python3
"""Deck motion harness: record a real open and close at 60 fps and score NAMED invariants.

Every check is a marker with a stable id, so a regression names itself instead of hiding in a screenshot:

    [PASS] open-m1-start-shows-face      the card shows its picture and name, no body plate
    [FAIL] open-m2-body-hidden-before-35 the form's content must not paint before FACE_FADE
    ...

Usage (a live instance must already be running, see `live.sh up`):

    python3 harness/scripts/deck_motion_probe.py --display :96 --control <dir> [--tile upscale]
                                                  [--out /tmp/opencode/deck-probe]

Exit code 1 if any marker fails.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
FFMPEG = REPO / "bin" / "ffmpeg"
FRAME_W, FRAME_H = 1900, 1200


# ---------------------------------------------------------------------------- control channel


def ask(control: Path, verb: str, seconds: float = 10.0) -> dict:
    request_id = uuid.uuid4().hex[:10]
    answers = control / "answers"
    answers.mkdir(parents=True, exist_ok=True)
    target = answers / f"{request_id}.json"
    (control / "request").write_text(f"{verb}#{request_id}", encoding="utf-8")
    deadline = time.time() + seconds
    while time.time() < deadline:
        if target.exists():
            try:
                return json.loads(target.read_text(encoding="utf-8"))
            except ValueError:
                pass
        time.sleep(0.01)
    raise SystemExit(f"control channel did not answer {verb!r}")


def widget_rect(answer: dict) -> tuple[int, int, int, int]:
    x, y = answer["global"]
    w, h = answer["size"]
    return int(x), int(y), int(w), int(h)


# ---------------------------------------------------------------------------- recording


def record(display: str, out: Path, click: tuple[int, int], seconds: float = 1.8) -> list[Path]:
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    env = dict(os.environ, DISPLAY=display)
    grab = subprocess.Popen(
        [str(FFMPEG), "-hide_banner", "-loglevel", "error", "-y",
         "-f", "x11grab", "-framerate", "60",
         "-video_size", f"{FRAME_W}x{FRAME_H}", "-i", f"{display}.0+0,0",
         "-t", str(seconds), str(out / "clip.mkv")],
        env=env,
    )
    time.sleep(0.5)
    subprocess.run(["xdotool", "mousemove", str(click[0]), str(click[1]), "click", "1"], env=env, check=True)
    grab.wait()
    subprocess.run([str(FFMPEG), "-hide_banner", "-loglevel", "error", "-y",
                    "-i", str(out / "clip.mkv"), str(out / "f-%03d.png")], check=True)
    return sorted(out.glob("f-*.png"))


def frame(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.int16)


PAGE = np.array([239, 233, 220], dtype=np.int16)


def _luma(image: np.ndarray) -> np.ndarray:
    return image.mean(axis=2)


def deck_stage_rect(control: Path, tile: str) -> tuple[int, int, int, int]:
    """The deck's own rect while the card is open - the strip the analysis is clipped to."""
    answer = ask(control, "state:pipelineDeck")
    return widget_rect(answer)


def moved_box(reference: np.ndarray, image: np.ndarray, strip: tuple[int, int, int, int]) -> tuple[int, int, int, int] | None:
    """The card's box: what changed inside the stage strip since the pre-click frame."""
    left, top, right, bottom = strip
    diff = np.abs(image[top:bottom, left:right] - reference[top:bottom, left:right]).sum(axis=2)
    ys, xs = np.where(diff > 40)
    if xs.size < 400:
        return None
    return left + int(xs.min()), top + int(ys.min()), left + int(xs.max()), top + int(ys.max())


def _bezier(count: int = 240) -> tuple[np.ndarray, np.ndarray]:
    """The deck's own open/close curve: `fromCubicBezier((0.45, 0), (0.80, 1))` (see `deck._motion_curve`)."""
    t = np.linspace(0.0, 1.0, count)
    x = 3 * (1 - t) ** 2 * t * 0.45 + 3 * (1 - t) * t ** 2 * 0.80 + t ** 3
    y = 3 * (1 - t) ** 2 * t * 0.0 + 3 * (1 - t) * t ** 2 * 1.0 + t ** 3
    return x, y


_BEZIER_X, _BEZIER_Y = _bezier()


def eased(fraction: float) -> float:
    return float(np.interp(max(0.0, min(1.0, fraction)), _BEZIER_X, _BEZIER_Y))


def lerp_rect(a: tuple[int, int, int, int], b: tuple[int, int, int, int], value: float) -> tuple[int, int, int, int]:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return (
        int(round(ax + (bx - ax) * value)), int(round(ay + (by - ay) * value)),
        int(round(aw + (bw - aw) * value)), int(round(ah + (bh - ah) * value)),
    )


def body_rect(box: tuple[int, int, int, int], scale: float) -> tuple[int, int, int, int]:
    """(left, top, right, bottom) of the card's body: under the header band, inside the box."""
    x, y, w, h = box
    band = int(round(116 * scale))
    pad = max(4, int(8 * scale))
    return x + pad, y + band, x + w - pad, y + h - 4


def ink(image: np.ndarray, rect: tuple[int, int, int, int]) -> tuple[int, float]:
    """(count, mean luma) of the text-dark pixels inside *rect*."""
    left, top, right, bottom = rect
    crop = _luma(image[max(0, top): bottom, max(0, left): right])
    if crop.size == 0:
        return 0, 255.0
    dark = crop[crop < 140]
    if dark.size == 0:
        return 0, 255.0
    return int(dark.size), float(dark.mean())


def near_white(pixel: np.ndarray, tolerance: int = 6) -> bool:
    return bool(np.all(np.abs(pixel.astype(np.int16) - 255) <= tolerance))


class Report:
    """Named markers, each PASS/FAIL with the number behind it."""

    def __init__(self) -> None:
        self.rows: list[tuple[str, bool, str]] = []

    def check(self, marker: str, ok: bool, detail: str) -> None:
        self.rows.append((marker, bool(ok), detail))

    def emit(self) -> int:
        failed = 0
        for marker, ok, detail in self.rows:
            print(f"[{'PASS' if ok else 'FAIL'}] {marker:34s} {detail}")
            if not ok:
                failed += 1
        print(f"\n{len(self.rows) - failed}/{len(self.rows)} markers pass")
        return 1 if failed else 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--display", required=True)
    parser.add_argument("--control", required=True)
    parser.add_argument("--tile", default="upscale")
    parser.add_argument("--out", default="/tmp/opencode/deck-probe")
    parser.add_argument("--record", action="store_true", help="write the metrics as the baseline")
    parser.add_argument("--baseline", default="", help="compare against this baseline json")
    args = parser.parse_args()

    control = Path(args.control)
    out = Path(args.out)
    report = Report()

    tile = ask(control, f"state:deckTile_{args.tile}")
    tx, ty, tw, th = widget_rect(tile)
    open_frames = record(args.display, out / "open", (tx + tw // 2, ty + th // 2))
    frames = [frame(path) for path in open_frames]

    stage = deck_stage_rect(control, args.tile)
    sx, sy, sw, sh = stage
    scale = max(0.5, sh / 589.0)          # 589 design px is the stage at 1x (the deck's own trace)
    # the deck puts the stage at rail + gap from its own left edge (RAIL_WIDTH 112, GAP 16)
    stage_card = (sx + int(round(128 * scale)), sy, sw - int(round(128 * scale)), sh)
    strip = (stage_card[0], sy, sx + sw, sy + sh)
    reference = frames[0]

    def settle() -> np.ndarray:
        return frames[-1]

    settled = settle()
    settled_box = (tx, ty, tw, th)
    settled_ink = ink(settled, body_rect(stage_card, scale))

    moved = [i for i in range(1, len(frames)) if moved_box(reference, frames[i], strip) is not None]
    if not moved:
        report.check("open-m0-card-moves", False, "no motion in the capture")
        return report.emit()
    start_i, end_i = moved[0], moved[-1]
    span = max(1, end_i - start_i)

    tile_rect = (tx, ty, tw, th)

    def during(fraction: float) -> tuple[np.ndarray, tuple[int, int, int, int]]:
        image = frames[min(len(frames) - 1, start_i + int(span * fraction))]
        return image, lerp_rect(tile_rect, stage_card, eased(fraction))

    early, early_box = during(0.10)
    early_ink = ink(early, body_rect(early_box, scale))
    report.check(
        "open-m1-form-hidden-at-start",
        early_ink[0] <= max(1, int(settled_ink[0] * 0.25)),
        f"body ink {early_ink[0]}px at 10% vs {settled_ink[0]}px settled",
    )

    middle, mid_box = during(0.55)
    mid_ink = ink(middle, body_rect(mid_box, scale))
    fading = mid_ink[0] >= max(1, int(settled_ink[0] * 0.3)) and mid_ink[1] > settled_ink[1] + 18
    report.check(
        "open-m2-content-fades-in",
        fading,
        f"body ink {mid_ink[0]}px at 55%, mean {mid_ink[1]:.0f} (settled {settled_ink[0]}px, {settled_ink[1]:.0f})",
    )

    report.check(
        "open-m3-settles-opaque",
        settled_ink[0] > mid_ink[0] * 0.8 and settled_ink[1] <= mid_ink[1],
        f"settled {settled_ink[0]}px mean {settled_ink[1]:.0f}",
    )

    edges = {}
    if mid_box is not None:
        bx, by, bw, bh = mid_box
        left, top, right, bottom = bx, by, bx + bw, by + bh
        mid_x, mid_y = (left + right) // 2, (top + bottom) // 2
        edges = {
            "top": middle[top + 1, mid_x], "bottom": middle[bottom - 1, mid_x],
            "left": middle[mid_y, left + 1], "right": middle[mid_y, right - 1],
        }
    report.check(
        "open-m4-plate-not-over-the-ring",
        bool(edges) and not any(near_white(pixel) for pixel in edges.values()),
        "card edges " + ", ".join(f"{k}={tuple(int(v) for v in p)}" for k, p in edges.items()),
    )

    close = ask(control, f"state:deckClose_{args.tile}")
    cx, cy, cw, ch = widget_rect(close)
    close_frames = record(args.display, out / "close", (cx + cw // 2, cy + ch // 2))
    cframes = [frame(path) for path in close_frames]
    c_reference = cframes[0]
    c_moved = [i for i in range(1, len(cframes)) if moved_box(c_reference, cframes[i], strip) is not None]
    if not c_moved:
        report.check("close-m0-card-moves", False, "no motion in the close capture")
        return report.emit()
    c_start, c_end = c_moved[0], c_moved[-1]
    c_span = max(1, c_end - c_start)

    def close_at(fraction: float) -> tuple[np.ndarray, tuple[int, int, int, int]]:
        image = cframes[min(len(cframes) - 1, c_start + int(c_span * fraction))]
        return image, lerp_rect(stage_card, tile_rect, eased(fraction))

    early, early_box = close_at(0.05)
    late, late_box = close_at(0.55)
    early_ink = ink(early, body_rect(early_box, scale))
    late_ink = ink(late, body_rect(late_box, scale)) if late_box else (0, 255.0)
    report.check(
        "close-m1-content-fades-out",
        late_ink[0] <= max(1, int(early_ink[0] * 0.6)) and late_ink[1] >= early_ink[1],
        f"body ink {early_ink[0]}px/{early_ink[1]:.0f} at 5% -> {late_ink[0]}px/{late_ink[1]:.0f} at 55%",
    )

    left, top, right, bottom = body_rect(late_box, scale)
    crop = late[max(0, top): bottom, max(0, left): right]
    white = int((np.abs(crop - 255).sum(axis=2) <= 12).sum())
    report.check(
        "close-m2-no-flat-white-plate",
        white < 1500,
        f"{white} pure-white pixels inside the closing body",
    )

    metrics = {
        "open.early_ink": early_ink[0], "open.mid_ink": mid_ink[0], "open.mid_mean": round(mid_ink[1], 1),
        "open.settled_ink": settled_ink[0], "open.settled_mean": round(settled_ink[1], 1),
        "close.early_ink": early_ink[0], "close.late_ink": late_ink[0],
        "close.early_mean": round(early_ink[1], 1), "close.late_mean": round(late_ink[1], 1),
        "close.body_white": white,
    }
    baseline_path = out / "baseline.json"
    if args.record:
        baseline_path.write_text(json.dumps(metrics, indent=1), encoding="utf-8")
        print(f"baseline written: {baseline_path}")
    elif args.baseline:
        base = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
        for key, value in metrics.items():
            reference = base.get(key)
            if reference is None:
                continue
            tolerance = max(0.2 * abs(reference), 30 if "ink" in key or "white" in key else 12)
            ok = abs(value - reference) <= tolerance
            report.check(f"drift-{key}", ok, f"{value} vs baseline {reference} (tol {tolerance:.0f})")

    print(f"\nframes: open {len(frames)}, close {len(cframes)}; stage {stage}; artifacts in {out}")
    print(json.dumps(metrics))
    return report.emit()


if __name__ == "__main__":
    raise SystemExit(main())
