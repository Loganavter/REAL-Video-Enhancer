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


def card_size(image: np.ndarray, strip: tuple[int, int, int, int], reference: np.ndarray) -> int:
    """How many pixels changed inside the stage strip - monotonic through a flight, so frames can be paired."""
    left, top, right, bottom = strip
    diff = np.abs(image[top:bottom, left:right] - reference[top:bottom, left:right]).sum(axis=2)
    return int((diff > 40).sum())


def pair_frames(run: list[np.ndarray], ref: list[np.ndarray], strip, ref_static: np.ndarray) -> list[tuple[int, int]]:
    """Pair each run frame with the reference frame of the same flight phase (closest changed area)."""
    ref_sizes = [card_size(image, strip, ref_static) for image in ref]
    pairs = []
    for index, image in enumerate(run):
        size = card_size(image, strip, ref_static)
        if size < 400:
            continue
        best = min(range(len(ref)), key=lambda j: abs(ref_sizes[j] - size))
        pairs.append((index, best))
    return pairs


def content_alpha(run: np.ndarray, ref: np.ndarray, strip, body_colour: float = 255.0) -> tuple[float, int]:
    """How opaque the run's form is where the reference had dark ink.

    On the same flight phase both frames draw the same form at the same place; the run's ink is the reference's ink
    blended toward the body colour by the content's opacity. alpha = (body - run) / (body - ref) averaged over the
    reference's ink, which is exactly the fade's value - and 1.0 for a build that does not fade at all.
    """
    left, top, right, bottom = strip
    ref_grey = ref[top:bottom, left:right].mean(axis=2)
    run_grey = run[top:bottom, left:right].mean(axis=2)
    ink = ref_grey < 120
    if ink.sum() < 200:
        return -1.0, int(ink.sum())
    ref_values = ref_grey[ink]
    run_values = run_grey[ink]
    denominators = body_colour - ref_values
    usable = denominators > 40
    if usable.sum() < 100:
        return -1.0, int(ink.sum())
    values = (body_colour - run_values[usable]) / denominators[usable]
    return float(np.median(values)), int(ink.sum())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--display", required=True)
    parser.add_argument("--control", required=True)
    parser.add_argument("--tile", default="upscale")
    parser.add_argument("--out", default="/tmp/opencode/deck-probe")
    parser.add_argument("--reference", default="harness/fixtures/deck-reference",
                        help="frames + baseline.json of the accepted build")
    args = parser.parse_args()

    control = Path(args.control)
    out = Path(args.out)
    reference = Path(args.reference)
    report = Report()

    ref_open = sorted((reference / "open").glob("f-*.png"))
    ref_close = sorted((reference / "close").glob("f-*.png"))
    if not ref_open or not ref_close:
        report.check("ref-present", False, f"no reference frames under {reference}")
        return report.emit()
    ref_open_frames = [frame(path) for path in ref_open]
    ref_close_frames = [frame(path) for path in ref_close]

    tile = ask(control, f"state:deckTile_{args.tile}")
    tx, ty, tw, th = widget_rect(tile)
    open_frames = record(args.display, out / "open", (tx + tw // 2, ty + th // 2))
    frames = [frame(path) for path in open_frames]

    stage = deck_stage_rect(control, args.tile)
    sx, sy, sw, sh = stage
    scale = max(0.5, sh / 589.0)
    strip = (sx + int(round(128 * scale)), sy, sx + sw, sy + sh)
    ref_static = ref_open_frames[0]

    pairs = pair_frames(frames, ref_open_frames, strip, ref_static)
    if len(pairs) < 8:
        report.check("open-m0-flight-recorded", False, f"only {len(pairs)} paired frames")
        return report.emit()

    alphas = []
    doubled = 0
    for run_index, ref_index in pairs:
        alpha, ink = content_alpha(frames[run_index], ref_open_frames[ref_index], strip)
        if alpha > 0:
            alphas.append((run_index, alpha))
        run_ink = int((frames[run_index][strip[1]:strip[3], strip[0]:strip[2]].mean(axis=2) < 120).sum())
        ref_ink = int((ref_open_frames[ref_index][strip[1]:strip[3], strip[0]:strip[2]].mean(axis=2) < 120).sum())
        if ref_ink > 400 and run_ink > ref_ink * 1.35:
            doubled += 1

    report.check(
        "open-m1-no-doubled-content",
        doubled == 0,
        f"{doubled} frames carry far more ink than the reference (a doubled snapshot)",
    )
    early = [a for i, a in alphas if i <= pairs[0][0] + max(2, len(pairs) // 8)]
    if early:
        report.check(
            "open-m2-alpha-at-start",
            0.55 <= float(np.mean(early)) <= 0.92,
            f"content alpha {np.mean(early):.2f} over the first frames (reference build: 1.00)",
        )
    late = [a for i, a in alphas if i >= pairs[-1][0] - max(2, len(pairs) // 8)]
    if late and early:
        report.check(
            "open-m3-alpha-climbs",
            float(np.mean(late)) > float(np.mean(early)) + 0.05,
            f"alpha {np.mean(early):.2f} -> {np.mean(late):.2f}",
        )
    if alphas:
        report.check(
            "open-m4-lands-opaque",
            alphas[-1][1] >= 0.93,
            f"alpha {alphas[-1][1]:.2f} on the last paired frame",
        )

    close = ask(control, f"state:deckClose_{args.tile}")
    cx, cy, cw, ch = widget_rect(close)
    close_frames = record(args.display, out / "close", (cx + cw // 2, cy + ch // 2))
    cframes = [frame(path) for path in close_frames]
    cpairs = pair_frames(cframes, ref_close_frames, strip, ref_close_frames[0])
    calphas = []
    for run_index, ref_index in cpairs:
        alpha, _ink = content_alpha(cframes[run_index], ref_close_frames[ref_index], strip)
        if alpha > 0:
            calphas.append((run_index, alpha))
    if len(calphas) >= 6:
        first = float(np.mean([a for i, a in calphas[: max(2, len(calphas) // 6)]]))
        last = float(np.mean([a for i, a in calphas[-max(2, len(calphas) // 6):]]))
        report.check(
            "close-m1-alph-paths-down",
            first - last > 0.15,
            f"content alpha {first:.2f} -> {last:.2f} through the close",
        )
    else:
        report.check("close-m1-alph-paths-down", False, "too few paired close frames")

    print(f"\nframes: open {len(frames)} paired {len(pairs)}, close {len(cframes)} paired {len(cpairs)}")
    print(f"open alpha by phase: " + " ".join(f"{a:.2f}" for _i, a in alphas[::max(1, len(alphas)//6)]))
    print(f"close alpha by phase: " + " ".join(f"{a:.2f}" for _i, a in calphas[::max(1, len(calphas)//6)]))
    return report.emit()


if __name__ == "__main__":
    raise SystemExit(main())
