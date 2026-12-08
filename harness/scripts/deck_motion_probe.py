#!/usr/bin/env python3
"""Deck motion harness: record a real open and close at 60 fps and score NAMED invariants.

Every check is a marker with a stable id, so a regression names itself instead of hiding in a screenshot:

    [PASS] open-m1d-fade-matches-deck   worst |screen - deck| 0.04 over 9 frames (alpha 0.86..0.97)
    [FAIL] open-m1c-no-punch-through    1 frame shows the page inside the card: punch-062.png
    [FAIL] open-m0b-paired              only 3 frames joined (residual 0.42) - the instrument could not judge

How a frame is judged (this is the part that keeps the harness from lying):

1. The deck records every painted tick in `DeckTile.flight_ticks()`: the tick's own clock, an absolute
   `time.monotonic()` stamp, the flight's LINEAR progress, the alpha it applied, whether its fade snapshot painted,
   the snapshot's rect, the card's rect, the VISIBLE body rect and the corner radius.
2. The recorder stamps the same system-wide clock (`CLOCK_MONOTONIC`), so each frame is joined to the tick it was
   painted in by TIME. The join's offset absorbs the encoder's start latency and is then VERIFIED: the card area
   measured in the frame must match the card rect the joined tick claims.
3. The frame is judged against THAT tick's numbers, in card-local coordinates (the content travels and is clipped by
   the card, it never scales):
   * contrast over the visible card = tick alpha  -> a fade that ends early, an opaque snapshot over a faded panel,
     a doubled render or a blank card all move it;
   * a page-coloured pixel inside the card that the settled frame shows as plate/content -> a punched-through hole;
   * the panel's own ink appearing OUTSIDE the card's rect -> the snapshot drawn at the wrong size (the owner's
     "giant On over the faint one").

Usage (a live instance must already be running, see `src/devtools/live/live.sh up`):

    python3 harness/scripts/deck_motion_probe.py --display :96 --control <dir> [--tile upscale]
                                                  [--out /tmp/opencode/deck-probe]

Exit: 0 all markers pass, 1 a marker failed, 3 the INSTRUMENT could not judge (drive, capture or join), 2 usage.
`--record` WRITES the noise-model thresholds and runs no acceptance marker (its exit code is not a verdict).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import time
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
FFMPEG = REPO / "bin" / "ffmpeg"
FRAME_W, FRAME_H = 1900, 1200
FPS = 60.0

PAGE = np.array([239, 233, 220], dtype=np.int16)


# ---------------------------------------------------------------------------- control channel


class ControlUnavailable(RuntimeError):
    """The app's control channel did not answer: an INSTRUMENT failure, never a product verdict."""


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
    raise ControlUnavailable(f"control channel did not answer {verb!r}")


def ask_optional(control: Path, verb: str, seconds: float = 5.0) -> dict | None:
    """The same question, but "no answer" is a fact to report rather than a crash."""
    try:
        return ask(control, verb, seconds)
    except ControlUnavailable:
        return None


def _click(display: str, point: tuple[int, int]) -> None:
    subprocess.run(["xdotool", "mousemove", str(point[0]), str(point[1]), "click", "1"],
                   env=dict(os.environ, DISPLAY=display), check=True)


def wait_stable(control: Path, verb: str, timeout: float = 6.0, quiet: float = 0.20) -> dict | None:
    """Ask until the answer stops changing: the deck lays its tiles out (and scrolls) on startup.

    A click at a rect measured while the page is still moving lands on nothing - measured 2026-12-06: the same
    build opened from a hand click two minutes after boot and missed from the harness's first click.
    """
    deadline = time.time() + timeout
    previous = None
    while time.time() < deadline:
        answer = ask_optional(control, verb, 3)
        if answer is None:
            return None
        current = (tuple(answer.get("global") or ()), tuple(answer.get("size") or ()))
        if previous == current:
            return answer
        previous = current
        time.sleep(quiet)
    return ask_optional(control, verb, 3)


def widget_rect(answer: dict) -> tuple[int, int, int, int]:
    x, y = answer["global"]
    w, h = answer["size"]
    return int(x), int(y), int(w), int(h)


# ---------------------------------------------------------------------------- recording


def record(display: str, out: Path, click: tuple[int, int], seconds: float = 1.8,
           control: Path | None = None, verb: str | None = None):
    """Record *seconds* at 60 fps, click mid-clip; returns (frames, t_grab, t_click) on the harness's clock.

    `time.monotonic()` is CLOCK_MONOTONIC on Linux - the same system-wide clock the app stamps its ticks with - so
    the two processes can be joined without a shared file. The encoder's start latency is unknown; it is absorbed by
    the join offset, and the join is then verified against the card's own area.
    """
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    env = dict(os.environ, DISPLAY=display)
    t_grab = time.monotonic()
    grab = subprocess.Popen(
        [str(FFMPEG), "-hide_banner", "-loglevel", "error", "-y",
         "-f", "x11grab", "-framerate", "60",
         "-video_size", f"{FRAME_W}x{FRAME_H}", "-i", f"{display}.0+0,0",
         "-t", str(seconds), str(out / "clip.mkv")],
        env=env,
    )
    time.sleep(0.5)
    t_click = time.monotonic()
    if control is not None and verb:
        # The click is delivered by the APP's own event loop (`click:<objectName>@x,y`). An X click through xdotool
        # competed with the recorder's own x11grab and, on a loaded machine, never reached the widget: the card did
        # not open and the run read "the fade has no ramp" (measured 2026-12-06 - the same click from a hand opened
        # it). In-process delivery has no such race.
        ask(control, verb, seconds=10.0)
    else:
        subprocess.run(["xdotool", "mousemove", str(click[0]), str(click[1]), "click", "1"], env=env, check=True)
    grab.wait()
    subprocess.run([str(FFMPEG), "-hide_banner", "-loglevel", "error", "-y",
                    "-i", str(out / "clip.mkv"), str(out / "f-%03d.png")], check=True)
    return sorted(out.glob("f-*.png")), t_grab, t_click


def frame(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.int16)


def _luma(image: np.ndarray) -> np.ndarray:
    return image.mean(axis=2)


def deck_stage_rect(control: Path) -> tuple[int, int, int, int]:
    return widget_rect(ask(control, "state:pipelineDeck"))


# ---------------------------------------------------------------------------- the deck's own ticks


def _bracket_list(line: str, key: str):
    """The JSON list that follows *key* in a trace line (the line may carry other fields after it)."""
    start = line.find(key)
    if start < 0:
        return []
    start += len(key)
    depth = 0
    for index in range(start, len(line)):
        char = line[index]
        if char == "[":
            depth += 1
        elif char == "]":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(line[start:index + 1])
                except ValueError:
                    return []
    return []


def _scalar(line: str, key: str) -> str:
    start = line.find(key)
    if start < 0:
        return ""
    start += len(key)
    end = line.find(" ", start)
    return line[start:] if end < 0 else line[start:end]


def trace_lines(log_path: Path, tile: str) -> list[dict]:
    """Every `deck-*` trace line for *tile*: its ticks at that instant, and its violation list."""
    found: list[dict] = []
    if not log_path.exists():
        return found
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.startswith("deck-") or f" {tile}:" not in line:
            continue
        found.append({
            "tag": line.split(" ", 1)[0][5:],
            "ticks": _bracket_list(line, "ticklog="),
            "violations": _bracket_list(line, "violations="),
            "alphas": [float(v) for v in _bracket_list(line, "alphas=")],
        })
    return found


def journal(lines: list[dict]) -> list[tuple]:
    """All ticks over all trace lines, deduplicated by their wall stamp and sorted by it (the log accumulates)."""
    seen: dict[float, tuple] = {}
    for line in lines:
        for tick in line["ticks"]:
            seen[round(float(tick[1]), 4)] = tuple(tick)
    return [seen[key] for key in sorted(seen)]


def gesture_ticks(all_ticks: list[tuple], t_click: float, rising: bool) -> list[tuple]:
    """The ticks of the gesture that started at *t_click*: the journal is a rolling record, not a per-flight one."""
    window = [tick for tick in all_ticks if t_click - 0.02 <= float(tick[1]) <= t_click + 1.5]
    if not window:
        return []
    # Keep the journal's own order and cut at the first turn-around: the LAST tick of a flight has the picture
    # dropped again (morph 1.0), so filtering by "the picture was the paint" truncated the ramp at its top
    # (measured 2026-12-06: the open's record ended at p=0.75).
    # Keep the first contiguous flight: stop where the alpha turns around (the next gesture's ticks are later).
    chosen = [window[0]]
    for tick in window[1:]:
        previous = float(chosen[-1][3])
        current = float(tick[3])
        # The journal is ROLLING and the deck's clock (`ms`) restarts with every gesture: a `ms` that goes BACKWARDS is
        # a different flight - the settle's own paint after a new `begin_paint_blend`, or the next gesture's first
        # tick. Slicing across that made a ramp report "16 ticks over -1 ms" (measured 2026-12-07).
        if float(tick[0]) < float(chosen[-1][0]):
            break
        if rising and current < previous - 0.05:
            break
        if not rising and current > previous + 0.05:
            break
        chosen.append(tick)
    return chosen


def all_violations(lines: list[dict]) -> list:
    found: list = []
    for line in lines:
        found.extend(line["violations"] or [])
    return found


def value_at(ticks: list, progress: float) -> float | None:
    """The alpha the deck applied at the tick nearest *progress* (None when the flight never got there)."""
    if not ticks:
        return None
    best = min(ticks, key=lambda tick: abs(float(tick[2]) - progress))
    if abs(float(best[2]) - progress) > 0.08:
        return None
    return float(best[3])


def ramp_spec(side: str, progress: float) -> float:
    """The owner's curve, written out: an open starts at ZERO and is opaque only at the very end.

    Owner, 2026-12-07: "стартовать прям с нуля и к 100% доходить лишь под самый конец", then "невидимым он держался
    до 0.3 анимации". The deck holds ZERO through the first 0.3 of the flight and then climbs as a quadratic ease-in
    over what is left (0.30 -> 0.00, 0.5 -> 0.08, 0.8 -> 0.51, 1.00 at the end). A close walks the same path
    backwards; the deck's one implementation is `panel_fade_alpha`.
    """
    p = max(0.0, min(1.0, float(progress)))
    x = p if side == "open" else 1.0 - p
    hold = 0.30
    if x <= hold:
        return 0.0
    t = (x - hold) / (1.0 - hold)
    return t * t


# Fade windows: outside them a DIFFERENT layer legitimately paints over the panel (the grid face on an opening
# card, the stage band on a closing one), so a contrast measurement there would judge that layer, not the fade.
# The window is where the FORM is the only thing in that region. A closing card hands its body over to the face at
# `BODY_HANDOVER_AT` of the blend, and the face is a dark artwork (the grid look) - past that point a contrast read
# at the form's glyphs measures the artwork, not the fade (measured 2026-12-06: screen 1.11 where the deck applied
# 0.34, with the face in those pixels).
# The window is where the deck's own alpha is above the measurement's noise floor (~0.13). With a p^2
# opening curve that is the last half of the flight; the early part of the curve is checked exactly (to
# 0.01) by `m3-curve` against the deck's own numbers.
# The window is where the deck's own alpha is above the measurement's noise floor (~0.13). With the hold
# at zero through 0.30 and a quadratic climb after it, that is the last third of an open; the early part of
# the curve (including the hold itself) is checked exactly on the deck's own numbers by `m2` and `m3`.
FADE_WINDOW = {"open": (0.62, 0.98), "close": (0.05, 0.38)}


# ---------------------------------------------------------------------------- screen geometry


def tick_body_local(tick: tuple) -> tuple[int, int, int, int]:
    """The stage body in CARD-LOCAL coordinates: the panel is placed at the final box and never scales (R20)."""
    card, body = tick[6], tick[7]
    return body[0] - card[0], body[1] - card[1], body[2], body[3]


def local_view(image: np.ndarray, card: tuple, local: tuple) -> np.ndarray:
    """The (body-local sized) window of *image* that the card at *card* would show, padded with page when clipped."""
    lx, ly, w, h = local
    x0, y0 = card[0] + lx, card[1] + ly
    out = np.empty((h, w, 3), dtype=np.int16)
    out[:, :] = PAGE
    if w <= 0 or h <= 0:
        return out
    sx, sy = max(0, x0), max(0, y0)
    ex, ey = min(image.shape[1], x0 + w), min(image.shape[0], y0 + h)
    if ex > sx and ey > sy:
        out[sy - y0:ey - y0, sx - x0:ex - x0] = image[sy:ey, sx:ex]
    return out


def card_mask(card: tuple, local: tuple, radius: int, inset: int = 0) -> np.ndarray:
    """True where a body-local point lies inside the card's ROUNDED rect (the arc, not the bounding box)."""
    lx, ly, w, h = local
    _, _, card_w, card_h = card
    xs = np.arange(w) + lx
    ys = np.arange(h) + ly
    inside = ((xs >= inset) & (xs < card_w - inset))[None, :] & \
             ((ys >= inset) & (ys < card_h - inset))[:, None]
    if radius > 0:
        r = max(1, radius - inset)
        for cx in (r, card_w - r):
            for cy in (r, card_h - r):
                corner = ((xs < cx) if cx == r else (xs >= cx))[None, :] & \
                         ((ys < cy) if cy == r else (ys >= cy))[:, None]
                dx = (xs - cx)[None, :]
                dy = (ys - cy)[:, None]
                inside &= ~(corner & ((dx * dx + dy * dy) > r * r))
    return inside


def panel_ink(reference: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """The reference frame's own glyph pixels inside *mask* - the panel's text, and nothing else.

    A percentile is the wrong tool here: a form is mostly its plate, so the "darkest 4 %" is the plate itself and
    the mask swallows the whole frame (measured 2026-12-06: p4 = p12 = 255 on a white form). Glyphs are defined
    against the plate instead - at least 40 luma levels darker than the form's own background.
    """
    grey = _luma(reference)
    if int(mask.sum()) < 200:
        return np.zeros_like(mask)
    plate = float(np.median(grey[mask]))
    return (grey <= plate - 40.0) & mask


def panel_alpha(view: np.ndarray, reference: np.ndarray, mask: np.ndarray,
                shift: tuple[int, int] = (0, 0)) -> float | None:
    """How much of the PANEL'S ink is on screen, against whatever sits behind it in this frame.

    A whole-region contrast cannot do this: the card's own face (its plate, its picture) comes and goes during a
    flight and dominates a percentile. So the measurement is anchored to the glyphs themselves - the reference
    frame's darkest pixels - and the background is read from the SAME frame's non-ink pixels. At zero fade the
    glyph area shows the background and the ratio is 0, whatever the background happens to be; at full fade it is 1.
    """
    ink = panel_ink(reference, mask)
    if shift != (0, 0):
        # The form sits a few pixels away from where the reference has it (a placement drift); sample the frame where
        # the glyphs actually are, or a fade reads as "no content".
        ink = np.roll(np.roll(ink, shift[1], axis=0), shift[0], axis=1)
    if int(ink.sum()) < 80:
        return None
    plate_now = float(np.median(_luma(view)[mask & ~ink]))
    plate_ref = float(np.median(_luma(reference)[mask & ~ink]))
    ink_now = float(np.mean(_luma(view)[ink]))
    ink_ref = float(np.mean(_luma(reference)[ink]))
    denominator = plate_ref - ink_ref
    if denominator < 40.0:
        return None
    return (plate_now - ink_now) / denominator


def page_holes(now: np.ndarray, then: np.ndarray, mask: np.ndarray, tolerance: int = 4) -> int:
    """Page-coloured pixels inside the card that the settled frame shows as plate/content - a punched-through hole.

    A hole has to survive a small REGISTRATION shift. The snapshot and the live panel are two renderings of the same
    form and can disagree by a pixel or two at the edges; a one-pixel band of page along the form's border is that,
    not a hole (measured 2026-12-06: a 6 px band at the panel's left edge fired on every frame of a correct build).
    A real hole is page-coloured at every shift, so the reported count is the MINIMUM over the shifts.
    """
    worst = None
    is_page = np.all(np.abs(now - PAGE) <= tolerance, axis=2)
    for dy in (-4, -3, -2, -1, 0, 1, 2, 3, 4):
        for dx in (-4, -3, -2, -1, 0, 1, 2, 3, 4):
            shifted = np.roll(np.roll(then, dy, axis=0), dx, axis=1)
            was_page = np.all(np.abs(shifted - PAGE) <= tolerance, axis=2)
            # "substantially different" matters: a plate that happens to sit within a few levels of the page colour
            # is not a hole, and flips across the tolerance from frame to frame (measured: now [241,231,223] vs the
            # reference [239,233,226] - both are the plate).
            different = np.abs(shifted - now).max(axis=2) > 50
            count = int((is_page & ~was_page & different & mask).sum())
            if worst is None or count < worst:
                worst = count
    return worst or 0


def ink_centroid(view: np.ndarray, mask: np.ndarray, patch: tuple[int, int, int, int] | None = None):
    """Where the form's own ink sits inside *mask* - (x, y) in body-local pixels, None when there is no ink.

    With *patch* the centroid is taken over one FIXED window of the body. That matters: the growing card clips the
    form, so a centroid over "whatever ink is visible" moves even when nothing moves (measured: 21 px on a correct
    open). A window that every tick can see holds still unless the content itself does.
    """
    grey = _luma(view)
    if patch is not None:
        left, top, right, bottom = patch
        patch_mask = np.zeros_like(mask)
        patch_mask[max(0, top):max(0, bottom), max(0, left):max(0, right)] = True
        mask = mask & patch_mask
    if int(mask.sum()) < 200:
        return None
    plate = float(np.median(grey[mask]))
    ink = (grey <= plate - 40.0) & mask
    if int(ink.sum()) < 120:
        return None
    ys, xs = np.nonzero(ink)
    return float(xs.mean()), float(ys.mean())


def patch_shift(now: np.ndarray, reference: np.ndarray, patch: tuple[int, int, int, int],
                reach: int = 24) -> tuple[int, int] | None:
    """How far the form's first row has MOVED: the shift of *patch* that best matches the reference.

    Greyscale correlation on one fixed window, not a thresholded centroid: under a fade the threshold keeps a
    different subset of the glyphs on every frame, and a centroid over that subset moves without anything moving
    (measured: 23 px on a correct open). The patch holds both rows of a label and grey levels, so it matches only
    where the content really is.
    """
    left, top, right, bottom = patch
    grey_now = _luma(now)
    grey_ref = _luma(reference)
    if right - left < 20 or bottom - top < 10:
        return None
    window = grey_ref[top:bottom, left:right]
    if window.std() < 12.0:                   # a blank window cannot be matched
        return None
    best: tuple[float, int, int] | None = None
    for dy in range(-reach, reach + 1, 2):
        for dx in range(-reach, reach + 1, 2):
            moved = grey_now[top + dy:bottom + dy, left + dx:right + dx]
            if moved.shape != window.shape:
                continue
            error = float(np.abs(moved - window).mean())
            if best is None or error < best[0]:
                best = (error, dx, dy)
    if best is None or best[0] > 45.0:        # the content is faded out or absent: no measurement
        return None
    return best[1], best[2]


def hole_samples(now: np.ndarray, then: np.ndarray, mask: np.ndarray, tolerance: int = 3,
                 limit: int = 3) -> list[tuple[int, int, list[int], list[int]]]:
    """The first few pixels the punch marker counted, with both colours - a plate that happens to equal the page
    colour must be distinguishable from a real hole by reading the numbers, not by guessing."""
    is_page = np.all(np.abs(now - PAGE) <= tolerance, axis=2)
    was_page = np.all(np.abs(then - PAGE) <= tolerance, axis=2)
    ys, xs = np.nonzero(is_page & ~was_page & mask)
    return [(int(x), int(y), [int(v) for v in now[y, x]], [int(v) for v in then[y, x]])
            for y, x in list(zip(ys, xs))[:limit]]


def stray_ink(now: np.ndarray, then: np.ndarray, mask_inside: np.ndarray) -> int:
    """The panel's own dark pixels appearing OUTSIDE the card - a snapshot drawn where the card is not.

    Same registration rule as `page_holes`: the count is the minimum over small shifts, so a hairline of the form's
    own edge cannot pass for content painted in the wrong place.
    """
    worst = None
    dark_now = _luma(now) < 160
    for dy in (-2, -1, 0, 1, 2):
        for dx in (-2, -1, 0, 1, 2):
            ink = _luma(np.roll(np.roll(then, dy, axis=0), dx, axis=1)) < 130
            count = int((ink & ~mask_inside & dark_now).sum())
            if worst is None or count < worst:
                worst = count
    return worst or 0


# ---------------------------------------------------------------------------- pairing


def pair_by_time(frames: list[np.ndarray], ticks: list[tuple], t_grab: float) -> dict:
    """Join each frame to its tick by the shared monotonic clock, then VERIFY the join by the card's area."""
    if not ticks:
        return {"pairs": [], "offset": 0, "residual": 1.0, "coverage": (0.0, 0.0)}
    settled = max((tick[6] for tick in ticks), key=lambda card: card[2] * card[3])
    settled_area = max(1, settled[2] * settled[3])
    expected_frame = float((float(ticks[0][1]) - t_grab) * FPS)
    areas = [area_of_card(image, settled) for image in frames]
    best = (1e9, 0, [])
    # +-40 frames: the encoder's start latency is not constant, and on a loaded machine it can exceed half a
    # second - a +-12 frame window then matches a wrong offset and the flight's first ticks fall outside the
    # recording (measured 2026-12-06: coverage started at p=0.24 on a fresh instance).
    for offset in range(int(round(expected_frame)) - 40, int(round(expected_frame)) + 41):
        pairs, deltas = [], []
        for index, area in enumerate(areas):
            tick_index = index - offset
            if not (0 <= tick_index < len(ticks)):
                continue
            card = ticks[tick_index][6]
            expected = card[2] * card[3]
            if expected <= 0:
                continue
            pairs.append((index, tick_index))
            deltas.append(abs(area - expected) / settled_area)
        if len(pairs) < 6:
            continue
        residual = float(np.mean(deltas))
        if residual < best[0]:
            best = (residual, offset, pairs)
    residual, offset, pairs = best
    progresses = [float(ticks[ti][2]) for _fi, ti in pairs]
    coverage = (min(progresses), max(progresses)) if progresses else (0.0, 0.0)
    return {"pairs": pairs, "offset": offset, "residual": residual, "coverage": coverage,
            "expected_frame": expected_frame}


def area_of_card(image: np.ndarray, rect: tuple) -> int:
    """Painted area (pixels differing from the page) inside *rect* - the card's own footprint, no neighbours."""
    left, top, right, bottom = clip_rect((rect[0], rect[1], rect[0] + rect[2], rect[1] + rect[3]), image.shape)
    if right <= left or bottom <= top:
        return 0
    crop = image[top:bottom, left:right]
    return int((np.abs(crop - PAGE).sum(axis=2) > 12).sum())


def inflate(rect, by: int) -> tuple[int, int, int, int]:
    x, y, w, h = rect
    return x - by, y - by, w + 2 * by, h + 2 * by


def clip_rect(rect, shape):
    left, top, right, bottom = rect
    height, width = shape[:2]
    return max(0, left), max(0, top), min(width, right), min(height, bottom)


# ---------------------------------------------------------------------------- judging a gesture


def refine_join(frames: list[np.ndarray], ticks: list[tuple], join: dict) -> list[tuple[int, int]]:
    """Let each frame take the tick next door when its card area matches that one better.

    The offset absorbs the encoder's latency as ONE number, which leaves up to a frame of error at the ends of the
    flight. A frame is therefore allowed to move by +-1 tick, chosen by the card's own measured area - the sequence
    stays monotone because both sides are monotone, and the label still comes from the deck.
    """
    settled_area = max(1, max(tick[6][2] * tick[6][3] for tick in ticks))
    refined = []
    for frame_index, tick_index in join["pairs"]:
        window = [index for index in (tick_index - 1, tick_index, tick_index + 1) if 0 <= index < len(ticks)]
        # Area ALONE cannot separate the last ticks of a flight: near the settled size two ticks differ by a few
        # pixels, so a frame painted at alpha 0.68 was matched to the tick that says 1.0 and the fade read as opaque
        # (measured 2026-12-07). The area error decides, and the time distance breaks its ties.
        expected = frame_index - join["offset"]
        scored = [(abs(area_of_card(frames[frame_index], ticks[index][6]) - ticks[index][6][2] * ticks[index][6][3])
                   / settled_area + 0.02 * abs(index - expected), index) for index in window]
        residual, best = min(scored)
        if residual > 0.12:
            # A frame the deck dropped or painted twice cannot be paired confidently; judging it against the nearest
            # tick anyway put junk into the fade (measured 2026-12-06: the same build read 0.86 and 0.15 on the same
            # progress under load). It is dropped, and `m0b` reports how many were.
            continue
        refined.append((frame_index, best))
    return refined


def inset_for(frame: np.ndarray, tick: tuple) -> int:
    """How far inside the tick's card the analysis must stay: the join's leftover error, in pixels.

    A one-frame error on a card growing 30 px per frame shows up as a band of page at the edge - the shape of the
    defect this harness looks for. Converting the area error into a perimeter inset keeps that error out of the test
    instead of letting it become a finding.
    """
    card = tick[6]
    expected = max(1, card[2] * card[3])
    measured = area_of_card(frame, card)
    perimeter = max(1, 2 * (card[2] + card[3]))
    return 4 + min(24, int(round(abs(measured - expected) / perimeter)))


def evaluate(frames: list[np.ndarray], ticks: list[tuple], join: dict,
             reference: np.ndarray, reference_tick: tuple) -> dict:
    """Judge every joined frame against its own tick, in card-local coordinates.

    *reference* is a frame that is certainly settled (the last one of an open, the pre-click one of a close): the
    content at full opacity, at the same card-local coordinates the flight's frames are sampled in. Taking it from
    the pair whose tick says alpha 1.0 was wrong by one frame at the end of a flight, and one frame of card
    displacement reads as a contrast the flight never had.
    """
    rows: list[dict] = []
    pairs = refine_join(frames, ticks, join) if join["pairs"] and ticks else []
    if not pairs:
        return {"rows": [], "settled_progress": 0.0}
    def ink_count(image, tick, patch=None) -> int:
        """Dark pixels in *patch* (body-local) - the form's text, or its absence."""
        view = local_view(image, tick[6], tick_body_local(tick))
        mask = card_mask(tick[6], tick_body_local(tick), int(tick[8]), inset=inset_for(image, tick))
        if patch is not None:
            left, top, right, bottom = patch
            window = np.zeros_like(mask)
            window[max(0, top):max(0, bottom), max(0, left):max(0, right)] = True
            mask = mask & window
        if int(mask.sum()) < 200:
            return 0
        grey = _luma(view)
        plate = float(np.median(grey[mask]))
        return int(((grey <= plate - 40.0) & mask).sum())

    if reference is None or reference_tick is None:
        # A gesture is measured against the frame the deck itself calls fully opaque IN THAT GESTURE. The closing
        # card lays its form out at the box the open gave it, and the settled open's own card sits at another origin
        # - sampling one through the other put every glyph ~28 px off and read "no content" on frames that show the
        # whole form (measured 2026-12-06).
        # The reference must be a frame the deck itself calls (nearly) opaque AND that carries content: the highest
        # alpha alone can land on a blank first frame, and "most dark pixels" alone lands on the grid ARTWORK once a
        # closing card shows it - which is far darker than the form's text, so every measurement was taken against
        # the wrong picture (measured 2026-12-06: the close read 0.12 where the deck applied 0.81).
        candidates = [pair for pair in pairs if float(ticks[pair[1]][3]) >= 0.90] or pairs
        index, tick_index = max(candidates, key=lambda pair: ink_count(frames[pair[0]], ticks[pair[1]]))
        reference, reference_tick = frames[index], ticks[tick_index]
    settled_tick = reference_tick
    settled = reference
    local = tick_body_local(settled_tick)
    settled_radius = int(settled_tick[8])
    settled_inset = inset_for(settled, settled_tick)
    settled_view = local_view(settled, settled_tick[6], local)
    settled_card_mask = card_mask(settled_tick[6], local, settled_radius, inset=settled_inset)
    first_row = np.zeros_like(settled_card_mask)
    # The patch the presence marker looks at is where the form's TEXT is, taken from the reference frame itself. A
    # fixed top-left window is the form's MARGIN: it held 65 of the picture's 4 304 glyph pixels, so a correct flight
    # was reported as "the form is missing" (measured 2026-12-06).
    reference_ink = panel_ink(settled_view, settled_card_mask)
    if int(reference_ink.sum()) >= 200:
        ys, xs = np.nonzero(reference_ink)
        patch = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
        # the top-left block of the form's text: the "On" row, which survives the longest while a card shrinks
        first_row[int(ys.min()):int(ys.min()) + 90, int(xs.min()):int(xs.min()) + 300] = True
        patch_ink = ink_count(settled, settled_tick, patch)
    else:
        patch = (0, 0, 150, 80)
        patch_ink = 0
    settled_centroid = None

    for frame_index, tick_index in pairs:
        tick = ticks[tick_index]
        inset = inset_for(frames[frame_index], tick)
        view = local_view(frames[frame_index], tick[6], local)
        mask = card_mask(tick[6], local, int(tick[8]), inset=inset)
        then_mask = settled_card_mask & mask & first_row
        if int(then_mask.sum()) < 200:
            continue
        shift = patch_shift(view, settled_view, patch)
        alpha_value = panel_alpha(view, settled_view, then_mask, shift or (0, 0))
        if alpha_value is None:
            # Fallback: the card region's own contrast against the reference's, on the SAME mask. It needs only a
            # piece of the card, not a glyph cluster - which is what a closing card leaves once its rows are clipped
            # away (measured 2026-12-06: the close had 1 measurable frame of 8). It is sound here because the live
            # form is suppressed: only the picture (or the face, outside the fade window) paints.
            then_region = settled_view[mask]
            now_region = view[mask]
            if int(mask.sum()) < 400:
                continue
            base = float(np.percentile(_luma(settled_view)[mask], 98) - np.percentile(_luma(settled_view)[mask], 2))
            here = float(np.percentile(_luma(view)[mask], 98) - np.percentile(_luma(view)[mask], 2))
            if base < 30.0:
                continue
            alpha_value = float(np.clip(here / base, 0.0, 1.5))
        alpha_screen = float(np.clip(alpha_value, 0.0, 1.5))
        rows.append({
            "frame": frame_index,
            "shift": shift,
            "form_ink": ink_count(frames[frame_index], tick, patch),
            "progress": float(tick[2]),
            "alpha_deck": float(tick[3]),
            "alpha_screen": alpha_screen,
            "holes": page_holes(view, settled_view, mask, tolerance=3),
            "hole_samples": hole_samples(view, settled_view, mask, tolerance=3),
            "stray": stray_ink(view, settled_view,
                               card_mask(tick[6], local, int(tick[8]), inset=2)),
            "inset": inset,
            "snapshot": bool(tick[4]),
        })
    # Endpoint calibration: the frame whose deck alpha is ~1.0 must read 1.0 on screen. If it does not, the
    # instrument has a SCALE error (the picture is a rendered pixmap, the reference is the live form: glyph
    # antialiasing differs), and every reading moves with it. Dividing it out compares the SHAPE of the fade, which
    # is what the owner is asking about ("start at zero, 100% only at the end"); the absolute endpoint is the anchor.
    opaque = [row for row in rows if row["alpha_deck"] >= 0.95 and row["alpha_screen"] > 0.05]
    scale = 1.0
    if opaque:
        anchor = max(opaque, key=lambda row: row["alpha_deck"])
        scale = min(1.4, max(0.7, anchor["alpha_screen"] / anchor["alpha_deck"]))
    for row in rows:
        row["alpha_screen"] = float(np.clip(row["alpha_screen"] / scale, 0.0, 1.5))
    return {"rows": rows, "settled_progress": float(settled_tick[2]), "patch": patch, "patch_ink": patch_ink,
            "scale": round(scale, 3)}


# ---------------------------------------------------------------------------- reporting


class Report:
    """Named markers, each PASS/FAIL with the number behind it."""

    def __init__(self) -> None:
        self.rows: list[tuple[str, bool, str]] = []
        self.instrument_failed = False

    def check(self, marker: str, ok: bool, detail: str) -> None:
        self.rows.append((marker, bool(ok), detail))

    def instrument(self, marker: str, ok: bool, detail: str) -> None:
        """A marker about the DRIVE/CAPTURE/JOIN, not about the product: its failure is exit 3."""
        self.rows.append((marker, bool(ok), detail))
        if not ok:
            self.instrument_failed = True

    def emit(self) -> int:
        failed = 0
        for marker, ok, detail in self.rows:
            print(f"[{'PASS' if ok else 'FAIL'}] {marker:34s} {detail}")
            if not ok:
                failed += 1
        print(f"\n{len(self.rows) - failed}/{len(self.rows)} markers pass")
        if failed and self.instrument_failed:
            print("VERDICT: the INSTRUMENT could not judge this run (drive, capture or join) - not a product result")
            return 3
        return 1 if failed else 0


# ---------------------------------------------------------------------------- one measured gesture


def measure(control: Path, display: str, tile: str, out: Path, log: Path,
            click_offset: int = 0) -> dict:
    """Record one open and one close, join the frames to the deck's ticks, and judge them.

    Every step that can fail because of the DRIVE or the ENVIRONMENT is recorded on the result (not raised away):
    the run must be able to say "I could not judge" instead of blaming the product for a missed click.
    """
    result: dict = {"tile": tile, "out": str(out), "preconditions": {}}

    alive = ask_optional(control, "where:")
    result["preconditions"]["control"] = alive is not None
    deck = wait_stable(control, "state:pipelineDeck")
    result["preconditions"]["deck"] = deck is not None
    result["env"] = {"tile": tile, "deck": widget_rect(deck) if deck else None}

    # A fresh app can come up with a stage already open (its layout restores the last card), and then the "open"
    # click lands on a card that is already up: no flight, and the post-condition says "the click did not open the
    # card" (measured 2026-12-06). Close it first, using the deck's own close button, and wait for the settle.
    if trace_lines(log, tile) and trace_lines(log, tile)[-1]["tag"] in {"settled", "open", "opened"}:
        closer = ask_optional(control, f"state:deckClose_{tile}")
        if closer is not None:
            cx, cy, cw, ch = widget_rect(closer)
            _click(display, (cx + cw // 2, cy + ch // 2))
            time.sleep(1.2)
            result["preconditions"]["started_closed"] = True

    tile_answer = wait_stable(control, f"state:deckTile_{tile}")
    result["preconditions"]["tile"] = tile_answer is not None
    if tile_answer is None:
        return result

    # The deck SCROLLS while the page settles, so the rect asked a moment ago can be stale by the time the click
    # lands - measured 2026-12-06: the tile sat at y=1016, the click hit nothing, and that read as "the fade has no
    # ramp" until the post-condition said "the click did not open the card". One bounded retry, recorded.
    attempts = 0
    while True:
        attempts += 1
        tx, ty, tw, th = widget_rect(wait_stable(control, f"state:deckTile_{tile}") or tile_answer)
        open_paths, open_grab, open_click = record(
            display, out / "open", (tx + tw // 2, ty + th // 2 + click_offset),
            control=None if click_offset else control,
            verb=None if click_offset else f"click:deckTile_{tile}@{tw // 2},{th // 2}")
        open_frames = [frame(path) for path in open_paths]
        lines = trace_lines(log, tile)
        ticks = gesture_ticks(journal(lines), open_click, rising=True)
        if ticks or attempts >= 3 or click_offset:
            break
        # A tile can sit outside the viewport (the deck is a long page) and a click then lands on nothing. Scroll the
        # page back to the top STYLE the deck uses (Home) and ask again.
        print(f"  the click did not open the card (attempt {attempts}) - scrolling the page to its top and retrying",
              flush=True)
        subprocess.run(["xdotool", "key", "Home"], env=dict(os.environ, DISPLAY=display), check=False)
        time.sleep(0.6)
    result["open_attempts"] = attempts
    join = pair_by_time(open_frames, ticks, open_grab)
    # The reference is ONE joined pair: the frame the deck's own record labels fully opaque, and the tick that labels
    # it. Taking the last recorded frame and the largest tick separately mixed two moments - the deck scrolls after a
    # flight, so the same-size card sits at a different origin and every glyph is sampled from the wrong place
    # (measured 2026-12-06: the reference's own ink read 202 of 255, i.e. no text at all).
    open_pairs = refine_join(open_frames, ticks, join) if ticks else []
    if open_pairs:
        ref_index, ref_tick_index = max(open_pairs, key=lambda pair: float(ticks[pair[1]][3]))
        reference, reference_tick = open_frames[ref_index], ticks[ref_tick_index]
    else:
        reference, reference_tick = open_frames[-1], None
    close_answer = ask_optional(control, f"state:deckClose_{tile}")
    result["open"] = {
        "frames": open_frames, "paths": open_paths, "ticks": ticks, "join": join,
        "judged": evaluate(open_frames, ticks, join, reference, reference_tick) if reference_tick
        else {"rows": [], "settled_progress": 0.0},
        "violations": all_violations(lines),
        # POST-CONDITION of the open: the deck finished an opening flight AND its own close button now exists (the
        # card is up). A missed click fails HERE, as an instrument fault, not as "the fade has no ramp".
        "post": {
            "gesture": bool(ticks) and len(ticks) >= 3 and float(ticks[-1][3]) >= 0.90,
            "close_button": close_answer is not None,
            "ticks": len(ticks),
            "last_alpha": float(ticks[-1][3]) if ticks else None,
        },
    }

    if close_answer is None:
        result["close"] = {"frames": [], "paths": [], "ticks": [], "join": {
            "pairs": [], "offset": 0, "residual": 1.0, "coverage": (0.0, 0.0)},
            "judged": {"rows": [], "settled_progress": 0.0}, "violations": [],
            "post": {"gesture": False, "close_button": False, "ticks": 0, "last_alpha": None}}
        return result
    cx, cy, cw, ch = widget_rect(close_answer)
    close_paths, close_grab, close_click = record(
        display, out / "close", (cx + cw // 2, cy + ch // 2 + click_offset),
        control=None if click_offset else control,
        verb=None if click_offset else f"click:deckClose_{tile}@{cw // 2},{ch // 2}")
    lines = trace_lines(log, tile)
    ticks = gesture_ticks(journal(lines), close_click, rising=False)
    close_frames = [frame(path) for path in close_paths]
    join = pair_by_time(close_frames, ticks, close_grab)
    # The close starts from exactly the picture the open ended on: the same reference view, the same card-local
    # coordinates, so the two gestures are measured against one settled image instead of two (a pre-click frame is
    # settled at a DIFFERENT card rect, and sampling it through the first close tick's rect shifts every glyph).
    result["close"] = {
        "frames": close_frames, "paths": close_paths, "ticks": ticks, "join": join,
        "judged": evaluate(close_frames, ticks, join, None, None) if ticks
        else {"rows": [], "settled_progress": 0.0},
        "violations": all_violations(lines),
    }
    result["stack"] = stack_geometry(control)
    result["panels"] = panel_rects(control)
    result["close"]["post"] = {
        "gesture": bool(ticks) and len(ticks) >= 3 and float(ticks[-1][3]) <= 0.10,
        "ticks": len(ticks),
        "last_alpha": float(ticks[-1][3]) if ticks else None,
    }
    return result


# ---------------------------------------------------------------------------- markers


STAGE_TILES = ("interpolate", "decompress", "denoise", "deblur", "upscale")
MINI_MAX_WIDTH = 200          # a rail mini is ~96 px wide; a stage is the deck's width


def stack_geometry(control: Path) -> dict:
    """The deck's own rect and every OPEN stage's, straight from the control channel.

    The stage is told from a rail mini by WIDTH (a mini is ~96 px, a stage is the deck's width), so the probe needs no
    new verb: `state:` answers any widget by name.
    """
    deck = ask_optional(control, "state:pipelineDeck")
    stages = {}
    for tile in STAGE_TILES:
        answer = ask_optional(control, f"state:deckTile_{tile}")
        if answer is None:
            continue
        x, y, w, h = widget_rect(answer)
        if w > MINI_MAX_WIDTH:
            stages[tile] = (x, y, w, h)
    return {"deck": widget_rect(deck) if deck is not None else None, "stages": stages}


def panel_rects(control: Path) -> dict[str, tuple[int, int, int, int]]:
    """Each open stage's host panel, by the app's own object name (`<tile>StagePanel`)."""
    rects = {}
    for tile in STAGE_TILES:
        answer = ask_optional(control, f"state:{tile}StagePanel")
        if answer is not None:
            rects[tile] = widget_rect(answer)
    return rects


def _inside(inner: tuple[int, int, int, int], outer: tuple[int, int, int, int], slop: int = 2) -> bool:
    x, y, w, h = inner
    ox, oy, ow, oh = outer
    return (x >= ox - slop and y >= oy - slop and x + w <= ox + ow + slop and y + h <= oy + oh + slop)


def score(result: dict, report: Report, thresholds: dict, env: dict | None = None) -> None:
    """Every marker for one measured open + one measured close, instrument markers first."""
    env = env or {}
    pre = result.get("preconditions") or {}
    ready = all(pre.get(key) for key in ("control", "deck", "tile"))
    report.instrument(
        "preconditions",
        ready,
        f"control channel {pre.get('control')}, deck {pre.get('deck')}, tile {pre.get('tile')}"
        + ("" if ready else " - the drive cannot be judged, and a missed click is NOT a product result"),
    )
    frames = result.get("open", {}).get("frames") or []
    shape = (frames[0].shape[1], frames[0].shape[0]) if frames else None
    deck = (result.get("env") or {}).get("deck")
    want_frame = tuple(env.get("frame") or ())
    deck_min = tuple(env.get("deck_min") or ())
    problems = []
    if not shape:
        problems.append("no frames")
    elif want_frame and shape != want_frame:
        problems.append(f"frame {shape} != {want_frame}")
    if env.get("tile") and result.get("tile") != env["tile"]:
        problems.append(f"tile {result.get('tile')} != {env['tile']}")
    if deck is None:
        problems.append("the deck answered no rect")
    elif deck_min and (deck[2] < deck_min[0] or deck[3] < deck_min[1]):
        problems.append(f"deck {deck[2]}x{deck[3]} < {deck_min[0]}x{deck_min[1]}")
    report.instrument(
        "env-match",
        not problems,
        (f"frame {shape}, tile {result.get('tile')}, deck {deck[2] if deck else None}x"
         f"{deck[3] if deck else None}") + (f" - {', '.join(problems)}" if problems else " matches the manifest"),
    )

    # The STACK must fit the deck, and every stage's panel must fit its card. These two are pure geometry from the
    # control channel, and they name the defect a screenshot shows as "the second card is cut off at the deck's bottom
    # edge" (owner, 2026-12-07: "pan всё ещё дико кривой"): the deck's height is computed from the panels it can see,
    # and a panel that is not measured yet leaves the stack taller than the deck.
    geometry = result.get("stack") or {}
    deck = geometry.get("deck")
    stages = geometry.get("stages") or {}
    outside = {tile: rect for tile, rect in stages.items()
               if deck is not None and not _inside(rect, deck)}
    report.check(
        "stack-fits-deck",
        deck is not None and not outside,
        f"{len(stages)} open stage(s) in a deck of {None if deck is None else f'{deck[2]}x{deck[3]}'}"
        + ("" if not outside else f"; OUTSIDE the deck: " + ", ".join(
            f"{tile} {rect}" for tile, rect in outside.items())),
    )
    panels = result.get("panels") or {}
    spilled = {tile: rect for tile, rect in panels.items()
               if tile in stages and not _inside(rect, stages[tile])}
    report.check(
        "panel-fits-stage",
        not spilled,
        f"{len(panels)} panel(s) measured" + ("" if not spilled else "; SPILLING over the card: " + ", ".join(
            f"{tile} panel {rect} vs card {stages.get(tile)}" for tile, rect in spilled.items())),
    )

    tol_alpha = float(thresholds.get("alpha_tolerance", 0.12))
    tol_double = float(thresholds.get("double_tolerance", 0.08))
    tol_outside = int(thresholds.get("outside_ink", 40))
    tol_holes = int(thresholds.get("holes", 40))

    for side in ("open", "close"):
        data = result[side]
        frames, ticks, join, judged = data["frames"], data["ticks"], data["join"], data["judged"]

        post = data.get("post") or {}
        if side == "open":
            report.instrument(
                "open-m0d-gesture-opened",
                bool(post.get("gesture")) and bool(post.get("close_button")),
                f"journal {post.get('ticks')} ticks, last alpha {post.get('last_alpha')}, "
                f"close button {'present' if post.get('close_button') else 'MISSING'}"
                + ("" if post.get("gesture") else " - the click did not open the card"),
            )
        else:
            report.instrument(
                "close-m0d-gesture-closed",
                bool(post.get("gesture")),
                f"journal {post.get('ticks')} ticks, last alpha {post.get('last_alpha')}"
                + ("" if post.get("gesture") else " - the click did not close the card"),
            )
        report.instrument(f"{side}-m0-captured", len(frames) >= 30,
                          f"{len(frames)} frames recorded at {FPS:.0f} fps")
        if not ticks:
            report.check(f"{side}-m0b-paired", False,
                         "the app logged no tick after the click (nothing to join a frame to) - a build without the "
                         "deck's per-tick record cannot be judged frame by frame")
            for marker, detail in ((f"{side}-ramp-recorded", "the deck logged no alpha ramp at all"),
                                   (f"{side}-m1d-fade-matches-deck", "no tick record: the screen is NOT judged"),
                                   (f"{side}-m1c-no-punch-through", "no tick record: the screen is NOT judged")):
                report.check(marker, False, detail)
            continue

        report.instrument(
            f"{side}-m0b-paired",
            len(join["pairs"]) >= 8 and join["residual"] <= 0.15
            and join["coverage"][0] <= 0.30 and join["coverage"][1] >= 0.85,
            f"{len(join['pairs'])} frames joined at offset {join['offset']} (area residual {join['residual']:.3f}), "
            f"progress {join['coverage'][0]:.2f}..{join['coverage'][1]:.2f}",
        )

        # The room the DECK holds while it flies. Every tile keeps its old box for the first frames, so a deck that
        # gives its height back mid-flight crops the cards with its own bottom edge and the row stacked under it (RVE's
        # "Add to Render Queue") rides up over the animation (owner, 2026-12-07: "снова кнопка добавления в очередь у нас
        # обрежет анимацию"). A GROWTH mid-flight is harmless - more room never crops - so the rule is one-sided, and
        # it is read from the flight's own record rather than from a screenshot.
        rooms = [int(tick[9]) for tick in ticks if len(tick) > 9 and bool(tick[4])]
        if rooms:
            dropped = [(index, height) for index, height in enumerate(rooms) if height < rooms[0]]
            report.check(
                f"{side}-room-not-given-up",
                not dropped,
                f"the deck held {rooms[0]} px at the first painted tick and never went below it over {len(rooms)} "
                f"tick(s)" + ("" if not dropped else f" - it SHRANK to {dropped[0][1]} px at tick {dropped[0][0]}"),
            )
        else:
            report.instrument(
                f"{side}-room-not-given-up",
                False,
                "no flight tick carries the deck's height - a build older than the room record cannot answer it",
            )

        report.check(
            f"{side}-m1b-deck-invariant",
            not data["violations"],
            f"the deck flagged {len(data['violations'])} frame(s) where the live panel and the snapshot could both "
            "paint" + (f": {data['violations'][:3]}" if data["violations"] else ""),
        )

        rows = judged["rows"]
        low, high = FADE_WINDOW[side]
        # The fade is judged where the form EXISTS: its absence on a frame is `m0c`'s finding, not a fade value
        # (a frame with no form reads 0 and would drag the median of a correct fade).
        floor = max(40, int(0.25 * int(judged.get("patch_ink") or 0)))
        fade_rows = [row for row in rows if low <= row["progress"] <= high and row["form_ink"] >= floor]
        if len(fade_rows) >= 2:
            # The distribution, not one frame: a single frame can lose its measurement (a one-frame join error
            # moves the card 40 px, and the glyph mask misses), and that is the instrument, not the product. The
            # MEDIAN is the claim; the per-frame numbers are printed with --debug and the worst frame is named.
            errors = [row["alpha_screen"] - row["alpha_deck"] for row in fade_rows]
            median = float(statistics.median(errors))
            in_band = sum(1 for value in errors if abs(value) <= tol_alpha) / len(errors)
            worst = max(fade_rows, key=lambda row: abs(row["alpha_screen"] - row["alpha_deck"]))
            report.check(
                f"{side}-m1d-fade-matches-deck",
                abs(median) <= tol_alpha and in_band >= 0.6,
                f"median |screen - deck| {abs(median):.2f}, {in_band:.0%} of {len(fade_rows)} frames in "
                f"p {low:.2f}..{high:.2f} within {tol_alpha:.2f} (worst: frame {worst['frame']} "
                f"screen {worst['alpha_screen']:.2f} vs deck {worst['alpha_deck']:.2f})",
            )
            report.check(
                f"{side}-m1e-no-aligned-double",
                median <= tol_double,
                f"median screen-deck {median:+.2f} (a double render lands 2a - a^2, i.e. up to +0.25 mid-flight)",
            )
        else:
            # Few measurable frames is an INSTRUMENT failure only when the form was there and the measurement lost
            # it. When the form is not on the frames at all, the fade is missing and that is the PRODUCT's answer -
            # `m0c` names the same frames, and a broken build must not exit 3 ("could not judge") for it.
            blank = [row for row in rows if low <= row["progress"] <= high
                     and row["alpha_deck"] >= 0.5 and row["alpha_screen"] < 0.5 * row["alpha_deck"]]
            detail = (f"only {len(fade_rows)} measurable frame(s) inside p {low:.2f}..{high:.2f}")
            if blank:
                report.check(f"{side}-m1d-fade-matches-deck", False,
                             detail + f": the form is not on {len(blank)} of them, so there is no fade to measure")
            else:
                report.instrument(f"{side}-m1d-fade-matches-deck", False,
                                  detail + f" - the screen was NOT judged ({len(rows)} frames judged overall)")

        holes = [row for row in rows if row["holes"]]
        if holes:
            _dump(frames, holes[0]["frame"], Path(result["out"]), "punch")
        worst_holes = max((row["holes"] for row in rows), default=0)
        report.check(
            f"{side}-m1c-no-punch-through",
            worst_holes <= tol_holes,
            f"worst {worst_holes} page pixel(s) inside the card's rounded body over {len(rows)} frames "
            f"(tolerance {tol_holes})"
            + (f"; first offending frame {holes[0]['frame']} at p={holes[0]['progress']:.2f}, "
               f"e.g. now {holes[0]['hole_samples'][0][2]} vs reference {holes[0]['hole_samples'][0][3]}"
               if holes and holes[0].get("hole_samples") else ""),
        )

        low, high = FADE_WINDOW[side]
        # Presence is measured AGAINST THE DECK'S OWN ALPHA: at alpha 0.2 the ink is legitimately 20 % of the
        # reference's, so a threshold on darkness reports "missing" on a correct fade (measured: a form at alpha
        # 0.15 lands within 4 levels of the plate). A blank card at alpha 0.5+ is the defect this names.
        empty = [row for row in rows
                 if row["alpha_deck"] >= 0.5 and row["alpha_screen"] < 0.5 * row["alpha_deck"]]
        report.check(
            f"{side}-m0c-form-on-every-frame",
            not empty,
            f"the form is missing on {len(empty)} of {len(rows)} judged frames (measured presence below half of the "
            f"deck's alpha where it applied 0.5 or more)"
            + (f" (first: frame {empty[0]['frame']} at p={empty[0]['progress']:.2f}, "
               f"{empty[0]['form_ink']} ink px)" if empty else ""),
        )
        stray = max((row for row in rows), key=lambda row: row["stray"], default={"stray": 0, "frame": 0})
        if stray["stray"] > tol_outside:
            _dump(frames, stray["frame"], Path(result["out"]), "stray")
        report.check(
            f"{side}-m1a-no-paint-outside-card",
            stray["stray"] <= tol_outside,
            f"worst panel ink outside the card {stray['stray']} px (tolerance {tol_outside})",
        )

        _ramp_markers(report, side, ticks, tol_alpha)


def _dump(frames: list[np.ndarray], index: int, out: Path, label: str) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{label}-{index:03d}.png"
    Image.fromarray(frames[index].astype("uint8")).save(path)
    print(f"  saved {path}")
    return path


def _ramp_markers(report: Report, side: str, ticks: list[tuple], tol: float) -> None:
    """The fade's curve at fixed phases against the owner's spec - not merely 'monotone'."""
    first, last = float(ticks[0][3]), float(ticks[-1][3])
    peak = max(float(tick[3]) for tick in ticks)
    if side == "open":
        held = value_at(ticks, 0.30)
        report.check("open-m2-ramp-invisible-until-hold", first <= 0.08 and (held is None or held <= 0.02),
                     f"first painted alpha {first:.2f}, at p=0.30 {held if held is not None else 'not painted'} "
                     "(spec 0.00 - the form is invisible until 0.3 of the flight)")
        # "Lands opaque" is the PEAK of the ramp: a short flight (a style hint of 150 ms) can end its record before
        # the settle tick is printed, and the deck did reach 1.0 (measured 2026-12-06: 6 ticks, last 0.91, peak 1.00
        # on the settle).
        report.check("open-m4-lands-opaque", peak >= 0.95,
                     f"peak painted alpha {peak:.2f} (last {last:.2f}, spec 1.00)")
    else:
        start_progress = float(ticks[0][2])
        expected_first = ramp_spec("close", start_progress)
        report.check(
            "close-m1-ramp-starts-opaque",
            first >= expected_first - 0.04,
            f"first painted alpha {first:.2f} at p={start_progress:.2f} (spec {expected_first:.2f}) - the click is "
            "not the first paint, so the top of the curve is judged where the flight actually starts",
        )
        report.check("close-m3-lands-transparent", last <= 0.05, f"last painted alpha {last:.2f}")

    checked = [(progress, value_at(ticks, progress), ramp_spec(side, progress)) for progress in (0.2, 0.5, 0.8)]
    painted = [row for row in checked if row[1] is not None]
    skipped = [round(row[0], 1) for row in checked if row[1] is None]
    worst = max(painted, key=lambda row: abs(row[1] - row[2]), default=None)
    if worst is None:
        report.instrument(f"{side}-m3-curve-matches-spec", False, "the flight painted no tick near a checked phase")
    else:
        report.check(
            f"{side}-m3-curve-matches-spec",
            len(painted) >= 2 and abs(worst[1] - worst[2]) <= max(tol, 0.06),
            f"worst |deck - spec| {abs(worst[1] - worst[2]):.2f} at p={worst[0]:.1f} "
            f"(deck {worst[1]:.2f}, spec {worst[2]:.2f}), checked {len(painted)} of 3 phases"
            + (f"; never painted near {skipped} (the flight is short: {len(ticks)} ticks)" if skipped else ""),
        )

    span = float(ticks[-1][0]) - float(ticks[0][0])
    painted = len(ticks)
    expected = max(1.0, span / (1000.0 / FPS))
    report.check(
        f"{side}-m3b-ramp-spans-flight",
        span >= 120.0 and painted >= 0.4 * expected,
        f"{painted} painted ticks over {span:.0f} ms ({painted / max(span, 1.0) * 1000.0:.0f} fps painted)",
    )


# ---------------------------------------------------------------------------- baseline / noise model


def baseline_metrics(result: dict) -> dict:
    """The scalars the noise model learns from: how far the screen's alpha sits from the deck's, and the ink floors."""
    metrics: dict = {}
    for side in ("open", "close"):
        rows = [row for row in result[side]["judged"]["rows"] if 0.15 <= row["alpha_deck"] <= 0.95]
        errors = [row["alpha_screen"] - row["alpha_deck"] for row in rows
                  if row["alpha_screen"] == row["alpha_screen"]]
        metrics[f"{side}_alpha_median"] = statistics.median(errors) if errors else 0.0
        metrics[f"{side}_alpha_abs"] = statistics.median([abs(value) for value in errors]) if errors else 0.0
        metrics[f"{side}_stray"] = max((row["stray"] for row in result[side]["judged"]["rows"]), default=0)
        metrics[f"{side}_holes"] = max((row["holes"] for row in result[side]["judged"]["rows"]), default=0)
        shifts = [abs(row["shift"][0]) + abs(row["shift"][1]) for row in result[side]["judged"]["rows"]
                  if row["shift"] is not None]
        metrics[f"{side}_shift"] = max(shifts) if shifts else 0.0
    return metrics


def noise_model(runs: list[dict]) -> dict:
    """Thresholds from run-to-run noise: `mean + 6 sigma`, floored at a value a real defect still has to exceed.

    The statistic is the MEDIAN absolute screen-vs-deck error per run: a single frame that lost its measurement (a
    one-frame join error moves a growing card 40 px) is instrument noise, and the max over frames would let one such
    frame set the threshold for the whole flight.
    """
    def learn(key: str, floor: float, extra: float = 0.0) -> float:
        """The instrument's own noise, taken from its BEST run plus a margin.

        Not mean + 6 sigma: consecutive gestures on one live instance DEGRADE the app (fewer painted ticks, coarser
        joins), so later runs measure the app's decay rather than the instrument's noise, and `sigma` would set a
        threshold that hides real defects. The best run is what the instrument can do; the coverage markers (m0b,
        m3b) are what report a run that could not be measured as well.
        """
        values = [run[key] for run in runs]
        best = min(values) if values else 0.0
        return max(floor, best + extra)

    # The alpha tolerances are learned from the OPEN gesture only. The close currently has a real defect (its form
    # is opaque on screen and vanishes for a few frames - `close-m0c`/`close-m1d` say so), and letting a defect set
    # the noise floor of the very marker that catches it would hide it on the next run.
    # Both gestures now feed the alpha tolerance: the close's fade is measured too, and its own run-to-run error
    # (0.075-0.136 on a fresh instance) is the floor a product defect has to beat.
    return {
        "alpha_tolerance": round(max(learn("open_alpha_abs", 0.10, 0.03),
                                      learn("close_alpha_abs", 0.10, 0.03)), 3),
        "double_tolerance": round(max(0.06, learn("open_alpha_median", 0.06, 0.02),
                                      learn("close_alpha_median", 0.06, 0.02)), 3),
        "outside_ink": int(max(learn("open_stray", 60.0, 20.0), learn("close_stray", 60.0, 20.0))),
        "holes": int(max(learn("open_holes", 40.0, 20.0), learn("close_holes", 40.0, 20.0))),
        "runs": len(runs),
        "raw": runs,
    }


# ---------------------------------------------------------------------------- main


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--display", required=True)
    parser.add_argument("--control", required=True)
    parser.add_argument("--tile", default="upscale")
    parser.add_argument("--out", default="/tmp/opencode/deck-probe")
    parser.add_argument("--baseline", default="harness/fixtures/deck-motion-baseline.json",
                        help="thresholds measured from repeated runs of a known build (--record writes it)")
    parser.add_argument("--record", action="store_true",
                        help="measure and WRITE the baseline; acceptance markers do NOT run and the exit code is 0")
    parser.add_argument("--noise", type=int, default=3, help="with --record: how many runs the noise model uses")
    parser.add_argument("--debug", action="store_true", help="print every judged frame with the numbers behind it")
    parser.add_argument("--click-offset", type=int, default=0,
                        help="shift both clicks by N pixels down: the negative control for the gesture post-conditions")
    args = parser.parse_args()

    control = Path(args.control)
    out = Path(args.out)
    log = REPO / "log.txt"
    baseline_path = Path(args.baseline)
    if not baseline_path.is_absolute():
        baseline_path = REPO / baseline_path
    thresholds = json.loads(baseline_path.read_text(encoding="utf-8")) if baseline_path.exists() else {}

    if args.record:
        print("RECORD MODE - measuring thresholds, NOT running acceptance markers (never use as a gate)")
        runs = []
        for index in range(max(1, args.noise)):
            metrics = baseline_metrics(measure(control, args.display, args.tile, out / f"noise-{index}", log,
                                                args.click_offset))
            runs.append(metrics)
            print(f"  run {index + 1}/{args.noise}: {metrics}")
        thresholds = noise_model(runs)
        baseline_path.parent.mkdir(parents=True, exist_ok=True)
        baseline_path.write_text(json.dumps(thresholds, indent=1, sort_keys=True), encoding="utf-8")
        print(f"wrote {baseline_path}")
        return 0

    manifest = {}
    manifest_path = REPO / "harness/fixtures/deck-reference/manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    report = Report()
    try:
        result = measure(control, args.display, args.tile, out, log, args.click_offset)
    except ControlUnavailable as exc:
        report.instrument("preconditions", False, str(exc))
        return report.emit()
    score(result, report, thresholds, manifest.get("env"))
    if args.debug:
        for side in ("open", "close"):
            print(f"\n  {side} judged frames (frame, p, deck alpha, screen alpha, holes, stray, inset):")
            for row in result[side]["judged"]["rows"]:
                print(f"    {row['frame']:3d} p={row['progress']:.2f} deck={row['alpha_deck']:.2f} "
                      f"screen={row['alpha_screen']:.2f} holes={row['holes']:5d} stray={row['stray']:5d} "
                      f"inset={row['inset']} snapshot={int(row['snapshot'])}")
    for side in ("open", "close"):
        join, judged = result[side]["join"], result[side]["judged"]
        print(f"  {side}: {len(result[side]['ticks'])} ticks, {len(join['pairs'])} joined, "
              f"{len(judged['rows'])} judged, offset {join['offset']}, residual {join['residual']:.3f}")
    return report.emit()


if __name__ == "__main__":
    raise SystemExit(main())
