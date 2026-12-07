#!/usr/bin/env python3
"""Render the five pipeline cards' demo clips: three shapes, two languages, forty frames.

``src/ui/widgets/tile_preview.py`` is the contract this file satisfies:

* five effects (``interp, decomp, denoise, deblur, upscale``), named exactly as the mockup's
  short stage names;
* three *authored* shapes - ``wide`` 240x131 (the deck face's 150x82 = 1.83 slot, so the box and
  the picture finally share one aspect), ``square`` 240x240 (the deck's near-square face) and
  ``small`` 96x96 (the button render of the square family);
* 15 fps, 40 frames, one loop, ``QMovie`` stepped by the page's own clock;
* frame 20 (t = 1.3 s) is the reduced-motion still, so every clip is composed to read at that
  moment.

Naming (the interface the app resolves)::

    assets/tiles/<name>.<lang>.webp              wide
    assets/tiles/<name>_square.<lang>.webp       square
    assets/tiles/<name>_square_small.<lang>.webp small
    name in {interp, decomp, denoise, deblur, upscale}, lang in {ru, en}

The pre-2026-12-07 un-suffixed files (``interp.webp``, ``interp_square.webp``, ...) are deliberately
NOT rewritten or deleted: the widget's ``_ASSET_FILES`` still maps onto them until the sibling lane
moves the app onto the language-suffixed names, and their gates keep today's cards honest in the
meantime. This generator owns only the thirty suffixed names - ``assets/tiles/*.<lang>.webp``.

The art is the mockup's own scene (``design/mockups/tiles/tiles(1).html``): dusk sky, stars,
sun, ridge, ground, windmill, balloon and the picket fence, drawn here in PIL on the mockup's
height-normalised grid (``H = 120`` logical px, width from the shape's aspect) instead of a
browser canvas. That is why the wide render is a *re-authored* 1.83 composition rather than a
taller frame cropped.

The interpolation clip went through three briefs in one day. The lanes-with-labels version read as
a smeared streak and a stray ring ("choppy выглядит просто отвратительно"), a two-lane lattice
fixed the smear, and then the owner settled it: go back to the OLD mockup's composition (the one
the repo still ships as the un-suffixed ``interp.webp``), one scene with two bare markers, no
captions, no trail, and 3 fps instead of 5. So: a flat plate, a hairline at the interpolated
position with a white dot on it, a grey disc held on the last 3 fps sample above it, and a
timeline of coarse grey bars (the samples) with dense gold ticks between them (the frames the
interpolation has to invent).

The upscale clip is a radial reveal (owner, 2026-12-07: the old growing picture read as sliding in
from a corner): the same view, blocky at the edges, gains resolution from the CENTRE outwards, so
the reduced-motion still is half blocky field, half clean.

Captions. Only the wipe cards and the upscale stage badge carry text, as small low-contrast corner
tags (owner: the old 15 px banners "перекрывают 30% места необходимого для иллюстрации"). The
upscale card lost its title caption entirely ("неизвестно зачем добавлена надпись 'апскейл'") and
the interpolation card carries none at all, so those two effects render the same picture in both
languages.

Determinism: pure PIL + numpy, no network, no wall clock, no unseeded randomness (the noise uses
a splitmix64 index hash and the damage uses an xorshift seeded from the frame index), and the
encoder is given no timestamps. Two runs write byte-identical files - see ``--verify``.

Text and language. The RU set keeps today's Russian wording (``до`` / ``после``). The EN set
replaces every caption with an English one and carries no Cyrillic anywhere. The method
is a catalogue, not a font subset: every string a frame can draw is a ``TEXT[lang][key]`` entry,
``TEXT["en"]`` is asserted free of the Cyrillic block (U+0400..U+04FF) before a single file is
written, and the drawing helper only accepts catalogue keys - there is no free-form string path
into a frame. ``harness/tests/test_tile_assets.py`` re-runs the same assertion.

Usage::

    python3 tools/gen_tile_clips.py                 # write all 30 clips into assets/tiles
    python3 tools/gen_tile_clips.py --verify        # generate twice into temp dirs, compare bytes
    python3 tools/gen_tile_clips.py --only interp --lang en --shape square
"""
from __future__ import annotations

import argparse
import colorsys
import hashlib
import math
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets" / "tiles"
FONT_PATH = ROOT / "src" / "ui" / "fonts" / "FiraMono-Bold.ttf"

#: The mockup's logical grid: every composition is authored on 120 units of height.
LOGICAL_H = 120.0
FRAMES = 40
FPS = 15
#: 1000/15 = 66.67 ms; PIL stores integer milliseconds per frame.
FRAME_MS = round(1000 / FPS)
LOOP_SECONDS = FRAMES / FPS

EFFECTS = ("interp", "decomp", "denoise", "deblur", "upscale")
LANGS = ("ru", "en")

#: shape -> (width, height) in pixels. ``wide`` is the deck face's 150x82 slot (1.83), the square
#: and small shapes are authored on the same 120-unit grid at their own aspect.
SHAPES = {"wide": (240, 131), "square": (240, 240), "small": (96, 96)}
SUFFIX = {"wide": "", "square": "_square", "small": "_square_small"}
#: Chip font size in FINAL pixels. The wide asset is drawn into a 150 px slot (x0.625 on screen)
#: and the square into 174 px (x0.725), so those two land at ~6-7 px in the deck; the small asset
#: is shown at 1:1 in the 96 px button render. The captions are deliberately small (owner,
#: 2026-12-07: they covered a third of the picture) - a 10 px chip is ~7 px in the deck's face,
#: and the 8 px one is the largest that still reads as a tag rather than a banner at 96 px.
TEXT_PX = {"wide": 10, "square": 10, "small": 8}
#: Chip plate alpha: a low-contrast tag, not a banner. The glyphs stay white on purpose - the text
#: is the only thing that may be a hard edge in the picture.
CHIP_ALPHA = 120

PLATE = (0x16, 0x19, 0x22)
#: The mockup's lane colours (``interpolation`` in tiles(1).html).
LANE_LOW = (174, 183, 204)
LANE_HIGH = (251, 191, 36)

#: Per-effect scene hue (the mockup's own values).
HUE = {"interp": 215, "decomp": 200, "denoise": 250, "deblur": 160, "upscale": 320}

#: The one point of the loop every clip is composed to read at: t = 1.3 s -> frame 20.
STILL_FRAME = round(1.3 * FPS)

# --------------------------------------------------------------------------- text catalogue
#
# Every glyph a clip can show comes from here, keyed by language. The EN entries are asserted to
# carry no codepoint from the Cyrillic block, so an EN render cannot contain a Cyrillic caption;
# the RU entries keep today's Russian wording. Strings are short on purpose: the small shape is
# 96 px wide and the chip has to fit next to the picture.

TEXT = {
    "ru": {
        "wipe_before": "до",
        "wipe_after": "после",
        "x1": "×1",
        "x2": "×2",
        "x4": "×4",
    },
    "en": {
        "wipe_before": "before",
        "wipe_after": "after",
        "x1": "×1",
        "x2": "×2",
        "x4": "×4",
    },
}

_CYRILLIC = re.compile(r"[\u0400-\u04FF]")


def assert_catalogue() -> None:
    """The generator's own language gate - run before any file is written.

    An EN clip can never paint a Cyrillic caption because the drawing path only accepts catalogue
    keys and this asserts the whole EN catalogue is outside the Cyrillic block. The RU catalogue
    must still be Russian (at least one Cyrillic entry), otherwise "the RU set stays Russian"
    would be satisfied by an accidental English fallback.
    """
    for key, value in TEXT["en"].items():
        found = _CYRILLIC.search(value)
        assert not found, f"EN catalogue key {key!r} carries Cyrillic {found.group()!r}: {value!r}"
    assert any(_CYRILLIC.search(v) for v in TEXT["ru"].values()), (
        "the RU catalogue lost every Cyrillic caption; the RU set would fall back to English"
    )
    for lang in LANGS:
        for key in TEXT["en"]:
            assert key in TEXT[lang], f"TEXT[{lang!r}] is missing {key!r}"


# --------------------------------------------------------------------------- small utilities


def _clamp(v: float) -> float:
    return 0.0 if v < 0.0 else 1.0 if v > 1.0 else v


def _ease(v: float) -> float:
    v = _clamp(v)
    return v * v * (3.0 - 2.0 * v)


def _hsl(h: float, s: float, l: float) -> tuple[int, int, int]:
    r, g, b = colorsys.hls_to_rgb((h % 360.0) / 360.0, l / 100.0, s / 100.0)
    return round(r * 255), round(g * 255), round(b * 255)


class Rng:
    """The mockup's xorshift32, seeded - deterministic and platform-independent."""

    def __init__(self, seed: int):
        self.state = (int(seed) * 2654435761) & 0xFFFFFFFF or 1

    def __call__(self) -> float:
        s = self.state
        s ^= (s << 13) & 0xFFFFFFFF
        s ^= s >> 17
        s ^= (s << 5) & 0xFFFFFFFF
        self.state = s & 0xFFFFFFFF
        return self.state / 4294967296.0


def _rand01(count: int, seed: int) -> np.ndarray:
    """``count`` uniforms in [0, 1) from a splitmix64 index hash - no generator version drift."""
    idx = np.arange(count, dtype=np.uint64)
    z = idx * np.uint64(0x9E3779B97F4A7C15) + np.uint64(int(seed) & 0xFFFFFFFF)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z ^= z >> np.uint64(31)
    return (z >> np.uint64(11)).astype(np.float64) * (1.0 / float(1 << 53))


def _shift(arr: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """Shift an HxWx3 array with edge replication (no wrap-around seams)."""
    h, w = arr.shape[:2]
    ys = np.clip(np.arange(h) - dy, 0, h - 1)
    xs = np.clip(np.arange(w) - dx, 0, w - 1)
    return arr[ys][:, xs]


# --------------------------------------------------------------------------- the mockup scene


def _sky(width: int, height: int, hue: float) -> Image.Image:
    stops = (
        (0.0, _hsl(hue, 60, 22)),
        (0.55, _hsl(hue + 25, 65, 52)),
        (1.0, _hsl(hue + 70, 90, 74)),
    )
    ys = np.linspace(0.0, 1.0, height, dtype=np.float64)
    cols = np.zeros((height, 3), dtype=np.float64)
    for (p0, c0), (p1, c1) in zip(stops, stops[1:]):
        mask = (ys >= p0) & (ys <= p1)
        k = (ys[mask] - p0) / (p1 - p0)
        for ch in range(3):
            cols[mask, ch] = c0[ch] + (c1[ch] - c0[ch]) * k
    plane = np.repeat(cols[:, None, :], width, axis=1).astype(np.uint8)
    return Image.fromarray(plane, "RGB")


def scene(
    width: int, height: int, t: float, hue: float, ss: int = 3, balloon: bool = True, sun: bool = True
) -> Image.Image:
    """One frame of the mockup's landscape at ``width x height`` final pixels.

    Drawn ``ss`` times larger and downsampled with Lanczos for antialiasing. The composition is
    height-normalised exactly like the mockup: ``s = device_h / 120`` and the logical width falls
    out of the requested aspect, so a 240x131 frame is a genuinely wider scene (mountains, fence
    and sky extend), not a 160-tall frame cut down.
    """
    w_dev, h_dev = max(2, width * ss), max(2, height * ss)
    s = h_dev / LOGICAL_H
    w = w_dev / s                                   # logical width
    cx = w / 2.0
    spread = min(1.0, w / 130.0)
    u = (t / LOOP_SECONDS) % 1.0

    img = _sky(w_dev, h_dev, hue)
    d = ImageDraw.Draw(img)

    # stars
    for i in range(16):
        x = ((i * 47 + 11) % w) * s
        y = ((i * 19 + 5) % 36) * s
        d.rectangle([x, y, x + 1.3 * s, y + 1.3 * s], fill=(255, 255, 255))

    # sun
    if sun:
        sx, sy = (cx + 36 * spread) * s, 44 * s
        d.ellipse([sx - 17 * s, sy - 17 * s, sx + 17 * s, sy + 17 * s], fill=(0xFF, 0xE9, 0xA8))

    # far ridge: a zigzag that starts off-canvas and closes at the bottom
    ridge = [(-50 * s, h_dev)]
    x = (cx % 46) - 46
    i = 0
    while x < w + 69:
        y = 88 if i % 2 else (66 if i % 4 else 56)
        ridge.append((x * s, y * s))
        x += 23
        i += 1
    ridge.append(((w + 69) * s, h_dev))
    d.polygon(ridge, fill=_hsl(hue, 30, 40))

    # near ground: a slow sine band
    ground = [(0.0, h_dev)]
    x = 0.0
    while x <= w + 6:
        ground.append((x * s, (92 + math.sin((x - cx) / 26.0) * 6) * s))
        x += 6
    ground.append((w * s, h_dev))
    d.polygon(ground, fill=_hsl(hue + 10, 40, 18))

    # the windmill: pole + three blades, one full turn per loop (seamless)
    mx, my = cx - 32 * spread, 48.0
    d.polygon(
        [(mx - 1.2, my), (mx + 1.2, my), (mx + 3.5, 94.0), (mx - 3.5, 94.0)],
        fill=(255, 255, 255),
    )
    blade = max(1, round(2.6 * s))
    for i in range(3):
        a = math.tau * u + i * math.tau / 3.0
        ex, ey = mx + math.cos(a) * 25, my + math.sin(a) * 25
        d.line([mx * s, my * s, ex * s, ey * s], fill=(255, 255, 255), width=blade)
        d.ellipse(
            [ex * s - blade / 2, ey * s - blade / 2, ex * s + blade / 2, ey * s + blade / 2],
            fill=(255, 255, 255),
        )
    d.ellipse([(mx - 3.4) * s, (my - 3.4) * s, (mx + 3.4) * s, (my + 3.4) * s], fill=(255, 255, 255))

    # the balloon
    if not balloon:
        return img.resize((width, height), Image.Resampling.LANCZOS)
    bx = cx + 13 * spread + math.sin(math.tau * u) * 9
    by = 38 + math.sin(math.tau * u * 2) * 4
    d.ellipse([(bx - 12) * s, (by - 12) * s, (bx + 12) * s, (by + 12) * s], fill=(0xFF, 0x5D, 0x5D))
    d.ellipse([(bx - 4.5) * s, (by - 12) * s, (bx + 4.5) * s, (by + 12) * s], fill=(255, 255, 255))
    line_w = max(1, round(0.9 * s))
    d.line([(bx - 8) * s, (by + 9) * s, (bx - 3) * s, (by + 19) * s], fill=(0x2A, 0x1B, 0x1B), width=line_w)
    d.line([(bx + 8) * s, (by + 9) * s, (bx + 3) * s, (by + 19) * s], fill=(0x2A, 0x1B, 0x1B), width=line_w)
    d.rectangle([(bx - 4) * s, (by + 18) * s, (bx + 4) * s, (by + 23) * s], fill=(0x2A, 0x1B, 0x1B))

    # the picket fence that anchors the bottom edge
    fence = (255, 255, 255)
    x = cx % 9
    while x < w:
        d.rectangle([x * s, 103 * s, (x + 2) * s, 115 * s], fill=fence)
        x += 9
    d.rectangle([0, 106.5 * s, w * s, 108 * s], fill=fence)

    return img.resize((width, height), Image.Resampling.LANCZOS)


# --------------------------------------------------------------------------- damaged variants


def _damaged_blocks(f: "Frame", t: float, hue: float) -> Image.Image:
    """8-logical-px macroblocks, flattened detail and a few copied blocks (compression)."""
    clean = scene(f.w_px, f.h_px, t, hue)
    arr = np.asarray(clean, dtype=np.int16).copy()
    h, w = arr.shape[:2]
    bs = max(2, int(round(8 * f.px)))
    for by in range(0, h, bs):
        for bx in range(0, w, bs):
            region = arr[by:by + bs, bx:bx + bs]
            flat = region.reshape(-1, 3)
            avg = flat.mean(axis=0)
            detail = np.round((flat - avg) / 72.0) * 48.0
            quant = np.round((avg + detail) / 28.0) * 28.0
            arr[by:by + bs, bx:bx + bs] = quant.reshape(region.shape)
    rng = Rng(int(t * 6) + 1)
    cells_x, cells_y = max(1, w // bs), max(1, h // bs)
    for _ in range(7):
        bx = int(rng() * cells_x) * bs
        by = int(rng() * cells_y) * bs
        src = min(bx + bs, w - bs)
        arr[by:by + bs, bx:bx + bs] = arr[by:by + bs, src:src + bs]
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")


def _damaged_noise(f: "Frame", t: float, hue: float) -> Image.Image:
    """Luminance grain plus chroma speckle, a new pattern on every frame (denoise)."""
    clean = scene(f.w_px, f.h_px, t, hue)
    arr = np.asarray(clean, dtype=np.float64).copy()
    h, w = arr.shape[:2]
    seed = int(round(t * FPS)) * 3 + 7
    lum = (_rand01(h * w, seed) - 0.5).reshape(h, w) * 130.0
    chr_r = (_rand01(h * w, seed + 101) - 0.5).reshape(h, w) * 90.0
    chr_b = (_rand01(h * w, seed + 202) - 0.5).reshape(h, w) * 90.0
    arr[:, :, 0] += lum + chr_r
    arr[:, :, 1] += lum
    arr[:, :, 2] += lum + chr_b
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")


def _damaged_blur(f: "Frame", t: float, hue: float) -> Image.Image:
    """Camera shake: the average of twelve shifted copies (deblur)."""
    clean = scene(f.w_px, f.h_px, t, hue)
    arr = np.asarray(clean, dtype=np.float64)
    acc = np.zeros_like(arr)
    n = 12
    for i in range(n):
        k = i / (n - 1) - 0.5
        acc += _shift(arr, int(round(k * 15 * f.px)), int(round(k * 6 * f.px)))
    return Image.fromarray(np.clip(acc / n, 0, 255).astype(np.uint8), "RGB")


def _pixel_scene(f: "Frame", t: float, hue: float, lines: int) -> Image.Image:
    """The scene sampled at ``lines`` logical px tall, then nearest-upscaled (upscale)."""
    if not lines:
        return scene(f.w_px, f.h_px, t, hue)
    lw = max(4, int(round(f.w_px * lines / LOGICAL_H)))
    lh = max(4, int(round(f.h_px * lines / LOGICAL_H)))
    small = scene(lw, lh, t, hue, ss=1)
    return small.resize((f.w_px, f.h_px), Image.Resampling.NEAREST)


# --------------------------------------------------------------------------- frame carrier


class Frame:
    """A final-resolution RGBA frame on the mockup's logical grid."""

    def __init__(self, shape: str, image: Image.Image | None = None):
        self.shape = shape
        self.w_px, self.h_px = SHAPES[shape]
        self.px = self.h_px / LOGICAL_H                # final px per logical unit
        self.wl = self.w_px / self.px                  # logical width
        if image is None:
            self.img = Image.new("RGBA", (self.w_px, self.h_px), PLATE + (255,))
        else:
            self.img = image.convert("RGBA").copy()

    def draw(self) -> ImageDraw.ImageDraw:
        return ImageDraw.Draw(self.img)

    def L(self, v: float) -> float:
        """Logical -> final px."""
        return v * self.px

    def put(self, image: Image.Image) -> None:
        self.img.paste(image.convert("RGBA"), (0, 0))


def _chip(
    f: Frame,
    text: str,
    x: float,
    y: float,
    size: int,
    align: str = "left",
    valign: str = "top",
    opacity: int = CHIP_ALPHA,
) -> None:
    """A small rounded dark tag with white text.

    ``x``/``y`` are FINAL pixels; ``align``/``valign`` say which point of the tag they name
    (``left|center|right`` and ``top|center|bottom``), so a caller can pin a tag to a corner or
    centre it on an element without knowing the measured box.
    """
    font = ImageFont.truetype(str(FONT_PATH), size)
    pad_x = max(3, round(size * 0.40))
    pad_y = max(2, round(size * 0.28))
    tw = float(font.getlength(text))
    box_h = size + 2 * pad_y
    box_w = tw + 2 * pad_x
    if align == "right":
        x -= box_w
    elif align == "center":
        x -= box_w / 2.0
    if valign == "bottom":
        y -= box_h
    elif valign == "center":
        y -= box_h / 2.0
    x, y = float(round(x)), float(round(y))
    layer = Image.new("RGBA", f.img.size, (0, 0, 0, 0))
    ld = ImageDraw.Draw(layer)
    ld.rounded_rectangle([x, y, x + box_w, y + box_h], radius=box_h / 2.0, fill=(0, 0, 0, opacity))
    ld.text((x + pad_x, y + box_h / 2.0), text, font=font, fill=(255, 255, 255, 255), anchor="lm")
    f.img.alpha_composite(layer)


def _stroke(f: Frame, xy, colour: tuple[int, int, int], alpha: int, width: int) -> None:
    """A polyline in FINAL pixels, blended (``ImageDraw`` on an RGBA frame would punch alpha)."""
    layer = Image.new("RGBA", f.img.size, (0, 0, 0, 0))
    ImageDraw.Draw(layer).line(xy, fill=colour + (alpha,), width=width, joint="curve")
    f.img.alpha_composite(layer)


def _disc(f: Frame, x: float, y: float, r: float, colour: tuple[int, int, int], alpha: int) -> None:
    """A translucent disc in FINAL pixels (the interpolation markers)."""
    layer = Image.new("RGBA", f.img.size, (0, 0, 0, 0))
    ImageDraw.Draw(layer).ellipse([x - r, y - r, x + r, y + r], fill=colour + (alpha,))
    f.img.alpha_composite(layer)


# --------------------------------------------------------------------------- the five pictures


def _wipe_progress(t: float) -> float:
    """Damaged -> clean, one way, half-way at the still frame (t = 1.3 s -> p = 0.5)."""
    return _ease((t - 0.33) / 2.0)


def _base_wipe(f: Frame, t: float, damaged) -> float:
    clean = scene(f.w_px, f.h_px, t, HUE[f.effect])
    spoiled = damaged(f, t, HUE[f.effect])
    p = _wipe_progress(t)
    x = int(round(p * f.w_px))
    if x <= 0:
        f.put(spoiled)
    elif x >= f.w_px:
        f.put(clean)
    else:
        out = clean.copy()
        out.paste(spoiled.crop((x, 0, f.w_px, f.h_px)), (x, 0))
        f.put(out)
        d = f.draw()
        width = max(1, round(1.8 * f.px))
        d.line([x, 0, x, f.h_px], fill=(255, 255, 255, 255), width=width)
        r = f.L(4.5)
        d.ellipse([x - r, f.h_px / 2 - r, x + r, f.h_px / 2 + r], fill=(255, 255, 255, 255))
    return p


#: Sample positions per leg of the sweep. A 1.33 s leg at 3 fps is four samples, so the coarse
#: marker holds each position for 1/3 s = five display frames - the visible "step".
COARSE_STEPS = 4


def _base_interp(f: Frame, t: float) -> None:
    """The mockup's interpolation picture: one scene, one timeline, two markers.

    The composition is the one the repo still ships as the un-suffixed ``interp.webp`` (owner,
    2026-12-07: "вернуться к старому макету интерполяции вместо текущего дублирования"): a flat
    plate, a thin vertical hairline at the interpolated position with a small white dot on it, the
    coarse marker above it, and a timeline along the bottom that is a coarse grey bar at every
    source sample and a dense gold tick between them. The two markers make the same sweep: the
    white dot glides, the grey disc is held on the last 3 fps sample and jumps (that is what the
    gold ticks between the bars are for). No captions and no trail - the owner called the old
    ghost/comet tail "смазанный хвост" and the labels noise; the markers stay bare.

    ``sweep`` is a triangle so the loop closes on itself; the 0.20 phase offset keeps the
    reduced-motion still (t = 1.3 s -> sweep 0.40) off a sample boundary, so the still shows the
    coarse disc a step behind the dot instead of the two sitting on top of each other.
    """
    u = (t / LOOP_SECONDS) % 1.0
    phase = (u + 0.20) % 1.0
    sweep = 1.0 - abs(2.0 * phase - 1.0)

    W, H = float(f.w_px), float(f.h_px)
    f.put(Image.new("RGB", (f.w_px, f.h_px), PLATE))

    left, right = 0.055 * W, 0.945 * W
    dot_y = 0.47 * H
    ball_y = 0.355 * H
    track_y = 0.72 * H
    dot_r = max(2.0, 0.024 * H)
    ball_r = max(5.0, 0.062 * H)
    bar_h = max(1.0, 0.022 * H)
    bar_w = 0.030 * W
    tick_h = max(1.0, 0.032 * H)
    # the markers never leave the frame: the axis is inset by the coarse disc's own radius
    left, right = left + 0.92 * ball_r, right - 0.92 * ball_r
    span = right - left
    line_x = left + sweep * span

    def x_at(s: float) -> float:
        return left + s * span

    # --- the timeline: a grey bar per 3 fps sample, dense gold ticks between --------------
    layer = Image.new("RGBA", f.img.size, (0, 0, 0, 0))
    ld = ImageDraw.Draw(layer)
    sub = 4
    for i in range(COARSE_STEPS * sub + 1):
        x = x_at(i / (COARSE_STEPS * sub))
        if i % sub == 0:
            ld.rectangle(
                [x - bar_w / 2.0, track_y - bar_h / 2.0, x + bar_w / 2.0, track_y + bar_h / 2.0],
                fill=(96, 104, 122, 235),
            )
        else:
            w = max(1, round(0.005 * W))
            ld.rectangle([x - w / 2.0, track_y - tick_h / 2.0, x + w / 2.0, track_y + tick_h / 2.0],
                         fill=LANE_HIGH + (170,))
    f.img.alpha_composite(layer)

    # --- the hairline at the interpolated position ---------------------------------------
    _stroke(f, [(line_x, 0.06 * H), (line_x, track_y + tick_h)], (255, 255, 255), 185,
            max(1, round(0.010 * W)))

    # --- the coarse marker: held on the last 3 fps sample --------------------------------
    held = math.floor(sweep * COARSE_STEPS) / COARSE_STEPS
    _disc(f, x_at(held), ball_y, ball_r, LANE_LOW, 235)
    # --- the interpolated marker: the continuous position --------------------------------
    _disc(f, line_x, dot_y, dot_r, (255, 255, 255), 255)


#: The upscale clip's blocky detail level: the scene sampled at this many logical px of height and
#: nearest-upscaled. 24 gives ~7 px blocks on the 240 px frames - the same picture, visibly a worse
#: source at the reveal's edge, and still coarse enough to read at 96 px.
LS_BLOCK_LINES = 24


def _base_upscale(f: Frame, i: int) -> None:
    """Resolution revealed RADIALLY from the centre: blocky at the edges, crisp inside the circle.

    Owner, 2026-12-07: the old clip read as the picture sliding in from a corner in a left-to-right
    wipe ("апскейлится из правого нижнего угла"). The demonstration the card needs is the classic
    one - the same view, blocky, sharpening outwards from the middle - so the reduced-motion still
    (p = 0.5) is half blocky field and half clean picture, with the reveal edge a visible circle.
    """
    t = i / FPS
    p = _wipe_progress(t)
    hue = HUE["upscale"]
    blocky = np.asarray(_pixel_scene(f, t, hue, LS_BLOCK_LINES), dtype=np.uint8)
    clean = np.asarray(scene(f.w_px, f.h_px, t, hue), dtype=np.uint8)
    h, w = clean.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    radius = p * math.hypot(w, h) / 2.0
    inside = np.hypot(xx - cx, yy - cy) <= radius
    f.put(Image.fromarray(np.where(inside[..., None], clean, blocky), "RGB"))

    if 0.0 < p < 1.0:
        # the moving edge: a thin light ring, so the growth reads as a reveal and not a dissolve
        layer = Image.new("RGBA", f.img.size, (0, 0, 0, 0))
        r = max(1.0, radius)
        ImageDraw.Draw(layer).ellipse(
            [cx - r, cy - r, cx + r, cy + r],
            outline=(255, 255, 255, 80),
            width=max(1, round(1.1 * f.px)),
        )
        f.img.alpha_composite(layer)


def _base(effect: str, shape: str, i: int) -> Frame:
    f = Frame(shape)
    f.effect = effect
    t = i / FPS
    if effect == "interp":
        _base_interp(f, t)
    elif effect == "decomp":
        _base_wipe(f, t, _damaged_blocks)
    elif effect == "denoise":
        _base_wipe(f, t, _damaged_noise)
    elif effect == "deblur":
        _base_wipe(f, t, _damaged_blur)
    elif effect == "upscale":
        _base_upscale(f, i)
    else:  # pragma: no cover - guarded by the module constants
        raise ValueError(f"unknown effect {effect!r}")
    return f


# --------------------------------------------------------------------------- captions


def _labels(f: Frame, effect: str, lang: str, i: int) -> None:
    """Draw this frame's captions - only catalogue keys can reach a pixel.

    Every tag is a small, low-contrast chip pinned where the picture carries no subject (owner,
    2026-12-07: the captions covered a third of the illustration): the wipe tags sit in the two
    top corners of the sky, and the upscale card carries no title caption at all - only the ×N
    stage badge in the top corner (owner: the word "апскейл" on the upscale card said nothing the
    card did not). The interpolation card carries no caption anywhere.
    """
    size = TEXT_PX[f.shape]
    pad = max(3.0, round(0.022 * f.w_px))

    if effect in ("decomp", "denoise", "deblur"):
        p = _wipe_progress(i / FPS)
        if p > 42.0 / f.wl:
            _chip(f, TEXT[lang]["wipe_after"], pad, pad, size)
        if p < 1.0 - 30.0 / f.wl:
            _chip(f, TEXT[lang]["wipe_before"], f.w_px - pad, pad, size, align="right")
        return

    if effect == "upscale":
        if f.shape == "small":
            # at 96 px the badge is three unreadable pixels of grey on a moving picture; the
            # centre-out reveal is the whole message at thumbnail size
            return
        p = _wipe_progress(i / FPS)
        key = "x1" if p < 0.35 else ("x2" if p < 0.70 else "x4")
        _chip(
            f, TEXT[lang][key], f.w_px - pad, pad, size,
            align="right", valign="top", opacity=CHIP_ALPHA,
        )
        return


# --------------------------------------------------------------------------- encode


def _encode(frames: list[Image.Image], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        path,
        format="WEBP",
        save_all=True,
        append_images=frames[1:],
        duration=FRAME_MS,
        loop=0,
        quality=82,
        method=4,
    )


def _render(effect: str, shape: str, lang: str) -> list[Image.Image]:
    out = []
    for i in range(FRAMES):
        f = _base(effect, shape, i)
        _labels(f, effect, lang, i)
        out.append(f.img)
    return out


def asset_path(name: str, shape: str, lang: str) -> Path:
    return ASSETS / f"{name}{SUFFIX[shape]}.{lang}.webp"


def generate(out_dir: Path, only=(), langs=LANGS, shapes=()) -> list[Path]:
    """Write every requested clip into ``out_dir``; returns the paths in a stable order."""
    assert_catalogue()
    effects = [e for e in EFFECTS if not only or e in only]
    shape_names = [s for s in SHAPES if not shapes or s in shapes]
    written = []
    for effect in effects:
        for shape in shape_names:
            bases = [_base(effect, shape, i) for i in range(FRAMES)]
            for lang in langs:
                frames = []
                for i, base in enumerate(bases):
                    f = Frame(shape, base.img)
                    f.effect = effect
                    _labels(f, effect, lang, i)
                    frames.append(f.img)
                path = out_dir / f"{effect}{SUFFIX[shape]}.{lang}.webp"
                _encode(frames, path)
                written.append(path)
    return written


# --------------------------------------------------------------------------- entry point


def _verify() -> int:
    """Generate twice into separate temp dirs and compare the bytes."""
    digests = []
    for _ in range(2):
        with tempfile.TemporaryDirectory(prefix="tile-clips-") as tmp:
            paths = generate(Path(tmp))
            digests.append({
                p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)
            })
    if digests[0] != digests[1]:
        differing = [n for n in digests[0] if digests[0][n] != digests[1].get(n)]
        print(f"NOT deterministic: {differing}", file=sys.stderr)
        return 1
    print(f"deterministic: {len(digests[0])} files, two runs, identical sha256")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(ASSETS), help="output directory (default: assets/tiles)")
    parser.add_argument("--only", nargs="*", default=(), choices=EFFECTS, help="subset of effects")
    parser.add_argument("--lang", nargs="*", default=list(LANGS), choices=LANGS, help="subset of languages")
    parser.add_argument("--shape", nargs="*", default=(), choices=tuple(SHAPES), help="subset of shapes")
    parser.add_argument("--verify", action="store_true", help="write twice to temp dirs and compare bytes")
    parser.add_argument("--quiet", action="store_true", help="no per-file line")
    args = parser.parse_args(argv)

    if args.verify:
        return _verify()

    out = Path(args.out)
    paths = generate(out, only=set(args.only), langs=tuple(args.lang), shapes=tuple(args.shape))
    for path in paths:
        size = path.stat().st_size
        if not args.quiet:
            print(f"  {path.name}: {size / 1024:.0f} KiB")
    print(f"wrote {len(paths)} clips into {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
