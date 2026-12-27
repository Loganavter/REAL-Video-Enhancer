"""The fifteen tile loops must stay one format, one loop length and one naming scheme.

Why this exists. The five wide loops (``src/resources/tiles/<effect>.webp``) are frame captures of the mockup
page (``src/ui/widgets/tile_preview.py`` plays them through a ``QMovie``), and the committed set had
drifted: measured 2026-12-04 at the base commit they were 66, 66, 66, 72 and 75 frames at 1000/67 fps -
three different loop lengths from one renderer, and the 72-frame file ended on a black frame. A caption
like "240x160, 15 fps, ~4.4 s" could not be checked by anything, so nothing caught it. A re-capture has
the same freedom, and each effect now ships three shapes - wide (240x160), square (240x240) for a large
control and ``*_square_small`` (96x96) for a button-sized one - which must stay interchangeable with
each other (same fps, same loop length) or the control sizes will play out of phase and drift apart.

The before -> after direction is a measurement, not an assertion: it was taken once during the render
(damaged-coverage 1 -> 0 for the wipe tiles, per-frame Laplacian / tick-rail cells for the rest) and is
recorded with its numbers in the cell's ``DONE.md``, once per shape. This file holds the cheap format
invariants (ffprobe headers, nothing decoded) plus the user's 2026-12-05 square guard: three frames per
loop are decoded and their four EDGES are sampled, and every square loop is compared against the wide loop
contained in a square - the letterbox the user rejected. That is 3 frames x 15 files decoded, not the whole
set, so the suite stays fast.
"""
from __future__ import annotations

import ast
import json
import shutil
import subprocess
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "src" / "resources" / "tiles"
PREVIEW = ROOT / "src" / "ui" / "widgets" / "tile_preview.py"

#: Measured off the rendered set: every loop is 4.4 s at 15 fps.
FRAMES = 66
FPS = Fraction(15, 1)
WIDE = (240, 160)
SIDE = 240
SMALL = 96
#: ``tile_preview.STILL_FRAME`` is 20 (1.3 s at 15 fps); a loop shorter than that would pin reduced
#: motion to a frame past its end.
MIN_FRAMES = 22

EFFECTS = ("interp", "decomp", "denoise", "deblur", "upscale")


def _wide(effect: str) -> Path:
    return ASSETS / f"{effect}.webp"


def _square(effect: str) -> Path:
    return ASSETS / f"{effect}_square.webp"


def _small(effect: str) -> Path:
    return ASSETS / f"{effect}_square_small.webp"


def _files() -> list[Path]:
    return (
        [_wide(e) for e in EFFECTS]
        + [_square(e) for e in EFFECTS]
        + [_small(e) for e in EFFECTS]
    )


@lru_cache(maxsize=None)
def _probe(path: str) -> dict:
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        pytest.skip("ffprobe is not installed; the animation headers cannot be read")
    out = subprocess.run(
        [ffprobe, "-v", "error", "-count_frames", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,nb_read_frames,r_frame_rate", "-of", "json", path],
        check=True, capture_output=True, text=True,
    ).stdout
    streams = json.loads(out)["streams"]
    assert streams, f"{path}: no video stream"
    return streams[0]


def _app_asset_map() -> dict[str, str]:
    """``tile_preview._ASSET_FILES`` read from the source, so this file needs no PySide6 import."""
    tree = ast.parse(PREVIEW.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "_ASSET_FILES" for t in node.targets
        ):
            return ast.literal_eval(node.value)
    pytest.fail("tile_preview._ASSET_FILES is gone; the asset names no longer have a mapping")


def test_the_fifteen_files_exist_and_are_not_empty():
    missing = [str(p.relative_to(ROOT)) for p in _files() if not p.is_file()]
    assert not missing, f"missing tile animations: {missing}"
    empty = [p.name for p in _files() if p.stat().st_size < 4096]
    assert not empty, f"tile animations too small to be a loop: {empty}"


def test_wide_names_still_resolve_for_the_app():
    """The wide names are what the app loads; renaming them silently leaves every card on its plate."""
    for effect, name in _app_asset_map().items():
        assert (ASSETS / name).is_file(), f"{effect} maps to {name}, which is not in src/resources/tiles"


def test_every_wide_loop_is_240x160():
    for effect in EFFECTS:
        stream = _probe(str(_wide(effect)))
        assert (stream["width"], stream["height"]) == WIDE, f"{effect}.webp is {stream['width']}x{stream['height']}"


def test_every_square_loop_is_square():
    for effect in EFFECTS:
        stream = _probe(str(_square(effect)))
        assert stream["width"] == stream["height"] == SIDE, (
            f"{effect}_square.webp is {stream['width']}x{stream['height']}, not {SIDE}x{SIDE}"
        )


def test_every_button_loop_is_96x96():
    """The small shape is drawn for a button; a 240 file under this name would be scaled by the app."""
    for effect in EFFECTS:
        stream = _probe(str(_small(effect)))
        assert (stream["width"], stream["height"]) == (SMALL, SMALL), (
            f"{effect}_square_small.webp is {stream['width']}x{stream['height']}, not {SMALL}x{SMALL}"
        )


def test_all_fifteen_share_one_frame_rate_and_one_loop_length():
    """A sibling that runs at another length drifts out of phase with its wide control."""
    rates, lengths = {}, {}
    for path in _files():
        stream = _probe(str(path))
        rates[path.name] = Fraction(stream["r_frame_rate"])
        lengths[path.name] = int(stream["nb_read_frames"])
    assert set(rates.values()) == {FPS}, f"frame rates differ from {FPS}: {rates}"
    assert set(lengths.values()) == {FRAMES}, f"loop lengths differ from {FRAMES}: {lengths}"
    assert min(lengths.values()) > MIN_FRAMES, f"a loop is shorter than the still frame: {lengths}"


#: The widget's plate (``tile_preview._PLATE_RGB``). A letterboxed wide loop inside a 240x240 frame is this
#: colour on the whole top and bottom band - the exact defect the user reported on 2026-12-05.
PLATE = (0x16, 0x19, 0x22)
#: Three moments of the loop: the resting frame, the reduced-motion still moment, and a late frame.
EDGE_FRAMES = (0, 20, 40)
EDGE_DEPTH = 5
#: Effects whose artwork is a landscape: sky, fence and ground must reach all four edges.
SCENE_EFFECTS = ("decomp", "denoise", "deblur")


def _decode_frame(path: Path, index: int, width: int, height: int) -> bytes:
    """One frame of an animated WebP as raw RGB24 (ffprobe reads headers; this decodes a known index)."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("ffmpeg is not installed; the square frames cannot be decoded")
    out = subprocess.run(
        [ffmpeg, "-v", "error", "-i", str(path),
         "-vf", f"select=eq(n\\,{index})", "-frames:v", "1",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        check=True, capture_output=True,
    ).stdout
    expected = width * height * 3
    assert len(out) == expected, f"{path.name} frame {index}: {len(out)} bytes, expected {expected}"
    return out


def _edge_bands(data: bytes, side: int = SIDE) -> dict[str, list[tuple[int, int, int]]]:
    """The four EDGES of the frame as pixel lists - the composition must reach all of them."""
    def px(x: int, y: int) -> tuple[int, int, int]:
        i = (y * side + x) * 3
        return data[i], data[i + 1], data[i + 2]

    return {
        "top": [px(x, y) for y in range(EDGE_DEPTH) for x in range(side)],
        "bottom": [px(x, side - 1 - y) for y in range(EDGE_DEPTH) for x in range(side)],
        "left": [px(x, y) for x in range(EDGE_DEPTH) for y in range(side)],
        "right": [px(side - 1 - x, y) for x in range(EDGE_DEPTH) for y in range(side)],
    }


def _mean(pixels: list[tuple[int, int, int]]) -> tuple[float, float, float]:
    n = len(pixels)
    return tuple(sum(p[i] for p in pixels) / n for i in range(3))


def _dist(a, b) -> float:
    return sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5


def _plate_share(pixels: list[tuple[int, int, int]]) -> float:
    return sum(1 for p in pixels if _dist(p, PLATE) < 10) / len(pixels)


@pytest.mark.parametrize("effect", SCENE_EFFECTS)
def test_every_square_scene_loop_fills_its_edges_with_scene(effect: str):
    """(2026-12-05) the square render must be authored square, not the wide loop contained in a square.

    A contained 240x160 loop leaves 40 px of plate above and below. Three frames per effect, four edges each:
    the band's mean must be far from the plate, most of its pixels must not be the plate, and it must carry
    more than one colour (sky, fence, ground - not one flat fill).
    """
    path = _square(effect)
    for index in EDGE_FRAMES:
        bands = _edge_bands(_decode_frame(path, index, SIDE, SIDE))
        for side, pixels in bands.items():
            mean = _mean(pixels)
            assert _dist(mean, PLATE) > 24, (
                f"{path.name} frame {index} {side} edge is the plate colour, not the scene: {mean}"
            )
            assert _plate_share(pixels) < 0.5, (
                f"{path.name} frame {index} {side} edge is {_plate_share(pixels):.0%} plate - a letterbox band"
            )
            quantised = {(r // 16, g // 16, b // 16) for r, g, b in pixels}
            assert len(quantised) >= 2, (
                f"{path.name} frame {index} {side} edge has only {len(quantised)} colours - a flat bar"
            )


@pytest.mark.parametrize("effect", EFFECTS)
def test_no_square_loop_is_the_wide_loop_letterboxed(effect: str):
    """The literal defect: the square file must not be the wide 240x160 frame pasted into 240x240 with 40 px
    of plate above and below. Built as a reference from the committed wide loop at the same frame and compared
    pixel for pixel; the authored square compositions differ by 5-50/255, the letterbox copy by ~0."""
    square = _square(effect)
    wide = _wide(effect)
    for index in EDGE_FRAMES:
        square_px = _decode_frame(square, index, SIDE, SIDE)
        wide_px = _decode_frame(wide, index, 240, 160)
        bar = bytes(PLATE) * (SIDE * 40)
        letterbox = bar + wide_px + bar
        diff = sum(abs(a - b) for a, b in zip(square_px, letterbox)) / len(letterbox)
        assert diff > 4.0, (
            f"{square.name} frame {index} is the wide loop letterboxed (mean |diff| {diff:.1f}/255)"
        )


def test_interp_uses_the_authored_square_geometry():
    """Interpolation is a lane on the plate, so its edges are plate BY DESIGN. The square-ness shows in the
    lane: the authored canvas is 120 logical px wide and 120 tall, so the 8-tick rail sits at 83/120 = 69% of
    the height and spans the (square) logical width. The letterboxed wide loop put it at 46% of the height."""
    path = _square("interp")
    for index in EDGE_FRAMES:
        data = _decode_frame(path, index, SIDE, SIDE)
        best_count, best_row = 0, -1
        for y in range(int(SIDE * 0.55), SIDE):
            xs = [
                x for x in range(SIDE)
                if _dist(data[(y * SIDE + x) * 3:(y * SIDE + x) * 3 + 3], PLATE) > 40
            ]
            if len(xs) < 2 or (xs[-1] - xs[0]) < SIDE * 0.8:
                continue                    # a ball or a tag, not the rail that spans the logical width
            if len(xs) > best_count:
                best_count, best_row = len(xs), y
        assert best_row >= 0, f"{path.name} frame {index}: no tick rail found"
        assert 0.62 <= best_row / SIDE <= 0.76, (
            f"{path.name} frame {index}: tick rail at {best_row / SIDE:.0%} of the height, "
            "not the authored square position (~69%) - a letterboxed wide loop sits at ~46%"
        )
        assert best_count > SIDE * 0.2, "the tick rail must span the authored square width"


def test_upscale_fills_the_square_once_it_has_grown():
    """Upscale's last third is the full-resolution picture: authored square, it reaches all four edges. A wide
    loop contained in the square would still have its 40 px plate bands here."""
    path = _square("upscale")
    for index in (45, 50, 55):
        bands = _edge_bands(_decode_frame(path, index, SIDE, SIDE))
        for side, pixels in bands.items():
            assert _plate_share(pixels) < 0.2, (
                f"{path.name} frame {index} {side} edge is {_plate_share(pixels):.0%} plate at full size"
            )
