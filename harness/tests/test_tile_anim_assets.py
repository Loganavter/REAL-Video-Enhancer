"""The fifteen tile loops must stay one format, one loop length and one naming scheme.

Why this exists. The five wide loops (``assets/tiles/<effect>.webp``) are frame captures of the mockup
page (``src/ui/widgets/tile_preview.py`` plays them through a ``QMovie``), and the committed set had
drifted: measured 2026-12-04 at the base commit they were 66, 66, 66, 72 and 75 frames at 1000/67 fps -
three different loop lengths from one renderer, and the 72-frame file ended on a black frame. A caption
like "240x160, 15 fps, ~4.4 s" could not be checked by anything, so nothing caught it. A re-capture has
the same freedom, and each effect now ships three shapes - wide (240x160), square (240x240) for a large
control and ``*_square_small`` (96x96) for a button-sized one - which must stay interchangeable with
each other (same fps, same loop length) or the control sizes will play out of phase and drift apart.

The before -> after direction is a measurement, not an assertion: it was taken once during the render
(damaged-coverage 1 -> 0 for the wipe tiles, per-frame Laplacian / tick-rail cells for the rest) and is
recorded with its numbers in the cell's ``DONE.md``, once per shape. Decoding 990 frames here to re-derive
it would make this suite slow for no extra guard, so this file only holds the cheap format invariants:
ffprobe reads each header, nothing is decoded.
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
ASSETS = ROOT / "assets" / "tiles"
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
        assert (ASSETS / name).is_file(), f"{effect} maps to {name}, which is not in assets/tiles"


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
