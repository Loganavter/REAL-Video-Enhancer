"""Offscreen gates for the five plain-QPainter tile previews.

No timer lives in ``TilePreview``: these tests call ``advance`` by hand, which is exactly the page's
contract. Two of the guards are deliberate tripwires rather than behaviour checks:

* ``still`` / ``paused`` byte-identity catch a tile that sneaks in a ``QTimer``, reads the wall clock, or
  uses unseeded randomness - any of those would make two consecutive ``render()`` calls differ even
  though the page's clock never ticked.
* ``cost`` catches a return to the naive pixel grid (hundreds of ``fillRect`` calls per tile): that was
  measured at 1.01 ms/tile, about 5 ms/frame for five tiles, against this module's cached-background +
  small-``QImage`` path. It also catches a per-frame rebuild of the *large* scene pixmaps.

Pixels on a real display remain a supervisor job: see ``LIVE-PROOF WANTED`` in the cell's ``DONE.md``.
"""
from __future__ import annotations

import time

import pytest

pytest.importorskip("PySide6")

from PySide6.QtGui import QImage  # noqa: E402

from src.ui.widgets.tile_preview import (  # noqa: E402
    STILL_PHASE,
    TILE_EFFECTS,
    TilePreview,
)

TILE_SIZE = (260, 160)
FRAMES = 100
#: The plan's bar is 0.4-1.0 ms/frame for all five. 2.0 is the regression tripwire: the naive
#: 1600-rect grid measured ~5 ms/frame for five tiles, so it lands well above this line.
COST_CEILING_MS = 2.0


def _render(tile: TilePreview, image: QImage | None = None) -> QImage:
    """Paint the widget into an QImage without a window or event loop."""
    if image is None:
        image = QImage(tile.size(), QImage.Format_ARGB32)
    tile.render(image)  # QWidget.render(target: QPaintDevice)
    return image


def _bytes(image: QImage) -> bytes:
    return bytes(image.constBits())


def _tile(effect: str) -> TilePreview:
    tile = TilePreview(effect)
    tile.resize(*TILE_SIZE)
    return tile


@pytest.mark.parametrize("effect", TILE_EFFECTS)
def test_every_effect_paints_something(qapp, effect):
    image = _render(_tile(effect))
    assert not image.isNull(), f"{effect} rendered a null image"
    assert (image.width(), image.height()) == TILE_SIZE
    # A non-empty image here means more than a flat background fill: every effect draws its own
    # dynamic geometry on top of the cached gradient.
    distinct = set(_bytes(image))
    assert len(distinct) > 8, f"{effect} painted only {len(distinct)} distinct byte values"


@pytest.mark.parametrize("effect", TILE_EFFECTS)
def test_advance_changes_the_render(qapp, effect):
    tile = _tile(effect)
    first = _bytes(_render(tile))
    for _ in range(3):
        tile.advance(0.25)
    second = _bytes(_render(tile))
    assert first != second, f"{effect} did not animate when the page clock advanced 0.75 s"


@pytest.mark.parametrize("effect", TILE_EFFECTS)
def test_still_is_byte_identical(qapp, effect):
    tile = _tile(effect)
    tile.set_still(True)
    first = _bytes(_render(tile))
    for _ in range(4):
        tile.advance(0.5)
    second = _bytes(_render(tile))
    assert first == second, f"{effect} changed in still mode - a clock or unseeded noise leaked in"


@pytest.mark.parametrize("effect", TILE_EFFECTS)
def test_paused_is_byte_identical(qapp, effect):
    tile = _tile(effect)
    tile.set_running(False)
    first = _bytes(_render(tile))
    tile.advance(1.0)
    second = _bytes(_render(tile))
    assert first == second, f"{effect} changed while paused - advance must be a no-op"


def test_still_pins_the_documented_phase(qapp):
    tile = _tile("interpolation")
    tile.advance(0.7)
    tile.set_still(True)
    still_bytes = _bytes(_render(tile))
    fresh = _tile("interpolation")
    fresh.set_still(True)
    assert still_bytes == _bytes(_render(fresh)), "still mode must always paint the one fixed phase"
    assert fresh._phase == STILL_PHASE


def test_set_accent_changes_the_render(qapp):
    tile = _tile("interpolation")
    before = _bytes(_render(tile))
    from PySide6.QtGui import QColor

    tile.set_accent(QColor("#ff5533"))
    assert _bytes(_render(tile)) != before, "accent colour must reach the painted geometry"


def test_unknown_effect_is_rejected(qapp):
    with pytest.raises(ValueError):
        TilePreview("not-an-effect")


def test_cost_five_tiles_one_hundred_frames(qapp):
    """Measure the real render cost of five tiles over 100 shared-clock frames, report ms/frame."""
    tiles = [TilePreview(effect) for effect in TILE_EFFECTS]
    assert len(tiles) == 5
    images = []
    for tile in tiles:
        tile.resize(*TILE_SIZE)
        images.append(QImage(tile.size(), QImage.Format_ARGB32))
        _render(tile, images[-1])  # warm up caches and the paint engine

    started = time.perf_counter()
    for _ in range(FRAMES):
        for tile, image in zip(tiles, images):
            tile.advance(1.0 / 30.0)
            _render(tile, image)
    elapsed = time.perf_counter() - started
    ms_per_frame = elapsed * 1000.0 / FRAMES
    print(
        f"\n[cost] {len(tiles)} tiles x {FRAMES} frames: {ms_per_frame:.3f} ms/frame "
        f"(all five), {elapsed:.2f} s total; plan bar 0.4-1.0 ms/frame"
    )
    assert ms_per_frame < COST_CEILING_MS, (
        f"{ms_per_frame:.3f} ms/frame for five tiles exceeds {COST_CEILING_MS} ms: a per-frame large "
        "pixmap rebuild or the naive fillRect pixel grid has crept back in"
    )
