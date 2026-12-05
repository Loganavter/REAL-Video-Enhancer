"""Offscreen gates for the five mockup-artwork tile previews.

No timer lives in ``TilePreview``: these tests call ``advance`` by hand, which is exactly the page's
contract. Two of the guards are deliberate tripwires rather than behaviour checks:

* ``still`` / ``paused`` byte-identity catch a tile that sneaks in a ``QTimer``, reads the wall clock, or
  uses unseeded randomness - any of those would make two consecutive ``render()`` calls differ even
  though the page's clock never ticked.
* ``cost`` catches a return to per-frame re-encoding of the artwork or a paint path that scales the
  full-size frame without the one contained draw; the plan bar is 0.4-1.0 ms/frame for all five.

Pixels on a real display remain a supervisor job: see ``LIVE-PROOF WANTED`` in the cell's ``DONE.md``.
"""
from __future__ import annotations

import time
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

from PySide6.QtCore import QRectF  # noqa: E402
from PySide6.QtGui import QColor, QImage  # noqa: E402

from src.ui.widgets import tile_preview as tp  # noqa: E402
from src.ui.widgets.tile_preview import (  # noqa: E402
    FRAME_RATE,
    STILL_FRAME,
    STILL_PHASE,
    TILE_EFFECTS,
    TilePreview,
)

TILE_SIZE = (260, 160)
#: The deck's face slot (TILE 190x200 minus face padding/gap) - the size in the owner's 2026-12-05 report.
FACE_SIZE = (174, 156)
FRAMES = 100
#: The plan's bar is 0.4-1.0 ms/frame for all five. 2.0 is the regression tripwire: a per-frame
#: re-encode or a naive fillRect grid lands well above this line.
COST_CEILING_MS = 2.0


def _render(tile: TilePreview, image: QImage | None = None) -> QImage:
    """Paint the widget into an QImage without a window or event loop."""
    if image is None:
        image = QImage(tile.size(), QImage.Format_ARGB32)
        # The preview is translucent (its rounded corners must show the parent, not a square erase), so the corners
        # are only deterministic if the target starts from a known value.
        image.fill(QColor(0, 0, 0, 0))
    tile.render(image)  # QWidget.render(target: QPaintDevice)
    return image


def _bytes(image: QImage) -> bytes:
    return bytes(image.constBits())


def _tile(effect: str, *, shown: bool = True) -> TilePreview:
    tile = TilePreview(effect)
    tile.resize(*TILE_SIZE)
    if shown:
        tile.show()  # advance() deliberately skips stepping a hidden preview
    return tile


def _source_frame(tile: TilePreview) -> QImage:
    """Frame 0 of the asset this tile loaded, as an image, for column-by-column comparison."""
    assert tile._movie is not None, "the tile must have loaded an asset to check its crop"
    return tile._movie.currentPixmap().toImage().convertToFormat(QImage.Format_ARGB32)


def _band_mean(image: QImage, x0: int, x1: int, y0: int, y1: int) -> tuple[float, float, float]:
    """Mean RGB over a rectangle - averaging over rows absorbs the half-source-pixel scaling error."""
    n = max(1, (x1 - x0) * (y1 - y0))
    total = [0, 0, 0]
    for x in range(max(0, x0), min(image.width(), x1)):
        for y in range(max(0, y0), min(image.height(), y1)):
            c = image.pixelColor(x, y)
            total[0] += c.red()
            total[1] += c.green()
            total[2] += c.blue()
    return tuple(v / n for v in total)


def _frame(tile: TilePreview) -> int:
    return tile._movie.currentFrameNumber() if tile._movie is not None else -1


@pytest.mark.parametrize("effect", TILE_EFFECTS)
def test_every_effect_paints_a_non_uniform_picture(qapp, effect):
    image = _render(_tile(effect))
    assert not image.isNull(), f"{effect} rendered a null image"
    assert (image.width(), image.height()) == TILE_SIZE
    # The mockup artwork is a real picture, not a flat plate: many distinct byte values.
    distinct = set(_bytes(image))
    assert len(distinct) > 8, f"{effect} painted only {len(distinct)} distinct byte values"


@pytest.mark.parametrize("effect", TILE_EFFECTS)
def test_advance_changes_the_render(qapp, effect):
    tile = _tile(effect)
    tile.set_hovered(True)          # playback is gated on hover (owner, 2026-12-04)
    first = _bytes(_render(tile))
    before_frame = _frame(tile)
    for _ in range(3):
        tile.advance(0.25)
    second = _bytes(_render(tile))
    assert first != second, f"{effect} did not animate when the page clock advanced 0.75 s"
    assert _frame(tile) != before_frame, f"{effect} did not step the movie frames"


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
    before_frame = _frame(tile)
    tile.advance(1.0)
    second = _bytes(_render(tile))
    assert first == second, f"{effect} changed while paused - advance must be a no-op"
    assert _frame(tile) == before_frame, f"{effect} stepped a frame while paused"


def test_still_pins_the_documented_moment(qapp):
    tile = _tile("interpolation")
    tile.advance(0.7)
    tile.set_still(True)
    still_bytes = _bytes(_render(tile))
    fresh = _tile("interpolation")
    fresh.set_still(True)
    assert still_bytes == _bytes(_render(fresh)), "still mode must always paint the one fixed phase"
    assert fresh._phase == STILL_PHASE
    assert _frame(fresh) == STILL_FRAME == round(STILL_PHASE * FRAME_RATE)


def test_set_accent_keeps_the_mockup_palette(qapp):
    tile = _tile("interpolation")
    before = _bytes(_render(tile))
    tile.set_accent(QColor("#ff5533"))
    # The picture comes from the mockup's artwork; accent is page state, not a painter here.
    assert _bytes(_render(tile)) == before


def test_hidden_preview_does_not_step(qapp):
    tile = _tile("interpolation")
    assert tile.isVisible()
    tile.hide()
    assert not tile.isVisible()
    before_frame, before_phase = _frame(tile), tile._phase
    before_bytes = _bytes(_render(tile))
    for _ in range(6):
        tile.advance(0.25)
    assert _frame(tile) == before_frame, "a hidden preview must not decode frames"
    assert tile._phase == before_phase
    assert _bytes(_render(tile)) == before_bytes


def test_missing_asset_paints_the_plate_without_raising(qapp, monkeypatch, tmp_path):
    monkeypatch.setattr(tp, "_assets_dir", lambda: Path(tmp_path))
    tile = TilePreview("deblur")
    tile.resize(*TILE_SIZE)
    tile.show()
    assert tile._movie is None
    image = QImage(tile.size(), QImage.Format_ARGB32)
    image.fill(QColor(0, 0, 0, 0))
    _render(tile, image)
    assert not image.isNull()
    assert image.pixelColor(20, 20) == QColor("#161922"), "the neutral plate must be painted"
    # The plate is a ROUNDED plate: its corner must stay untouched, or the square corner shows over the tile's
    # rounded slot (owner, 2026-12-04).
    assert image.pixelColor(0, 0).alpha() == 0, "the plate's corner must be cut, not squared"
    inside = [image.pixelColor(x, y) for x in range(18, tile.width() - 18, 9)
              for y in range(18, tile.height() - 18, 9)]
    assert len({c.name() for c in inside}) == 1, "a missing asset must have no picture drawn on the plate"
    tile.advance(0.5)  # no movie: a no-op, not an exception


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
        tile.show()
        images.append(QImage(tile.size(), QImage.Format_ARGB32))
        _render(tile, images[-1])  # warm up the paint engine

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
        f"{ms_per_frame:.3f} ms/frame for five tiles exceeds {COST_CEILING_MS} ms"
    )


def test_a_movie_whose_first_frame_is_in_flight_is_kept_and_fills_in(qapp, monkeypatch, tmp_path):
    """The live window's first frame was not decoded yet when the tile was built.

    Measured 2026-12-04: four of the five assets answered a null `currentPixmap()` right after `start()` and the old
    `isNull()` gate dropped those movies for good - four blank tiles, one working. A movie that is VALID must be
    kept; the plate is painted until a frame exists, and the first paint takes whatever frame has landed.
    """
    from PySide6.QtGui import QColor, QPixmap

    from src.ui.widgets import tile_preview

    (tmp_path / "interp.webp").write_bytes(b"placeholder")
    monkeypatch.setattr(tile_preview, "_assets_dir", lambda: tmp_path)

    real = QPixmap(8, 8)
    real.fill(QColor("#ff0000"))

    class _InFlight:
        CacheNone = 0

        def __init__(self, _path):
            self._ready = False

        def setCacheMode(self, _mode):
            pass

        def start(self):
            pass

        def setPaused(self, _paused):
            pass

        def isValid(self):
            return True

        def jumpToFrame(self, _index):
            return True

        def currentPixmap(self):
            return real if self._ready else QPixmap()

        def jumpToNextFrame(self):
            self._ready = True
            return True

        def stop(self):
            pass

    monkeypatch.setattr(tile_preview, "QMovie", _InFlight)
    tile = tile_preview.TilePreview("interpolation")
    assert tile._movie is not None, "a valid movie with a frame in flight must not be dropped"
    tile.resize(40, 40)
    tile.show()                       # advance() steps only a visible preview, like the page's clock
    qapp.processEvents()
    tile.grab()                       # paints the plate, then takes the frame if it exists
    tile.set_hovered(True)
    tile.advance(1 / 15)
    image = tile.grab().toImage()
    assert image.pixelColor(20, 20).red() > 200, "the frame that landed must reach the paint"


def test_a_resting_card_shows_the_first_frame_and_plays_only_on_hover(qapp):
    """Owner, 2026-12-04: five tiles animating at once is noise - play on hover, from the beginning, rest on frame 0."""
    tile = _tile("denoise")
    resting = _bytes(_render(tile))
    for _ in range(8):
        tile.advance(0.25)                    # the page clock keeps ticking, the card is not pointed at
    assert _bytes(_render(tile)) == resting, "a card without the pointer on it must not animate"
    assert _frame(tile) == 0, "a resting card shows its FIRST frame"

    tile.set_hovered(True)
    for _ in range(4):
        tile.advance(0.25)
    playing = _bytes(_render(tile))
    assert playing != resting, "a pointed-at card must play"
    assert _frame(tile) > 0

    tile.set_hovered(False)
    assert _bytes(_render(tile)) == resting, "leaving rewinds to the first frame"
    assert _frame(tile) == 0


def test_face_shows_the_whole_frame_no_side_crop(qapp):
    """Owner, 2026-12-05: the right-hand "original" plate must be painted in the 174x156 face.

    The old cover crop scaled the 240x160 loop by 0.975 to fill the slot HEIGHT, cutting
    (240 - 174/0.975)/2 = 30.8 px off each side - the composition's right edge never reached the card.
    Contain keeps the full width and letterboxes with the plate the widget already painted. Measured on
    columns: the source's right 10% must land on the painted content's right 10%, within smoothing error.
    """
    tile = TilePreview("deblur")
    tile.resize(*FACE_SIZE)
    src = _source_frame(tile)
    img = _render(tile)
    content = tp._contained_rect(src.width(), src.height(), QRectF(tile.rect()))

    # Resting card is frame 0 of the chosen asset - the same picture a hover starts from.
    assert tile.scrub_report()["frame"] == 0
    assert not tile._frame_pixmap.isNull()
    frame_img = tile._frame_pixmap.toImage().convertToFormat(QImage.Format_ARGB32)
    assert _band_mean(frame_img, 0, src.width(), 0, src.height()) == pytest.approx(
        _band_mean(src, 0, src.width(), 0, src.height()), abs=0.01
    )

    # One uniform scale, full frame contained, centred; never a side crop.
    assert abs(content.width() / src.width() - content.height() / src.height()) < 1e-6
    assert content.width() <= tile.width() and content.height() <= tile.height()
    assert content.x() >= 0 and content.y() >= 0
    # Cover would have dropped 30.8 px (> 10% of 240) off the right; contain maps source x=239 into the slot.
    cover_ratio = max(tile.width() / src.width(), tile.height() / src.height())
    assert (src.width() - tile.width() / cover_ratio) / 2 > src.width() * 0.1

    # Right 10% of the source vs right 10% of the painted content: same colours.
    src_right = _band_mean(src, int(src.width() * 0.9), src.width(),
                           int(src.height() * 0.3), int(src.height() * 0.7))
    painted_right = _band_mean(img, int(content.x() + content.width() * 0.9),
                               int(content.x() + content.width()),
                               int(content.y() + content.height() * 0.3),
                               int(content.y() + content.height() * 0.7))
    assert max(abs(a - b) for a, b in zip(src_right, painted_right)) < 8, (
        f"the source's right 10% is missing from the painted face: {src_right} vs {painted_right}"
    )
    # And the left 10% - the crop used to eat both sides.
    src_left = _band_mean(src, 0, int(src.width() * 0.1),
                          int(src.height() * 0.3), int(src.height() * 0.7))
    painted_left = _band_mean(img, int(content.x()),
                              int(content.x() + content.width() * 0.1),
                              int(content.y() + content.height() * 0.3),
                              int(content.y() + content.height() * 0.7))
    assert max(abs(a - b) for a, b in zip(src_left, painted_left)) < 8, (
        f"the source's left 10% is missing from the painted face: {src_left} vs {painted_left}"
    )


def test_hover_leave_cycle_changes_no_face_geometry(qapp):
    """Playing and resting must use the same fit: a hover/leave cycle cannot shift or re-crop the face."""
    tile = TilePreview("deblur")
    tile.resize(*FACE_SIZE)

    def geometry():
        frame = tile._frame_pixmap
        return (
            tile.width(), tile.height(),
            tp._contained_rect(frame.width(), frame.height(), QRectF(tile.rect())),
        )

    before = geometry()
    tile.set_hovered(True)
    for _ in range(4):
        tile.advance(0.25)
    during = geometry()
    tile.set_hovered(False)
    after = geometry()
    assert before == during == after
    assert tile.scrub_report()["frame"] == 0, "leaving must rewind to the same first frame"
