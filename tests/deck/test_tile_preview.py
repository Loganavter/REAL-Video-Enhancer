"""Offscreen gates for the five mockup-artwork tile previews.

No timer lives in ``TilePreview``: these tests call ``advance`` by hand, which is exactly the page's
contract. Two of the guards are deliberate tripwires rather than behaviour checks:

* ``still`` / ``paused`` byte-identity catch a tile that sneaks in a ``QTimer``, reads the wall clock, or
  uses unseeded randomness - any of those would make two consecutive ``render()`` calls differ even
  though the page's clock never ticked.
* ``cost`` catches a return to per-frame re-encoding of the artwork or a paint path that scales the
  full-size frame without the one contained draw; the plan bar is 0.4-1.0 ms/frame for all five.
* the slot gates assert the FILL from the paint rect (2026-12-07: 13 px of plate on each side of
  the deck's face) and that the two host slots at the shipped renders' own ratios crop nothing, and the
  language gates pin ``<stem>.<lang>.webp`` first / bare fallback, phase
  continuity across a switch and a byte-identical still.

Pixels on a real display remain a supervisor job: see ``LIVE-PROOF WANTED`` in the cell's ``DONE.md``.
"""
from __future__ import annotations

import time
from pathlib import Path

import math

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

from PySide6.QtCore import QRectF  # noqa: E402
from PySide6.QtGui import QColor, QImage  # noqa: E402

from sli_ui_toolkit.ui.widgets.composite.deck import (FACE_PAD_X, HEADER_PICTURE_H,  # noqa: E402
                                                      HEADER_PICTURE_W, MINI_HEIGHT, MINI_SIZE)

from src.ui.widgets import tile_preview as tp  # noqa: E402
from src.ui.widgets.tile_preview import (  # noqa: E402
    FRAME_RATE,
    STILL_FRAME,
    STILL_PHASE,
    TILE_EFFECTS,
    TilePreview,
)

TILE_SIZE = (260, 160)
#: The deck's face slot: the card is 190 wide with 8 px of face padding each side, and the slot is SQUARE
#: (`deck.FACE_SLOT`), so 174x174 - the size the user's 2026-12-05 and 2026-12-07 reports both describe.
FACE_SIZE = (174, 174)
#: The open stage's header slot, read from the deck itself so the two sides cannot drift: it is 3:2, the wide
#: loop's OWN ratio, so a 240x160 render lands whole (measured 2026-12-07).
WIDE_SLOTS = ((HEADER_PICTURE_W, HEADER_PICTURE_H),)
FRAMES = 100
#: The real artwork directory, captured before a language test replaces `_assets_dir` with a fixture dir.
REAL_TILES = Path(tp.__file__).resolve().parents[2] / "resources" / "tiles"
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
    tile.set_hovered(True)          # playback is gated on hover (2026-12-04)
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
    # rounded slot (2026-12-04).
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
    (tmp_path / "interp_square.webp").write_bytes(b"placeholder")
    (tmp_path / "interp_square_small.webp").write_bytes(b"placeholder")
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
    # 120x120 is a square slot (> 96, so not the button render): the shape switch must not drop the movie.
    tile.resize(120, 120)
    tile.show()                       # advance() steps only a visible preview, like the page's clock
    qapp.processEvents()
    tile.grab()                       # paints the plate, then takes the frame if it exists
    tile.set_hovered(True)
    tile.advance(1 / 15)
    image = tile.grab().toImage()
    assert image.pixelColor(20, 20).red() > 200, "the frame that landed must reach the paint"


def test_a_resting_card_shows_the_first_frame_and_plays_only_on_hover(qapp):
    """(2026-12-04) five tiles animating at once is noise - play on hover, from the beginning, rest on frame 0."""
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


@pytest.mark.parametrize("effect", TILE_EFFECTS)
def test_face_paints_the_authored_square_with_no_bars_and_no_side_crop(qapp, effect):
    """(2026-12-05) the near-square face must be a REAL square render, not the wide loop letterboxed.

    The face (174x174) asks for ``<effect>_square.webp`` (240x240), which is authored at its own width - the
    scene reaches all four edges. It is drawn to COVER: full width in the slot (no side crop, the old wide
    cover lost 30.8 px per side) and at most a top/bottom sliver given up, so there is no plate band anywhere.
    Each painted edge band is compared to the source band it maps from: left/right must be the source's
    left/right (no side crop), top/bottom the source rows the cover keeps (no plate bar).
    """
    tile = TilePreview(effect)
    tile.resize(*FACE_SIZE)
    tile.show()                       # a hidden widget defers its resize event until shown
    report = tile.scrub_report()
    asset = tp._ASSET_FILES[effect].replace(".webp", "_square.webp")
    assert report["shape"] == "square", f"the face must ask for the square render, got {report}"
    assert report["asset"] == asset, report["asset"]
    src = _source_frame(tile)
    assert (src.width(), src.height()) == (240, 240), "the face must be playing the square asset"

    img = _render(tile)
    target = tp._covered_rect(src.width(), src.height(), QRectF(tile.rect()))
    assert target.width() >= tile.width() - 0.5, "cover must fill the face's width"
    assert abs(target.x()) < 0.5 and abs(target.x() + target.width() - tile.width()) < 0.5
    scale = target.width() / src.width()

    # Compare each painted edge band to the source rows/columns it maps from, over the central part of the
    # edge (away from the rounded corners).
    k_dst = max(2, int(img.width() * 0.03))
    k_src = max(2, int(k_dst / scale))
    py0, py1 = int(img.height() * 0.28), int(img.height() * 0.60)
    sy0 = max(0, int((py0 - target.y()) / scale))
    sy1 = min(src.height(), int((py1 - target.y()) / scale))
    for source_x, painted_x in ((0, 0), (src.width() - k_src, img.width() - k_dst)):
        source_band = _band_mean(src, source_x, source_x + k_src, sy0, sy1)
        painted_band = _band_mean(img, painted_x, painted_x + k_dst, py0, py1)
        assert max(abs(a - b) for a, b in zip(source_band, painted_band)) < 10, (
            f"{effect}: the face's {'left' if source_x == 0 else 'right'} edge is not the source edge: "
            f"{source_band} vs {painted_band}"
        )

    x0, x1 = int(img.width() * 0.2), int(img.width() * 0.8)
    sy_top = max(0, int((0 - target.y()) / scale))
    sy_bottom = min(src.height(), int(((img.height() - 1) - target.y()) / scale))
    for painted_band, source_band in (
        (_band_mean(img, x0, x1, 0, 2), _band_mean(src, x0, x1, sy_top, sy_top + 2)),
        (_band_mean(img, x0, x1, img.height() - 2, img.height()),
         _band_mean(src, x0, x1, sy_bottom - 1, sy_bottom)),
    ):
        assert max(abs(a - b) for a, b in zip(source_band, painted_band)) < 10, (
            f"{effect}: the face's top/bottom edge is not the source edge: {source_band} vs {painted_band}"
        )

    # On a landscape effect the plate must not appear anywhere on the four edges at all: that is the letterbox.
    if effect in ("compression", "denoise", "deblur"):
        plate = (0x16, 0x19, 0x22)
        y0, y1 = int(img.height() * 0.3), int(img.height() * 0.7)
        for band in (
            _band_mean(img, x0, x1, 0, 2),
            _band_mean(img, x0, x1, img.height() - 2, img.height()),
            _band_mean(img, 0, 2, y0, y1),
            _band_mean(img, img.width() - 2, img.width(), y0, y1),
        ):
            assert math.dist(band, plate) > 20, f"{effect}: an edge of the face is the plate: {band}"


@pytest.mark.parametrize("effect", TILE_EFFECTS)
def test_the_mini_slot_stays_square_with_the_96px_render(qapp, effect):
    """The collapsed mini is ~60x60: it must use the authored 96x96 button render, square like its slot."""
    tile = TilePreview(effect)
    tile.setMinimumSize(0, 0)     # the deck does this: a 60 px mini may shrink below the standalone floor
    tile.resize(60, 60)
    tile.show()
    report = tile.scrub_report()
    assert report["shape"] == "small", report
    assert report["asset"] == tp._SMALL_ASSET_FILES[effect], report["asset"]
    src = _source_frame(tile)
    assert (src.width(), src.height()) == (96, 96)


def test_the_wide_header_keeps_the_wide_loop(qapp):
    """The open stage's 3:2 header is a wide slot: it must not be forced onto the square render."""
    tile = TilePreview("interpolation")
    tile.resize(HEADER_PICTURE_W, HEADER_PICTURE_H)
    tile.show()
    report = tile.scrub_report()
    assert report["shape"] == "wide", report
    assert report["asset"] == "interp.webp", report["asset"]
    src = _source_frame(tile)
    assert (src.width(), src.height()) == (240, 160)


def test_face_playback_is_gated_by_pointer_hover_and_reports_both_fields(qapp):
    """B7: a face plays only while hovered; scrub_report names hover and play truthfully and separately."""
    tile = _tile("denoise")
    report = tile.scrub_report()
    assert report["hovered"] is False and report["playing"] is False, report
    before = _frame(tile)
    tile.advance(0.25)
    assert _frame(tile) == before, "a resting face must not advance"

    tile.set_hovered(True)
    report = tile.scrub_report()
    assert report["hovered"] is True and report["playing"] is True, report
    tile.advance(0.25)
    assert _frame(tile) > before, "a hovered face must advance"

    tile.set_hovered(False)
    report = tile.scrub_report()
    assert report["hovered"] is False and report["playing"] is False, report
    rested = _frame(tile)
    tile.advance(0.25)
    assert _frame(tile) == rested, "leaving rewinds and stops the face"


def test_always_play_header_keeps_advancing_when_hover_leaves(qapp):
    """B7: the open-stage header's play gate is explicit and independent of pointer hover."""
    tile = _tile("interpolation")
    tile.set_always_play()
    assert tile.always_play is True and tile.playing is True
    tile.set_hovered(True)
    tile.advance(0.25)
    before = _frame(tile)
    assert before > 0
    tile.set_hovered(False)
    report = tile.scrub_report()
    assert report["hovered"] is False, "the field is the pointer truth, not the play gate"
    assert report["playing"] is True, "always-play survives the pointer leaving"
    tile.advance(0.25)
    assert _frame(tile) > before, "an always-play header keeps stepping after hover leaves"

    explicit = _tile("deblur")
    explicit.set_playing(True)
    assert explicit.playing is True and explicit.scrub_report()["hovered"] is False
    explicit.set_playing(False)
    assert explicit.playing is False


def test_the_page_never_uses_set_hovered_for_header_playback():
    """B7 AST guard: the open-stage header must use the always-play API, not set_hovered(True)."""
    import ast
    from pathlib import Path

    from src.ui.pages import general_settings as gs

    tree = ast.parse(Path(gs.__file__).read_text(encoding="utf-8"))
    offenders = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "set_hovered"):
            continue
        if any(isinstance(arg, ast.Constant) and arg.value is True for arg in node.args):
            offenders.append(node.lineno)
    assert offenders == [], (
        f"general_settings.py starts playback with set_hovered(True) at lines {offenders}; "
        "use set_always_play() / set_playing()")


def test_open_stage_headers_use_the_always_play_api(qapp):
    page = _general_page(qapp)
    for tile_id, header in page._header_previews.items():
        report = header.scrub_report()
        assert header.always_play is True, f"{tile_id}: the header must use the always-play gate"
        assert report["playing"] is True, f"{tile_id}: the header must play without hover: {report}"
        assert report["hovered"] is False, f"{tile_id}: no pointer is on the header: {report}"


def test_hover_leave_cycle_changes_no_face_geometry(qapp):
    """Playing and resting must use the same fit: a hover/leave cycle cannot shift or re-crop the face."""
    tile = TilePreview("deblur")
    tile.resize(*FACE_SIZE)

    def geometry():
        frame = tile._frame_pixmap
        return (
            tile.width(), tile.height(),
            tp._covered_rect(frame.width(), frame.height(), QRectF(tile.rect())),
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


# --- the slot is filled, whatever family it asks for ----------------------------------------------------


@pytest.mark.parametrize("effect", TILE_EFFECTS)
@pytest.mark.parametrize("slot", WIDE_SLOTS)
def test_a_wide_slot_is_filled_edge_to_edge(qapp, effect, slot):
    """(2026-12-07) the box under the clip was never the clip's size.

    CONTAIN turned the 240x160 loop into a letterbox with plate on each side of the deck's earlier face; the
    slot asks for the wide family and the family FILLS it: the paint rect covers the slot, is tight in the
    slot's own width while the loop is no wider than the slot, and the frame's edge columns reach the painted
    edges (a plate band would answer with the plate's flat colour). At the header's 3:2 the fit is the identity
    rect - the clip is shown whole (measured 2026-12-07).
    """
    tile = TilePreview(effect)
    tile.resize(*slot)
    tile.show()                       # a hidden widget defers its resize event until shown
    report = tile.scrub_report()
    assert report["shape"] == "wide", f"a {slot} slot asks for the wide loop, got {report}"
    src = _source_frame(tile)
    assert src.width() / src.height() > 1.4, "the wide loop is the 240x160 asset (or the re-authored 240x131)"

    img = _render(tile)
    target = tp._covered_rect(src.width(), src.height(), QRectF(tile.rect()))
    # The paint rect COVERS the slot: no plate band anywhere, one uniform scale. The fit is tight in at least
    # one dimension, and while the slot is at least as wide as the loop it is the WIDTH (today's 240x160 loop
    # in both slots), so the clip keeps its full width and gives up only sky/ground.
    assert target.width() >= tile.width() - 0.5 and target.height() >= tile.height() - 0.5, (
        f"{slot}: the clip ({target.width():.1f}x{target.height():.1f}) leaves plate bands"
    )
    assert min(target.width() - tile.width(), target.height() - tile.height()) < 0.5, (
        f"{slot}: the fit is loose in both axes - a bar is showing"
    )
    assert target.width() / src.width() == pytest.approx(target.height() / src.height()), (
        "the fill must use ONE uniform scale"
    )
    if tile.width() / tile.height() >= src.width() / src.height():
        assert abs(target.x()) < 0.5, f"{slot}: {target.x():.1f} px of plate on the left"
        assert abs(target.width() - tile.width()) < 0.5, (
            f"{slot}: the clip is {target.width():.1f} px wide in a {tile.width()} px slot"
        )

    # And the frame reaches the painted edge: compare each painted side band with the source columns it maps
    # from (away from the rounded corners, which legitimately show the parent through).
    scale = target.width() / src.width()
    k_dst = max(2, int(img.width() * 0.04))
    k_src = max(2, int(k_dst / scale))
    y0, y1 = int(img.height() * 0.3), int(img.height() * 0.7)
    sy0 = max(0, int((y0 - target.y()) / scale))
    sy1 = min(src.height(), int((y1 - target.y()) / scale))
    for painted_x in (0, img.width() - k_dst):
        source_x = max(0, min(src.width() - k_src, int(round((painted_x - target.x()) / scale))))
        source_band = _band_mean(src, source_x, source_x + k_src, sy0, sy1)
        painted_band = _band_mean(img, painted_x, painted_x + k_dst, y0, y1)
        assert max(abs(a - b) for a, b in zip(source_band, painted_band)) < 10, (
            f"{effect} in {slot}: the {'left' if painted_x == 0 else 'right'} edge is not the source edge: "
            f"{source_band} vs {painted_band}"
        )


def test_the_header_slot_shows_the_whole_wide_clip(qapp):
    """The header is 3:2, the 240x160 loop's own ratio: the covering fit must be the identity rect.

(2026-12-07) at the old 128x80 (1.6) a cover scaled to the width and
    threw 5 px of the clip's height away. The slot is read from the deck (`HEADER_PICTURE_W/H`), so a drift on
    either side fails here instead of showing up as a cropped header.
    """
    tile = TilePreview("interpolation")
    tile.resize(HEADER_PICTURE_W, HEADER_PICTURE_H)
    tile.show()
    src = _source_frame(tile)
    assert (src.width(), src.height()) == (240, 160), "the header plays the wide loop"
    target = tp._covered_rect(src.width(), src.height(), QRectF(tile.rect()))
    assert target == QRectF(tile.rect()), (
        f"a 240x160 clip is cropped in the {HEADER_PICTURE_W}x{HEADER_PICTURE_H} header: {target}")
    assert HEADER_PICTURE_W * 160 == HEADER_PICTURE_H * 240, "the header slot is not 3:2"


def test_the_rail_mini_slot_is_square_and_shows_the_whole_square_clip(qapp):
    """The rail tile is square, its plate pads 8 px, so the slot is 80x80 and the 96x96 render lands whole.

    Red-before (measured 2026-12-07): the old 96x88 tile
    gave an 80x72 slot and an 80x80 cover cut 8 px off the clip's height.
    """
    width = MINI_SIZE - 2 * FACE_PAD_X
    height = MINI_HEIGHT - 2 * FACE_PAD_X
    assert width == height, f"the rail mini's picture slot is {width}x{height}, not square"
    tile = TilePreview("interpolation")
    tile.resize(width, height)
    tile.show()
    src = _source_frame(tile)
    assert (src.width(), src.height()) == (96, 96), f"the mini asks the 96x96 render, got {src.size()}"
    target = tp._covered_rect(src.width(), src.height(), QRectF(tile.rect()))
    assert target == QRectF(tile.rect()), f"a 96x96 clip is cropped in the {width}x{height} mini: {target}"


# --- two languages ---------------------------------------------------------------------------------------


def _copy_asset(directory: Path, name: str, alias: str | None = None) -> None:
    """Put a real asset into ``directory`` under ``alias`` - the language layer is the same loop, localised."""
    source = REAL_TILES / name
    assert source.is_file(), f"asset missing: {source}"
    (directory / (alias or name)).write_bytes(source.read_bytes())


def _language_dir(monkeypatch, tmp_path, *, translated: bool, name: str = "interp.webp") -> Path:
    """A one-effect asset dir, with or without the English layer, wired through `_assets_dir`."""
    _copy_asset(tmp_path, name)
    if translated:
        _copy_asset(tmp_path, name, name.replace(".webp", ".en.webp"))
    monkeypatch.setattr(tp, "_assets_dir", lambda: tmp_path)
    return tmp_path


def test_set_language_prefers_the_translated_file_and_falls_back_to_the_bare_name(
        qapp, monkeypatch, tmp_path):
    """(2026-12-07) only a Russian set of clips existed.

    ``<stem>.<lang>.webp`` wins the moment it exists; a language without a file keeps today's bare render up
    (a half-translated pack is supported, and a missing file must never blank the tile).
    """
    _language_dir(monkeypatch, tmp_path, translated=True)
    tile = _tile("interpolation")             # 260x160 -> the wide family, so the fixture needs one file
    assert tile.scrub_report()["asset"] == "interp.webp"
    assert tile.scrub_report()["language"] == ""

    tile.set_language("en")
    report = tile.scrub_report()
    assert report["language"] == "en", report
    assert report["asset"] == "interp.en.webp", f"the translated layer must win, got {report}"
    assert report["movie"] is True, "a translated file must be decoded, not just named"

    # No `ru` file in the fixture: the bare render is the fallback, still decoded.
    tile.set_language("ru")
    report = tile.scrub_report()
    assert report["language"] == "ru", report
    assert report["asset"] == "interp.webp", report
    assert report["movie"] is True

    # A code that could be a path never becomes a filename.
    tile.set_language("../en")
    assert tile.scrub_report()["language"] == ""
    assert tile.scrub_report()["asset"] == "interp.webp"
    assert tile.scrub_report()["movie"] is True


def test_the_square_shape_also_resolves_its_language_file(qapp, monkeypatch, tmp_path):
    """The face's authored square render is localized by the same rule: ``interp_square.<lang>.webp``."""
    _language_dir(monkeypatch, tmp_path, translated=True, name="interp_square.webp")
    tile = TilePreview("interpolation")
    tile.resize(*FACE_SIZE)                   # 174x174 -> the square family
    tile.show()
    assert tile.scrub_report()["shape"] == "square"
    assert tile.scrub_report()["asset"] == "interp_square.webp"
    tile.set_language("en")
    report = tile.scrub_report()
    assert report["asset"] == "interp_square.en.webp", report
    assert report["movie"] is True


def test_a_language_switch_while_playing_keeps_the_phase(qapp, monkeypatch, tmp_path):
    """The switch must act on the picture, not on the clip: no restart to frame 0, no jump, same phase."""
    _language_dir(monkeypatch, tmp_path, translated=True)
    tile = _tile("interpolation")
    tile.set_hovered(True)
    for _ in range(3):
        tile.advance(0.2)
    frame_before, phase_before = _frame(tile), tile._phase
    assert frame_before > 0, "the test needs a clip that has already been playing"

    tile.set_language("en")
    assert tile.scrub_report()["asset"] == "interp.en.webp"
    assert _frame(tile) == frame_before, (
        f"the switch moved the clip from frame {frame_before} to {_frame(tile)}"
    )
    assert tile._phase == phase_before, "the page clock's phase must survive the switch"

    tile.advance(0.2)
    assert _frame(tile) > frame_before, "the clip must keep playing after the switch"
    assert tile._phase > phase_before


def test_a_still_stays_byte_identical_across_a_language_switch(qapp, monkeypatch, tmp_path):
    """Reduced motion outranks the language: the one fixed frame is the same picture before and after a switch."""
    _language_dir(monkeypatch, tmp_path, translated=True)
    tile = _tile("interpolation")
    tile.set_still(True)
    assert _frame(tile) == STILL_FRAME
    before = _bytes(_render(tile))

    tile.set_language("en")
    assert tile.scrub_report()["asset"] == "interp.en.webp"
    assert _frame(tile) == STILL_FRAME, "a still must be seeked back to its own frame, not to frame 0"
    assert tile._phase == STILL_PHASE
    assert _bytes(_render(tile)) == before, "a translated still must be the same picture, byte for byte"

    # And a language with no file at all keeps the very same still up.
    tile.set_language("ru")
    assert tile.scrub_report()["asset"] == "interp.webp"
    assert _bytes(_render(tile)) == before


# --- the page is the switch -------------------------------------------------------------------------------


def _general_page(qapp):
    """A real General page at factor 1.0, built the way `test_deck_wiring._build` builds it (offscreen)."""
    import sys as _sys
    import types as _types

    if "resources_rc" not in _sys.modules:
        _sys.modules["resources_rc"] = _types.ModuleType("resources_rc")
    for name, attrs in (("cpuinfo", {"get_cpu_info": lambda *a, **k: {}}),
                        ("pypresence", {"Presence": object})):
        try:
            __import__(name)
        except ModuleNotFoundError:
            module = _types.ModuleType(name)
            for attr, value in attrs.items():
                setattr(module, attr, value)
            _sys.modules[name] = module

    from sli_ui_toolkit.managers import UiScale

    from src.ui.text import i18n
    from src.ui.theme import toolkit_boot
    from src.ui.theme import toolkit_theme
    from src.ui.pages import general_settings as gs

    UiScale.get_instance().set_factor(1.0)
    toolkit_boot.ensure()
    toolkit_theme.install(qapp)
    i18n.configure_i18n("en")
    page = gs.GeneralSettingsPage()
    root = page.build()
    i18n.install(root)
    return page


def test_the_page_hands_its_language_to_both_preview_lists(qapp):
    """`retranslate(language)` is the page's one switch - both pictures of every stage follow it, same clock."""
    from src.ui.text import i18n

    before = i18n.current_language()
    try:
        page = _general_page(qapp)
        faces = tuple(page._tile_previews.values())
        headers = tuple(page._header_previews.values())
        assert len(faces) == len(headers) == 5

        page.retranslate("en")
        assert {preview.language for preview in (*faces, *headers)} == {"en"}

        clock = page._preview_clock
        active, interval = clock.isActive(), clock.interval()
        page.retranslate("ru")
        assert {preview.language for preview in (*faces, *headers)} == {"ru"}
        # A language change never creates or restarts a clock: it is the page's one timer (and `faces` are the
        # same widgets, only their layer changed).
        assert page._preview_clock is clock
        assert (clock.isActive(), clock.interval()) == (active, interval)
    finally:
        i18n.configure_i18n(before)


def test_the_corner_radius_is_the_hosts_to_state(qapp):
    """The deck states each slot's radius (face 16, header 12 design px); the paint must follow.

    At factor 1.0 the pixel (4, 3) sits ~1 px outside a 16 px arc (centre 16,16) and ~0.7 px
    inside a 12 px one (centre 12,12) - a header preview still cutting at 16 left a dark
    crescent of the deck's well inside its corners.
    """
    from sli_ui_toolkit.managers import UiScale

    scale = UiScale.get_instance()
    previous = scale.factor()
    scale.set_factor(1.0)
    try:
        tile = _tile("deblur")
        assert _render(tile).pixelColor(4, 3).alpha() < 90, "the default 16 px arc must mostly exclude (4, 3)"
        tile.set_corner_radius(12)
        assert _render(tile).pixelColor(4, 3).alpha() > 170, "the stated 12 px arc must mostly include (4, 3)"
    finally:
        scale.set_factor(previous)

