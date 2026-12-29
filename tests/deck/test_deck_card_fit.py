"""The deck's card box and picture-slot clips follow the design, not the window.

Two owner reports (2026-12-04) share this file:

* *"нужно убрать скейлинг по ширине и высоте у этих карточек за исключением изменения размера всего интерфейса
  UI"* - a card is ONE design box (`TILE_WIDTH` x `TILE_HEIGHT` resolved through `scaled_px` at the live
  `UiScale` factor); the deck's own width may only pick how many cards stand in a row and leave the excess as
  margin, and `UiScale` is the one scaler allowed to resize a card;
* *"первый кадр как-то криво обрезан - слева и сверху там углы прямоугольные"* - a hosted preview is a CHILD
  widget that paints itself after the tile's `paintEvent` returns, so the slot's rounded plate was covered by the
  child's square corners until the host's own artwork drew over them. The child is now masked to the slot's
  rounded region, and the corner row below reads a real `grab()` of the tile.

Offscreen only: masks and geometry are read from the widgets, and the pixel row samples a `grab()` (the tile's
own paint device), so no window is needed.
"""

from __future__ import annotations

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QPoint, QRect, QSize, Qt
from PySide6.QtGui import QColor, QPainter, QPixmap
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QWidget

from sli_ui_toolkit import ThemeManager
from sli_ui_toolkit.ui.managers.ui_scale import UiScale, scaled_px
from src.ui.widgets.tile_deck import (FACE_GAP, FACE_NAME_BLOCK, FACE_PAD_BOTTOM, FACE_PAD_TOP,
                                      FACE_PAD_X, FACE_SLOT, GAP, RAIL_WIDTH, STAGE_MIN_WIDTH,
                                      TILE_HEIGHT, TILE_WIDTH, TileDeck)


def _theme() -> None:
    from src.ui.theme import toolkit_theme

    tm = ThemeManager.get_instance()
    tm.register_palettes(toolkit_theme.palette("light"), toolkit_theme.palette("dark"))
    tm.set_theme("light")


def _deck(qtbot, count: int = 5, width: int = 900) -> TileDeck:
    _theme()
    deck = TileDeck()
    qtbot.addWidget(deck)
    deck.set_animated(False)                 # geometry is asserted, not watched
    for index in range(count):
        deck.add_tile(f"t{index}", title=f"Tile {index}", detail=f"{index + 1}x")
    deck.resize(width, deck.sizeHint().height())
    deck.show()
    qtbot.waitExposed(deck)
    qtbot.wait(10)
    return deck


@pytest.fixture
def ui_factor():
    """Yield the process-wide `UiScale` and restore it: one singleton is shared with every later test."""
    scale = UiScale.get_instance()
    original = scale.factor()
    yield scale
    scale.set_factor(original)


class _SolidPreview(QWidget):
    """A host-style preview that paints one flat colour, so a corner leak is unmistakable in a grab."""

    COLOUR = QColor(0xE0, 0x10, 0x60)

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API
        painter = QPainter(self)
        painter.fillRect(self.rect(), self.COLOUR)
        painter.end()


def _close_enough(a: QColor, b: QColor, tolerance: int = 40) -> bool:
    return all(abs(getattr(a, channel)() - getattr(b, channel)()) <= tolerance
               for channel in ("red", "green", "blue"))


# -- the card box comes from the design, not the window -------------------------------------------------


def test_the_card_box_is_identical_at_two_very_different_deck_widths(qtbot):
    """900 px and 1600 px draw the SAME card; only the column count and the margin differ."""
    narrow = _deck(qtbot, 5, 900)
    wide = _deck(qtbot, 5, 1600)

    narrow_card = narrow.target_rects()["t0"]
    wide_card = wide.target_rects()["t0"]
    assert narrow_card.size() == wide_card.size() == QSize(scaled_px(TILE_WIDTH), scaled_px(TILE_HEIGHT)), (
        "a card must not grow or shrink with the deck's width")
    assert narrow._grid_columns() < wide._grid_columns(), "the width decides how many cards fit a row"
    assert max(rect.right() for rect in wide.target_rects().values()) < wide.width() - scaled_px(TILE_WIDTH), (
        "an excess of space stays as margin instead of stretching the cards")


def test_the_deck_asks_for_one_card_wide_and_never_for_the_grid(qtbot):
    """`sizeHint` still names no width (it fed the page's scroll content); the CARD width is the minimum."""
    deck = _deck(qtbot, 5, 900)
    assert deck.sizeHint().width() == 0, "the deck still does not ask a layout for its grid width"
    assert deck.minimumSizeHint().width() == scaled_px(TILE_WIDTH), (
        "below one card the deck cannot draw without clipping a card")

    deck.open("t0")
    assert deck.minimumSizeHint().width() == (scaled_px(RAIL_WIDTH) + scaled_px(GAP)
                                              + scaled_px(STAGE_MIN_WIDTH)), (
        "an open deck's floor is the rail plus the stage's own minimum")


def test_the_ui_scale_is_the_one_scaler_of_the_card_box(qtbot, ui_factor):
    """A factor change MUST resize the cards: it is the single allowed scaler (the window is not)."""
    deck = _deck(qtbot, 3, 900)
    before = QSize(deck.target_rects()["t0"].size())

    ui_factor.set_factor(1.5)
    qtbot.wait(50)                       # UiMetrics coalesces through a zero timer

    after = deck.target_rects()["t0"]
    assert after.size() != before, "an interface-scale change must resize the card"
    assert after.width() == scaled_px(TILE_WIDTH) == round(TILE_WIDTH * 1.5)
    assert after.height() == scaled_px(TILE_HEIGHT) == round(TILE_HEIGHT * 1.5)
    assert deck.minimumSizeHint().width() == scaled_px(TILE_WIDTH), "the floor follows the same factor"


# -- the face slot is square, so a 1:1 preview fits whole (owner, 2026-12-05) ----------------------------


def test_the_face_slot_is_square_and_the_card_height_is_derived_from_it(qtbot):
    """Owner, 2026-12-05, screenshot of the Decompress card: *"по высоте немного квадратные гифки не влазят,
    где-то на пикселей 8 обрезается"*.

    The face slot was 174x156 (the name strip was bottom-anchored, so the slot took whatever height was left), and
    the deck plays a 1:1 loop COVERED into it: ~10 px cut top and bottom. The slot's side is now the card's inner
    width, and the card's height is the sum of the square slot, the pads and the name strip - one derived number,
    never a separate magic box.
    """
    deck = _deck(qtbot, 3, 900)
    tile = deck.tile("t0")
    slot, name = tile.face_picture_rect(), tile.face_name_rect()

    assert slot.width() == slot.height() == scaled_px(FACE_SLOT), "a square loop must land in a square slot"
    assert slot.width() == scaled_px(TILE_WIDTH) - 2 * scaled_px(FACE_PAD_X), "the side is the face's inner width"
    assert name.top() > slot.bottom(), "the name strip stays whole BELOW the picture"
    assert name.bottom() < tile.height(), "the name strip is inside the card"
    assert TILE_HEIGHT == (FACE_PAD_TOP + FACE_SLOT + FACE_GAP + FACE_NAME_BLOCK + FACE_PAD_BOTTOM), (
        "the card height is derived from the square slot, not a separate number")
    assert deck.target_rects()["t0"].size() == QSize(scaled_px(TILE_WIDTH), scaled_px(TILE_HEIGHT))
    assert tile.height() == scaled_px(TILE_HEIGHT)


def test_five_190_wide_cards_still_stand_in_one_row(qtbot):
    """The square slot grows the card DOWN; it does not narrow it, so five still fit one row."""
    # Five 190 px cards plus four 16 px gaps need 1014 px (a literal 1000 px row is 14 px short of five).
    width = 5 * scaled_px(TILE_WIDTH) + 4 * scaled_px(GAP)
    deck = _deck(qtbot, 5, width)
    rects = deck.target_rects()

    assert len({rect.top() for rect in rects.values()}) == 1, "five cards share one visual row"
    assert all(rect.width() == scaled_px(TILE_WIDTH) for rect in rects.values()), "the width did not shrink"
    assert rects["t4"].right() <= width, "the fifth card is not clipped at the deck's edge"


# -- a preview's rounded corners follow the WIDGET, not a stale slot (owner, 2026-12-05) -----------------


def _assert_corners_follow_after_own_resize(qtbot, deck, tile, picture) -> None:
    """Shrink the host preview on its own, as an aspect-fit surface / even-dimension decoder does, and probe.

    Red before the fix: `_place_pictures` masks the child after placing it, but nothing rebuilt the mask when the
    CHILD itself resized, so the old, larger `QRegion` stayed: the widget's right/bottom corners fell inside the
    stale region's straight edges and painted the preview's square corner over the card (owner circled the bottom
    two). The mask must equal the widget's own rect at every size.
    """
    reduced = QSize(picture.width() - 20, picture.height() - 20)
    picture.resize(reduced)
    picture.update()
    tile.update()
    qtbot.wait(20)

    local = QRect(0, 0, reduced.width(), reduced.height())
    assert picture.mask().boundingRect() == local, "the mask must be rebuilt for the widget's OWN rect"
    for corner in (local.topLeft(), local.topRight(), local.bottomLeft(), local.bottomRight()):
        assert not picture.mask().contains(corner), f"the {corner} corner must stay rounded"

    geometry = picture.geometry()
    image = tile.grab().toImage()
    for corner in (geometry.topLeft(), geometry.topRight(), geometry.bottomLeft(), geometry.bottomRight()):
        assert not _close_enough(image.pixelColor(corner), _SolidPreview.COLOUR), (
            f"the preview paints its square corner at {corner} over the card")


def test_a_face_preview_that_resizes_itself_keeps_all_four_rounded_corners(qtbot):
    deck = _deck(qtbot, 2, 900)
    tile = deck.tile("t0")
    picture = _SolidPreview()
    tile.set_face_picture(picture)
    qtbot.wait(10)

    _assert_corners_follow_after_own_resize(qtbot, deck, tile, picture)


def test_a_header_preview_that_resizes_itself_keeps_all_four_rounded_corners(qtbot):
    deck = _deck(qtbot, 2, 900)
    tile = deck.tile("t0")
    picture = _SolidPreview()
    tile.set_header_picture(picture)
    deck.open("t0")
    qtbot.wait(20)

    _assert_corners_follow_after_own_resize(qtbot, deck, tile, picture)


# -- the hosted picture is cut to its slot from the first paint ----------------------------------------


def test_a_hosted_face_picture_is_masked_to_its_rounded_slot(qtbot):
    deck = _deck(qtbot, 1, 900)
    tile = deck.tile("t0")
    picture = _SolidPreview()
    tile.set_face_picture(picture)
    qtbot.wait(10)

    slot = tile.face_picture_rect()
    local = QRect(0, 0, slot.width(), slot.height())
    mask = picture.mask()
    assert picture.geometry() == slot
    assert not mask.isEmpty(), "an unmasked child paints its square corners over the slot's plate"
    assert mask.boundingRect() == local, "the mask covers exactly the slot"
    assert mask.contains(local.center())
    covered = sum(rect.width() * rect.height() for rect in mask)
    assert covered < local.width() * local.height(), "the corners are genuinely cut, not a full-rect mask"
    for corner in (local.topLeft(), local.topRight(), local.bottomLeft(), local.bottomRight()):
        assert not mask.contains(corner), f"the {corner} corner must be outside a rounded slot"


def test_a_hosted_header_picture_is_masked_to_its_own_slot(qtbot):
    deck = _deck(qtbot, 1, 900)
    tile = deck.tile("t0")
    picture = _SolidPreview()
    tile.set_header_picture(picture)
    deck.open("t0")
    qtbot.wait(10)

    slot = tile.header_picture_rect()
    mask = picture.mask()
    assert picture.geometry() == slot
    assert mask.boundingRect() == QRect(0, 0, slot.width(), slot.height())
    assert not mask.contains(QPoint(0, 0)), "the header slot is rounded too (12 px, the mockup's smaller preview)"


def test_the_preview_paints_inside_its_slot_but_not_its_square_corner(qtbot):
    """The first-frame defect itself, on a real paint: solid child at the slot's top-left corner before playing."""
    deck = _deck(qtbot, 1, 900)
    tile = deck.tile("t0")
    picture = _SolidPreview()
    tile.set_face_picture(picture)
    qtbot.wait(10)

    slot = tile.face_picture_rect()
    image = tile.grab().toImage()
    assert _close_enough(image.pixelColor(slot.center()), _SolidPreview.COLOUR), (
        "the host's preview must still be visible inside its slot")
    assert not _close_enough(image.pixelColor(slot.topLeft()), _SolidPreview.COLOUR), (
        "the child paints over the slot's rounded corner again")


def test_the_picture_mask_follows_a_ui_scale_change(qtbot, ui_factor):
    """The mask is rebuilt with the slot: a factor change leaves no stale square (or stale size) behind."""
    deck = _deck(qtbot, 1, 900)
    tile = deck.tile("t0")
    picture = _SolidPreview()
    tile.set_face_picture(picture)
    qtbot.wait(10)
    before = QSize(picture.mask().boundingRect().size())

    ui_factor.set_factor(1.5)
    qtbot.wait(50)

    slot = tile.face_picture_rect()
    assert picture.geometry() == slot
    assert picture.mask().boundingRect() == QRect(0, 0, slot.width(), slot.height())
    assert picture.mask().boundingRect().size() != before, "the mask must follow the slot, not keep its old size"


# -- the hosted child is placed once, at the slot it will settle in (R20) -------------------------------


def test_a_hosted_picture_follows_the_card_while_the_panel_is_placed_once(qtbot):
    """A picture is a RENDER and must scale with the card; the host's form is a LAYOUT and must not follow it.

    Owner decision 2026-12-05: the other cards shrink the GIF to its final size on the first frame, with no delay or
    coordination with the card's own resize. A picture placed
    once at the destination box snaps to its rail size on frame 0 while the card is still a card. So the face
    preview is re-slotted from every blend tick - it IS the card's current slot, frame by frame - and the panel
    keeps its destination width and natural height (re-fitting it per frame is what re-wrapped the form).
    """
    _theme()
    deck = TileDeck()                       # animated: the open path the app uses
    qtbot.addWidget(deck)
    for index in range(4):
        deck.add_tile(f"t{index}", title=f"Tile {index}", detail=f"{index + 1}x")
    opened, neighbour = deck.tile("t1"), deck.tile("t2")
    panel_writes: list[str] = []

    class _WatchedPanel(QWidget):
        """The host's form: it must not be re-laid out while the card is moving."""

        def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
            if deck.isAnimating():
                panel_writes.append("panel.resize")
            super().resizeEvent(event)

    face, rail_face = _SolidPreview(), _SolidPreview()
    opened.set_face_picture(face)
    neighbour.set_face_picture(rail_face)
    panel = _WatchedPanel()
    opened.set_panel(panel)
    deck.resize(760, deck.sizeHint().height())
    deck.show()
    qtbot.waitExposed(deck)
    qtbot.wait(10)

    QTest.mouseClick(opened, Qt.MouseButton.LeftButton, pos=opened.rect().center())
    assert deck.current() == "t1", "a click on the face is how the app opens a card"
    target = deck.target_rects()["t1"]

    # Mid-flight: every hosted picture is the slot of the box its card has RIGHT NOW - it scales with the card.
    widths: list[int] = []
    face_sizes: list[int] = []
    while deck.isAnimating():
        qtbot.wait(16)
        if deck.isAnimating():
            assert face.geometry() == opened.face_picture_rect(), (
                "a hosted picture must be the card's CURRENT slot, not the destination's")
            assert rail_face.geometry() == neighbour.face_picture_rect(), (
                "a shrinking neighbour's picture follows its card too")
            widths.append(opened.width())
            face_sizes.append(face.width())
    assert len(set(widths)) > 2, f"the card did not move through several boxes: {sorted(set(widths))}"
    assert len(set(face_sizes)) > 2, f"the picture did not scale with the card: {face_sizes}"

    # The settle: the panel was never re-fitted, and every child sits in the settled slot.
    qtbot.waitUntil(lambda: not deck.isAnimating(), timeout=2000)
    qtbot.wait(20)
    assert panel_writes == [], f"the host's panel was re-fitted while the clock ran: {panel_writes}"
    assert opened.geometry() == target, "the card settled on its target box"
    pad_x, pad_top = scaled_px(FACE_PAD_X), scaled_px(FACE_PAD_TOP)
    slot = opened.face_picture_rect()
    assert slot.left() == pad_x and slot.top() == pad_top, "the mockup's pad, both sides"
    assert slot.width() == slot.height(), "the face slot is square, so a 1:1 preview fits whole"
    assert face.geometry() == slot, "the face picture sits exactly in the settled slot"
    assert rail_face.geometry() == neighbour.face_picture_rect(), (
        "the neighbour's preview is the rail slot it settled in")


# -- the deck's own static image path: painted through the SAME rounded slots ------------------------


def _solid_pixmap(colour: QColor, dpr: float, logical: int = 200) -> QPixmap:
    """A source tagged with its device ratio: its LOGICAL size stays `logical` at every DPR."""
    pixmap = QPixmap(int(round(logical * dpr)), int(round(logical * dpr)))
    pixmap.setDevicePixelRatio(dpr)
    pixmap.fill(colour)
    return pixmap


@pytest.mark.parametrize("dpr", [1.0, 1.5, 2.0])
def test_a_static_face_image_paints_through_the_rounded_slot(qtbot, dpr):
    """The deck clips the image to the face slot itself - a still image needs no host preview widget."""
    deck = _deck(qtbot, 1, 900)
    tile = deck.tile("t0")
    colour = QColor("#00e676")
    image = _solid_pixmap(colour, dpr)
    tile.set_face_image(image)
    qtbot.wait(10)

    assert tile.face_image() is image
    assert tile.face_image_source_size() == QSize(200, 200), "the source's LOGICAL size is reported honestly"
    slot = tile.face_picture_rect()
    frame = tile.grab().toImage()
    assert _close_enough(frame.pixelColor(slot.center()), colour), "the image fills the slot at DPR " + str(dpr)
    for corner in (slot.topLeft(), slot.topRight(), slot.bottomLeft(), slot.bottomRight()):
        assert not _close_enough(frame.pixelColor(corner), colour), (
            f"the deck must cut the {corner} corner at its own slot radius (DPR {dpr})")


@pytest.mark.parametrize("dpr", [1.0, 1.5, 2.0])
def test_a_static_header_image_paints_through_the_header_slot(qtbot, dpr):
    """The stage header uses its own, smaller radius - the image cannot borrow the face's arc."""
    deck = _deck(qtbot, 1, 900)
    tile = deck.tile("t0")
    colour = QColor("#2979ff")
    image = _solid_pixmap(colour, dpr, 160)
    tile.set_header_image(image)
    deck.open("t0")
    qtbot.wait(20)

    assert tile.header_image_source_size() == QSize(160, 160)
    slot = tile.header_picture_rect()
    frame = tile.grab().toImage()
    assert _close_enough(frame.pixelColor(slot.center()), colour), "the header image fills its slot"
    for corner in (slot.topLeft(), slot.topRight(), slot.bottomLeft(), slot.bottomRight()):
        assert not _close_enough(frame.pixelColor(corner), colour), (
            f"the header slot is rounded too (DPR {dpr})")
    tile.set_header_image(None)
    assert tile.header_image() is None


def test_the_hosted_widget_preview_path_is_unchanged_by_static_images(qtbot):
    """A host preview is still a child widget the deck parents and masks; setting an image does not take it over."""
    deck = _deck(qtbot, 1, 900)
    tile = deck.tile("t0")
    preview = _SolidPreview()
    tile.set_face_picture(preview)
    tile.set_face_image(_solid_pixmap(QColor("#00e676"), 1.0))
    qtbot.wait(10)

    slot = tile.face_picture_rect()
    assert preview.parent() is tile and preview.geometry() == slot
    assert not preview.mask().isEmpty(), "the hosted preview keeps its own rounded mask"
    frame = tile.grab().toImage()
    assert _close_enough(frame.pixelColor(slot.center()), _SolidPreview.COLOUR), (
        "the host's widget still paints over the static image, as it did before the image API")
    tile.set_face_image(None)
    assert tile.face_image() is None and tile.face_picture() is preview
