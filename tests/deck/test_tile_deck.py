"""`TileDeck`: a grid of tiles, one of which opens into a stage beside a rail.

The reference (a page of life-style tiles) is a CSS-grid + Web Animations morph. Qt has neither, so the deck places
its tiles itself and animates their `geometry`; these rows pin the geometry and the state machine, not the look.
"""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QEasingCurve, QEvent, QPoint, QPointF, QRect, QRectF, Qt
from PySide6.QtGui import QColor, QEnterEvent, QFocusEvent, QImage, QKeyEvent, QMouseEvent, QPainter, QPainterPath
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (QApplication, QGraphicsOpacityEffect, QHBoxLayout, QLabel, QPushButton, QVBoxLayout,
                               QWidget)

from sli_ui_toolkit import ThemeManager
from sli_ui_toolkit.ui.managers.navigation_manager import resolve_keyboard_focus
from sli_ui_toolkit.ui.managers.ui_scale import scaled_px
from sli_ui_toolkit.ui.widgets.atomic.minimalist_scrollbar import OverlayScrollArea
from src.ui.widgets.tile_deck import (BODY_PAD, CLOSE_SIZE, FACE_PICTURE_RADIUS, GAP, HEADER_PAD_X,
                                      HEADER_PICTURE_RADIUS, MINI_HEIGHT, MINI_RADIUS, MINI_SIZE,
                                      RAIL_WIDTH, TILE_HEIGHT, TILE_RADIUS, TileDeck)
from src.ui.widgets.tile_deck.deck import _FORM_BY_STATE


def _theme() -> None:
    from src.ui.theme import toolkit_theme

    tm = ThemeManager.get_instance()
    tm.register_palettes(toolkit_theme.palette("light"), toolkit_theme.palette("dark"))
    tm.set_theme("light")


def _reset_hover(tile) -> None:
    tile._hover = False                     # noqa: SLF001 - a known local hover state, independent of the platform
    tile._hover_card = False                # noqa: SLF001
    tile._hover_add = False                 # noqa: SLF001
    tile._sync_add_visibility()             # noqa: SLF001


def _mouse_move(widget, pos: QPoint) -> None:
    event = QMouseEvent(QEvent.Type.MouseMove, QPointF(pos), QPointF(pos),
                        Qt.MouseButton.NoButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier)
    QApplication.sendEvent(widget, event)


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


@contextmanager
def _deck_navigated(deck: TileDeck):
    """Declare the deck's canonical base surface (deck rows/rail/chrome + entry proxies)."""
    from sli_ui_toolkit.managers import NavigationManager
    from src.ui.navigation.page_navigation import deck_regions

    manager = NavigationManager.get_instance()
    before = list(manager.layers)
    node = manager.declare_surface(deck, deck_regions(deck), kind="base")
    try:
        yield node
    finally:
        for layer in reversed(list(manager.layers)):
            if layer not in before:
                manager.pop_layer(layer)


def test_a_closed_deck_is_a_grid_of_equal_tiles(qtbot):
    # 1100 px holds all five 190 px cards in one row; a 900 px deck wraps the fifth (columns follow the width,
    # the card does not - see tests/test_deck_card_fit.py).
    deck = _deck(qtbot, 5, 1100)
    rects = deck.target_rects()

    assert len(rects) == 5
    tops = {rect.top() for rect in rects.values()}
    assert len(tops) == 1, "five tiles in one row share a top edge"
    assert len({rect.height() for rect in rects.values()}) == 1
    assert rects["t0"].left() < rects["t1"].left() < rects["t4"].left()


def test_opening_one_tile_leaves_a_rail_and_a_stage(qtbot):
    deck = _deck(qtbot, 5, 900)
    deck.open("t2")
    rects = deck.target_rects()

    stage = rects["t2"]
    rail = [rects[key] for key in ("t0", "t1", "t3", "t4")]
    assert stage.left() >= RAIL_WIDTH, "the stage starts to the right of the rail"
    assert stage.width() > rail[0].width() * 4, "the stage is the wide half"
    assert all(rect.width() == rail[0].width() for rect in rail), "the rail is one square size"
    assert all(rect.height() <= scaled_px(MINI_HEIGHT) + 1 for rect in rail), "a rail tile keeps the mini height"
    assert len({rect.top() for rect in rail}) == len(rail), "rail tiles stack, never overlap"
    assert deck.current() == "t2"


def test_closing_returns_every_tile_to_the_grid(qtbot):
    deck = _deck(qtbot, 4, 900)
    grid = deck.target_rects()
    deck.open("t1")
    deck.close()

    assert deck.current() is None
    assert deck.target_rects() == grid


def test_the_stage_grows_to_its_panel_and_stays_bounded(qtbot):
    deck = _deck(qtbot, 3, 900)
    panel = QWidget()
    panel.setMinimumHeight(400)
    panel.setMaximumHeight(400)
    panel.setFixedHeight(400)
    deck.tile("t0").set_panel(panel)
    deck.open("t0")

    stage = deck.target_rects()["t0"]
    from src.ui.widgets.tile_deck import STAGE_MAX_HEIGHT, STAGE_MIN_HEIGHT
    assert STAGE_MIN_HEIGHT <= stage.height() <= STAGE_MAX_HEIGHT, "a stage is clamped, not unbounded"


def test_a_tile_reports_its_state_and_the_deck_signals_it(qtbot):
    deck = _deck(qtbot, 3, 900)
    seen: list = []
    deck.opened.connect(seen.append)
    deck.closed.connect(seen.append)

    deck.open("t1")
    deck.close()

    assert [tile.state() for tile in deck.tiles()] == ["grid", "grid", "grid"], "after close every tile is in the grid"
    assert seen == ["t1", "t1"]
    assert deck.tile("t1").panel() is None


def test_a_rail_tile_switches_the_stage_without_closing(qtbot):
    deck = _deck(qtbot, 3, 900)
    deck.open("t0")
    deck.open("t2")

    assert deck.current() == "t2"
    assert deck.tile("t2").state() == "open" and deck.tile("t0").state() == "mini"


def test_escape_closes_the_open_stage(qtbot):
    from PySide6.QtTest import QTest

    deck = _deck(qtbot, 3, 900)
    deck.open("t1")
    with _deck_navigated(deck):
        deck.setFocus()
        QTest.keyClick(deck, Qt.Key.Key_Escape)

    assert deck.current() is None


def test_a_panel_follows_its_tile_while_it_grows(qtbot):
    deck = _deck(qtbot, 3, 900)
    panel = QWidget()
    deck.tile("t0").set_panel(panel)
    deck.open("t0")
    qtbot.wait(10)

    tile = deck.tile("t0")
    assert tile.panel() is panel, "the host keeps its widget's identity through the scroll area"
    assert tile.scroll_area() is not None and tile.scroll_area().parent() is tile
    assert panel.parent() is tile.scroll_area().viewport(), "the host panel is reparented into the body scroller"
    assert tile.scroll_area().geometry().top() >= tile.header_height(), "the scroller sits under the header"
    assert tile.rect().contains(tile.scroll_area().geometry())


def test_a_tile_opens_a_close_control_in_its_header(qtbot):
    deck = _deck(qtbot, 3, 900)
    tile = deck.tile("t1")
    assert tile._close is None, "a closed tile has not built a close control yet"

    deck.open("t1")
    qtbot.wait(10)

    assert tile._close.isVisible() is True
    assert tile._close.geometry().right() <= tile.rect().right()
    tile._close.click()
    assert deck.current() is None, "the header's close control must leave the stage"


def test_the_close_control_is_a_circular_icon_no_tooltip(qtbot):
    """Owner, 2026-12-04: no tooltip, a round plate, and the bundled `close` SVG instead of the "x" character.

    The `x` was text: it rendered at the body face's weight and sat in a rounded-square plate, while the tooltip bubble
    ("Close") hung over the card header it belonged to.
    """
    from sli_ui_toolkit.icons import resolve_icon

    deck = _deck(qtbot, 3, 900)
    tile = deck.tile("t1")
    deck.open("t1")
    qtbot.wait(10)

    assert tile._close.toolTip() == "", "a cross in a bordered circle is its own label"
    assert tile._close.accessibleName() == "Close", "screen readers still get the word"
    assert tile._close._icon_unchecked == "close", "the glyph is the bundled SVG, not a text character"
    assert not resolve_icon("close").isNull(), "the bundled icon resolves in the active theme"
    assert tile._close.field_corner_radius() == CLOSE_SIZE // 2, "the plate is a circle, not a rounded square"


def test_the_grid_reduces_its_columns_to_fit_the_width(qtbot):
    """A five-across grid in a ~500 px column clipped the last tile (measured live 2026-12-03)."""
    deck = _deck(qtbot, 5, 460)

    rects = deck.target_rects()
    assert max(rect.right() for rect in rects.values()) < deck.width(), "a tile is clipped at the deck's edge"
    assert len({rect.top() for rect in rects.values()}) > 1, "five tiles cannot share one row at this width"


# -- the frame's motion (plan-tile-deck-motion-2026-12-04, P1) -----------------------------------------


def _animated_deck(qtbot, count: int = 3, width: int = 900) -> TileDeck:
    """The same deck as `_deck`, but with its geometry animation left on."""
    _theme()
    deck = TileDeck()
    qtbot.addWidget(deck)
    for index in range(count):
        deck.add_tile(f"t{index}", title=f"Tile {index}", detail=f"{index + 1}x")
    deck.resize(width, deck.sizeHint().height())
    deck.show()
    qtbot.waitExposed(deck)
    qtbot.wait(10)
    return deck


def test_the_motion_uses_the_reference_curve_and_a_clamped_duration(qtbot):
    deck = _animated_deck(qtbot, 3)
    deck.open("t0")
    # A NEIGHBOUR carries the reference curve; the morphing card carries the held one (it waits for them).
    anim = deck._tile_anims["t1"]

    if hasattr(QEasingCurve, "fromCubicBezier"):
        reference = QEasingCurve.fromCubicBezier(QPointF(0.22, 1), QPointF(0.36, 1))
        assert anim.easingCurve().type() == QEasingCurve.Type.BezierSpline
        assert anim.easingCurve().valueForProgress(0.1) == pytest.approx(reference.valueForProgress(0.1), abs=1e-4)
    else:  # PySide6 < 6.12: the documented OutQuint fallback
        assert anim.easingCurve().type() == QEasingCurve.Type.OutQuint
    assert 320 <= anim.duration() <= 400, "the desktop budget maps into the 320-400 ms band"


def test_duration_comes_from_the_style_hint_and_zero_means_no_animation(monkeypatch):
    class _Style:
        def __init__(self, hint: int) -> None:
            self.hint = hint

        def styleHint(self, _hint, *args) -> int:  # noqa: N802 - Qt API
            return self.hint

    for hint, expected in ((0, 0), (200, 360), (50, 320), (1000, 400)):
        monkeypatch.setattr(QApplication, "style", staticmethod(lambda h=hint: _Style(h)))
        assert TileDeck._duration_ms() == expected


def test_morph_is_a_painted_float_property(qtbot):
    """Content progress is a painted property, not an offscreen opacity effect - and it is clamped."""
    deck = _animated_deck(qtbot, 3)
    deck.open("t0")
    tile = deck.tile("t0")
    deck._tile_anims["t0"].pause()

    tile.setMorph(2.5)
    assert tile.morph == pytest.approx(1.0), "morph is clamped to [0, 1]"
    tile.setMorph(-1.0)
    assert tile.morph == pytest.approx(0.0)
    qtbot.wait(10)
    blank = tile.grab().toImage()
    tile.setMorph(1.0)
    qtbot.wait(10)
    full = tile.grab().toImage()
    assert blank != full, "morph changes what the tile paints, not just a stored number"


def test_morph_is_animated_alongside_the_geometry(qtbot):
    deck = _animated_deck(qtbot, 3)
    deck.open("t0")
    tile = deck.tile("t0")

    qtbot.waitUntil(lambda: 0.0 < tile.morph < 1.0, timeout=1500)
    assert deck.isAnimating(), "the frame animation is still running"
    qtbot.wait(400)
    assert tile.morph == pytest.approx(1.0), "a settled tile shows all its content"


def test_a_tile_runs_exactly_one_animation_and_it_is_the_geometry(qtbot):
    """R1/R8: the painted blend rides the geometry clock - there is no second `morph` animation object."""
    from PySide6.QtCore import QPropertyAnimation

    deck = _animated_deck(qtbot, 3)
    deck.open("t0")

    for tile in deck.tiles():
        running = [anim for anim in deck.findChildren(QPropertyAnimation)
                   if anim.state() == QPropertyAnimation.State.Running and anim.targetObject() is tile]
        assert len(running) == 1, f"{tile.tile_id()} runs {len(running)} animations, not one"
        assert running[0].propertyName() == b"geometry"
    assert not [anim for anim in deck.findChildren(QPropertyAnimation) if anim.propertyName() == b"morph"], (
        "morph is derived from the geometry animation, never animated by its own object")


def test_the_painted_state_is_one_blend_of_the_morph(qtbot):
    """R7/R12: the radius and the name block are functions of `morph`, never of the `_state` flag.

    Opening a card flips every neighbour to `mini` in the same turn. A painter that reads `_state` gives a
    neighbour a 16 px corner and drops its name on FRAME 0, while its box is still a full card - the owner's
    "огромные скачки интерфейса". The samples below prove the intermediate frames are intermediate.
    """
    deck = _animated_deck(qtbot, 3)
    deck.open("t0")
    neighbour = deck.tile("t1")
    assert neighbour.state() == "mini", "the neighbour's hit-test/navigation state flips immediately"
    deck._tile_anims["t1"].pause()          # freeze its clock; a painted value is a pure function of morph

    grid_radius, mini_radius = float(scaled_px(TILE_RADIUS)), float(scaled_px(MINI_RADIUS))
    radii, alphas = {}, {}
    for fraction in (0.25, 0.5, 0.75):
        neighbour.setMorph(fraction)
        radii[fraction] = neighbour.painted_radius()
        alphas[fraction] = neighbour.name_alpha()

    assert mini_radius < radii[0.75] < radii[0.5] < radii[0.25] < grid_radius, (
        f"the painted radius must interpolate 24 -> 16, not flip: {radii}")
    assert 0.0 < alphas[0.75] < alphas[0.5] < alphas[0.25] < 1.0, (
        f"the name block must dissolve, not vanish on frame 0: {alphas}")


def test_the_painted_corner_follows_the_morph_not_the_state(qtbot):
    """The radius is not just reported by `painted_radius()` - it is what the tile actually paints.

    Sampled on the top edge: as the corner arc tightens (24 px -> 16 px) the painted edge moves LEFT, so a pixel
    that is bare at a near-grid morph is already painted at a near-mini one.
    """
    from PySide6.QtCore import QPoint

    deck = _animated_deck(qtbot, 3)
    deck.open("t0")
    neighbour = deck.tile("t1")
    deck._tile_anims["t1"].pause()

    samples = {}
    for fraction in (0.25, 0.5, 0.75):
        neighbour.setMorph(fraction)
        qtbot.wait(10)                      # let the tile's own update land before the grab
        samples[fraction] = neighbour.grab().toImage().pixelColor(QPoint(11, 1)).alpha()

    assert samples[0.25] == 0, "a 22 px corner does not reach x = 11 on the top edge"
    assert samples[0.25] <= samples[0.5] < samples[0.75], (
        f"the painted corner must follow the blend, not a state flag: {samples}")


def test_a_flight_records_the_room_it_holds_on_every_tick(qtbot):
    """The harness must be able to ask "was the page given the space while the cards were still flying?" - per tick.

    Owner, 2026-12-07: the row under the deck ("Add to Render Queue") rode up over an OPEN whose stage is shorter than
    the grid. The room the deck holds is written into the flight's own record, so the answer comes from the product and
    not from a screenshot timed by a probe.
    """
    deck = _animated_deck(qtbot, 3)                 # this fixture's stage is SHORTER than its grid: an open shrinks
    deck.tile("t0").set_panel(QWidget())            # a panel is what the fade renders; without it there is no picture
    grid_height = deck.height()
    deck.open("t0")
    qtbot.waitUntil(lambda: not deck.isAnimating(), timeout=3000)
    ticks = deck.tile("t0").flight_ticks()
    # A tick that paints the fade's own picture is a tick of the FLIGHT; the settle's own paint (no picture) follows
    # the height step, and the journal is rolling rather than per flight, so it is not one of these.
    flying = [tick for tick in ticks if tick[4]]
    held = [tick[9] for tick in flying]
    assert flying, "the open painted at least one tick with the fade's picture"
    assert all(height == grid_height for height in held), (
        f"every painted tick of a shrinking open holds the grid's room, got {held} against {grid_height}")
    assert deck.height() < grid_height, "and the step down lands AFTER the flight, on an idle deck"
    assert deck.sizeHint().height() == deck.height(), "the hint the page lays out from stopped reserving the room too"


def test_the_deck_gives_up_room_only_when_nothing_is_moving(qtbot):
    """R16: the destination height is stepped ONCE - and a flight never takes room away.

    Owner decision 2026-12-05: the bottom rounded crop vanished at the start of a close. Owner decision 2026-12-07:
    room was given to the button well before the animation ended, cutting the painted area; an open stage shorter than
    the grid also made the add button crop the animation.

    Every tile keeps its OLD box for the first frames of a flight, so a deck that shrinks up front crops cards that are
    still tall, and the row stacked under the deck rides up over the animation. A GROWTH is the opposite: the card needs
    the room it is about to fill, and more room never crops anything.
    """
    def changes_of(deck: TileDeck) -> list[tuple[int, bool]]:
        changes: list[tuple[int, bool]] = []
        original = deck._sync_height

        def spy() -> None:
            before = deck.height()
            running = deck.isAnimating()
            original()
            if deck.height() != before:
                changes.append((deck.height(), running))

        deck._sync_height = spy         # type: ignore[method-assign] - the probe hooks it the same way
        return changes

    # (a) a stage TALLER than the grid: the room it is about to fill lands BEFORE the clock, and the close gives it
    #     back only at the settle (the card is still tall while it folds).
    deck = _animated_deck(qtbot, 3)
    panel = QWidget()                   # a real panel answers its hint through a LAYOUT; a bare widget answers (-1, -1)
    panel_layout = QVBoxLayout(panel)
    panel_layout.setContentsMargins(0, 0, 0, 0)
    panel_layout.addSpacing(400)
    deck.tile("t0").set_panel(panel)
    grid_height = deck.height()
    changes = changes_of(deck)

    deck.open("t0")
    assert changes and changes[0][1] is False, f"a growth is set BEFORE the clock starts, got {changes}"
    assert deck.height() > grid_height
    qtbot.waitUntil(lambda: not deck.isAnimating(), timeout=3000)
    assert len(changes) == 1, f"the growth steps once, got {changes}"

    tall = deck.height()
    deck.close()
    assert deck.height() == tall, (
        f"a close keeps the tall deck until the card has shrunk (cutting it earlier loses its bottom corners): {changes}")
    qtbot.waitUntil(lambda: not deck.isAnimating(), timeout=3000)
    assert len(changes) == 2, f"closing must step the page height once, when the wave is idle, got {changes}"
    assert changes[1][1] is False and changes[1][0] == grid_height, "the way back lands on an idle deck"

    # (b) a stage SHORTER than the grid (this fixture's own stage): the open is a SHRINK, so the grid's room stays for
    #     the whole flight and the step down lands at the settle.
    deck = _animated_deck(qtbot, 3)
    grid_height = deck.height()
    changes = changes_of(deck)
    deck.open("t0")
    assert deck.height() == grid_height, (
        "an open that would shrink the deck keeps the grid's room while the cards are still where they were")
    qtbot.waitUntil(lambda: not deck.isAnimating(), timeout=3000)
    assert len(changes) == 1, f"the shrink lands once, when nothing is moving, got {changes}"
    assert changes[0][1] is False and changes[0][0] < grid_height, (
        f"and it lands on the stage's own height, idle: {changes}")


def test_a_click_mid_flight_changes_nothing_and_keys_still_navigate(qtbot):
    """R21/R22: the pointer is gated at the surface for the flight; the keyboard is not gated at all.

    The app focuses and measures the open panel synchronously inside `opened`, and its fast-tier rows press
    Right/Left the moment a card opens, so disabling the deck (or swallowing keys) is not an option.
    """
    deck = _animated_deck(qtbot, 3)
    panel = QWidget()
    column = QVBoxLayout(panel)
    content = QWidget()
    content.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
    content.setMinimumSize(80, 24)
    column.addWidget(content)
    deck.tile("t0").set_panel(panel)
    with _deck_navigated(deck):
        deck.open("t0")
        stage, neighbour = deck.tile("t0"), deck.tile("t1")
        assert deck.isAnimating()

        QTest.mouseClick(neighbour, Qt.MouseButton.LeftButton, pos=neighbour.rect().center())
        assert deck.current() == "t0", "a click mid-flight must not toggle a second card"

        stage.setFocus()
        QTest.keyClick(stage, Qt.Key.Key_Right)
        assert QApplication.focusWidget() is stage._close, (
            "a key does exactly what it will do after the flight (bootstrap into the first declared close row)")

        qtbot.waitUntil(lambda: not deck.isAnimating(), timeout=2000)
        QTest.mouseClick(neighbour, Qt.MouseButton.LeftButton, pos=neighbour.rect().center())
        assert deck.current() == "t1", "once the deck has settled, the pointer opens the clicked card"


def test_a_closing_card_sends_its_header_picture_into_the_face_slot(qtbot):
    """Mirror of the open (owner decision 2026-12-05: the header follows different rules on the way back)."""
    deck = _animated_deck(qtbot, 2)
    tile = deck.tile("t0")
    deck.open("t0")
    qtbot.waitUntil(lambda: not deck.isAnimating(), timeout=2500)
    deck.close()
    # The slot the card is HEADING FOR: the face of the DESTINATION box AND of the form it lands in. With no other
    # stage open this close ends in the GRID, whose picture sits above the name strip - narrower and higher than a
    # rail mini's plate (owner decision 2026-12-07).
    assert tile.state() == "grid", "closing the only stage returns the deck to the grid"
    destination_face = tile._face_parts(tile._box(), 0.0)[0]
    tile.setMorph(0.0)
    start = QRect(tile.header_picture_rect())
    tile.setMorph(0.5)
    half = QRect(tile.header_picture_rect())
    tile.setMorph(0.75)
    later = QRect(tile.header_picture_rect())
    tile.setMorph(0.99)                       # the last frame still in flight
    end = QRect(tile.header_picture_rect())
    # The travel belongs to the SECOND half of the close (owner decision 2026-12-05):
    # the picture holds its stage size while the card is still mostly a stage, then lands on the face slot.
    assert half == start, f"the picture still has its stage size at HALF of the close: {half} vs {start}"
    assert later.width() > start.width(), "and it grows into the card's face in the second half"
    assert abs(end.width() - destination_face.width()) <= 4 and abs(end.height() - destination_face.height()) <= 4, (
        f"the wide picture lands in the destination's face slot at the end of the flight: {end} vs "
        f"{destination_face}")
    tile.setMorph(1.0)
    expected_rest = tile._face_parts(tile._box(), _FORM_BY_STATE[tile.state()].mini)[0]
    assert tile.face_picture_rect() == expected_rest, (
        "and the face takes over in its own slot - the DESTINATION box's, in the form it lands in")


def test_the_opening_picture_travels_into_the_stage_header_slot(qtbot):
    """The GIF is not scaled to the whole card: it flies into the header's 126x84 slot and swaps there.

    Owner decision 2026-12-05: resize the GIF to its own size and top-left position on the card, not to the card's full
    box.
    """
    deck = _animated_deck(qtbot, 2)
    tile = deck.tile("t0")
    deck.open("t0")
    header_slot = tile.header_picture_rect()
    tile.setMorph(0.0)
    start = QRect(tile.face_picture_rect())
    tile.setMorph(0.25)
    middle = QRect(tile.face_picture_rect())
    tile.setMorph(0.5)
    half = QRect(tile.face_picture_rect())
    tile.setMorph(1.0)
    end = QRect(tile.face_picture_rect())
    assert start.width() > header_slot.width(), "the face starts at its own (larger) slot"
    assert start.width() > middle.width() > half.width(), (start, middle, half)
    assert half == header_slot, f"it must already be the header slot at HALF of the flight: {half} vs {header_slot}"
    assert end == header_slot, f"and stay there: {end} vs {header_slot}"


def test_the_face_content_fades_in_the_first_third_of_the_open(qtbot):
    """The mockup fades the face over DURATION*0.35; a linear fade kept a grey veil at half opacity mid-open."""
    deck = _animated_deck(qtbot, 2)
    tile = deck.tile("t0")
    deck.open("t0")
    alphas = {m: (tile.setMorph(m), round(tile.painted().face, 3))[1] for m in (0.0, 0.2, 0.35, 0.5, 0.8)}
    assert alphas[0.0] == pytest.approx(1.0, abs=0.01), alphas
    assert alphas[0.2] < 0.5, f"the face must be mostly gone by 20 %: {alphas}"
    assert alphas[0.35] == pytest.approx(0.0, abs=0.01), f"gone by 35 %: {alphas}"
    assert alphas[0.5] == 0.0 and alphas[0.8] == 0.0, alphas


def test_the_picture_and_the_body_swap_at_the_end_of_the_flight(qtbot):
    """A closing card keeps its stage picture and its body almost to the end (owner, 2026-12-05).

    The face and the header are different widgets, so one is shown and the other hidden; the swap is the LAST thing
    the flight does (`HANDOVER_AT`), not the first (it used to happen on frame 0) and not the middle.
    """
    deck = _animated_deck(qtbot, 2)
    tile = deck.tile("t0")
    face, header = QWidget(tile), QWidget(tile)
    panel = QWidget()
    tile.set_face_picture(face)
    tile.set_header_picture(header)
    tile.set_panel(panel)
    # The blend is driven BY HAND here: a live clock keeps overwriting `setMorph` with its own values, so it is
    # stopped first (the state stays `open`; only the scalar is under the test's control).
    deck.open("t0")
    for animation in deck._tile_anims.values():
        animation.stop()
    tile.setMorph(0.0)
    # OPENING: the face (the GIF/artwork) rides the card; the wide stage picture arrives at the very end.
    assert face.isVisible() and not header.isVisible(), "an opening card keeps its face on frame 0"
    tile.setMorph(0.5)
    assert face.isVisible() and not header.isVisible(), "and all the way through the growth"
    tile.setMorph(0.99)
    qtbot.wait(320)                   # the handover is a crossfade: the outgoing picture is retired when it ends
    assert header.isVisible() and not face.isVisible(), "the header arrives at the end of the open"

    qtbot.waitUntil(lambda: not deck.isAnimating(), timeout=2500)
    deck.close()
    for animation in deck._tile_anims.values():
        animation.stop()                 # the close's own clock would overwrite the manual blend below
    tile.setMorph(0.5)
    assert header.isVisible() and not face.isVisible(), "a closing card keeps its stage picture at half way"
    assert panel.isVisible(), "and its body"
    # The body lives through the WHOLE close: the fade (the picture's alpha) is what takes it away. A visibility cut
    # at BODY_HANDOVER_AT deleted the form at ~40 % of the flight while the card was still large (owner, 2026-12-07:
    # "во время закрытия карточки - пан снизу удаляется практически сразу, не ожидая анимации").
    tile.setMorph(0.9)
    assert panel.isVisible(), "the body is still there at 90 % - the fade, not a visibility cut, ends it"
    assert tile.panel_content_alpha() < 0.15, "and what is left of the body has faded out"
    tile.setMorph(0.99)
    assert panel.isVisible(), "the body is still there on the last frames - the fade is what ends it"
    qtbot.wait(320)                   # the handover is a crossfade here too
    assert face.isVisible() and not header.isVisible(), "the face arrives at the very end of the close"
    tile.setMorph(1.0)
    assert not panel.isVisible(), "and the body goes at the settle, with the band"


# -- keyboard navigation: focus is the cursor, arrows never activate -----------------------------------


def _focus(deck: TileDeck, tile_id: str):
    tile = deck.tile(tile_id)
    tile.setFocus()
    assert QApplication.focusWidget() is tile
    return tile


def _row_ids(deck: TileDeck, top: int) -> list[str]:
    rects = deck.target_rects()
    return sorted((key for key, rect in rects.items() if rect.top() == top),
                  key=lambda key: rects[key].left())


class _AlphaWidget(QWidget):
    """A stand-in for a host preview that implements the deck's handover hook."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.alphas: list[float] = []

    def set_paint_alpha(self, alpha: float) -> None:
        self.alphas.append(float(alpha))


def test_a_neighbour_never_loses_its_face_to_a_stage_header(qtbot):
    """A rail mini has no stage header: showing one for a frame read as the GIF being swapped mid-flight."""
    deck = _animated_deck(qtbot, 2)
    tile = deck.tile("t0")
    face, header = QWidget(tile), QWidget(tile)
    tile.set_face_picture(face)
    tile.set_header_picture(header)
    deck.open("t0")
    neighbour = deck.tile("t1")
    n_face, n_header = QWidget(neighbour), QWidget(neighbour)
    neighbour.set_face_picture(n_face)
    neighbour.set_header_picture(n_header)
    for morph in (0.0, 0.5, 0.9, 0.99):
        neighbour.setMorph(morph)
        assert n_face.isVisible(), f"a neighbour keeps its face at morph {morph}"
        assert not n_header.isVisible(), f"a neighbour never wears the stage header at morph {morph}"


def test_the_card_waits_for_its_neighbours_and_leads_them_on_close(qtbot):
    """The four cards must not travel UNDER the card that is opening (owner, 2026-12-05).

    One gesture, two roles: the neighbours leave first and the morphing card takes the space after ~40 % of the
    clock; on close the card collapses first and the grid fills in behind it. Both roles still run on ONE animation
    per tile - the role is a curve, not a second clock.
    """
    def hold(curve) -> float:
        return curve.valueForProgress(0.2)

    deck = _animated_deck(qtbot, 3)
    deck.open("t0")
    card = deck._tile_anims["t0"].easingCurve()
    others = [anim.easingCurve() for tile_id, anim in deck._tile_anims.items() if tile_id != "t0"]
    # The two roles do not share one fallback: the neighbours travel on the
    # mockup's OutQuint, while the morphing card must stay near its grid box for
    # the first ~40 % (`InOutQuint`). PySide6 before 6.12 has no
    # `fromCubicBezier`, and the old single `expected` demanded OutQuint of the
    # card too, so the file only held on the 6.12 bindings (measured on the
    # Windows box's PySide6 6.8, 2026-12-11).
    has_cubic = hasattr(QEasingCurve, "fromCubicBezier")
    expected = QEasingCurve.Type.BezierSpline if has_cubic else QEasingCurve.Type.OutQuint
    card_expected = QEasingCurve.Type.BezierSpline if has_cubic else QEasingCurve.Type.InOutQuint
    assert others and all(curve.type() == expected for curve in others), "the neighbours take the mockup curve"
    assert all(curve.type() == expected for curve in others) and card.type() == card_expected
    assert hold(card) < 0.10, f"the opening card must still be near its grid box at 20 %: {hold(card)}"
    assert hold(others[0]) > 0.3, f"a neighbour must already be on its way at 20 %: {hold(others[0])}"

    qtbot.waitUntil(lambda: not deck.isAnimating(), timeout=2000)
    deck.close()
    card = deck._tile_anims["t0"].easingCurve()
    others = [anim.easingCurve() for tile_id, anim in deck._tile_anims.items() if tile_id != "t0"]
    assert card.type() == QEasingCurve.Type.OutCubic, "the closing card collapses first, front-loaded"
    assert hold(card) > hold(others[0]), (
        f"on close the card moves first and the grid fills in behind it: card={hold(card)} "
        f"neighbour={hold(others[0])}")


def test_restating_the_stage_cap_mid_flight_retargets_instead_of_snapping(qtbot):
    """A host re-states the cap right after `opened` to force a re-measure; it lands 41 ms into the flight.

    Measured live 2026-12-05: `open()` started the clock, the host's refresh called `set_stage_max_height` 41 ms
    later, and that call placed every tile at its target with `animate=False` - the first open of a card arrived with
    no animation while every later open played (the refresh only fires when the panel's arrangement changed).
    """
    deck = _animated_deck(qtbot, 3)
    deck.resize(760, deck.sizeHint().height())
    deck.show()
    qtbot.waitExposed(deck)
    deck.open("t0")
    qtbot.waitUntil(lambda: deck._tile_anims["t0"].currentTime() > 0, timeout=1500)
    tile = deck.tile("t0")
    deck.set_stage_max_height(scaled_px(640))
    qtbot.wait(10)
    assert deck.isAnimating(), "restating the cap must retarget a running transition, not end it"
    assert tile.geometry() != deck.target_rects()["t0"], "the card snapped to its target"
    qtbot.waitUntil(lambda: not deck.isAnimating(), timeout=2500)
    assert tile.geometry() == deck.target_rects()["t0"]

    # While idle the same call still places at once (a programmatic cap change is not a transition).
    deck.set_stage_max_height(scaled_px(600))
    qtbot.wait(10)
    assert not deck.isAnimating()
    assert tile.geometry() == deck.target_rects()["t0"]


def test_a_resize_before_the_first_frame_retargets_instead_of_killing_the_transition(qtbot):
    """The page reflows in the same event turn as the open (its own height change, and on some widths the scrollbar).

    That resize used to call `_relayout(animate=False)`, which placed every tile at its target: the FIRST open of a
    card arrived with no animation at all while every later open played (owner, 2026-12-05). Before the flight has
    drawn a frame there is nothing to snap, so the deck retargets; a later, interactive resize (a splitter drag)
    still places at once, because the layout must follow the pointer.
    """
    deck = _animated_deck(qtbot, 3)
    deck.resize(760, deck.sizeHint().height())
    deck.show()
    qtbot.waitExposed(deck)
    deck.open("t0")
    tile = deck.tile("t0")
    assert deck.isAnimating(), "the open started a clock"
    assert tile.geometry() != deck.target_rects()["t0"], "the card is still at its grid box: no frame drawn yet"

    deck.resize(deck.width() - 40, deck.height())      # the page reflow, delivered before the first tick
    qtbot.wait(20)
    assert deck.isAnimating(), "a resize before the first frame must retarget, not end the transition"
    qtbot.waitUntil(lambda: not deck.isAnimating(), timeout=2500)
    assert tile.geometry() == deck.target_rects()["t0"], "the retarget lands on the box the deck has now"


def test_a_width_resize_within_the_same_columns_does_not_replace_any_tile(qtbot):
    """A splitter drag changes the deck's width every pixel; the fixed-size grid only changes at column breakpoints.

    Resizing inside the same column count must leave every tile's geometry and destination alone - re-running the
    placement pass (and its per-tile update()) repaints all five tiles and their hosted previews every pixel for no
    layout change. Crossing a breakpoint must still reflow and land the tiles at their new targets.
    """
    deck = _deck(qtbot, 5, 900)
    columns = deck._grid_columns()
    card_w, _ = deck._tile_size()
    gap = scaled_px(GAP)
    same_width = (
        columns * card_w + (columns - 1) * gap + 2
        if columns > 1
        else card_w + 5
    )
    other_width = (
        (columns - 1) * card_w + (columns - 2) * gap + 2
        if columns > 1
        else 2 * card_w + gap + 2
    )
    before_rects = deck.target_rects()
    before_geoms = {tile.tile_id(): QRect(tile.geometry()) for tile in deck.tiles()}

    real_relayout = deck._relayout
    calls: list[bool] = []

    def relayout(*, animate: bool) -> None:
        calls.append(animate)
        real_relayout(animate=animate)

    deck._relayout = relayout
    try:
        deck.resize(same_width, deck.height())
        qtbot.wait(10)
        assert deck._grid_columns() == columns
        assert deck.target_rects() == before_rects
        assert calls == [], "same-column resize ran the full placement pass"
        assert {tile.tile_id(): QRect(tile.geometry()) for tile in deck.tiles()} == before_geoms

        deck.resize(other_width, deck.height())
        qtbot.wait(10)
        assert calls, "a column breakpoint must still re-place the tiles"
        assert deck.target_rects() != before_rects
        assert {tile.tile_id(): QRect(tile.geometry()) for tile in deck.tiles()} == deck.target_rects()
    finally:
        del deck._relayout


def test_a_resize_after_the_flight_started_places_at_once(qtbot):
    """An interactive resize (a splitter drag) must move the cards WITH the pointer, not animate behind it."""
    deck = _animated_deck(qtbot, 3)
    deck.resize(760, deck.sizeHint().height())
    deck.show()
    qtbot.waitExposed(deck)
    deck.open("t0")
    tile = deck.tile("t0")
    qtbot.waitUntil(lambda: deck._tile_anims["t0"].currentTime() > 0, timeout=1500)
    deck.resize(deck.width() - 40, deck.height())
    qtbot.wait(10)
    assert not deck.isAnimating(), "a resize after the first frame places at once"
    assert tile.geometry() == deck.target_rects()["t0"]


def test_the_growing_card_clips_its_children_to_its_rounded_frame(qtbot):
    """A hosted panel is laid out at the destination box, so mid-flight it is larger than the card.

    The CARD is not masked: a QWidget mask is a 1-bit region and cut its antialiased shell corners into steps
    (owner, 2026-12-05). While the fade's snapshot paints, the live scroller is masked AWAY (an empty region - it
    must not draw over the fade) and the snapshot carries the frame's inner region; at rest both are clear.
    """
    deck = _animated_deck(qtbot, 3)
    tile = deck.tile("t0")
    tile.set_panel(QWidget())
    deck.open("t0")
    qtbot.waitUntil(lambda: 0.4 < tile.morph < 0.95, timeout=2000)
    assert tile.mask().isEmpty(), "the card keeps its antialiased corners: no binary mask on the tile"
    assert tile._snapshot is not None and tile._snapshot.isVisible(), "the fade paints the panel's snapshot"
    assert not tile._snapshot.mask().isEmpty(), "and the snapshot is clipped to the card's rounded frame"
    qtbot.waitUntil(lambda: not deck.isAnimating(), timeout=2500)
    assert tile._snapshot is not None and not tile._snapshot.isVisible()
    assert tile._scroll.mask().isEmpty(), "a settled card carries no mask (its children fit it)"


# -- keyboard navigation: focus is the cursor, arrows never activate -----------------------------------


def _focus(deck: TileDeck, tile_id: str):
    tile = deck.tile(tile_id)
    tile.setFocus()
    assert QApplication.focusWidget() is tile
    return tile


def _row_ids(deck: TileDeck, top: int) -> list[str]:
    rects = deck.target_rects()
    return sorted((key for key, rect in rects.items() if rect.top() == top),
                  key=lambda key: rects[key].left())


class _AlphaWidget(QWidget):
    """A stand-in for a host preview that implements the deck's handover hook."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.alphas: list[float] = []

    def set_paint_alpha(self, alpha: float) -> None:
        self.alphas.append(float(alpha))


# -- keyboard navigation: focus is the cursor, arrows never activate -----------------------------------


def _focus(deck: TileDeck, tile_id: str):
    tile = deck.tile(tile_id)
    tile.setFocus()
    assert QApplication.focusWidget() is tile
    return tile


def _row_ids(deck: TileDeck, top: int) -> list[str]:
    rects = deck.target_rects()
    return sorted((key for key, rect in rects.items() if rect.top() == top),
                  key=lambda key: rects[key].left())


class _AlphaWidget(QWidget):
    """A stand-in for a host preview that implements the deck's handover hook."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.alphas: list[float] = []

    def set_paint_alpha(self, alpha: float) -> None:
        self.alphas.append(float(alpha))


def test_the_open_stage_is_the_topmost_tile(qtbot):
    """A travelling neighbour must pass BEHIND the stage, not across its body (seen live 2026-12-05)."""
    deck = _animated_deck(qtbot, 3)
    deck.open("t0")
    order = [widget for widget in deck.children() if isinstance(widget, type(deck.tile("t0")))]
    assert order[-1] is deck.tile("t0"), "the open stage sits above every other tile"
    deck.close()
    qtbot.waitUntil(lambda: not deck.isAnimating(), timeout=2000)
    # A closed deck has no stage to keep on top; the grid order is not required to change.
    assert deck.tile("t0").isVisible()


def test_a_mid_flight_retarget_starts_from_the_current_geometry(qtbot):
    """`setEndValue` alone re-interpolates from creation's start and jumps; stop + start=current does not."""
    deck = _animated_deck(qtbot, 3)
    deck.open("t0")
    tile = deck.tile("t0")
    anim = deck._tile_anims["t0"]
    original_start = anim.startValue()
    assert original_start is not None, "the tile's animation carries an explicit 'start = current' value"

    qtbot.waitUntil(lambda: tile.geometry() != original_start, timeout=1500)
    current = QRect(tile.geometry())
    assert current != QRect(original_start), "the tile is genuinely mid-flight"
    deck.open("t1")                       # retargets t0 from the stage toward the rail

    assert QRect(anim.startValue()) == current, "the retarget continues from where the tile IS"


def test_the_panel_keeps_its_final_box_while_the_frame_grows(qtbot):
    deck = _deck(qtbot, 3, 900)           # animated off: one settled stage to measure
    panel = QWidget()
    deck.tile("t0").set_panel(panel)
    deck.open("t0")
    tile = deck.tile("t0")
    final_panel = QRect(panel.geometry())
    final_scroll = QRect(tile.scroll_area().geometry())
    final_tile = QRect(tile.geometry())

    tile.resize(final_tile.width() // 2, final_tile.height())   # an intermediate animation frame

    assert panel.geometry() == final_panel, "the panel is laid out once; the frame clips it"
    assert tile.scroll_area().geometry() == final_scroll, "the scroller keeps its final box through the frames"
    assert panel.width() == final_tile.width() - 2 * scaled_px(BODY_PAD)


def test_the_rail_is_a_sibling_column_not_an_overlay(qtbot):
    deck = _deck(qtbot, 5, 900)
    deck.open("t2")
    rects = deck.target_rects()
    stage = rects["t2"]
    rail = [rects[key] for key in ("t0", "t1", "t3", "t4")]

    assert all(rect.right() <= RAIL_WIDTH for rect in rail), "every rail tile stays in the rail's own column"
    assert stage.left() >= RAIL_WIDTH, "the stage is a sibling column, not painted over the rail"


# -- keyboard navigation: focus is the cursor, arrows never activate -----------------------------------


def _focus(deck: TileDeck, tile_id: str):
    tile = deck.tile(tile_id)
    tile.setFocus()
    assert QApplication.focusWidget() is tile
    return tile


def _row_ids(deck: TileDeck, top: int) -> list[str]:
    rects = deck.target_rects()
    return sorted((key for key, rect in rects.items() if rect.top() == top),
                  key=lambda key: rects[key].left())


def test_right_and_left_walk_inside_a_visual_row(qtbot):
    deck = _deck(qtbot, 6, 460)                     # three columns, two rows
    row = _row_ids(deck, min(rect.top() for rect in deck.target_rects().values()))
    assert len(row) >= 2

    with _deck_navigated(deck):
        _focus(deck, row[0])
        QTest.keyClick(deck.tile(row[0]), Qt.Key.Key_Right)
        assert QApplication.focusWidget() is deck.tile(row[1]), "Right steps to the next tile in the row"
        QTest.keyClick(deck.tile(row[1]), Qt.Key.Key_Left)
        assert QApplication.focusWidget() is deck.tile(row[0]), "Left steps back"
        assert deck.current() is None, "moving focus never opens a stage"


def test_down_lands_on_the_tile_nearest_the_departing_x(qtbot):
    """RED-BEFORE: at the base commit the arrow does nothing at all, so focus stays on the departing tile."""
    deck = _deck(qtbot, 6, 460)
    rects = deck.target_rects()
    # Two ADJACENT rows: the six cards stand two-across at this width, so the second row is the neighbour Down
    # reaches (using top/bottom rows worked only while five-across fit, which the fixed card box retired).
    rows = sorted({rect.top() for rect in rects.values()})
    assert len(rows) >= 2, "the grid must have a second row for the x-nearest rule to mean anything"
    top, bottom = rows[0], rows[1]
    upper, lower = _row_ids(deck, top), _row_ids(deck, bottom)
    assert len(upper) >= 2 and len(lower) >= 2

    # Depart from the tile above the RIGHT end of the lower row, so the nearest-x candidate is not lower[0].
    depart = min(upper, key=lambda key: abs(rects[key].center().x() - rects[lower[-1]].center().x()))
    expected = min(lower, key=lambda key: abs(rects[key].center().x() - rects[depart].center().x()))
    assert expected == lower[-1], "the stand must actually discriminate x-nearest from first-in-row"

    with _deck_navigated(deck):
        _focus(deck, depart)
        QTest.keyClick(deck.tile(depart), Qt.Key.Key_Down)
        assert QApplication.focusWidget() is deck.tile(expected)
        QTest.keyClick(deck.tile(expected), Qt.Key.Key_Up)
        assert QApplication.focusWidget() is deck.tile(depart), "Up is the mirror of Down"


def test_home_and_end_go_to_the_first_and_last_grid_tiles(qtbot):
    deck = _deck(qtbot, 6, 460)
    with _deck_navigated(deck):
        _focus(deck, "t2")
        QTest.keyClick(deck.tile("t2"), Qt.Key.Key_End)
        assert QApplication.focusWidget() is deck.tile("t5")
        QTest.keyClick(deck.tile("t5"), Qt.Key.Key_Home)
        assert QApplication.focusWidget() is deck.tile("t0")


def test_an_arrow_at_the_decks_edge_is_ignored(qtbot):
    """Right at the last column is consumed; the bare deck's Up/Down edges consume (no page neighbour)."""
    deck = _deck(qtbot, 6, 460)
    rects = deck.target_rects()
    top = min(rect.top() for rect in rects.values())
    bottom = max(rect.top() for rect in rects.values())
    rightmost = _row_ids(deck, top)[-1]
    tile = deck.tile(rightmost)

    with _deck_navigated(deck):
        _focus(deck, rightmost)
        QTest.keyClick(tile, Qt.Key.Key_Right)
        assert QApplication.focusWidget() is tile
        _focus(deck, _row_ids(deck, bottom)[-1])
        QTest.keyClick(deck.tile(_row_ids(deck, bottom)[-1]), Qt.Key.Key_Down)
        assert QApplication.focusWidget() is deck.tile(_row_ids(deck, bottom)[-1])

    lone = _deck(qtbot, 1, 600)
    with _deck_navigated(lone):
        lone_tile = lone.tile("t0")
        _focus(lone, "t0")
        QTest.keyClick(lone_tile, Qt.Key.Key_Left)
        assert QApplication.focusWidget() is lone_tile, "Left row edge consumes"
        QTest.keyClick(lone_tile, Qt.Key.Key_Right)
        assert QApplication.focusWidget() is lone_tile, "Right row edge consumes"
        for key in (Qt.Key.Key_Up, Qt.Key.Key_Down):
            QTest.keyClick(lone_tile, key)
            assert QApplication.focusWidget() is lone_tile, f"{key} off a lone tile stays"


def test_an_open_cards_composite_row_is_one_keyboard_row(qtbot):
    """Supervisor report, 2026-12-05: a side-by-side pair inside an open card became two vertical keyboard rows.

    RED-BEFORE: `nav_rows()` returned the flat, y-then-x sorted leaf list, so `[left, right]` came back as two rows
    and Down stepped from one to the other - while `group_visual_rows([left, right])` answers one band. The card now
    returns that grouping, so every composite row is one keyboard row and a stack is one row per control. The host
    consumes the grouped answer directly; no page-side folding shim remains.
    """
    deck = _deck(qtbot, 2, 900)
    panel = QWidget()
    column = QVBoxLayout(panel)
    pair = QHBoxLayout()
    left, right = QPushButton("left"), QPushButton("right")
    pair.addWidget(left)
    pair.addWidget(right)
    column.addLayout(pair)
    above, below = QPushButton("above"), QPushButton("below")
    column.addWidget(above)
    column.addWidget(below)
    deck.tile("t0").set_panel(panel)
    deck.open("t0")
    qtbot.wait(20)

    rows = deck.keyboard_rows()
    assert all(isinstance(row, list) for row in rows), "every row is a band, never a bare widget"
    pair_row = next(row for row in rows if left in row)
    assert right in pair_row, "a side-by-side pair is ONE keyboard row"
    assert pair_row == [left, right], "members inside a row are x-sorted"
    above_row = next(row for row in rows if above in row)
    below_row = next(row for row in rows if below in row)
    assert above_row != below_row, "a vertical stack is one row per control"
    assert pair_row not in (above_row, below_row)


def test_the_rail_is_closed_tiles_outside_rows_and_spatial_arrows_enter_rows(qtbot):
    """Open stages are inline: rail minis are outside nav_rows; close is the first declared row."""
    deck = _deck(qtbot, 4, 900)
    panel = QWidget()
    column = QVBoxLayout(panel)
    content = QWidget()
    content.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
    content.setMinimumSize(80, 24)
    column.addWidget(content)
    deck.tile("t2").set_panel(panel)
    deck.open("t2")
    qtbot.wait(10)
    close = deck.tile("t2")._close
    assert close is not None and close.isVisible()
    rail = [tile.tile_id() for tile in deck.tiles() if tile.tile_id() != "t2"]
    assert rail == ["t0", "t1", "t3"]
    assert [tile.tile_id() for tile in deck._rail_tiles()] == rail
    rows = deck.keyboard_rows()
    declared = [member for row in rows for member in (row if isinstance(row, (list, tuple)) else [row])]
    assert rows[0] == [close], "the close button is the stage's header row"
    assert declared == [close, content], "the open stage declares close + its grouped content row"
    assert all(deck.tile(tile_id) not in declared for tile_id in rail), "rail minis are not declared rows"

    def deck_rect(widget):
        return QRect(widget.mapTo(deck, QPoint(0, 0)), widget.size())

    def overlap_y(a, b):
        return min(a.bottom(), b.bottom()) >= max(a.top(), b.top())

    def nearest(reference, candidates):
        ref = deck_rect(reference)
        rects = [(candidate, deck_rect(candidate)) for candidate in candidates]
        overlapping = [(candidate, rect) for candidate, rect in rects if overlap_y(ref, rect)]
        pool = overlapping or rects
        return min(
            pool,
            key=lambda pair: (abs(pair[1].center().y() - ref.center().y()), pair[1].top(), pair[1].left()),
        )[0]

    rail_widgets = [deck.tile(tile_id) for tile_id in rail]
    ordered = sorted(rail_widgets, key=lambda mini: (deck_rect(mini).top(), deck_rect(mini).left()))
    assert [mini.tile_id() for mini in ordered] == rail

    with _deck_navigated(deck):
        # Content row: Left at its left edge reaches the nearest rail mini; Up reaches the close header;
        # Right, Down, End stay on the declaring rows in a bare deck (the parent has no neighbour row).
        for key in (Qt.Key.Key_Right, Qt.Key.Key_Down, Qt.Key.Key_End):
            content.setFocus()
            assert QApplication.focusWidget() is content
            QTest.keyClick(content, key)
            assert QApplication.focusWidget() is content, f"{key} on the lone content row left it"
        content.setFocus()
        QTest.keyClick(content, Qt.Key.Key_Left)
        assert QApplication.focusWidget() is nearest(content, rail_widgets), (
            "Left at the content row's left edge reaches the nearest visible rail mini")
        for key in (Qt.Key.Key_Up, Qt.Key.Key_Home):
            content.setFocus()
            QTest.keyClick(content, key)
            assert QApplication.focusWidget() is close, f"{key} from first content reaches the close header"

        # Close header row: Left reaches the nearest rail mini; Right, Up, Home stay in a bare deck;
        # Down and End enter the card's content row.
        close.setFocus()
        QTest.keyClick(close, Qt.Key.Key_Left)
        assert QApplication.focusWidget() is nearest(close, rail_widgets), (
            "Left at the close row's left edge reaches the nearest visible rail mini")
        for key in (Qt.Key.Key_Right, Qt.Key.Key_Up, Qt.Key.Key_Home):
            close.setFocus()
            QTest.keyClick(close, key)
            assert QApplication.focusWidget() is close, f"{key} on the close header row must stay"
        for key in (Qt.Key.Key_Down, Qt.Key.Key_End):
            close.setFocus()
            QTest.keyClick(close, key)
            assert QApplication.focusWidget() is content, f"{key} on the close header enters content"

        # Rail minis: Left consumes; Right enters the nearest visible declared row control; Up/Down walk the
        # rail minis top-to-bottom; the ends stay on the rail in a bare deck (no page row above/below).
        for tile_id in rail:
            mini = deck.tile(tile_id)
            mini.setFocus()
            QTest.keyClick(mini, Qt.Key.Key_Left)
            assert QApplication.focusWidget() is mini, "Left on a rail mini is consumed"
            expected = nearest(mini, [close, content])
            mini.setFocus()
            QTest.keyClick(mini, Qt.Key.Key_Right)
            assert QApplication.focusWidget() is expected, "Right on a rail mini enters the nearest declared row"
        for upper, lower in zip(ordered, ordered[1:]):
            upper.setFocus()
            QTest.keyClick(upper, Qt.Key.Key_Down)
            assert QApplication.focusWidget() is lower, "Down walks the rail minis top-to-bottom"
            lower.setFocus()
            QTest.keyClick(lower, Qt.Key.Key_Up)
            assert QApplication.focusWidget() is upper, "Up walks the rail minis bottom-to-top"
        for end, key in ((ordered[0], Qt.Key.Key_Up), (ordered[-1], Qt.Key.Key_Down)):
            end.setFocus()
            QTest.keyClick(end, key)
            assert QApplication.focusWidget() is end, "a bare deck has no page row at the rail ends"

        # The open header tile still has no custom rail-return axis: Left is consumed on chrome,
        # Right/Down bootstrap into the first declared row (close), Up into the last (content).
        header = deck.tile("t2")
        header.setFocus()
        QTest.keyClick(header, Qt.Key.Key_Left)
        assert QApplication.focusWidget() is header, "Left on the open header must stay"
        header.setFocus()
        QTest.keyClick(header, Qt.Key.Key_Right)
        assert QApplication.focusWidget() is close, "Right on the open header enters the first declared row"
        header.setFocus()
        QTest.keyClick(header, Qt.Key.Key_Down)
        assert QApplication.focusWidget() is close
        header.setFocus()
        QTest.keyClick(header, Qt.Key.Key_Up)
        assert QApplication.focusWidget() is content
        assert deck.current() == "t2", "none of these moves opens or closes a stage"


def test_content_left_edge_consumes_when_no_closed_rail_minis_exist(qtbot):
    """Left at a content row's left edge consumes when every tile is an open stage (no rail column)."""
    deck = _deck(qtbot, 2, 900)
    contents = {}
    for tile_id in ("t0", "t1"):
        panel = QWidget()
        column = QVBoxLayout(panel)
        content = QWidget()
        content.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        content.setMinimumSize(80, 24)
        column.addWidget(content)
        deck.tile(tile_id).set_panel(panel)
        contents[tile_id] = content
    deck.open("t0")
    deck.open("t1", exclusive=False)
    qtbot.wait(20)
    assert deck.open_stages() == ["t0", "t1"]
    assert deck._rail_tiles() == [], "no closed tile remains to form the rail column"
    with _deck_navigated(deck):
        content = contents["t0"]
        content.setFocus()
        assert QApplication.focusWidget() is content
        QTest.keyClick(content, Qt.Key.Key_Left)
        assert QApplication.focusWidget() is content, "Left consumes with no rail mini to reach"


def test_multi_open_stage_rows_rail_and_owning_escape(qtbot):
    """Two open stages declare both contents in order; rail excludes both; Escape closes the owning card."""
    deck = _deck(qtbot, 4, 900)
    panels = {}
    contents = {}
    for tile_id in ("t0", "t1"):
        panel = QWidget()
        column = QVBoxLayout(panel)
        content = QWidget()
        content.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        content.setMinimumSize(80, 24)
        content.setObjectName(f"{tile_id}Content")
        column.addWidget(content)
        deck.tile(tile_id).set_panel(panel)
        panels[tile_id] = panel
        contents[tile_id] = content
    deck.open("t0")
    deck.open("t1", exclusive=False)
    qtbot.wait(20)
    assert deck.open_stages() == ["t0", "t1"]
    assert [tile.tile_id() for tile in deck._rail_tiles()] == ["t2", "t3"], (
        f"open cards must never appear in the rail: {[t.tile_id() for t in deck._rail_tiles()]}")
    close_t0 = deck.tile("t0")._close
    close_t1 = deck.tile("t1")._close
    assert close_t0 is not None and close_t1 is not None
    assert deck.stage_rows("t0") == [[close_t0], [contents["t0"]]]
    assert deck.stage_rows("t1") == [[close_t1], [contents["t1"]]]
    assert deck.stage_rows("t2") == [], "a closed stage declares no stage rows"
    assert deck.keyboard_rows() == [[close_t0], [contents["t0"]], [close_t1], [contents["t1"]]], (
        "keyboard_rows concatenates open_stages() close+content stage_rows top-to-bottom")

    # Escape on the TOP close button closes only the top card; the bottom card stays open and the bare
    # deck gives focus back to the closed tile (the page host restores the recorded opener).
    with _deck_navigated(deck):
        top_close = deck.tile("t0")._close
        assert top_close is not None and top_close.isVisible()
        top_close.setFocus()
        QTest.keyClick(top_close, Qt.Key.Key_Escape)
        qtbot.wait(20)
        assert deck.open_stages() == ["t1"], f"Escape on t0's close button closed the wrong card: {deck.open_stages()}"
        assert QApplication.focusWidget() is deck.tile("t0")
        assert deck.tile("t1").state() == "open"

        # Escape from focus on the remaining open tile closes it too (owning card, fallback last-opened).
        deck.tile("t1").setFocus()
        QTest.keyClick(deck.tile("t1"), Qt.Key.Key_Escape)
        qtbot.wait(20)
        assert deck.open_stages() == []
        assert QApplication.focusWidget() is deck.tile("t1")


def test_shift_activation_on_a_rail_mini_stacks_and_grid_shift_swaps(qtbot):
    """Shift+Space/Return/Enter on a rail mini emits add_requested (stack); plain activation swaps; grid
    activation stays plain and auto-repeat is suppressed."""
    deck = _deck(qtbot, 3, 600)
    deck.set_animated(False)
    deck.open("t0")
    qtbot.wait(20)
    mini = deck.tile("t1")
    assert mini.state() == "mini"

    with _deck_navigated(deck):
        # Shift auto-repeat is suppressed.
        repeat = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.ShiftModifier, "", True)
        mini.setFocus()
        QApplication.sendEvent(mini, repeat)
        assert repeat.isAccepted()
        assert deck.open_stages() == ["t0"], "Shift auto-repeat on a rail mini added/opened a card"

        # Each Shift+activation on the rail mini stacks it under the open card.
        for key in (Qt.Key.Key_Return, Qt.Key.Key_Space, Qt.Key.Key_Enter):
            if "t1" in deck.open_stages():
                deck.close("t1")
                qtbot.wait(10)
            assert deck.open_stages() == ["t0"]
            assert mini.state() == "mini"
            mini.setFocus()
            QTest.keyClick(mini, key, Qt.KeyboardModifier.ShiftModifier)
            qtbot.wait(10)
            assert deck.open_stages() == ["t0", "t1"], f"Shift+{key.name} on a rail mini did not stack t1"
            assert deck.tile("t0").state() == "open" and mini.state() == "open"

        # Plain activation on a rail mini still SWAPS (only the target stays open).
        deck.close("t1")
        qtbot.wait(10)
        assert deck.open_stages() == ["t0"]
        assert mini.state() == "mini"
        mini.setFocus()
        QTest.keyClick(mini, Qt.Key.Key_Return)
        qtbot.wait(10)
        assert deck.open_stages() == ["t1"], f"plain Return on a rail mini must swap, got {deck.open_stages()}"

        # Shift on a closed GRID tile behaves as plain activation (swap), not stack.
        deck.close()
        qtbot.wait(10)
        grid_tile = deck.tile("t0")
        assert grid_tile.state() == "grid"
        grid_tile.setFocus()
        QTest.keyClick(grid_tile, Qt.Key.Key_Return, Qt.KeyboardModifier.ShiftModifier)
        qtbot.wait(10)
        assert deck.open_stages() == ["t0"], "Shift on a grid tile must act as plain activation"


def test_activation_keys_emit_once_and_auto_repeat_is_suppressed(qtbot):
    deck = _deck(qtbot, 1, 600)
    tile = deck.tile("t0")
    seen: list[str] = []
    tile.activated.connect(seen.append)
    with _deck_navigated(deck):
        for key in (Qt.Key.Key_Space, Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if deck.is_open("t0"):
                deck.close("t0")
            event = QKeyEvent(QEvent.Type.KeyPress, key, Qt.KeyboardModifier.NoModifier)
            tile.setFocus()
            QApplication.sendEvent(tile, event)
            assert event.isAccepted()
        assert seen == ["t0", "t0", "t0"], "Space/Return/Enter each activate a closed tile once"

        for key in (Qt.Key.Key_Space, Qt.Key.Key_Return, Qt.Key.Key_Enter):
            event = QKeyEvent(QEvent.Type.KeyPress, key, Qt.KeyboardModifier.NoModifier, "", True)
            tile.setFocus()
            QApplication.sendEvent(tile, event)
            assert event.isAccepted(), "an auto-repeat press is accepted but suppressed"
        assert seen == ["t0", "t0", "t0"], "auto-repeat must not emit a second activation"

    deck2 = _deck(qtbot, 2, 600)
    opened = deck2.tile("t0")
    deck2.open("t0")
    opened_seen: list[str] = []
    opened.activated.connect(opened_seen.append)
    with _deck_navigated(deck2):
        for key in (Qt.Key.Key_Space, Qt.Key.Key_Return, Qt.Key.Key_Enter):
            event = QKeyEvent(QEvent.Type.KeyPress, key, Qt.KeyboardModifier.NoModifier)
            opened.setFocus()
            QApplication.sendEvent(opened, event)
    assert opened_seen == [], "activation is a no-op while the tile is already open"


def test_arrows_move_focus_and_never_activate_a_tile(qtbot):
    deck = _deck(qtbot, 6, 460)
    activations: list[str] = []
    for tile in deck.tiles():
        tile.activated.connect(activations.append)
    with _deck_navigated(deck):
        _focus(deck, "t0")
        for key in (Qt.Key.Key_Right, Qt.Key.Key_Down, Qt.Key.Key_Left, Qt.Key.Key_Up,
                    Qt.Key.Key_End, Qt.Key.Key_Home):
            QTest.keyClick(QApplication.focusWidget(), key)
            assert activations == [], f"{key} activated a tile while moving focus"
            assert deck.current() is None, f"{key} opened a stage while moving focus"


def test_widget_owns_no_arrow_key_handler(qtbot):
    """The tile has no widget arrow keyPressEvent; arrows are declared canonically and never activate."""
    from src.ui.widgets.tile_deck.deck import DeckTile

    assert DeckTile.keyPressEvent is QWidget.keyPressEvent
    deck = _deck(qtbot, 2, 600)
    tile = deck.tile("t0")
    seen: list[str] = []
    tile.activated.connect(seen.append)
    with _deck_navigated(deck):
        for key in (Qt.Key.Key_Left, Qt.Key.Key_Right, Qt.Key.Key_Up, Qt.Key.Key_Down,
                    Qt.Key.Key_Home, Qt.Key.Key_End):
            tile.setFocus()
            QTest.keyClick(tile, key)
            assert seen == [], f"{key} must not ride the tile widget's activation path"


def test_escape_closes_the_stage_and_returns_focus_to_its_opener(qtbot):
    deck = _deck(qtbot, 3, 900)
    deck.open("t1")
    opener = deck.tile("t1")
    with _deck_navigated(deck):
        _focus(deck, "t1")
        deck.setFocus()
        QTest.keyClick(deck, Qt.Key.Key_Escape)

    assert deck.current() is None
    assert QApplication.focusWidget() is opener


def test_escape_from_a_rail_mini_also_returns_focus_to_the_opener(qtbot):
    deck = _deck(qtbot, 3, 900)
    deck.open("t1")
    opener = deck.tile("t1")
    with _deck_navigated(deck):
        mini = _focus(deck, "t0")
        QTest.keyClick(mini, Qt.Key.Key_Escape)

    assert deck.current() is None
    assert QApplication.focusWidget() is opener, "the rail mini Escape closes the last-opened card"


def test_every_tile_states_its_key_map_to_accessibility(qtbot):
    deck = _deck(qtbot, 1, 600)
    tile = deck.tile("t0")
    assert tile.accessibleName() == "Tile 0"
    assert tile.accessibleDescription() == "Enter opens the stage; arrows move between stages"


def test_keyboard_focus_uses_the_toolkit_resolver(qtbot):
    deck = _deck(qtbot, 1, 600)
    tile = deck.tile("t0")
    assert tile.focusPolicy() == Qt.FocusPolicy.StrongFocus
    assert tile._keyboard_focus is False

    reason = Qt.FocusReason.TabFocusReason
    tile.focusInEvent(QFocusEvent(QEvent.Type.FocusIn, reason))
    assert tile._keyboard_focus == bool(resolve_keyboard_focus(reason)), (
        "focus modality is resolved centrally, not by a literal in the tile")
    tile.focusOutEvent(QFocusEvent(QEvent.Type.FocusOut))
    assert tile._keyboard_focus is False


def test_a_keyboard_focused_tile_paints_the_accent_ring(qtbot):
    """The deck paints its own ring (`paint_focus_ring`) because a tile is not a Button.

    Offscreen, the live capture cannot prove the ring: on a session without a window manager the window is not active,
    so `hasFocus()` is false and the gate correctly suppresses it. This row forces the same state the toolkit's button
    ring test uses and samples the painted edge.
    """
    from PySide6.QtGui import QColor, QImage, QPainter
    from sli_ui_toolkit.theme import ThemeManager

    tm = ThemeManager.get_instance()
    from sli_ui_toolkit import FLUENT_DARK, FLUENT_LIGHT

    tm.register_palettes(FLUENT_LIGHT, FLUENT_DARK)
    tm.set_theme("light")

    deck = TileDeck()
    deck.resize(300, 240)
    deck.show()
    tile = deck.add_tile("ring", title="Ring")
    deck._relayout(animate=False)
    qtbot.waitExposed(deck)
    tile.setFocus(Qt.FocusReason.OtherFocusReason)
    qtbot.wait(20)
    tile._keyboard_focus = True

    image = tile.grab().toImage()

    # `accent` is not in the FLUENT palettes the ring test binds; the widget falls back to #4aa3ff.
    try:
        accent = QColor(tm.get_color("accent"))
    except Exception:
        accent = QColor("#4aa3ff")
    if not accent.isValid():
        accent = QColor("#4aa3ff")
    matches = 0
    for y in range(6, tile.height() - 6):
        for x in range(0, 4):
            c = image.pixelColor(x, y)
            if abs(c.red() - accent.red()) < 45 and abs(c.blue() - accent.blue()) < 45:
                matches += 1
    assert matches > 5, "a keyboard-focused tile must paint the accent ring on its edge"


class _AlphaWidget(QWidget):
    """A stand-in for a host preview that implements the deck's handover hook."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.alphas: list[float] = []

    def set_paint_alpha(self, alpha: float) -> None:
        self.alphas.append(float(alpha))


def test_the_picture_swap_is_a_dissolve_across_the_whole_flight(qtbot):
    """The fade runs through the ANIMATION, not on its last frames (owner, 2026-12-05).

    A host preview exposes `set_paint_alpha`; the deck ramps it on both pictures with the flight's own scalar -
    incoming = morph, outgoing = 1 - morph - so a quarter of the way the content is a quarter blended, half way it is
    half, and the incoming lands opaque on the last frame. A host without the hook gets the instant swap, which the
    row above covers.
    """
    deck = _animated_deck(qtbot, 2)
    tile = deck.tile("t0")
    face, header = _AlphaWidget(tile), _AlphaWidget(tile)
    tile.set_face_picture(face)
    tile.set_header_picture(header)
    deck.open("t0")
    for animation in deck._tile_anims.values():
        animation.stop()                         # the blend is driven by hand, but the deck stays ANIMATED
    deck._transition_tile = "t0"

    tile.setMorph(0.0)
    assert face.isVisible() and header.isVisible(), "both pictures paint from the first frame"
    assert face.alphas[-1] == pytest.approx(1.0) and header.alphas[-1] == pytest.approx(0.0)

    tile.setMorph(0.25)
    assert face.alphas[-1] == pytest.approx(0.75) and header.alphas[-1] == pytest.approx(0.25)
    tile.setMorph(0.5)
    assert face.alphas[-1] == pytest.approx(0.5) and header.alphas[-1] == pytest.approx(0.5), \
        "half way the two are half and half - the fade is not waiting for the end"
    tile.setMorph(0.75)
    assert header.alphas[-1] == pytest.approx(0.75)
    tile.setMorph(1.0)
    assert header.alphas[-1] == pytest.approx(1.0) and not face.isVisible(), "the incoming lands opaque"

    # and the same dissolve on the way back, with the roles swapped
    deck.close()
    for animation in deck._tile_anims.values():
        animation.stop()
    deck._transition_tile = "t0"
    tile.setMorph(0.5)
    assert face.alphas[-1] == pytest.approx(0.5) and header.alphas[-1] == pytest.approx(0.5)
    tile.setMorph(1.0)
    assert face.alphas[-1] == pytest.approx(1.0) and not header.isVisible()


def test_a_close_starts_on_the_stage_picture_and_hands_over_once(qtbot):
    """A close's FIRST frame paints the wide stage picture at full strength: the face fades in across the flight.

    Regression (2026-12-05, live probe): a stopped `QPropertyAnimation` keeps the time it last stood at, and writing
    its start value re-evaluated the paint blend at that stale time - the finished open's `t == duration` read as
    morph 1.0 on the close's first frame, so the face was already opaque before the card moved and the close played
    face -> header -> face. The deck rewinds the clock before writing the new start/end values.
    """
    deck = _animated_deck(qtbot, 2)
    tile = deck.tile("t0")
    face, header = _AlphaWidget(tile), _AlphaWidget(tile)
    tile.set_face_picture(face)
    tile.set_header_picture(header)

    deck.open("t0")
    qtbot.waitUntil(lambda: not deck.isAnimating(), timeout=2500)
    qtbot.wait(40)
    assert header.alphas[-1] == pytest.approx(1.0) and face.alphas[-1] == pytest.approx(0.0)

    deck.close()
    assert header.alphas[-1] == pytest.approx(1.0), \
        "the close's first frame is still the stage picture - the face may only fade in across the flight"
    assert face.alphas[-1] == pytest.approx(0.0)
    qtbot.waitUntil(lambda: not deck.isAnimating(), timeout=2500)
    qtbot.wait(40)
    assert face.alphas[-1] == pytest.approx(1.0) and not header.isVisible(), "and the close lands on the face"


def test_both_pictures_share_one_rect_while_they_dissolve(qtbot):
    """The dissolve overlays two pictures in the SAME rect - one slot, so no double image and no ghost.

    Regression (owner, 2026-12-05): the outgoing face used to be re-placed into the card's own face slot the moment
    the geometry clock ended, and on a settled stage that slot is nearly the whole card - a stage-sized ghost of the
    tile's button picture flashed over the body. Both pictures now live in the TRAVELLING rect for the whole flight,
    including its last frames.
    """
    deck = _animated_deck(qtbot, 2)
    tile = deck.tile("t0")
    face, header = _AlphaWidget(tile), _AlphaWidget(tile)
    tile.set_face_picture(face)
    tile.set_header_picture(header)
    deck.open("t0")
    for animation in deck._tile_anims.values():
        animation.stop()
    deck._transition_tile = "t0"

    for progress in (0.0, 0.25, 0.5, 0.75, 0.99):
        tile.setMorph(progress)
        assert face.isVisible() and header.isVisible(), f"both pictures paint at {progress}"
        assert face.geometry() == header.geometry(), f"one rect at {progress}"
        assert face.geometry() == tile.face_picture_rect(), f"the TRAVELLING slot at {progress}"
    tile.setMorph(0.25)
    assert face.geometry() != tile.header_picture_rect(), "early in the flight it is NOT yet the header's slot"
    tile.setMorph(1.0)
    assert not face.isVisible(), "and the outgoing picture is retired on the last frame"


def test_the_mid_flight_clip_stops_at_the_border_ring(qtbot):
    """The body's paint is clipped to the ring's INNER edge, not the outer one - the border stays unpainted over.

    The ring is ONE pixel inside the outer path, and the card's own mask cannot exclude it without clipping the ring
    itself. Whichever child paints the body - the live scroller or the fade's snapshot - carries the inner region.
    """
    deck = _animated_deck(qtbot, 3)
    tile = deck.tile("t0")
    tile.set_panel(QWidget())
    deck.open("t0")
    qtbot.waitUntil(lambda: 0.4 < tile.morph < 0.95, timeout=2000)

    assert tile.mask().isEmpty(), "the card itself is never masked - its corners stay antialiased"
    framed = tile._snapshot if (tile._snapshot is not None and tile._snapshot.isVisible()) else tile._scroll
    assert framed is not None, "a card with a panel owns a body"
    bounds = framed.mask().boundingRect()
    assert not bounds.isEmpty(), "the body's paint is clipped to the card's rounded frame"
    assert bounds.width() == tile.width() - 2 and bounds.height() == tile.height() - 2, \
        f"one pixel in from every edge: {bounds} in {tile.size()}"
    assert bounds.x() == 1 - framed.x() and bounds.y() == 1 - framed.y(), \
        "in the child's own coordinates, the inner region starts one pixel inside the card"

    qtbot.waitUntil(lambda: not deck.isAnimating(), timeout=2500)
    assert tile._scroll.mask().isEmpty(), "a settled card drops the scroller's mask"


class _Solid(QWidget):
    """A panel that paints one unmistakable colour - anything it draws outside the body is a leak."""

    COLOUR = "#ff00ff"

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(600, 600)

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(self.COLOUR))
        p.end()


def test_the_panel_never_paints_over_the_border_ring_mid_flight(qtbot):
    """The ring is one pixel wide; the panel is laid out for the DESTINATION box and overflows the card mid-flight.

    Painted proof (owner, 2026-12-05): render the card at a mid-flight morph and read the four border pixels. The
    body's paint - the live scroller or the fade's snapshot - is clipped to the inner region, so the ring is never
    the panel's colour.
    """
    deck = _animated_deck(qtbot, 3)
    tile = deck.tile("t0")
    tile.set_panel(_Solid())
    deck.open("t0")
    qtbot.waitUntil(lambda: 0.35 < tile.morph < 0.65, timeout=2000)

    image = QImage(tile.size(), QImage.Format.Format_ARGB32)
    image.fill(0)
    tile.render(image)
    width, height = image.width(), image.height()
    edges = {
        "top": (width // 2, 0), "bottom": (width // 2, height - 1),
        "left": (0, height // 2), "right": (width - 1, height // 2),
    }
    for name, (x, y) in edges.items():
        colour = image.pixelColor(x, y).name()
        assert colour != _Solid.COLOUR, f"the panel paints over the {name} border ring"


def test_the_stage_content_fades_with_the_flight(qtbot):
    """The form fades by compositing its OWN picture at an alpha - one painter, no coloured plate.

    Owner, 2026-12-07: the form must be INVISIBLE until 0.3 of the animation, then climb and be opaque only at the very
    end (`panel_fade_alpha`: a hold at zero, then a quadratic ease-in). A close walks the same path backwards.
    """
    deck = _animated_deck(qtbot, 2)
    tile = deck.tile("t0")
    panel = QWidget()
    tile.set_panel(panel)
    deck.open("t0")
    for animation in deck._tile_anims.values():
        animation.stop()                     # the blend is driven by hand, but the deck stays ANIMATED
    deck._transition_tile = "t0"

    tile.setMorph(0.0)
    assert panel.isVisible(), "the host still focuses and measures it inside the flight"
    effect = panel.graphicsEffect()
    assert effect is None or effect.opacity() == 0.0, (
        "no graphics effect fades the form: the picture carries the alpha, and an effect may only SUPPRESS the live "
        "form (opacity 0) so it does not paint under its own picture")
    assert tile._snapshot is not None and tile._snapshot.isVisible(), "the snapshot paints from the first frame"
    assert tile.panel_content_alpha() == pytest.approx(0.0, abs=0.02), "nothing on the first frame"

    tile.setMorph(0.3)
    assert tile.panel_content_alpha() == pytest.approx(0.0, abs=0.02), "still invisible at 0.3 of the flight"
    tile.setMorph(0.6)
    assert tile.panel_content_alpha() == pytest.approx(0.18, abs=0.02), "then it climbs: (0.6-0.3)/0.7 squared"
    tile.setMorph(0.8)
    assert tile.panel_content_alpha() == pytest.approx(0.51, abs=0.02), "and the last stretch approaches opaque"
    assert tile._scroll.mask().isEmpty(), "while the live scroller is masked away under the snapshot"

    tile.setMorph(1.0)
    assert tile._snapshot is not None and not tile._snapshot.isVisible(), "a settled card paints the live panel"
    assert tile._scroll.mask().isEmpty(), "with its own mask dropped"

    deck.close()
    for animation in deck._tile_anims.values():
        animation.stop()
    deck._transition_tile = "t0"
    tile.setMorph(0.0)
    assert tile.panel_content_alpha() == pytest.approx(1.0), "a close starts with the form fully opaque"
    tile.setMorph(0.5)                       # the close walks the same curve backwards
    assert tile.panel_content_alpha() == pytest.approx(0.08, abs=0.02), "and fades out along the opening curve, reversed"


def _dark_pixels(widget, area: QRect | None = None) -> int:
    """How many text-dark pixels a widget renders - the one number that says 'the content is on screen'."""
    image = QImage(widget.size(), QImage.Format.Format_ARGB32)
    image.fill(0)
    widget.render(image)
    array = np.frombuffer(image.constBits(), dtype=np.uint8).reshape(
        image.height(), image.bytesPerLine() // 4, 4)[:, :image.width(), :]
    dark = array[:, :, :3].mean(axis=2) < 120
    if area is not None:
        x0, y0 = max(0, area.left()), max(0, area.top())
        x1, y1 = min(dark.shape[1], area.right() + 1), min(dark.shape[0], area.bottom() + 1)
        if x1 <= x0 or y1 <= y0:
            return 0
        dark = dark[y0:y1, x0:x1]
    return int(dark.sum())


def test_every_painted_tick_records_what_the_screen_was_asked_to_paint(qtbot):
    """`flight_ticks()` is the harness's only honest label: one record per painted tick, with the box and the alpha.

    A recorded frame can then be judged against the state it was painted in, instead of the harness guessing the
    phase from a colour band (owner, 2026-12-06: the harness must not be the thing that lies). The journal is
    ROLLING, not per flight: a late relayout after a close must not wipe the ticks the harness needs.
    """
    deck = _animated_deck(qtbot, 2)
    tile = deck.tile("t0")
    tile.set_panel(QWidget())
    deck.open("t0")
    for animation in deck._tile_anims.values():
        animation.stop()
    deck._transition_tile = "t0"

    mark = __import__("time").monotonic()
    tile.setMorph(0.1)
    tile.set_flight_progress(0.4)
    tile.setMorph(0.4)
    tile.set_flight_progress(0.8)
    tile.setMorph(0.8)

    ticks = [tick for tick in tile.flight_ticks() if float(tick[1]) >= mark]
    assert len(ticks) == 3, "one record per painted tick, not one per flight"
    assert [tick[2] for tick in ticks] == [0.1, 0.4, 0.8], "the LINEAR fraction the fade used, per tick"
    ms, wall, progress, alpha, snap, snap_rect, card, body, radius, deck_height = ticks[-1]
    assert abs(wall - __import__("time").monotonic()) < 60.0, "the wall stamp is the shared monotonic clock"
    assert alpha == pytest.approx(tile.panel_content_alpha(), abs=0.001)
    assert snap is True, "this tick paints the fade's own picture"
    assert snap_rect[2] > 0 and card[2] > 0 and body[2] > 0
    assert radius > 0, "the painted radius, so a harness can mask the arc instead of a bounding box"
    assert deck_height == deck.height(), (
        "the room the deck held on this tick - the row under the deck is placed by it, so the harness reads it instead "
        "of guessing whether the page had already taken the space back")
    card_left, card_top, card_w, card_h = card
    body_left, body_top, body_w, body_h = body
    assert body_left >= card_left and body_top >= card_top, "the visible body is inside the card"
    assert body_left + body_w <= card_left + card_w
    assert body_top + body_h <= card_top + card_h

    before = len(tile.flight_ticks())
    deck.close()
    for animation in deck._tile_anims.values():
        animation.stop()
    tile.setMorph(0.2)
    after = tile.flight_ticks()
    assert len(after) >= before + 1, "the journal keeps the earlier flight instead of restarting"
    walls = [float(tick[1]) for tick in after]
    assert walls == sorted(walls), "ordered by the shared monotonic clock - a reader slices it by time"


def test_the_fade_is_real_on_screen_and_a_mask_is_not_a_hide(qtbot):
    """Red-before gate for the defect that hid the fade: the live form painted over its own picture.

    `setMask(QRegion())` does NOT stop a widget's children from painting (measured on Qt 6.12: an empty mask left a
    label's 234 dark pixels on screen). While the deck relies on that mask, the form paints at full opacity under its
    own picture for the whole flight. The gate renders the real widgets and asks the pixels: at fade 0 the form's
    text must be gone.
    """
    _theme()
    deck = TileDeck()
    qtbot.addWidget(deck)
    deck.add_tile("t0", title="A")
    deck.add_tile("t1", title="B")
    deck.resize(1100, 700)
    deck.show()
    qtbot.waitExposed(deck)
    qtbot.wait(10)
    tile = deck.tile("t0")
    panel = QWidget()
    panel.setStyleSheet("background: #ffffff;")
    layout = QVBoxLayout(panel)
    for text in ("XXXXXXXXXXXXXXXXXXXX", "YYYYYYYYYYYYYYYYYYYY"):
        label = QLabel(text)
        label.setStyleSheet("color: #000000; font-size: 22px; background: #ffffff;")
        layout.addWidget(label)
    tile.set_panel(panel)
    deck.open("t0")
    for animation in deck._tile_anims.values():
        animation.stop()
    tile.setGeometry(QRect(0, 0, 900, 560))
    deck._transition_tile = "t0"
    tile.set_flight_progress(0.5)
    tile.setMorph(0.5)
    qtbot.wait(10)
    assert tile._snapshot is not None and tile._snapshot.isVisible()
    origin = panel.mapTo(tile, QPoint(0, 0))
    area = QRect(origin, panel.size()).intersected(QRect(0, 0, tile.width(), tile.height()))
    assert area.width() > 100 and area.height() > 60
    tile._snapshot.set_alpha(1.0)
    strong = _dark_pixels(tile, area)
    tile._snapshot.set_alpha(0.0)
    gone = _dark_pixels(tile, area)
    assert strong > 400, f"the form's text renders at full fade (measured {strong})"
    assert gone < strong * 0.2, (
        f"at zero fade the content must be gone; measured {gone} of {strong} - the live form paints under the fade")


def test_the_fade_picture_is_opaque_and_carries_the_card_surface(qtbot):
    """The picture must have no transparent gap: a transparent pixel composites against the WINDOW background.

    The controls never show the page because each paints its own plate; the form paints none, so its picture was
    transparent between the rows - and on a translucent top-level that hole is filled by what is behind the window
    (the page), which is the beige the owner kept seeing inside the card (2026-12-07). The picture is now filled with
    the card's surface before the form is drawn, and `render()` is told NOT to paint the form's palette background
    (which the form inherits from the page).
    """
    deck = _animated_deck(qtbot, 2)
    tile = deck.tile("t0")
    panel = QWidget()
    panel.setStyleSheet("background: #ffffff;")
    QVBoxLayout(panel).addWidget(QLabel("form"))
    tile.set_panel(panel)
    deck.open("t0")
    for animation in deck._tile_anims.values():
        animation.stop()
    deck._transition_tile = "t0"
    tile.set_flight_progress(0.5)
    tile.setMorph(0.5)

    frame = tile._snapshot_frame
    assert frame is not None and not frame.isNull(), "the flight took its picture"
    image = frame.toImage()
    array = np.frombuffer(image.constBits(), dtype=np.uint8).reshape(
        image.height(), image.bytesPerLine() // 4, 4)[:, :image.width(), :]
    assert int((array[:, :, 3] < 250).sum()) == 0, (
        f"the picture has {int((array[:, :, 3] < 250).sum())} non-opaque pixels - a hole composites against the "
        "window background (the page)")
    corner = image.pixelColor(4, 4)
    surface = tile._surface()
    assert (corner.red(), corner.green(), corner.blue()) == (surface.red(), surface.green(), surface.blue()), (
        f"the picture's own background is the card's surface, not the form's palette: {corner.getRgb()[:3]} vs "
        f"{(surface.red(), surface.green(), surface.blue())}")


def test_a_card_names_itself_to_the_mouse_only_in_the_rail(qtbot):
    """The RAIL paints no name block, so the tooltip is the only way to tell one card from another - and it is the only
    state that gets one.

    Owner decision 2026-12-07: hovering names the card in the rail, while the grid states nothing on hover. The text is
    the tile's own title, so a host that retranslates through
    `set_content`/`set_title` retranslates the tooltip too.
    """
    deck = _animated_deck(qtbot, 2)
    tile = deck.tile("t0")
    # A grid card PAINTS its name, so it states nothing on hover (a popup that repeats its anchor is noise).
    assert tile.state() == "grid"
    assert tile.toolTip() == "", "a grid card paints its name; the hover would only repeat it"

    tile.set_content(title="Denoise", detail="off")
    assert tile.toolTip() == "", "still a grid card"

    tile.set_title("Deblur")
    assert tile.toolTip() == "", "a grid card stays silent through a language pass"

    # The RAIL is the case the tooltip exists for: the mini form paints no name block.
    tile._set_state("mini")                       # noqa: SLF001 - the rail is a painted state
    assert tile.toolTip() == "Deblur", "a rail card names itself"
    assert tile._face_picture is None or tile._face_picture.toolTip() == "Deblur"

    tile._set_state("open")                       # noqa: SLF001
    assert tile.toolTip() == "", "an open stage paints its name in the band - no hover on it"

    tile.set_content(title="")
    tile._set_state("mini")                       # noqa: SLF001
    assert tile.toolTip() == "", "no title, no tooltip"


def test_the_host_states_facts_and_the_card_decides_where_they_show(qtbot):
    """A host states the stage's FACTS; the card puts its name first and shows the pair only in the rail.

    RVE states the same facts on the rail card as on the ribbon cell below it (one text, one writer). The card owns the
    NAME and the state rule, so a host pass that runs while the deck is in the grid cannot leave a hover behind, and a
    card that folds back to the grid loses the rail's hover without the host writing anything.
    """
    deck = _animated_deck(qtbot, 2)
    tile = deck.tile("t0")
    tile.set_content(title="Upscale", detail="off")

    tile.set_hover_facts("Model  rife4.6\n×2")
    assert tile.toolTip() == "", "the facts wait: a grid card shows nothing on hover"

    tile._set_state("mini")                       # noqa: SLF001
    assert tile.toolTip() == "Upscale\nModel  rife4.6\n×2", "the rail card names itself, then the facts"

    tile._set_state("grid")                       # noqa: SLF001
    assert tile.toolTip() == "", "back in the grid the card is silent again - one state rule, no host pass"

    # A host with no facts still gets the name (the card is a rail mini and paints no name block).
    tile.set_hover_facts("")
    tile._set_state("mini")                       # noqa: SLF001
    assert tile.toolTip() == "Upscale"
    assert tile._face_picture is None or tile._face_picture.toolTip() == "Upscale"


def test_the_card_states_its_name_and_its_facts_for_a_host(qtbot):
    """`title()` is the card's name; `set_hover_facts` is the host's one line - neither is the other's job."""
    deck = _animated_deck(qtbot, 2)
    tile = deck.tile("t0")
    assert tile.title() == "Tile 0"
    tile.set_title("Denoise")
    assert tile.title() == "Denoise"
    tile.set_hover_facts("fast")
    tile._set_state("mini")                       # noqa: SLF001
    assert tile.title() == "Denoise" and tile.toolTip() == "Denoise\nfast"


def test_a_rail_card_offers_an_add_control_on_hover_and_it_stacks(qtbot):
    """Owner, 2026-12-07: a small control in a rail card's top-right corner ADDS a card; a click on the card SWAPS.

    "клик по ней это добавление карточки вместо свопа последней открытой ... Клик мимо неё - своп". The control is the
    rail's own: a grid card is one of five with no open stage to add anything to, so it never shows one, and an open
    stage is already a card. It appears on HOVER - a mini is 96 px wide and a permanent button would sit on the artwork.
    """
    deck = _animated_deck(qtbot, 3)
    deck.set_animated(False)
    deck.open("t0")
    qtbot.wait(20)
    tile = deck.tile("t1")
    control = tile.add_control()
    assert control is not None, "every card owns the control; its state decides whether it shows"
    assert tile.state() == "mini"
    # Start from a KNOWN local hover state: no Enter was asked for here, so state it outright.
    _reset_hover(tile)
    assert not control.isVisible(), "a rail card states nothing until the pointer is on it"

    QApplication.sendEvent(tile, QEvent(QEvent.Type.Enter))
    assert control.isVisible(), "the hover is what shows the add control"
    slot = tile.add_rect()
    assert tile.rect().contains(slot), f"the control sits inside the card: {slot.getRect()} in {tile.rect().getRect()}"
    assert slot.right() > tile.width() // 2 and slot.top() < tile.height() // 2, (
        f"the control belongs in the TOP-RIGHT corner, got {slot.getRect()} of a {tile.width()}x{tile.height()} card")

    control.click()
    assert deck.open_stages() == ["t0", "t1"], (
        f"the add control ADDS a card under the open one, got {deck.open_stages()}")
    assert deck.tile("t0").state() == "open", "the card that was already open stayed open"

    # The card's OWN click is still the swap - the control is the only stacking path.
    deck.close("t1")
    assert deck.open_stages() == ["t0"]
    deck.open("t1")
    qtbot.wait(20)
    assert tile.state() == "open"
    deck.toggle("t0")            # what the rail card's own click delivers (stacking is off)
    assert deck.open_stages() == ["t0"], f"a rail card's own click must SWAP, got {deck.open_stages()}"


def test_a_closing_card_does_not_force_its_add_control_on(qtbot):
    """A closing card must not force its add control on (owner decision 2026-12-07).

    The pointer sits on the cross that closed the card, and the cross is INSIDE the card - so the tile counts as
    hovered, and without the flight guard the control appeared on the very first frame of a close and rode the folding
    card down the rail. A card that is still flying is not a rail card yet; the settle re-states it.
    """
    deck = _animated_deck(qtbot, 3)
    deck.open("t0")
    deck.open("t1", exclusive=False)          # t1 joins t0, so closing t0 leaves it in the RAIL
    qtbot.waitUntil(lambda: not deck.isAnimating(), timeout=3000)
    tile = deck.tile("t0")
    control = tile.add_control()
    QApplication.sendEvent(tile, QEvent(QEvent.Type.Enter))     # the pointer that is about to click the cross

    deck.close("t0")
    assert deck.isAnimating(), "the close really is a flight"
    assert tile.state() == "mini"
    assert not control.isVisible(), "a card that is still folding must not show the add control"

    qtbot.waitUntil(lambda: not deck.isAnimating(), timeout=3000)
    assert control.isVisible(), "once it has landed in the rail, the hovered card states it again"

    QApplication.sendEvent(tile, QEvent(QEvent.Type.Leave))
    assert not control.isVisible(), "and the pointer leaving takes it away"


def test_rail_add_control_stays_visible_returning_from_control_to_card(qtbot):
    """Moving card -> add control -> card must not hide the control under a hovered card.

    The add control's Leave used to test only whether the pointer was on the control, which is False once the pointer
    is over the card interior. Qt sends no Enter to the tile on that return, so the card lost its hover and hid the
    control while the pointer was still on it. The hover covers the card AND its control, and ends only when the
    pointer leaves both.
    """
    deck = _animated_deck(qtbot, 3)
    deck.set_animated(False)
    deck.open("t0")
    qtbot.wait(20)
    tile = deck.tile("t1")
    control = tile.add_control()
    _reset_hover(tile)
    assert not control.isVisible()
    seen: list[bool] = []
    tile.hovered_changed.connect(seen.append)

    interior = tile.rect().center()
    add_point = control.rect().center()
    enter_add = QEnterEvent(QPointF(add_point), QPointF(add_point), QPointF(add_point))

    # Card hover, then the parent/child sandwich driven only by local events.
    QApplication.sendEvent(tile, QEvent(QEvent.Type.Enter))
    assert control.isVisible(), "entering the card shows the add control"
    assert seen == [True]

    QApplication.sendEvent(control, enter_add)
    assert tile._hover is True and control.isVisible(), "stepping onto the control keeps the card hovered"
    assert seen == [True], "the control is part of the card's hover, not a second edge"

    QApplication.sendEvent(control, QEvent(QEvent.Type.Leave))
    _mouse_move(tile, interior)
    assert tile._hover is True, "returning onto the card interior keeps the card hovered"
    assert control.isVisible(), "the add control stays visible while the card is hovered"
    assert seen == [True]

    # Enter the control, leave the tile (child takeover), then leave the control: the card ends once.
    QApplication.sendEvent(control, enter_add)
    QApplication.sendEvent(tile, QEvent(QEvent.Type.Leave))
    assert tile._hover is True and control.isVisible(), "the control keeps the card hovered after the tile Leave"
    QApplication.sendEvent(control, QEvent(QEvent.Type.Leave))
    assert not tile._hover, "leaving the control toward outside ends the hover"
    assert not control.isVisible(), "and takes the add control away"
    assert seen == [True, False], (
        f"the host hears one True and one False across the sandwich: {seen}")

    # Leaving the card directly (when not over the control) also hides it as before.
    QApplication.sendEvent(tile, QEvent(QEvent.Type.Enter))
    _mouse_move(tile, interior)
    assert control.isVisible()
    QApplication.sendEvent(tile, QEvent(QEvent.Type.Leave))
    assert not tile._hover and not control.isVisible()
    assert seen == [True, False, True, False]

    # Return from the control onto the card again, then click it: stacking still works.
    QApplication.sendEvent(tile, QEvent(QEvent.Type.Enter))
    QApplication.sendEvent(control, enter_add)
    QApplication.sendEvent(tile, QEvent(QEvent.Type.Leave))
    _mouse_move(tile, interior)
    QApplication.sendEvent(control, QEvent(QEvent.Type.Leave))
    assert tile._hover is True and control.isVisible(), "the control survived the second round trip"
    control.click()
    assert deck.open_stages() == ["t0", "t1"], "the visible control is clickable after the return"


def test_a_card_with_no_body_to_render_takes_no_painter(qtbot):
    """Owner, 2026-12-07: three `QPainter` lines per frame in the log, no visual defect.

    A folding card's body shrinks to zero and `QPixmap(0, ...)` is NULL - `QPainter(frame)` cannot begin on a null
    device, so Qt printed `Paint device returned engine == 0`, `Cannot render with an inactive painter` and `Painter
    not active, aborted` for every tick of the tail. The picture is optional (the caller refuses a size mismatch), so
    an empty body answers an EMPTY picture.
    """
    deck = _animated_deck(qtbot, 2)
    tile = deck.tile("t0")
    tile.set_panel(QWidget())
    deck.open("t0")
    qtbot.waitUntil(lambda: not deck.isAnimating(), timeout=2000)

    assert not tile._grab_body().isNull(), "an open stage renders a real picture"
    tile._scroll.setGeometry(0, 0, 0, 0)          # the folded body a close passes through
    frame = tile._grab_body()
    assert frame.isNull(), (
        "a card with nothing to render answers an empty picture instead of painting on a null device")


def test_the_add_control_belongs_to_the_rail_only(qtbot):
    """A grid card never shows it: there is no open stage to add it to, and the click already opens exactly it."""
    deck = _animated_deck(qtbot, 3)
    deck.set_animated(False)
    tile = deck.tile("t1")
    assert tile.state() == "grid"
    QApplication.sendEvent(tile, QEvent(QEvent.Type.Enter))
    assert not tile.add_control().isVisible(), "a grid card has no add control, hovered or not"

    deck.open("t0")
    qtbot.wait(20)
    assert tile.add_control().isVisible(), "in the rail the same card shows it while hovered"
    deck.close("t0")
    qtbot.wait(20)
    assert tile.state() == "grid" and not tile.add_control().isVisible(), (
        "back in the grid the control goes with the rail")


def test_several_stages_stack_instead_of_swapping(qtbot):
    """Several stages stack under one another instead of swapping (owner decision 2026-12-07).

    `open(..., exclusive=False)` stacks: each open tile is a full stage, in the order it was opened, one under the
    other; the closed ones keep the rail column. Closing one leaves the rest open and re-stacks them.
    """
    deck = _animated_deck(qtbot, 3)
    deck.set_animated(False)                       # place in one pass: the boxes are what this test is about
    deck.open("t0")
    deck.open("t1", exclusive=False)
    deck.resize(deck.width(), deck.sizeHint().height())
    qtbot.wait(20)

    first, second, third = deck.tile("t0"), deck.tile("t1"), deck.tile("t2")
    assert deck.open_stages() == ["t0", "t1"], "both stages stayed open, in the order they were opened"
    assert first.state() == "open" and second.state() == "open"
    assert third.state() == "mini", "the closed cards keep the rail"
    assert deck.is_open("t0") and deck.is_open("t1") and not deck.is_open("t2")

    rects = deck.target_rects()
    top, bottom = rects["t0"], rects["t1"]
    assert top.top() == 0, "the first stage starts the deck"
    assert bottom.top() > top.bottom(), (
        f"the second stage must sit UNDER the first, got {top.getRect()} then {bottom.getRect()}")
    assert top.width() == bottom.width(), "both stages are the same width - the stage box, not a card"
    assert deck.sizeHint().height() > bottom.bottom(), "the deck is tall enough for both stages"

    # Closing the FIRST one leaves the second open and moves it up to the top of the deck.
    deck.close("t0")
    deck.resize(deck.width(), deck.sizeHint().height())
    qtbot.wait(20)
    assert deck.open_stages() == ["t1"]
    assert second.state() == "open" and first.state() != "open"
    assert deck.target_rects()["t1"].top() == 0, "the remaining stage took the top slot"

    # The default is still a SWAP: a host that wants one card at a time keeps today's behaviour.
    deck.open("t0")
    assert deck.open_stages() == ["t0"], "exclusive is the default"
    assert second.state() != "open"


def test_a_card_closes_itself_not_the_primary(qtbot):
    """The cross on a card closes THAT card - with a stack open, "the primary" was the wrong one.

    Owner decision 2026-12-07: closing always took the top card, not the one the user picked. The button emits
    the tile's own id; the deck used to ignore it and close whatever `_open` pointed at.
    """
    deck = _animated_deck(qtbot, 3)
    deck.set_animated(False)
    deck.open("t0")
    deck.open("t1", exclusive=False)
    assert deck.open_stages() == ["t0", "t1"]

    deck.tile("t0").closed.emit("t0")          # what the cross does
    qtbot.wait(20)
    assert deck.open_stages() == ["t1"], f"closing t0 took the wrong card: {deck.open_stages()}"


def test_a_card_back_from_a_stage_keeps_its_own_picture_slot(qtbot):
    """The picture's travel into the stage header must END with the flight.

    While a tile is the deck's transition, its slot resolvers blend toward the OTHER form's slot. The role outlives
    the flight by one pass, so a card that just came back from a stage kept the header's slot on a 96x88 rail
    card - a small picture inside a big blank card (owner decision 2026-12-07). The settle now ends the role and
    re-places the pictures.
    """
    deck = _animated_deck(qtbot, 2)
    deck.set_animated(False)
    tile = deck.tile("t0")
    slib = QWidget(tile)
    tile.set_face_picture(slib)

    deck.open("t0")
    qtbot.wait(20)
    deck.close("t0")
    qtbot.wait(20)

    assert not tile._flying(), "the closed card is no longer the deck's transition"
    slot = tile.face_picture_rect()
    assert tile._face_picture.geometry() == slot, (
        f"the closed card's picture sits at {tile._face_picture.geometry().getRect()} instead of its own slot "
        f"{slot.getRect()}")
    assert slot != tile.header_picture_rect(), (
        f"the card still points at the HEADER's slot: {slot.getRect()} vs {tile.header_picture_rect().getRect()}")
    assert slot.width() > tile.header_picture_rect().width(), (
        f"a rail card's picture is its plate, not the stage header's slot: {slot.getRect()}")


def test_the_close_targets_the_form_it_lands_in_grid_or_rail(qtbot):
    """Closing to the GRID and closing to the RAIL are different destinations, and the picture must know which.

    Owner, 2026-12-07: sizing was right when a card folded into the rail column ("карточки свопаются") and wrong when
    the LAST card closed, because the travel still aimed at the mini's plate: a square in the middle of the card, while
    a grid card's picture sits above its name strip and is shorter.
    """
    deck = _animated_deck(qtbot, 3)
    deck.set_animated(False)
    tile = deck.tile("t0")

    def travel_end() -> QRect:
        deck._transition_tile = "t0"
        tile.setMorph(0.99)
        end = QRect(tile.header_picture_rect())
        tile.setMorph(1.0)
        return end

    # (a) the only stage closes -> the GRID: the picture lands on the grid slot, name strip included
    deck.open("t0")
    qtbot.wait(20)
    deck.close("t0")
    qtbot.wait(20)
    assert tile.state() == "grid"
    grid_end = travel_end()
    grid_slot = tile._face_parts(tile._box(), 0.0)[0]
    assert abs(grid_end.height() - grid_slot.height()) <= 4, (
        f"a close to the grid must land on the grid slot: {grid_end.getRect()} vs {grid_slot.getRect()}")

    # (b) a close with another stage still open -> the RAIL mini: the picture fills the plate
    deck.open("t0")
    deck.open("t1", exclusive=False)
    qtbot.wait(20)
    deck.close("t0")
    qtbot.wait(20)
    assert tile.state() == "mini"
    rail_end = travel_end()
    rail_slot = tile._face_parts(tile._box(), 1.0)[0]
    assert abs(rail_end.height() - rail_slot.height()) <= 4, (
        f"a close to the rail must fill the mini plate: {rail_end.getRect()} vs {rail_slot.getRect()}")
    # The two destinations are DIFFERENT slots, and the mistake the owner reported is aiming at the wrong one: a grid
    # card's picture is not the mini's plate.
    assert grid_end != rail_end, "a close to the grid and a close to the rail landed on the same slot"
    grid_plate = tile._face_parts(tile._box(), 1.0)[0]
    assert abs(grid_end.height() - grid_plate.height()) > 4 or abs(grid_end.width() - grid_plate.width()) > 4, (
        "the GRID destination must not be the mini's plate (that is the bug the owner saw)")


def test_a_grid_card_shows_one_picture_and_the_stage_header_waits_for_the_open(qapp, qtbot):
    """The stage header's picture must be HIDDEN on a grid card - including the very first time the deck is shown.

    Measured 2026-12-09 (owner: every card showed its artwork AND the stage header's copy of it until a card was
    opened and closed): `_sync_picture_visibility` ran once at build, while the window was not up yet, and its hide
    was gated on `isVisible()` - False for any child of a window that is not up, so `setVisible(False)` never ran and
    Qt showed both pictures the moment the deck appeared. Nothing re-ran the sync until a state flip.
    """
    deck = TileDeck()
    qtbot.addWidget(deck)
    deck.resize(620, 420)
    tile = deck.add_tile("a")
    face, header = QWidget(), QWidget()
    tile.set_face_picture(face)
    tile.set_header_picture(header)
    deck.show()
    qtbot.wait(40)

    assert tile.state() == "grid"
    assert face.isVisible(), "the face is the grid card's picture"
    assert not header.isVisible(), "the stage header's picture belongs to the OPEN card, not to the grid"
    assert header.isHidden(), "hidden by its own flag, so it cannot reappear with the window"

    # The open really shows the header (the pin above is not 'always hidden'): the header takes over at the flight's
    # handover, so wait for the card to arrive rather than for one tick.
    deck.open("a")
    assert tile.state() == "open"
    qtbot.waitUntil(lambda: header.isVisible(), timeout=2000)
    assert header.isVisible(), "the open stage paints its header picture"


def test_the_stage_keeps_one_height_for_panel_tile_and_deck(qapp, qtbot):
    """The deck's empty band and the panel's stale height are one defect: three numbers, one measurement.

    Measured 2026-12-09 (row rve-deck-stage-height-2026-12-05): after an open settled, a row added to the panel left it
    `86` tall against a `109` hint while the tile stayed at its old box - the deck reserved the difference as an empty
    band under the card, and nothing re-synced any of the three. The panel's own LayoutRequest now re-states panel, tile
    and deck from ONE measured hint.
    """
    from sli_ui_toolkit.ui.managers.ui_scale import scaled_px
    from src.ui.widgets.tile_deck.deck import BODY_PAD

    deck = TileDeck()
    qtbot.addWidget(deck)
    deck.resize(650, 400)
    deck.set_stacking(False)
    deck.set_animated(False)          # the offscreen stand has no frame clock: a flight would never settle

    panel = QWidget()
    layout = QVBoxLayout(panel)
    layout.setContentsMargins(0, 0, 0, 0)
    for index in range(4):
        layout.addWidget(QLabel(f"row {index}"))

    tile = deck.add_tile("a")
    tile.set_panel(panel)
    deck.show()
    qtbot.wait(30)
    deck.open("a")
    qtbot.wait(30)

    def expected() -> int:
        return tile.header_height() + panel.sizeHint().height() + 2 * scaled_px(BODY_PAD)

    assert tile.height() == expected(), f"the stage box is not header + panel + padding ({tile.height()} vs {expected()})"
    assert deck.height() == expected(), (
        f"the deck reserves {deck.height() - tile.height()} px of empty band under the stage")

    # the form grows AFTER the settle: all three follow the one measured hint
    layout.addWidget(QLabel("row added after the settle"))
    qtbot.wait(50)
    assert panel.height() == panel.sizeHint().height(), "the panel kept its stale height"
    assert tile.height() == expected(), "the tile kept the old stage box"
    assert deck.height() == expected(), (
        f"the deck kept {deck.height() - expected()} px the panel no longer needs")


def test_the_deck_states_each_picture_slots_corner_radius(qtbot):
    """A preview painting its own corners must cut them at the SLOT's radius, not its default.

    The well behind the picture is rounded to the slot radius (face 16, header 12 design px);
    a preview cutting at 16 in the 12 px header slot leaves a crescent of dark well showing
    inside its arc at the corners.
    """
    deck = _deck(qtbot, count=1)

    class _Pic(QWidget):
        def __init__(self):
            super().__init__()
            self.radii: list[int] = []

        def set_corner_radius(self, px: int) -> None:
            self.radii.append(px)

    face, header = _Pic(), _Pic()
    deck.tile("t0").set_face_picture(face)
    deck.tile("t0").set_header_picture(header)
    assert face.radii == [FACE_PICTURE_RADIUS]
    assert header.radii == [HEADER_PICTURE_RADIUS]


# -- lazy stage chrome: a closed grid is painters, not hidden stage machines -------------------------


def test_closed_tiles_own_no_hidden_chrome(qtbot):
    """Three freshly built closed tiles carry no scroll-area stack, close button or add control.

    Handing a panel over at build time used to create the overlay scroll area immediately, so every card of a grid
    owned a viewport, two custom bars and an edge fade behind its face. The panel now stays with its host until the
    tile opens; nothing about the hidden stack is allocated before then (measured 2026-12-15).
    """
    deck = _deck(qtbot, 3, 900)
    panels: list[QWidget] = []
    for tile in deck.tiles():
        panel = QWidget()
        panels.append(panel)
        tile.set_panel(panel)
    qtbot.wait(10)

    assert len(deck.findChildren(OverlayScrollArea)) == 0, "a closed grid has no scroll-area stack"
    assert not [child for child in deck.findChildren(QWidget)
                if child.objectName().startswith(("deckClose_", "deckAdd_"))], "no hidden control children"
    for tile, panel in zip(deck.tiles(), panels):
        assert tile._scroll is None
        assert tile._close is None
        assert tile._add is None
        assert panel.parent() is None, "the host still owns its panel until the tile opens"


def test_set_panel_hides_a_shown_host_panel_until_the_stage_opens(qtbot):
    """A host handing over an already-visible panel must not leave a stray top-level window behind."""
    deck = _deck(qtbot, 2, 900)
    panel = QWidget()
    panel.show()
    qtbot.wait(10)
    assert panel.isVisible() and panel.isWindow()

    tile = deck.tile("t0")
    tile.set_panel(panel)
    qtbot.wait(10)
    assert not panel.isVisible(), "a detached closed-tile panel must be hidden, not left as a top-level window"

    deck.open("t0")
    qtbot.waitUntil(lambda: not deck.isAnimating(), timeout=3000)
    assert panel.isVisible()
    assert panel.parent() is tile.scroll_area().viewport()


def test_open_attaches_panel_before_first_stage_measure(qtbot):
    """The stage measures the panel after it has a parent, so font/theme inheritance is in the first box."""
    deck = _deck(qtbot, 2, 900)
    tile = deck.tile("t0")
    panel = QWidget()
    tile.set_panel(panel)
    assert panel.parentWidget() is None

    seen_parents: list[QWidget | None] = []
    measure = tile.prepare_stage_measure

    def spy() -> None:
        seen_parents.append(panel.parentWidget())
        measure()

    tile.prepare_stage_measure = spy  # type: ignore[method-assign]
    deck.open("t0")
    qtbot.wait(10)
    assert seen_parents, "opening measured the stage"
    assert seen_parents[0] is tile.scroll_area().viewport(), (
        "the panel must be attached before the first stage measurement")


def test_first_open_builds_and_settles_chrome_and_close_reopen_retains_state(qtbot):
    """The first open builds the chrome in the same pass that settles the stage box; close/reopen reuses it."""
    deck = _deck(qtbot, 3, 900)
    panel = QWidget()
    tile = deck.tile("t1")
    tile.set_panel(panel)
    # Offscreen Qt can hover whichever card the pointer happens to sit over; start from a known idle pointer so the
    # rail's add control is built by the explicit hover below, not by a stray Enter from the platform.
    for other in deck.tiles():
        _reset_hover(other)
    assert tile._scroll is None and tile._close is None

    deck.open("t1")
    qtbot.wait(10)

    scroll, close = tile.scroll_area(), tile._close
    assert isinstance(scroll, OverlayScrollArea) and scroll.parent() is tile
    assert len(deck.findChildren(OverlayScrollArea)) == 1, "only the open tile owns a scroller"
    assert close is not None and close.isVisible()
    assert panel.parent() is scroll.viewport(), "the panel is attached on first open, with the same identity"
    assert scroll.geometry().top() >= tile.header_height(), "the scroller sits under the header, not over the face"
    pad = scaled_px(HEADER_PAD_X)
    assert close.pos() == QPoint(max(pad, tile.width() - close.width() - pad),
                                 max(0, (tile.header_height() - close.height()) // 2)), (
        "the control is placed at the settled stage box before the first paint")

    # A rail card builds its add control only when the rail hover needs it; the control keeps the same signal path.
    rail = deck.tile("t0")
    assert rail._add is None
    QApplication.sendEvent(rail, QEvent(QEvent.Type.Enter))
    add = rail.add_control()
    assert add is not None and add.isVisible() and add.parent() is rail
    assert add.objectName() == "deckAdd_t0"

    deck.close("t1")
    qtbot.wait(10)
    assert not close.isVisible() and tile.state() == "grid"
    assert tile.scroll_area() is scroll and tile.panel() is panel, "close hides the chrome, it does not discard it"
    assert len(deck.findChildren(OverlayScrollArea)) == 1, "closing does not build a second scroller"

    deck.open("t1")
    qtbot.wait(10)
    assert tile._close is close and close.isVisible()
    assert tile.scroll_area() is scroll and panel.parent() is scroll.viewport()
    assert len(deck.findChildren(OverlayScrollArea)) == 1, "reopening reuses the one scroller"
    close.click()
    assert deck.current() is None, "the lazily built control still closes the stage"
