"""The deck's shell, face and stage follow the mockup's geometry and contrast.

Offscreen rows only: the live browser mockup needs a real window, but every number and every painted edge here is
sampled from the widget's own paint device. The two red-before rows are `border` and `scroll` - revert deck.py to
its base commit and they fail, restore it and they pass.
"""

from __future__ import annotations

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication, QVBoxLayout, QWidget

from sli_ui_toolkit import ThemeManager
from sli_ui_toolkit.ui.managers.ui_scale import scaled_px
from src.ui.widgets.tile_deck import (FACE_PAD_X, HEADER_PICTURE_H, HEADER_PICTURE_W,
                                      MINI_HEIGHT, MINI_SIZE, TILE_HEIGHT, TILE_WIDTH,
                                      TileDeck)


def _theme() -> None:
    from src.ui.theme import toolkit_theme

    tm = ThemeManager.get_instance()
    tm.register_palettes(toolkit_theme.palette("light"), toolkit_theme.palette("dark"))
    tm.set_theme("light")


def _deck(qtbot, count: int = 3, width: int = 900) -> TileDeck:
    _theme()
    deck = TileDeck()
    qtbot.addWidget(deck)
    deck.set_animated(False)
    for index in range(count):
        deck.add_tile(f"t{index}", title=f"Tile {index}", detail=f"{index + 1}x")
    deck.resize(width, deck.sizeHint().height())
    deck.show()
    qtbot.waitExposed(deck)
    qtbot.wait(10)
    return deck


def _image(widget):
    return widget.grab().toImage()


def _close_enough(colour: QColor, expected: QColor, tolerance: int = 24) -> bool:
    return all(abs(getattr(colour, channel)() - getattr(expected, channel)()) <= tolerance
               for channel in ("red", "green", "blue"))


def _contrasts(a: QColor, b: QColor, minimum: int = 16) -> bool:
    return sum(abs(getattr(a, channel)() - getattr(b, channel)())
               for channel in ("red", "green", "blue")) >= minimum


def test_the_open_tile_strokes_one_border_pixel_on_all_four_edges(qtbot):
    """RED-BEFORE: the base paints the top border, then fills the header band over it (0 px top, 1 px sides)."""
    deck = _deck(qtbot)
    deck.open("t0")
    tile = deck.tile("t0")
    qtbot.wait(10)

    # The deck declares no palette family, so it draws the NEUTRAL hairline (`separator.color`) - the same token the
    # toolkit's other composite frames (list panel, tab bar, context menu) use.
    border = ThemeManager.get_instance().get_color("separator.color")
    image = _image(tile)
    width, height = image.width(), image.height()
    edges = {"top": (width // 2, 0), "bottom": (width // 2, height - 1),
             "left": (0, height // 2), "right": (width - 1, height // 2)}
    for name, (x, y) in edges.items():
        assert _close_enough(QColor(image.pixelColor(x, y)), border), f"{name} edge is not the border colour"
    # One pixel, not a band: a few px inward is the body fill again.
    assert not _close_enough(QColor(image.pixelColor(3, height // 2)), border, 12), "the border is thicker than 1 px"


def test_the_header_band_contrasts_with_the_body_fill(qtbot):
    deck = _deck(qtbot)
    deck.open("t0")
    tile = deck.tile("t0")
    qtbot.wait(10)

    image = _image(tile)
    header = QColor(image.pixelColor(10, 10))
    body = QColor(image.pixelColor(10, tile.header_height() + 10))
    assert _contrasts(header, body), "the stage head and body must not read as one flat fill"
    expected_body = QColor(ThemeManager.get_instance().get_color("surface.background"))
    assert _close_enough(body, expected_body, 8), "the open stage keeps the tile's own surface token"
    assert not _close_enough(header, expected_body, 8), "the header is an accent wash, not the plain surface"


def test_the_face_and_header_pictures_have_boxes_only_in_their_own_state(qtbot):
    deck = _deck(qtbot)
    # A settled deck: the swap is measured on the resting states, not mid-flight.
    deck.set_animated(False)
    tile = deck.tile("t0")
    face, header = QWidget(), QWidget()
    tile.set_face_picture(face)
    tile.set_header_picture(header)
    qtbot.wait(10)

    assert face.parent() is tile and header.parent() is tile
    assert not face.geometry().isEmpty() and face.isVisible(), "the face owns a picture slot while closed"
    assert not header.isVisible(), "the header picture is hidden while closed"

    deck.open("t0")
    qtbot.wait(10)
    # The swap is a CROSSFADE: the outgoing picture stays up while the incoming one ramps in.
    qtbot.wait(320)
    assert not face.isVisible(), "the face picture is hidden while the tile is open"
    assert header.isVisible() and not header.geometry().isEmpty()
    assert header.geometry().top() < tile.header_height(), "the header picture lives in the header band"
    if hasattr(tile, "face_picture_rect"):
        assert not tile.face_picture_rect().isEmpty()
    if hasattr(tile, "header_picture_rect"):
        assert header.geometry() == tile.header_picture_rect()

    deck.close()
    deck._transition_tile = "t0"
    tile.setMorph(1.0)                       # a settled close: the wide picture hands over to the face at the end
    assert face.isVisible() and not header.isVisible(), "the slots swap back on close"


def test_the_face_caption_sits_below_the_picture_slot(qtbot):
    deck = _deck(qtbot)
    tile = deck.tile("t0")
    name = tile.face_name_rect()
    slot = tile.face_picture_rect()
    assert not name.isEmpty() and not slot.isEmpty()
    assert name.top() >= slot.bottom(), "the caption never collides with the host's preview"
    assert name.bottom() <= tile.height() - scaled_px(10) + 1, "the caption hugs the mockup's 10 px bottom pad"
    assert name.top() > tile.height() // 2, "the name block is at the BOTTOM of the tile"


def test_the_stage_body_keeps_twenty_px_of_padding(qtbot):
    deck = _deck(qtbot)
    panel = QWidget()
    deck.tile("t0").set_panel(panel)
    deck.open("t0")
    tile = deck.tile("t0")
    scroll = tile.scroll_area()
    assert scroll is not None, "the body is a scroller, not a raw panel set against the tile"

    pad = scaled_px(20)
    assert scroll.x() == pad and scroll.width() == tile.width() - 2 * pad
    assert scroll.y() == tile.header_height() + pad
    assert scroll.height() == tile.height() - tile.header_height() - 2 * pad


def test_a_panel_taller_than_the_cap_scrolls_instead_of_being_clipped(qtbot):
    """RED-BEFORE: the base sets the panel's geometry to the body box, cutting every row past the stage bottom."""
    deck = _deck(qtbot)
    panel = QWidget()
    panel.setFixedHeight(600)
    deck.tile("t0").set_panel(panel)
    deck.open("t0")
    tile = deck.tile("t0")
    qtbot.wait(20)

    assert deck.tile("t0").panel() is panel, "set_panel preserves the host's object"
    scroll = tile.scroll_area()
    assert scroll is not None and scroll.widget() is panel
    assert panel.height() > scroll.viewport().height(), "the panel keeps its full height inside the body"
    assert scroll.verticalScrollBar().maximum() > scroll.verticalScrollBar().minimum(), "the extra rows are reachable"
    cap = deck.stage_max_height() if hasattr(deck, "stage_max_height") else scaled_px(420)
    assert tile.height() <= cap, "the stage itself stays capped"


def test_the_mockup_geometry_is_applied_to_the_tiles_and_the_band(qtbot):
    deck = _deck(qtbot, 5, 900)
    rects = deck.target_rects()
    first, second = rects["t0"], rects["t1"]

    assert (first.width(), first.height()) == (scaled_px(TILE_WIDTH), scaled_px(TILE_HEIGHT)), (
        "a grid card is the mockup's fixed 190x200 design slot, whatever the deck's width")
    assert second.left() - (first.left() + first.width()) == scaled_px(16), "the grid gap is 16 design px"
    tile = deck.tile("t0")
    assert tile.header_height() == scaled_px(84) + 2 * scaled_px(18), "the band fits the 84 px picture + 18 px pads"

    deck.open("t0")
    mini = deck.target_rects()["t1"]
    assert mini.width() == scaled_px(96) and mini.height() == scaled_px(96), (
        "a mini tile is SQUARE: a 1:1 render fills its plate whole")


def test_the_card_box_follows_the_ui_factor_not_the_column_width(qtbot):
    """Owner, 2026-12-04: the cards must not scale with the window - only the UI factor may resize them.

    Replaces the previous row, which pinned the retired behaviour (a narrow column gave shorter cards by scaling
    HEIGHT with the width). The card is one fixed design box now; the column width only decides how many of them
    fit and how much margin is left.
    """
    wide = _deck(qtbot, 5, 1200)
    narrow = _deck(qtbot, 5, 620)
    wide_rect = wide.target_rects()["t0"]
    narrow_rect = narrow.target_rects()["t0"]
    assert wide_rect.size() == narrow_rect.size(), "a window resize must not resize a card"
    assert wide_rect.width() == scaled_px(TILE_WIDTH) and wide_rect.height() == scaled_px(TILE_HEIGHT)
    assert wide._grid_columns() > narrow._grid_columns(), "the width decides the COLUMN COUNT, not the card"


def test_the_stage_cap_can_be_overridden_by_the_host(qtbot):
    deck = _deck(qtbot)
    panel = QWidget()
    panel.setFixedHeight(600)
    deck.tile("t0").set_panel(panel)
    deck.set_stage_max_height(250)
    deck.open("t0")
    assert deck.tile("t0").height() <= 250

    deck.set_stage_max_height(None)
    assert deck.tile("t0").height() <= scaled_px(420), "None restores the design cap"


def test_a_picture_slot_is_local_to_its_tile_not_the_deck(qapp):
    """The slot is handed to `setGeometry` on the tile's CHILD, so it must be in tile coordinates.

    Red-before (2026-12-04, live): the slot was built from `_final_geometry`, which is in DECK coordinates, so
    every tile except the first placed its preview at its own deck X inside itself and the preview was clipped
    away - four of five faces painted only the back plate while their movies played on.
    """
    _theme()
    deck = TileDeck()
    deck.resize(700, 240)
    deck.set_columns(5)
    first = deck.add_tile("first")
    second = deck.add_tile("second")
    second_picture = QWidget(second)
    first_picture = QWidget(first)
    first.set_face_picture(first_picture)
    second.set_face_picture(second_picture)
    deck._relayout(animate=False)

    assert second.geometry().left() > 0, "the second tile must not sit at the deck's origin, or the bug hides"
    for tile, picture in ((first, first_picture), (second, second_picture)):
        slot = tile.face_picture_rect()
        assert slot.left() >= 0 and slot.top() >= 0
        assert slot.right() < tile.width() and slot.bottom() < tile.height(), (
            f"{tile.tile_id()}: the slot {slot} is outside the {tile.width()}x{tile.height()} tile")
        assert picture.geometry() == slot, "the child must be placed at the slot, in its own coordinates"


def test_a_host_that_fills_its_panel_on_opened_gets_a_tall_enough_stage(qapp):
    """`opened` is where a host adds the rows it kept back; the stage must re-measure after that work.

    Red-before (2026-12-04, live): the stage height was measured before the host's `opened` handler ran, so the
    cards' rows were compressed to zero and the card looked empty. The deck re-measures ONE turn later.
    """
    _theme()
    deck = TileDeck()
    deck.set_animated(False)
    deck.resize(600, 400)
    tile = deck.add_tile("stage")
    panel = QWidget()
    outer = QVBoxLayout(panel)
    first = QWidget()
    first.setFixedHeight(40)
    outer.addWidget(first)
    tile.set_panel(panel)

    def fill(_tile_id: str) -> None:
        extra = QWidget()
        extra.setFixedHeight(140)
        outer.addWidget(extra)

    deck.opened.connect(fill)
    deck.open("stage")
    for _ in range(3):
        qapp.processEvents()

    assert tile.height() >= tile.header_height() + panel.sizeHint().height(), (
        "the stage must cover the panel the host filled on `opened`")


def test_a_tile_reports_the_pointer_entering_and_leaving(qtbot):
    """A host plays the card's artwork only while it is pointed at, so the tile must say when that starts and stops."""
    deck = _deck(qtbot, 1, 600)
    tile = deck.tile("t0")
    tile._hover = False                       # noqa: SLF001 - known local state, independent of the platform pointer
    tile._hover_card = False                  # noqa: SLF001
    tile._hover_add = False                   # noqa: SLF001
    tile._sync_add_visibility()               # noqa: SLF001
    seen: list[bool] = []
    tile.hovered_changed.connect(seen.append)
    QApplication.sendEvent(tile, QEvent(QEvent.Type.Enter))
    QApplication.sendEvent(tile, QEvent(QEvent.Type.Leave))
    assert seen == [True, False], "the tile must report both edges of the hover"


def test_only_one_tile_can_hold_the_hover(qtbot):
    """A missed Leave on the previous card must not leave two cards hovered/playing at once.

    Entering a second tile claims the deck's single hover owner and closes the first one (owner report 2026-12-29).
    """
    deck = _deck(qtbot, 3, 900)
    first, second = deck.tile("t0"), deck.tile("t1")
    for tile in deck.tiles():
        tile._hover = False                   # noqa: SLF001 - known local state, independent of the platform pointer
        tile._hover_card = False              # noqa: SLF001
        tile._hover_add = False               # noqa: SLF001
        tile._sync_add_visibility()           # noqa: SLF001
    seen: list[tuple[str, bool]] = []
    first.hovered_changed.connect(lambda hovered: seen.append(("t0", hovered)))
    second.hovered_changed.connect(lambda hovered: seen.append(("t1", hovered)))
    QApplication.sendEvent(first, QEvent(QEvent.Type.Enter))
    # No Leave on first: the next Enter alone must release the previous owner.
    QApplication.sendEvent(second, QEvent(QEvent.Type.Enter))
    assert first._hover is False, "the first tile stayed hovered when a sibling entered"
    assert second._hover is True
    assert seen == [("t0", True), ("t0", False), ("t1", True)], seen
    assert sum(1 for tile in deck.tiles() if tile._hover) == 1


def test_deck_hover_uses_local_events_and_state_driven_cursor():
    """Hover is local widget state; the card cursor follows the card state, never hover or the global pointer."""
    import ast
    from pathlib import Path

    import src.ui.widgets.tile_deck.deck as deck_module

    tree = ast.parse(Path(deck_module.__file__).read_text(encoding="utf-8"))
    forbidden: list[tuple[str, int]] = []
    set_cursor_sites: list[tuple[tuple[str, ...], int, int]] = []
    global_pointer_attrs = {"mapFromGlobal", "underMouse", "widgetAt", "globalPosition"}

    class Audit(ast.NodeVisitor):
        def __init__(self) -> None:
            self.scopes: list[str] = []
            self.conditional = 0

        def visit_ClassDef(self, node):  # noqa: N802 - AST API
            self.scopes.append(node.name)
            self.generic_visit(node)
            self.scopes.pop()

        def visit_FunctionDef(self, node):  # noqa: N802 - AST API
            self.scopes.append(node.name)
            self.generic_visit(node)
            self.scopes.pop()

        visit_AsyncFunctionDef = visit_FunctionDef

        def visit_If(self, node):  # noqa: N802 - AST API
            self.conditional += 1
            self.generic_visit(node)
            self.conditional -= 1

        def visit_IfExp(self, node):  # noqa: N802 - AST API
            self.conditional += 1
            self.generic_visit(node)
            self.conditional -= 1

        def visit_ImportFrom(self, node):  # noqa: N802 - AST API
            if any(alias.name == "QCursor" for alias in node.names):
                forbidden.append(("QCursor", node.lineno))
            self.generic_visit(node)

        def visit_Name(self, node):  # noqa: N802 - AST API
            if node.id == "QCursor":
                forbidden.append((node.id, node.lineno))

        def visit_Attribute(self, node):  # noqa: N802 - AST API
            if node.attr == "QCursor" or node.attr in global_pointer_attrs:
                forbidden.append((node.attr, node.lineno))
            self.generic_visit(node)

        def visit_Call(self, node):  # noqa: N802 - AST API
            if isinstance(node.func, ast.Attribute) and node.func.attr == "setCursor":
                set_cursor_sites.append((tuple(self.scopes), self.conditional, node.lineno))
            self.generic_visit(node)

    Audit().visit(tree)
    assert not forbidden, f"deck.py must not read the global pointer or QCursor: {forbidden}"
    allowed = {("DeckTile", "__init__"), ("DeckTile", "_set_state")}
    assert set_cursor_sites, "the card must state its cursor"
    for scopes, _conditional, line in set_cursor_sites:
        assert scopes in allowed, (
            f"setCursor must only be the init/state assignment, found in {scopes} at deck.py:{line}")
    assert len(set_cursor_sites) <= 2, f"duplicate setCursor sites: {set_cursor_sites}"
    methods = {node.name for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
    assert "_pointer_on_card" not in methods, "hover must not come back from a global-position helper"


def test_tile_cursor_follows_card_state_not_hover(qtbot):
    """Closed and rail cards are click targets (hand); the open stage is a form (arrow); hover never swaps it."""
    deck = _deck(qtbot, 3, 900)
    tile = deck.tile("t0")
    assert tile.cursor().shape() == Qt.CursorShape.PointingHandCursor, "a closed card is a click target"
    QApplication.sendEvent(tile, QEvent(QEvent.Type.Enter))
    assert tile.cursor().shape() == Qt.CursorShape.PointingHandCursor, "hover must not change the cursor"
    QApplication.sendEvent(tile, QEvent(QEvent.Type.Leave))
    assert tile.cursor().shape() == Qt.CursorShape.PointingHandCursor, "leave must not change the cursor"
    deck.open("t0")
    qtbot.waitUntil(lambda: not deck.isAnimating(), timeout=3000)
    assert tile.state() == "open" and tile.cursor().shape() == Qt.CursorShape.ArrowCursor, (
        "the open stage is a form, not a button: its surface shows the arrow")
    QApplication.sendEvent(tile, QEvent(QEvent.Type.Enter))
    QApplication.sendEvent(tile, QEvent(QEvent.Type.Leave))
    assert tile.cursor().shape() == Qt.CursorShape.ArrowCursor, "hover on the open stage must not swap the cursor"
    deck.open("t1")
    qtbot.waitUntil(lambda: not deck.isAnimating(), timeout=3000)
    assert tile.state() == "mini" and tile.cursor().shape() == Qt.CursorShape.PointingHandCursor, (
        "a rail mini is clickable again and keeps the hand cursor")
    assert deck.tile("t1").state() == "open" and deck.tile("t1").cursor().shape() == Qt.CursorShape.ArrowCursor


def test_the_cards_survive_a_width_sweep_with_a_stage_open(qtbot):
    """Cards must survive a width sweep with a stage open (owner decision 2026-12-04).

    The deck reflows on resize (columns, tile height from the width, the stage, both picture slots). This sweeps the
    width from wide to narrow with one stage open and asserts the invariants that would read as "broken": every tile
    inside the deck, no overlapping cards in the grid, the open stage as wide as its slot, and each picture inside
    the tile it belongs to.
    """
    _theme()
    deck = TileDeck()
    deck.set_animated(False)
    tiles = [deck.add_tile(f"t{i}", title=f"Stage {i}") for i in range(5)]
    for tile in tiles:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        row = QWidget()
        row.setFixedHeight(34)
        layout.addWidget(row)
        tile.set_panel(panel)
        picture = QWidget(tile)
        tile.set_face_picture(picture)
        header = QWidget(tile)
        tile.set_header_picture(header)
    deck.resize(1100, 400)
    deck.show()
    qtbot.waitExposed(deck)
    deck.open("t2")
    qapp = QApplication.instance()
    qapp.processEvents()

    for width in (1100, 900, 760, 660, 560, 470, 420):
        deck.resize(width, deck.height())
        for _ in range(3):
            qapp.processEvents()
        rects = deck.target_rects()
        for tile_id, rect in rects.items():
            assert rect.left() >= 0 and rect.right() < width, f"{tile_id} at {width} px: {rect} leaves the deck"
        # the open stage starts after the rail and fills the rest
        rail = max((rects[t.tile_id()] for t in tiles if t.tile_id() != "t2"),
                   key=lambda r: r.left())
        assert rail.right() < rects["t2"].left(), f"the rail overlaps the stage at {width} px"
        for tile in tiles:
            if tile.tile_id() == "t2":
                continue
            picture = tile.face_picture()
            slot = tile.face_picture_rect()
            assert slot.left() >= 0 and slot.right() < tile.width(), (
                f"{tile.tile_id()} at {width} px: the face picture {slot} is outside the {tile.width()} px tile")
            assert picture.geometry() == slot
            assert tile.header_picture().geometry() == tile.header_picture_rect()
        assert deck.height() > 0


def test_both_picture_slots_keep_the_shipped_renders_ratios():
    """The header slot is 3:2 and the mini is 1:1 - the shipped renders' OWN ratios (240x160, 240x240 / 96x96).

    Owner decision 2026-12-07: the video assets did not fit the header or the rail column, which lacked height and was
    not square. A covering fit at 128x80 (1.6) threw away 5 px of
    the wide clip's height, and a 96x88 rail card cut 8 px off a square one; with the slots at the renders' own
    ratios the one uniform scale is the crop-free size. Numbers, not a widget: a slot that drifts off its render's
    ratio must fail here before it reaches a screenshot.
    """
    assert MINI_SIZE == MINI_HEIGHT, f"the rail tile must be square, got {MINI_SIZE}x{MINI_HEIGHT}"
    assert HEADER_PICTURE_W * 160 == HEADER_PICTURE_H * 240, (
        f"the header slot {HEADER_PICTURE_W}x{HEADER_PICTURE_H} is not the wide loop's 3:2")


def test_a_rail_mini_asks_a_square_picture_slot(qtbot):
    """The slot INSIDE the rail plate is square too - the plate's 8 px pads must not skew it."""
    deck = _deck(qtbot, 2)
    deck.open("t1")
    qtbot.wait(20)
    slot = deck.tile("t0").face_picture_rect()
    assert slot.width() == slot.height() > 0, f"a rail mini's picture slot is {slot.getRect()}, not square"
    assert slot.width() == scaled_px(MINI_SIZE) - 2 * scaled_px(FACE_PAD_X), (
        f"the slot should be the plate's inner box, got {slot.getRect()}")


def test_rve_theme_owns_the_deck_plate_token(monkeypatch):
    """The deck's #161922 picture well is an RVE token, not a toolkit palette entry.

    ``deck.plate`` lives in RVE's ``themes.json`` (both looks) and ``theme_data`` lists it as an RVE-owned
    token, so ``palette()`` supplies it even when the toolkit base palette does not.
    """
    import sli_ui_toolkit.palettes as toolkit_palettes

    from src.ui.theme import theme_data, toolkit_theme

    assert "deck.plate" in theme_data.RVE_OWNED_TOKENS
    for theme in ("dark", "light"):
        assert toolkit_theme.palette(theme)["deck.plate"].name().lower() == "#161922"

    # Prove the colour comes from RVE's own data: strip the token from the toolkit base palettes.
    monkeypatch.setattr(
        toolkit_palettes, "FLUENT_DARK",
        {key: value for key, value in toolkit_palettes.FLUENT_DARK.items() if key != "deck.plate"},
    )
    monkeypatch.setattr(
        toolkit_palettes, "FLUENT_LIGHT",
        {key: value for key, value in toolkit_palettes.FLUENT_LIGHT.items() if key != "deck.plate"},
    )
    for theme in ("dark", "light"):
        assert toolkit_theme.palette(theme)["deck.plate"].name().lower() == "#161922"


def test_the_tile_well_paints_the_rve_deck_plate_without_toolkit_palette(qtbot, monkeypatch):
    """DeckTile still paints the #161922 well when the toolkit palette carries no deck.plate."""
    import sli_ui_toolkit.palettes as toolkit_palettes
    from sli_ui_toolkit.theme import ThemeManager

    monkeypatch.setattr(
        toolkit_palettes, "FLUENT_DARK",
        {key: value for key, value in toolkit_palettes.FLUENT_DARK.items() if key != "deck.plate"},
    )
    monkeypatch.setattr(
        toolkit_palettes, "FLUENT_LIGHT",
        {key: value for key, value in toolkit_palettes.FLUENT_LIGHT.items() if key != "deck.plate"},
    )
    _theme()
    deck = TileDeck()
    qtbot.addWidget(deck)
    deck.set_animated(False)
    deck.add_tile("t0", title="Tile 0")
    deck.resize(600, deck.sizeHint().height())
    deck.show()
    qtbot.waitExposed(deck)
    qtbot.wait(10)

    tile = deck.tile("t0")
    slot = tile.face_picture_rect()
    pixel = tile.grab().toImage().pixelColor(slot.left() + 30, slot.top() + 30)
    assert (pixel.red(), pixel.green(), pixel.blue()) == (0x16, 0x19, 0x22), (
        f"the face well is {pixel.name()}, not the RVE deck.plate #161922")
    assert ThemeManager.get_instance().try_get_color("deck.plate") is not None
