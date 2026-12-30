"""Real-key card navigation contract: GeneralSettingsPage deck through its nested section.

Every assertion drives the real page built by its own ``build()``, the shell's
``ToolbarRowsSection`` over ``page.nav_rows`` + ``page.decorate_navigation`` and the one process-wide
``NavigationManager``, with real ``QTest.keyClick`` events. Offscreen only; the live focus ring and
rail look are left to the supervisor (``LIVE-PROOF WANTED`` in DONE.md).

The contract under test is the single-owner card navigation (RVE NAVIGATION §1/§2.4/§3, toolkit
NAVIGATION §1/§1.1/§18):

* closed grid: Left/Right inside a visual band, Up/Down nearest-x band, page edges yield,
  Home/End first/last tile, arrows never activate a tile;
* opening via Enter/Space focuses the first CONTENT control (never the panel wrapper or close
  chrome);
* open cards are INLINE page content: declared rows are each open stage's close-button header row
  followed by its grouped content rows (``TileDeck.stage_rows`` concatenated in ``open_stages()``
  order), Up/Down walk them and yield at the deck's outer edges to the page rows above/below;
  Up from a card's first content row reaches that card's close button, Down from close enters its
  first content, Right inside a row follows the toolkit default (row edge consumed), Left at a
  row's left edge reaches the nearest visible closed rail mini by vertical geometry, Home/End map
  to the first close of the first open card / last content of the last;
* rail minis are the CLOSED tiles only; Left on a rail mini is consumed, Right enters the nearest
  visible declared row control across ALL open stages by vertical geometry, Up/Down walk the rail
  minis top-to-bottom (yielding at the ends to the page rows above/below); the open tile/panel
  chrome is ordinary focusable controls reached by native Tab/click, and arrows on them use the
  toolkit bootstrap (Down/Right enter first declared row, Up enters last, Left consumed);
* Escape clears the owning open card from a deep panel child, the close/tile/deck or a rail mini
  and restores the opener tile with keyboard focus; Escape from page focus leaves the card open;
* activation keys suppress auto-repeat and a non-repeat Space/Return/Enter emits once;
* declared rows cover every visible enabled focusable deck control except an explicit documented
  chrome list (closed rail minis, open tile header/plate, panel wrapper, stage scroll pane); the
  open-card close button is a declared header row.
"""

from __future__ import annotations

import sys
import types

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")
for _name, _attrs in (("cpuinfo", {"get_cpu_info": lambda *a, **k: {}}),
                      ("pypresence", {"Presence": object})):
    try:  # pragma: no cover - depends on the interpreter
        __import__(_name)
    except ModuleNotFoundError:  # pragma: no cover
        _module = types.ModuleType(_name)
        for _attr, _value in _attrs.items():
            setattr(_module, _attr, _value)
        sys.modules[_name] = _module

from PySide6.QtCore import QEvent, QPoint, QRect, Qt  # noqa: E402
from PySide6.QtGui import QKeyEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QWidget  # noqa: E402

from qt_test_helpers import install_toolkit as _toolkit  # noqa: E402
from qt_test_helpers import settle_rounds_8 as _settle  # noqa: E402
from qt_test_helpers import (nav_cleanup_layers, nav_flat_widgets, nav_layers,  # noqa: E402
                             nav_page_regions, nav_region_rows)


_BUILT_ROOTS: list[QWidget] = []


@pytest.fixture
def nav_cleanup(qapp):
    """Remove only the sections these tests register and close every page root they built."""
    from sli_ui_toolkit.managers import NavigationManager

    manager = NavigationManager.get_instance()
    before = nav_layers(manager)
    yield manager
    # A click in a previous page/test can leave the toolkit's click-realign anchor pending in the shared
    # manager; clear it so the next page's first arrow navigates from its own focus.
    cancel = getattr(manager, "cancel_click_realign", None)
    if callable(cancel):
        cancel()
    nav_cleanup_layers(manager, before)
    while _BUILT_ROOTS:
        root = _BUILT_ROOTS.pop()
        try:
            root.close()
            root.deleteLater()
        except RuntimeError:
            pass
    qapp.processEvents()


def _general(qapp, nav_cleanup):
    """A shown GeneralSettingsPage with its canonical base surface declared."""
    from src.ui.pages.general_settings import GeneralSettingsPage
    from src.ui.text import i18n

    _toolkit(qapp)
    page = GeneralSettingsPage()
    root = page.build()
    i18n.install(root)
    root.resize(900, 1200)
    root.show()
    _settle(qapp, 8)
    page.pipelineDeck.set_animated(False)
    page._section = nav_cleanup.declare_surface(root, page.navigation_regions(), kind="base")
    _settle(qapp, 4)
    page._test_root = root
    _BUILT_ROOTS.append(root)
    return page


# --- helpers -----------------------------------------------------------------------------------


def _focus():
    return QApplication.focusWidget()


def _name(widget: QWidget | None) -> str:
    if widget is None:
        return "<none>"
    return widget.objectName() or type(widget).__name__


def _focus_widget(widget: QWidget, qapp) -> None:
    from sli_ui_toolkit.managers import focus_reason

    widget.setFocus(focus_reason())
    _settle(qapp, 4)
    assert _focus() is widget, f"could not focus {_name(widget)}, actual focus is {_name(_focus())}"


def _press(widget: QWidget, key: int, qapp) -> QWidget:
    """Focus *widget*, send one real key press, settle, and return the actual focus."""
    _focus_widget(widget, qapp)
    QTest.keyClick(_focus(), key)
    _settle(qapp, 6)
    return _focus()


def _rows(deck) -> list[list[QWidget]]:
    rows: list[list[QWidget]] = []
    for row in deck.keyboard_rows():
        members = list(row) if isinstance(row, (list, tuple)) else [row]
        rows.append(members)
    return rows


def _members(rows: list[list[QWidget]]) -> list[QWidget]:
    return [widget for row in rows for widget in row]


def _row_of(rows: list[list[QWidget]], widget: QWidget | None) -> int:
    for index, row in enumerate(rows):
        if any(widget is member for member in row):
            return index
    return -1


def _page_row_index(page, widget: QWidget | None) -> int:
    regions = nav_page_regions(page)
    ids = [item.id for item in regions]
    for region_id in ("page-above", "page-below"):
        if widget is None or region_id not in ids:
            continue
        if any(w is widget or w.isAncestorOf(widget)
               for w in nav_flat_widgets(nav_region_rows(regions, region_id))):
            return ids.index(region_id)
    return -1


def _center_x(widget: QWidget) -> float:
    return float(widget.mapToGlobal(widget.rect().center()).x())


def _nearest(row: list[QWidget], reference: QWidget) -> QWidget:
    reference_x = _center_x(reference)
    return min(row, key=lambda candidate: abs(_center_x(candidate) - reference_x))


def _open_upscale(page, qapp) -> QWidget:
    deck = page.pipelineDeck
    tile = deck.tile("upscale")
    _focus_widget(tile, qapp)
    QTest.keyClick(tile, Qt.Key.Key_Return)
    _settle(qapp, 12)
    assert deck.current() == "upscale", "Return on the focused tile did not open the upscale stage"
    return tile


def _visible_rail(deck) -> list[QWidget]:
    return [tile for tile in deck._rail_tiles() if tile.isVisible() and tile.isEnabled()]


def _deck_rect(widget: QWidget, deck) -> QRect:
    return QRect(widget.mapTo(deck, QPoint(0, 0)), widget.size())


def _vertical_overlap(a: QRect, b: QRect) -> bool:
    return min(a.bottom(), b.bottom()) >= max(a.top(), b.top())


def _spatial_pick(deck, reference: QWidget, candidates: list[QWidget]) -> QWidget:
    ref = _deck_rect(reference, deck)
    rects = [(candidate, _deck_rect(candidate, deck)) for candidate in candidates]
    overlapping = [(candidate, rect) for candidate, rect in rects if _vertical_overlap(ref, rect)]
    pool = overlapping or rects
    return min(
        pool,
        key=lambda pair: (abs(pair[1].center().y() - ref.center().y()), pair[1].top(), pair[1].left()),
    )[0]


def _rail_order(deck) -> list[QWidget]:
    return sorted(_visible_rail(deck),
                  key=lambda mini: (_deck_rect(mini, deck).top(), _deck_rect(mini, deck).left()))


def _nearest_rail(deck, widget: QWidget) -> QWidget | None:
    rail = _visible_rail(deck)
    return _spatial_pick(deck, widget, rail) if rail else None


def _nearest_content(deck, widget: QWidget) -> QWidget | None:
    content = [member for member in _members(_rows(deck))
               if member.isVisible() and member.isEnabled()]
    return _spatial_pick(deck, widget, content) if content else None


def _focusable_widgets(container: QWidget) -> list[QWidget]:
    from sli_ui_toolkit.managers import accepts_keyboard_focus

    return [
        child
        for child in container.findChildren(QWidget)
        if accepts_keyboard_focus(child) and child.isVisible() and child.isEnabled()
    ]


# --- closed grid -------------------------------------------------------------------------------


def test_closed_grid_real_key_walk_edges_home_end_and_no_activation(qapp, nav_cleanup):
    page = _general(qapp, nav_cleanup)
    root = page._test_root
    # 760 px wraps the five cards into 3 + 2 so nearest-x is a real choice between two lower tiles.
    root.resize(760, 1200)
    _settle(qapp, 8)
    deck = page.pipelineDeck

    rows = _rows(deck)
    assert [len(row) for row in rows] == [3, 2], (
        f"expected the closed deck to wrap into 3 + 2 tiles at 760 px, got {[len(r) for r in rows]}")
    upper, lower = rows[0], rows[-1]
    assert upper[0] is deck.tile("interpolate") and lower[-1] is deck.tile("upscale")

    activated: list[str] = []
    opened: list[str] = []
    for tile in deck.tiles():
        tile.activated.connect(activated.append)
    deck.opened.connect(opened.append)

    # Left/Right walk inside the visual row.
    _focus_widget(upper[0], qapp)
    for index in range(1, len(upper)):
        landed = _press(_focus(), Qt.Key.Key_Right, qapp)
        assert landed is upper[index], f"Right landed on {_name(landed)}, expected {_name(upper[index])}"
    for index in range(len(upper) - 2, -1, -1):
        landed = _press(_focus(), Qt.Key.Key_Left, qapp)
        assert landed is upper[index], f"Left landed on {_name(landed)}, expected {_name(upper[index])}"

    # Up/Down land on the nearest-x tile of the adjacent band.
    for index in (0, 2):
        source = upper[index]
        expected = _nearest(lower, source)
        landed = _press(source, Qt.Key.Key_Down, qapp)
        assert landed is expected, (
            f"Down from {_name(source)} landed on {_name(landed)}, expected nearest-x {_name(expected)}")
    landed = _press(lower[1], Qt.Key.Key_Up, qapp)
    assert landed is _nearest(upper, lower[1]), "Up must mirror the nearest-x rule"

    # Home/End are the first/last tile of the grid.
    landed = _press(upper[1], Qt.Key.Key_Home, qapp)
    assert landed is upper[0], "Home lands on the first tile of the grid"
    landed = _press(upper[1], Qt.Key.Key_End, qapp)
    assert landed is lower[-1], "End lands on the last tile of the grid"

    # Top/bottom edges yield to the page rows above/below the deck.
    regions = nav_page_regions(page)
    ids = [item.id for item in regions]
    above_idx, deck_idx, below_idx = ids.index("page-above"), ids.index("deck"), ids.index("page-below")
    assert above_idx < deck_idx < below_idx
    landed = _press(upper[0], Qt.Key.Key_Up, qapp)
    assert not deck.isAncestorOf(landed), "Up at the grid's top edge stayed inside the deck"
    assert _page_row_index(page, landed) == above_idx, (
        f"Up at the grid's top edge landed outside the row above the deck: {_name(landed)}")
    landed = _press(lower[-1], Qt.Key.Key_Down, qapp)
    assert not deck.isAncestorOf(landed), "Down at the grid's bottom edge stayed inside the deck"
    assert _page_row_index(page, landed) == below_idx, (
        f"Down at the grid's bottom edge landed outside the row below the deck: {_name(landed)}")

    assert activated == [], f"an arrow key activated a tile: {activated}"
    assert opened == [], f"an arrow key opened a stage: {opened}"
    assert deck.current() is None, "the closed grid walk must never open a stage"


# --- opening lands on the first content control ------------------------------------------------


def test_enter_and_space_open_and_focus_the_first_content_control(qapp, nav_cleanup):
    page = _general(qapp, nav_cleanup)
    deck = page.pipelineDeck
    tile = deck.tile("upscale")

    for key in (Qt.Key.Key_Return, Qt.Key.Key_Space):
        assert deck.current() is None, "the stage must be closed before the next opening key"
        _focus_widget(tile, qapp)
        QTest.keyClick(tile, key)
        _settle(qapp, 12)
        assert deck.current() == "upscale", f"{key.name} on the focused tile did not open the stage"

        rows = _rows(deck)
        assert rows and rows[0], "the open card declares its close header row"
        close = getattr(tile, "_close", None)
        assert close is not None and rows[0] == [close], "row 0 is the close-button header row"
        assert rows[1] and rows[1][0] is page.upscaleCheckBox, (
            f"the first content row must be the enable switch, got {_name(rows[1][0])}")
        first = rows[1][0]
        assert _focus() is first, (
            f"opening via {key.name} focused {_name(_focus())}, not the first content control")
        assert _focus() is not tile.panel(), "opening focused the panel wrapper"
        assert _focus() is not close, "opening focused the close button row"

        deck.close()
        _settle(qapp, 10)
        assert deck.current() is None


# --- open panel rows, edges and containment ----------------------------------------------------


def test_open_panel_row_walk_edges_yield_to_page_and_row_edges_consume(qapp, nav_cleanup):
    page = _general(qapp, nav_cleanup)
    deck = page.pipelineDeck
    tile = _open_upscale(page, qapp)
    panel = tile.panel()
    close = tile._close
    rows = _rows(deck)
    names = [[_name(w) for w in row] for row in rows]
    assert names == [
        ["deckClose_upscale"],
        ["upscaleCheckBox"],
        ["upscaleModelComboBox"],
        ["selectPytorchCustomModel", "selectNCNNCustomModel"],
        ["upscaleScaleSpinBox"],
        ["qualityPresetComboBox"],
        ["reuseMode"],
    ], f"unexpected upscale panel rows: {names}"
    assert rows[0] == [close], "the open card declares its close button as its header row"
    content = _members(rows[1:])
    content_ids = {id(w) for w in content}
    declared_ids = content_ids | {id(close)}

    # Up/Down walk the declared rows, one band per press, starting from the close header row.
    _focus_widget(rows[0][0], qapp)
    for expected_row in range(1, len(rows)):
        landed = _press(_focus(), Qt.Key.Key_Down, qapp)
        assert _row_of(rows, landed) == expected_row, (
            f"Down from row {expected_row - 1} landed on {_name(landed)} (row {_row_of(rows, landed)})")
        assert id(landed) in declared_ids
        if expected_row:
            assert id(landed) in content_ids and panel.isAncestorOf(landed)

    # Down at the deck's bottom edge yields to the page row below (ordinary ToolbarRowsSection hand-off).
    landed = _press(_focus(), Qt.Key.Key_Down, qapp)
    assert landed is page.addToRenderQueueButton, (
        f"Down at the panel's bottom edge landed on {_name(landed)}, not the page row below")
    assert not deck.isAncestorOf(landed)
    assert deck.current() == "upscale"

    _focus_widget(rows[-1][-1], qapp)
    for expected_row in range(len(rows) - 2, -1, -1):
        landed = _press(_focus(), Qt.Key.Key_Up, qapp)
        assert _row_of(rows, landed) == expected_row, (
            f"Up from row {expected_row + 1} landed on {_name(landed)} (row {_row_of(rows, landed)})")
    # Up from the close row at the deck's top edge yields to the page row above.
    landed = _press(_focus(), Qt.Key.Key_Up, qapp)
    assert landed is page.backendComboBox, (
        f"Up at the panel's top edge landed on {_name(landed)}, not the page row above")
    assert not deck.isAncestorOf(landed)
    assert deck.current() == "upscale"

    # Up from the first content row reaches the card's close button; Down from close returns to content.
    assert _press(rows[1][0], Qt.Key.Key_Up, qapp) is close
    assert _press(close, Qt.Key.Key_Down, qapp) is rows[1][0]

    # Home/End own the stack endpoints: first close of the first open card / last content.
    _focus_widget(rows[3][0], qapp)
    assert _press(_focus(), Qt.Key.Key_Home, qapp) is close, "Home goes to the first close row"
    assert _press(_focus(), Qt.Key.Key_End, qapp) is rows[-1][-1], "End goes to the last content control"

    # Close header row: Left reaches the nearest rail mini, Right consumes at the row edge.
    rail = _visible_rail(deck)
    assert _press(close, Qt.Key.Key_Left, qapp) is _nearest_rail(deck, close)
    assert _press(close, Qt.Key.Key_Right, qapp) is close

    # The custom-model pair is one left/right row; Right edge consumes, Left edge reaches the nearest rail mini.
    pair_row = next(row for row in rows if page.selectPytorchCustomModel in row)
    first, second = pair_row
    pair_index = rows.index(pair_row)
    assert _press(first, Qt.Key.Key_Right, qapp) is second, "Right moves inside the custom-model pair"
    assert _press(_focus(), Qt.Key.Key_Right, qapp) is second, (
        "the pair's right edge must stay in the row")
    expected_rail = _nearest_rail(deck, first)
    assert expected_rail in rail
    assert _press(first, Qt.Key.Key_Left, qapp) is expected_rail, (
        "the pair's left edge must reach the nearest visible rail mini")
    assert _press(second, Qt.Key.Key_Left, qapp) is first, "Left moves back inside the pair"
    assert _press(first, Qt.Key.Key_Down, qapp) is rows[pair_index + 1][0], "Down leaves the pair as one row"
    assert _press(second, Qt.Key.Key_Up, qapp) is rows[pair_index - 1][0], "Up leaves the pair as one row"
    assert _press(rows[1][0], Qt.Key.Key_Left, qapp) is _nearest_rail(deck, rows[1][0]), (
        "Left at the first content row's left edge reaches the nearest rail mini")
    assert _press(rows[1][0], Qt.Key.Key_Right, qapp) is rows[1][0], (
        "Right at a single-control row edge consumes")

    # Every content arrow stays on declared rows or yields at the deck edge to the page row above/below; Left
    # at a row's left edge enters the rail column (never open chrome), Right never leaves rows for the rail.
    rail_ids = {id(mini) for mini in rail}
    leftmost_ids = {id(row[0]) for row in rows[1:]}
    chrome = {id(tile), id(panel)}
    page_edges = {id(page.addToRenderQueueButton), id(page.backendComboBox)}
    for control in content:
        for key in (Qt.Key.Key_Left, Qt.Key.Key_Right, Qt.Key.Key_Up, Qt.Key.Key_Down,
                    Qt.Key.Key_Home, Qt.Key.Key_End):
            landed = _press(control, key, qapp)
            assert id(landed) not in chrome, (
                f"{key.name} from {_name(control)} landed on deck chrome {_name(landed)}")
            if key == Qt.Key.Key_Left:
                if id(control) in leftmost_ids:
                    assert landed is _nearest_rail(deck, control), (
                        f"Left from row-leading {_name(control)} must reach the nearest rail mini, got {_name(landed)}")
                    assert id(landed) in rail_ids
                else:
                    assert id(landed) in content_ids and panel.isAncestorOf(landed), (
                        f"Left from {_name(control)} left content for {_name(landed)}")
            elif key == Qt.Key.Key_Right:
                assert id(landed) in content_ids and panel.isAncestorOf(landed), (
                    f"Right from {_name(control)} left content for {_name(landed)}")
                assert id(landed) not in rail_ids
            elif key in (Qt.Key.Key_Home, Qt.Key.Key_End):
                assert id(landed) in declared_ids, (
                    f"{key.name} from {_name(control)} left declared rows for {_name(landed)}")
            else:
                assert (id(landed) in declared_ids or id(landed) in page_edges), (
                    f"{key.name} from {_name(control)} landed on {_name(landed)}, neither declared row nor page edge")
            if key != Qt.Key.Key_Left:
                assert id(landed) not in rail_ids, (
                    f"{key.name} from {_name(control)} jumped to rail mini {_name(landed)}")


def test_narrow_stacked_custom_model_pair_keeps_its_rows(qapp, nav_cleanup):
    """The stacked narrow pair stays two rows (smallest-leaf tolerance), and folds back to one row."""
    page = _general(qapp, nav_cleanup)
    root = page._test_root
    deck = page.pipelineDeck
    _open_upscale(page, qapp)
    first, second = page.selectPytorchCustomModel, page.selectNCNNCustomModel

    rows = _rows(deck)
    assert _row_of(rows, first) == _row_of(rows, second), "at 900 px the pair is one keyboard row"
    assert _press(first, Qt.Key.Key_Right, qapp) is second, "wide pair Right moves to the second button"
    assert _press(first, Qt.Key.Key_Down, qapp) is page.upscaleScaleSpinBox, "wide pair Down leaves it"

    root.resize(470, 1200)
    _settle(qapp, 12)
    rows = _rows(deck)
    first_row, second_row = _row_of(rows, first), _row_of(rows, second)
    assert first_row >= 0 and second_row >= 0
    assert second_row == first_row + 1, (
        f"the stacked narrow pair must be two adjacent rows, got rows {first_row} and {second_row}")
    assert _press(first, Qt.Key.Key_Down, qapp) is second, (
        "Down on the stacked pair must step to the second button, not skip it")
    assert _press(second, Qt.Key.Key_Up, qapp) is first, "Up mirrors the stacked pair"

    root.resize(900, 1200)
    _settle(qapp, 12)
    rows = _rows(deck)
    assert _row_of(rows, first) == _row_of(rows, second), "after wide resize the pair is one row again"
    assert _press(first, Qt.Key.Key_Right, qapp) is second, "wide reflow restores Right inside the pair"
    assert _press(first, Qt.Key.Key_Down, qapp) is page.upscaleScaleSpinBox, (
        "wide reflow restores Down leaving the pair")


# --- rail minis / close header row / open chrome bootstrap ------------------------------------


def test_rail_minis_route_spatially_and_close_is_a_navigable_row(qapp, nav_cleanup):
    """Rail minis route by geometry; the open-card close button is a normal header row (not chrome)."""
    page = _general(qapp, nav_cleanup)
    deck = page.pipelineDeck
    tile = _open_upscale(page, qapp)
    rows = _rows(deck)
    close = tile._close
    assert rows[0] == [close], "the close button is the stage's header row"
    content = _members(rows)          # close + content controls, in declared row order
    rail = _visible_rail(deck)
    assert [t.tile_id() for t in rail] == ["interpolate", "decompress", "denoise", "deblur"]
    declared_ids = {id(w) for w in content}
    assert not (declared_ids & {id(t) for t in rail}), "rail minis must not be declared rows"
    assert id(tile) not in declared_ids, "the open tile chrome must not be a declared row"
    assert id(tile.panel()) not in declared_ids, "the panel plate must not be a declared row"

    rail_order = _rail_order(deck)
    assert rail_order == rail, "rail minis walk in visual top-to-bottom order"
    top, bottom = rail_order[0], rail_order[-1]
    # Left on a rail mini consumes; Right enters the nearest visible declared row control by vertical geometry.
    assert _press(top, Qt.Key.Key_Left, qapp) is top, "Left on a rail mini is consumed"
    for mini in rail_order:
        expected = _nearest_content(deck, mini)
        assert expected in content
        assert _press(mini, Qt.Key.Key_Right, qapp) is expected, (
            f"Right on {_name(mini)} must enter the nearest declared row control")
        assert _press(mini, Qt.Key.Key_Left, qapp) is mini
    # Up/Down walk the visible rail minis top-to-bottom; the ends hand off to the page rows above/below.
    for upper, lower in zip(rail_order, rail_order[1:]):
        assert _press(upper, Qt.Key.Key_Down, qapp) is lower
        assert _press(lower, Qt.Key.Key_Up, qapp) is upper
    assert _press(top, Qt.Key.Key_Up, qapp) is page.backendComboBox, (
        "Up at the rail top yields to the page row above")
    assert _press(bottom, Qt.Key.Key_Down, qapp) is page.addToRenderQueueButton, (
        "Down at the rail bottom yields to the page row below")
    assert _press(top, Qt.Key.Key_Home, qapp) is close, "Home maps to the first declared row (close)"
    assert _press(top, Qt.Key.Key_End, qapp) is content[-1], "End maps to the last deck content"

    # Close header row: Left -> nearest rail mini, Right consumes, Up yields above, Down enters first content.
    assert _press(close, Qt.Key.Key_Left, qapp) is _nearest_rail(deck, close)
    assert _press(close, Qt.Key.Key_Right, qapp) is close
    assert _press(close, Qt.Key.Key_Down, qapp) is page.upscaleCheckBox
    assert _press(page.upscaleCheckBox, Qt.Key.Key_Up, qapp) is close
    assert _press(close, Qt.Key.Key_Up, qapp) is page.backendComboBox

    # Open tile/panel chrome (not rows) keeps the toolkit bootstrap.
    for chrome in (tile, tile.panel()):
        assert _press(chrome, Qt.Key.Key_Left, qapp) is chrome, (
            f"Left on {_name(chrome)} is consumed")
        assert _press(chrome, Qt.Key.Key_Right, qapp) is close, (
            f"Right on {_name(chrome)} enters the first declared row (close)")
        assert _press(chrome, Qt.Key.Key_Down, qapp) is close
        assert _press(chrome, Qt.Key.Key_Up, qapp) is content[-1]
    assert deck.current() == "upscale" and deck.open_stages() == ["upscale"]


def test_escape_is_panel_scoped_restores_opener_and_chrome_is_tab_only(qapp, nav_cleanup):
    page = _general(qapp, nav_cleanup)
    deck = page.pipelineDeck
    tile = deck.tile("upscale")

    _focus_widget(tile, qapp)
    QTest.keyClick(tile, Qt.Key.Key_Return)
    _settle(qapp, 12)
    assert deck.current() == "upscale"
    assert _focus() is page.upscaleCheckBox

    panel = tile.panel()
    close = getattr(tile, "_close", None)
    assert panel is not None and close is not None
    rows = _rows(deck)
    declared_ids = {id(w) for w in _members(rows)}
    from sli_ui_toolkit.managers import accepts_keyboard_focus

    # The close button is a declared header row (Tab + arrows); the panel plate stays Tab-focusable chrome.
    assert accepts_keyboard_focus(close) and close.isVisible() and close.isEnabled(), (
        "the close control must stay focusable for Tab")
    assert accepts_keyboard_focus(panel) and panel.isVisible() and panel.isEnabled(), (
        "the panel wrapper must stay focusable for Tab")
    assert id(close) in declared_ids and rows[0] == [close], "the close button is the stage's first row"
    assert id(panel) not in declared_ids and id(tile) not in declared_ids
    assert close.focusPolicy() & Qt.FocusPolicy.TabFocus
    assert panel.focusPolicy() & Qt.FocusPolicy.TabFocus

    # Native Tab/Backtab: content -> close -> leaves the open deck into the page -> returns to close -> content.
    _focus_widget(rows[-1][-1], qapp)
    QTest.keyClick(_focus(), Qt.Key.Key_Tab)
    _settle(qapp, 4)
    assert _focus() is close, "Tab from the last content control reaches the native next stop (close)"
    QTest.keyClick(_focus(), Qt.Key.Key_Tab)
    _settle(qapp, 4)
    assert not deck.isAncestorOf(_focus()), "Tab from the close button must leave the open deck for the page"
    QTest.keyClick(_focus(), Qt.Key.Key_Backtab)
    _settle(qapp, 4)
    assert _focus() is close, "Backtab from the page returns to the close button"
    QTest.keyClick(_focus(), Qt.Key.Key_Backtab)
    _settle(qapp, 4)
    assert _focus() is rows[-1][-1], "Backtab from the close button returns to the last content control"

    # Escape outside the panel/deck is somebody else's key and leaves the stage open.
    _focus_widget(page.inputFileText, qapp)
    QTest.keyClick(page.inputFileText, Qt.Key.Key_Escape)
    _settle(qapp, 6)
    assert deck.current() == "upscale", "Escape outside the panel/deck closed the stage"

    # Escape from a deep panel child closes the stage and restores actual focus to the opener tile.
    deep = page.upscaleModelComboBox
    assert panel.isAncestorOf(deep)
    _focus_widget(deep, qapp)
    QTest.keyClick(deep, Qt.Key.Key_Escape)
    _settle(qapp, 10)
    assert deck.current() is None, "Escape from a deep panel child did not close the stage"
    assert _focus() is tile, f"Escape restored focus to {_name(_focus())}, not the opener tile"
    assert tile._keyboard_focus is True, "Escape restores the opener tile with keyboard focus modality"


# --- activation and auto-repeat ----------------------------------------------------------------


def test_activation_auto_repeat_is_suppressed_and_non_repeat_emits_once(qapp, nav_cleanup):
    page = _general(qapp, nav_cleanup)
    deck = page.pipelineDeck
    tile = deck.tile("upscale")
    emitted: list[str] = []
    opened: list[str] = []
    tile.activated.connect(emitted.append)
    deck.opened.connect(opened.append)

    # Auto-repeat on a closed tile is accepted by the tile but must not emit/open anything.
    _focus_widget(tile, qapp)
    for key in (Qt.Key.Key_Space, Qt.Key.Key_Return, Qt.Key.Key_Enter):
        event = QKeyEvent(QEvent.Type.KeyPress, key, Qt.KeyboardModifier.NoModifier, "", True)
        QApplication.sendEvent(tile, event)
        _settle(qapp, 4)
        assert event.isAccepted(), f"auto-repeat {key.name} was not accepted"
        assert emitted == [], f"auto-repeat {key.name} emitted activated: {emitted}"
        assert opened == [] and deck.current() is None, f"auto-repeat {key.name} opened a stage"

    # A non-repeat Space/Return/Enter emits once and opens the stage once.
    for key in (Qt.Key.Key_Space, Qt.Key.Key_Return, Qt.Key.Key_Enter):
        deck.close()
        _settle(qapp, 10)
        assert deck.current() is None
        emitted.clear()
        opened.clear()
        _focus_widget(tile, qapp)
        QTest.keyClick(tile, key)
        _settle(qapp, 12)
        assert emitted == ["upscale"], f"{key.name} emitted {emitted!r}, expected one activation"
        assert opened == ["upscale"], f"{key.name} opened {opened!r}, expected one open"
        assert deck.current() == "upscale", f"{key.name} did not open the stage"

        # An auto-repeat press while the stage is open must not open a second time.
        repeat = QKeyEvent(QEvent.Type.KeyPress, key, Qt.KeyboardModifier.NoModifier, "", True)
        QApplication.sendEvent(tile, repeat)
        _settle(qapp, 4)
        assert opened == ["upscale"] and emitted == ["upscale"], (
            f"auto-repeat {key.name} on the open tile emitted/opened again")


# --- declared rows vs visible enabled focusable controls ---------------------------------------


def test_declared_rows_cover_focusables_with_documented_chrome_exceptions(qapp, nav_cleanup):
    from sli_ui_toolkit.managers import accepts_keyboard_focus

    page = _general(qapp, nav_cleanup)
    deck = page.pipelineDeck

    # Closed: every visible enabled focusable is declared in the grid rows.
    closed_rows = _rows(deck)
    closed_declared = _members(closed_rows)
    closed_focusable = _focusable_widgets(deck)
    assert {id(w) for w in closed_declared} == {id(w) for w in closed_focusable}, (
        "closed deck has focusable controls outside the declared rows: "
        f"{[_name(w) for w in closed_focusable if id(w) not in {id(d) for d in closed_declared}]}")

    # Open: every visible enabled focusable is declared content or one of the documented chrome
    # categories below (and no chrome is declared as a traversal row).
    tile = _open_upscale(page, qapp)
    panel = tile.panel()
    close = tile._close
    scroll = tile.scroll_area()
    rail = [t for t in deck.tiles() if t.tile_id() != "upscale" and t.isVisible() and t.isEnabled()]
    assert panel is not None and close is not None and scroll is not None and len(rail) == 4

    open_rows = _rows(deck)
    declared = _members(open_rows)
    declared_ids = {id(w) for w in declared}
    focusables = _focusable_widgets(deck)
    focusable_ids = {id(w) for w in focusables}
    assert declared_ids <= focusable_ids, (
        "a declared row contains a control that is not visible/enabled/focusable: "
        f"{[_name(w) for w in declared if id(w) not in focusable_ids]}")

    # The open-card close button is a normal navigable header row, not chrome.
    assert id(close) in declared_ids and open_rows[0] == [close], (
        "the open card's close button must be the stage's first declared row")

    # Documented exceptions (RVE NAVIGATION §2.4 / §3; toolkit NAVIGATION §2.3/§18):
    # - closed rail minis: ordinary focusable controls outside the declared rows;
    # - open tile: the card header/plate chrome;
    # - panel wrapper: the surface plate, a Tab-focusable wrapper, never a row;
    # - stage scroll pane: an OverlayScrollArea scroll pane is a Tab stop, never an arrow row.
    documented = {
        "closed rail minis (ordinary focusables outside rows)": rail,
        "open tile header/plate (chrome)": [tile],
        "panel wrapper/plate (Tab-focusable chrome)": [panel],
        "stage scroll pane (OverlayScrollArea, never an arrow row)": [scroll],
    }
    documented_ids: set[int] = set()
    for reason, widgets in documented.items():
        for widget in widgets:
            assert accepts_keyboard_focus(widget) and widget.isVisible() and widget.isEnabled(), (
                f"documented chrome {_name(widget)} ({reason}) is no longer focusable")
            assert id(widget) not in declared_ids, (
                f"chrome {_name(widget)} ({reason}) must not be declared as a traversal row")
            assert id(widget) not in documented_ids, (
                f"chrome {_name(widget)} is listed in two exception categories")
            documented_ids.add(id(widget))

    undeclared_ids = focusable_ids - declared_ids
    assert undeclared_ids == documented_ids, (
        "undeclared focusable deck controls do not match the documented chrome list: "
        f"extra={[_name(w) for w in focusables if id(w) in undeclared_ids - documented_ids]}, "
        f"missing={[_name(w) for w in focusables if id(w) not in undeclared_ids and id(w) in documented_ids]}")
