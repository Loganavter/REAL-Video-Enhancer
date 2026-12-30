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
* open card is ONE keyboard surface: content rows keep row walk and Left/Right within a row
  (including the narrow/wide custom-model pair), first/last content Up/Down consume, Left at a
  row's left edge enters the rail cursor, Right at a row's right edge stays; panel arrows never reach
  the page;
* rail axis (the rail column sits LEFT of the open card): reachable by Left from a content row's
  left edge, Up/Down walk visible rail minis and consume at the ends, Right enters the open card's
  first control, Left stays on the rail, Left from the header/plate returns to the rail cursor,
  Home/End go to rail endpoints;
* Escape comes from a deep panel child or the rail, restores the opener tile with keyboard focus,
  and is panel-scoped; Tab/Backtab cycle inside the open card + rail (content -> close -> rail)
  and the panel wrapper is not a traversal row;
* activation keys suppress auto-repeat and a non-repeat Space/Return/Enter emits once;
* declared rows cover every visible enabled focusable deck control except an explicit documented
  chrome list (rail minis, open header/plate, panel wrapper, close chrome, stage scroll pane).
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

from PySide6.QtCore import QEvent, Qt  # noqa: E402
from PySide6.QtGui import QKeyEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QWidget  # noqa: E402

from qt_test_helpers import install_toolkit as _toolkit  # noqa: E402
from qt_test_helpers import settle_rounds_8 as _settle  # noqa: E402


_BUILT_ROOTS: list[QWidget] = []


@pytest.fixture
def nav_cleanup(qapp):
    """Remove only the sections these tests register and close every page root they built."""
    from sli_ui_toolkit.managers import NavigationManager

    manager = NavigationManager.get_instance()
    before = [owner for owner, _ in manager._sections]
    yield manager
    for owner, _ in list(manager._sections):
        if owner not in before:
            manager.unregister(owner)
    while _BUILT_ROOTS:
        root = _BUILT_ROOTS.pop()
        try:
            root.close()
            root.deleteLater()
        except RuntimeError:
            pass
    qapp.processEvents()


def _general(qapp, nav_cleanup):
    """A shown, registered GeneralSettingsPage exactly as the shell wires it."""
    from sli_ui_toolkit.managers import ToolbarRowsSection

    from src.ui.pages.general_settings import GeneralSettingsPage
    from src.ui.text import i18n

    _toolkit(qapp)
    page = GeneralSettingsPage()
    root = page.build()
    i18n.install(root)
    root.resize(900, 1200)
    root.show()
    _settle(qapp, 8)
    section = ToolbarRowsSection(page.nav_rows, tag="cards-general")
    page.decorate_navigation(section)
    nav_cleanup.register(root, section)
    _settle(qapp, 4)
    page._section = section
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
    for row in deck.nav_rows():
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
    rows = [row for row in page.nav_rows() if row is not None and row.isVisible()]
    for index, row in enumerate(rows):
        if widget is row or (widget is not None and row.isAncestorOf(widget)):
            return index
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
    deck_row = _page_row_index(page, deck)
    assert deck_row >= 1, "the general page must declare rows above the deck"
    landed = _press(upper[0], Qt.Key.Key_Up, qapp)
    assert not deck.isAncestorOf(landed), "Up at the grid's top edge stayed inside the deck"
    assert 0 <= _page_row_index(page, landed) < deck_row, (
        f"Up at the grid's top edge landed outside the row above the deck: {_name(landed)}")
    landed = _press(lower[-1], Qt.Key.Key_Down, qapp)
    assert not deck.isAncestorOf(landed), "Down at the grid's bottom edge stayed inside the deck"
    assert _page_row_index(page, landed) > deck_row, (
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
        assert rows and rows[0], "the open card declares no content rows"
        first = rows[0][0]
        assert first is page.upscaleCheckBox, (
            f"the first content row must be the enable switch, got {_name(first)}")
        assert _focus() is first, (
            f"opening via {key.name} focused {_name(_focus())}, not the first content control")
        assert _focus() is not tile.panel(), "opening focused the panel wrapper"
        close = getattr(tile, "_close", None)
        assert close is not None and _focus() is not close, "opening focused the close chrome"

        deck.close()
        _settle(qapp, 10)
        assert deck.current() is None


# --- open panel rows, edges and containment ----------------------------------------------------


def test_open_panel_row_walk_edges_containment_and_never_into_tiles(qapp, nav_cleanup):
    page = _general(qapp, nav_cleanup)
    deck = page.pipelineDeck
    tile = _open_upscale(page, qapp)
    panel = tile.panel()
    rows = _rows(deck)
    names = [[_name(w) for w in row] for row in rows]
    assert names == [
        ["upscaleCheckBox"],
        ["upscaleModelComboBox"],
        ["selectPytorchCustomModel", "selectNCNNCustomModel"],
        ["upscaleScaleSpinBox"],
        ["qualityPresetComboBox"],
        ["reuseMode"],
    ], f"unexpected upscale panel rows: {names}"
    content = _members(rows)
    content_ids = {id(w) for w in content}

    # Up/Down walk the declared rows, one band per press.
    _focus_widget(rows[0][0], qapp)
    for expected_row in range(1, len(rows)):
        landed = _press(_focus(), Qt.Key.Key_Down, qapp)
        assert _row_of(rows, landed) == expected_row, (
            f"Down from row {expected_row - 1} landed on {_name(landed)} (row {_row_of(rows, landed)})")
        assert id(landed) in content_ids and panel.isAncestorOf(landed)
    # The open card is ONE keyboard surface: first/last content rows consume Up/Down (never the page).
    landed = _press(_focus(), Qt.Key.Key_Down, qapp)
    assert landed is rows[-1][-1], "Down at the panel's bottom edge must stay on the last content control"
    assert deck.isAncestorOf(landed) and panel.isAncestorOf(landed)

    _focus_widget(rows[-1][-1], qapp)
    for expected_row in range(len(rows) - 2, -1, -1):
        landed = _press(_focus(), Qt.Key.Key_Up, qapp)
        assert _row_of(rows, landed) == expected_row, (
            f"Up from row {expected_row + 1} landed on {_name(landed)} (row {_row_of(rows, landed)})")
    landed = _press(_focus(), Qt.Key.Key_Up, qapp)
    assert landed is rows[0][0], "Up at the panel's top edge must stay on the first content control"
    assert deck.isAncestorOf(landed) and panel.isAncestorOf(landed)

    # Home/End own the panel's content endpoints.
    _focus_widget(rows[3][0], qapp)
    assert _press(_focus(), Qt.Key.Key_Home, qapp) is rows[0][0], "Home goes to the first content control"
    assert _press(_focus(), Qt.Key.Key_End, qapp) is rows[-1][-1], "End goes to the last content control"

    # The custom-model pair is one left/right row; the rail is LEFT of the card, so its left edge enters
    # the rail cursor and its right edge stays.
    first, second = rows[2]
    rail = [t for t in deck.tiles() if t.tile_id() != "upscale" and t.isVisible() and t.isEnabled()]
    assert _press(first, Qt.Key.Key_Right, qapp) is second, "Right moves inside the custom-model pair"
    assert _press(_focus(), Qt.Key.Key_Right, qapp) is second, (
        "the pair's right edge must stay in the panel")
    assert _press(first, Qt.Key.Key_Left, qapp) is rail[0], (
        "the pair's left edge must enter the rail cursor")
    assert _press(_focus(), Qt.Key.Key_Right, qapp) is rows[0][0], (
        "Right from a rail mini enters the first content control")
    assert _press(rows[2][1], Qt.Key.Key_Left, qapp) is first, "Left moves back inside the pair"
    assert _press(first, Qt.Key.Key_Left, qapp) is rail[0], "the pair's left edge enters the rail"
    assert _press(first, Qt.Key.Key_Down, qapp) is rows[3][0], "Down leaves the pair as one row"
    assert _press(second, Qt.Key.Key_Up, qapp) is rows[1][0], "Up leaves the pair as one row"

    # Every panel arrow either stays on panel content (Left at a row's left edge enters the rail cursor);
    # it never reaches a page control, the open tile, the close button or the panel wrapper chrome.
    chrome = {id(tile), id(tile._close), id(panel)}
    for control in content:
        for key in (Qt.Key.Key_Left, Qt.Key.Key_Right, Qt.Key.Key_Up, Qt.Key.Key_Down,
                    Qt.Key.Key_Home, Qt.Key.Key_End):
            landed = _press(control, key, qapp)
            assert deck.isAncestorOf(landed), (
                f"{key.name} from {_name(control)} left the deck for {_name(landed)}")
            assert id(landed) not in chrome, (
                f"{key.name} from {_name(control)} landed on deck chrome {_name(landed)}")
            if key == Qt.Key.Key_Left:
                assert (id(landed) in content_ids and panel.isAncestorOf(landed)) or landed in rail, (
                    f"Left from {_name(control)} landed on {_name(landed)}, neither content nor rail")
            elif key == Qt.Key.Key_Right:
                assert id(landed) in content_ids and panel.isAncestorOf(landed), (
                    f"Right from {_name(control)} left the content for {_name(landed)}")
            else:
                assert id(landed) in content_ids and panel.isAncestorOf(landed), (
                    f"{key.name} from {_name(control)} left the content for {_name(landed)}")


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


# --- rail axis ---------------------------------------------------------------------------------


def test_rail_axis_walk_enter_and_return_to_cursor(qapp, nav_cleanup):
    page = _general(qapp, nav_cleanup)
    deck = page.pipelineDeck
    tile = _open_upscale(page, qapp)
    panel = tile.panel()
    rows = _rows(deck)
    content = _members(rows)
    rail = [t for t in deck.tiles() if t.tile_id() != "upscale" and t.isVisible() and t.isEnabled()]
    assert [t.tile_id() for t in rail] == ["interpolate", "decompress", "denoise", "deblur"]

    # Real reachability: open lands on the first content control; End goes to the last content
    # control; Left at its left edge enters the rail cursor (rail[0] was seeded by open()).
    assert _focus() is content[0], "open must land on the first content control"
    assert _press(_focus(), Qt.Key.Key_End, qapp) is content[-1], "End reaches the last content control"
    landed = _press(_focus(), Qt.Key.Key_Left, qapp)
    assert landed is rail[0], f"Left at the content left edge landed on {_name(landed)}, not the rail"

    # Up/Down walk the rail mini column; the ends consume (stay on the rail, never the page).
    for index in range(1, len(rail)):
        landed = _press(_focus(), Qt.Key.Key_Down, qapp)
        assert landed is rail[index], f"Down on the rail landed on {_name(landed)}"
    landed = _press(_focus(), Qt.Key.Key_Down, qapp)
    assert landed is rail[-1], "Down at the rail's bottom edge must stay on the last rail mini"
    assert deck.isAncestorOf(landed)
    landed = _press(_focus(), Qt.Key.Key_Up, qapp)
    assert landed is rail[-2], "Up walks the rail column backwards"
    landed = _press(_focus(), Qt.Key.Key_Left, qapp)
    assert landed is rail[-2], "Left on the rail stays on the rail"

    # Home/End are the rail endpoints.
    landed = _press(_focus(), Qt.Key.Key_Home, qapp)
    assert landed is rail[0], "Home goes to the first rail mini"
    landed = _press(_focus(), Qt.Key.Key_Up, qapp)
    assert landed is rail[0], "Up at the rail's top edge must stay on the first rail mini"
    landed = _press(_focus(), Qt.Key.Key_End, qapp)
    assert landed is rail[-1], "End goes to the last rail mini"

    # Right from a rail mini enters the open card at its first content control.
    assert _press(_focus(), Qt.Key.Key_Right, qapp) is content[0], (
        "Right from a rail mini must focus the open card's first content control")

    # Left from the open header (tile) and the plate (panel) returns to the rail cursor
    # (rail[-1] was the last focused rail mini, reached above by real keys).
    assert _press(content[0], Qt.Key.Key_Left, qapp) is rail[-1], "Left from content returns to the rail cursor"
    landed = _press(tile, Qt.Key.Key_Left, qapp)
    assert landed is rail[-1], f"Left from the open header landed on {_name(landed)}, not the rail cursor"
    landed = _press(panel, Qt.Key.Key_Left, qapp)
    assert landed is rail[-1], f"Left from the panel plate landed on {_name(landed)}, not the rail cursor"

    # Open-card arrows never reach the page; Left goes content or rail; Right stays content.
    for control in content:
        for key in (Qt.Key.Key_Left, Qt.Key.Key_Right, Qt.Key.Key_Up, Qt.Key.Key_Down):
            landed = _press(control, key, qapp)
            assert deck.isAncestorOf(landed), (
                f"{key.name} from {_name(control)} left the open card for {_name(landed)}")
            if key == Qt.Key.Key_Left:
                assert panel.isAncestorOf(landed) or landed in rail, (
                    f"Left from {_name(control)} landed on {_name(landed)}")
            elif key == Qt.Key.Key_Right:
                assert panel.isAncestorOf(landed), (
                    f"Right from {_name(control)} left the card content for {_name(landed)}")
            else:
                assert panel.isAncestorOf(landed), (
                    f"{key.name} from {_name(control)} left the card content for {_name(landed)}")


# --- Escape, opener restoration, Tab-only chrome ------------------------------------------------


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

    # The close button and the panel plate are Tab stops, never traversal rows.
    assert accepts_keyboard_focus(close) and close.isVisible() and close.isEnabled(), (
        "the close control must stay focusable for Tab")
    assert accepts_keyboard_focus(panel) and panel.isVisible() and panel.isEnabled(), (
        "the panel wrapper must stay focusable for Tab")
    assert id(close) not in declared_ids and id(panel) not in declared_ids and id(tile) not in declared_ids
    assert close.focusPolicy() & Qt.FocusPolicy.TabFocus
    assert panel.focusPolicy() & Qt.FocusPolicy.TabFocus
    _focus_widget(rows[-1][-1], qapp)
    QTest.keyClick(_focus(), Qt.Key.Key_Tab)
    _settle(qapp, 4)
    assert _focus() is close, "Tab from the last content control must reach the close control"
    rail = [t for t in deck.tiles() if t.tile_id() != "upscale" and t.isVisible() and t.isEnabled()]
    QTest.keyClick(_focus(), Qt.Key.Key_Tab)
    _settle(qapp, 4)
    assert _focus() is rail[0], "Tab from the close control must enter the rail, not the page"
    QTest.keyClick(_focus(), Qt.Key.Key_Backtab)
    _settle(qapp, 4)
    assert _focus() is close, "Backtab from the first rail mini returns to the close control"
    QTest.keyClick(_focus(), Qt.Key.Key_Backtab)
    _settle(qapp, 4)
    assert _focus() is rows[-1][-1], "Backtab from the close control returns to the last content control"
    _focus_widget(rows[0][0], qapp)
    QTest.keyClick(_focus(), Qt.Key.Key_Backtab)
    _settle(qapp, 4)
    assert _focus() is rail[-1], "Backtab from the first content control wraps to the last rail mini"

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

    # Documented exceptions (RVE NAVIGATION §2.4 / §3; toolkit NAVIGATION §2.3/§18):
    # - rail minis: the separate vertical rail axis, not form rows;
    # - open tile: the card header/plate chrome;
    # - panel wrapper: the surface plate, a Tab-focusable wrapper, never a row;
    # - close button: close chrome, Tab stop + Escape, never a row;
    # - stage scroll pane: an OverlayScrollArea scroll pane is a Tab stop, never an arrow row.
    documented = {
        "rail minis (separate rail axis)": rail,
        "open tile header/plate (chrome)": [tile],
        "panel wrapper/plate (Tab-focusable chrome)": [panel],
        "close button (Tab + Escape chrome)": [close],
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
