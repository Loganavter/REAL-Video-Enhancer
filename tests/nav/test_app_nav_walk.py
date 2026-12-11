"""The page walk as ONE sequence: Down never goes back, Up never goes forward, nothing sits outside a declared row.

Why this file exists next to `test_app_nav_pages.py`: those tests assert one hand-off each (the strip's Down enters the
body, the deck's edge hands out). Each of them passed while the real page walked 3 of its 20 rows and then trapped on
the transport row - a per-hop test cannot see a SEAM, and a navigation walk breaks exactly at seams (two sections
owning one row, a row that is the control, an empty row read as the section's end).

The assertions are about the SHAPE of the movement, not a frozen list of names, so a page may gain a row without
rewriting this file:

* every focused widget belongs to a row the page declares (index >= 0);
* the row index is non-decreasing on Down and non-increasing on Up;
* the walk visits at least five distinct controls and finishes on the page's last row;
* Up from the bottom returns to row 0 (the tab strip) - the "you cannot come back" complaint, as an assertion.
"""

from __future__ import annotations

import sys
import types

import pytest

import sys as _sys
from pathlib import Path as _Path

# THE APP ROOT GOES FIRST for `src.*`. Two `src` packages exist (this tree and `backend/src`), and a namespace package
# resolves a submodule by scanning the parent path in order: with the backend first, `src.version` is the backend's and
# the app's `src.*` imports fall over. Every module that imports the app's `src.*` at module level states this.
_ROOT = str(_Path(__file__).resolve().parents[2])
if _ROOT in _sys.path:
    _sys.path.remove(_ROOT)
_sys.path.insert(0, _ROOT)
_sys.modules.pop("src.constants", None)

if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QWidget
from PySide6.QtTest import QTest

from sli_ui_toolkit.managers import NavigationManager
from sli_ui_toolkit.ui.managers.navigation_sections import ToolbarRowsSection
from sli_ui_toolkit.ui.managers.nav_rows import accepts_keyboard_focus
from src.ui.navigation.page_navigation import decorate_nested


def _toolkit(qapp) -> None:
    from src.ui.text import i18n
    from src.ui.theme import toolkit_boot
    from src.ui.theme import toolkit_theme
    from sli_ui_toolkit.ui.managers.ui_scale import UiScale

    UiScale.get_instance().set_factor(1.0)
    i18n.configure_i18n("en")
    toolkit_boot.ensure()
    toolkit_theme.install(qapp)


def _settle(qapp, rounds: int = 8) -> None:
    for _ in range(rounds):
        qapp.processEvents()


def _label(widget) -> str:
    return "" if widget is None else (widget.objectName() or type(widget).__name__)


def _row_index(rows, widget) -> int:
    """Which declared row holds this widget; -1 means the walk left the page's own declaration."""
    for index, row in enumerate(rows):
        if row is widget or row.isAncestorOf(widget):
            return index
    return -1


@pytest.fixture
def page(qapp):
    """A shown page with ONE section over its own provider - exactly what `AppNavigation.register_page` builds."""
    from src.ui.text import i18n
    from src.ui.pages.proc_page import ProcPagePage

    _toolkit(qapp)
    manager = NavigationManager.get_instance()
    before = [owner for owner, _ in manager._sections]
    builder = ProcPagePage()
    root = builder.build()
    i18n.install(root)
    root.resize(1000, 900)
    root.show()
    _settle(qapp)

    section = ToolbarRowsSection(root.nav_rows, tag="walk-proc")
    nested = getattr(root, "decorate_navigation", None)
    if callable(nested):
        nested(section)
    manager.register(root, section)
    _settle(qapp)

    yield root, section
    for owner, _ in list(manager._sections):
        if owner not in before:
            manager.unregister(owner)
    root.close()
    root.deleteLater()
    _settle(qapp)


def _first_tab_button(root) -> QWidget:
    host = root.findChild(QWidget, "processSettingsContainer")
    assert host is not None, "the process page must have its tab host"
    buttons = [w for w in host.tab_bar.findChildren(QWidget) if accepts_keyboard_focus(w)]
    assert buttons, "the tab bar must expose focusable tab buttons"
    return buttons[0]


def _walk(root, key, presses: int) -> list[tuple[str, int]]:
    seen: list[tuple[str, int]] = []
    for _ in range(presses):
        before = QApplication.focusWidget()
        QTest.keyClick(before, key)
        _settle(QApplication.instance(), 4)
        rows = [row for row in root.nav_rows() if row is not None and row.isVisible()]
        seen.append((_label(QApplication.focusWidget()), _row_index(rows, QApplication.focusWidget())))
    return seen


def test_down_walks_forward_and_up_returns_to_the_strip(page, qapp):
    root, _section = page
    first = _first_tab_button(root)
    first.setFocus(Qt.FocusReason.OtherFocusReason)
    _settle(qapp)

    rows = [row for row in root.nav_rows() if row is not None and row.isVisible()]
    assert len(rows) >= 3, "the process page must declare the strip, the body and the transport"

    down = _walk(root, Qt.Key.Key_Down, 14)

    assert all(index >= 0 for _name, index in down), (
        f"the walk left the page's declared rows: {down}")
    inside = [index for _name, index in down if index >= 0]
    assert inside == sorted(inside), f"Down went BACKWARDS through the rows: {down}"
    distinct = {name for name, _index in down if name}
    assert len(distinct) >= 5, f"the walk visited only {sorted(distinct)}"
    assert down[-1][1] == len(rows) - 1, f"the walk stopped at row {down[-1][1]} of {len(rows) - 1}: {down}"

    up = _walk(root, Qt.Key.Key_Up, len(down) + 2)

    assert all(index >= 0 for _name, index in up), f"Up left the page's declared rows: {up}"
    backwards = [index for _name, index in up]
    assert backwards == sorted(backwards, reverse=True), f"Up went FORWARDS through the rows: {up}"
    assert up[-1][1] == 0, f"Up did not return to the page's first row (the strip): {up}"


#: RATCHET, tightened 2026-12-04 (`app-nav-preview-column`): the preview column is ONE row slot of the page walk now.
#: Its bar (`renderPreviewBtn`'s neighbours, the transport/zoom/mode buttons), its scrubber and its two time-code fields
#: answer the arrows; the column is entered from the queue by Right and left by Left. `procPageScroll` left this list
#: too - it is a Tab stop the page CLAIMS (arrows enter the rows), not a scroll island. The list may only SHRINK.
UNREACHABLE_BY_ARROWS = {
    "scrollArea_4",          # the General tab's inner pane: a Tab stop the page walk does not route
}

#: A Tab stop the page CLAIMS without giving it a row: arrows from it bootstrap into the page's rows instead of
#: scrolling it (`page_navigation.claim_page_scroll_keys`). Proven with real key presses in
#: `test_preview_column_rows.py::test_the_page_scroller_hands_its_arrows_to_the_rows`.
CLAIMED_SCROLL_STOPS = {"procPageScroll"}


def test_every_control_of_the_page_has_a_row_or_a_named_gap(page, qapp):
    """No silent orphan: a focusable control outside every row must be on the named list of known gaps."""
    root, _section = page
    rows = [row for row in root.nav_rows() if row is not None and row.isVisible()]

    orphans = {
        _label(widget)
        for widget in root.findChildren(QWidget)
        if accepts_keyboard_focus(widget) and widget.isVisible()
        and all(not (row is widget or row.isAncestorOf(widget)) for row in rows)
    }
    # The window chrome and the rail belong to the shell, not this page.
    orphans -= {"", "closeButton", "menuButton"}
    # A claimed scroll stop is not a silent orphan: the page section hands its arrows to the rows (see the set above).
    orphans -= CLAIMED_SCROLL_STOPS

    new_gaps = orphans - UNREACHABLE_BY_ARROWS
    assert not new_gaps, (
        f"new focusable controls outside every declared row: {sorted(new_gaps)} - give them a row, or add them to "
        f"UNREACHABLE_BY_ARROWS with the measurement that proves they are an island")

    fixed = UNREACHABLE_BY_ARROWS - orphans
    assert not fixed, (
        f"{sorted(fixed)} are now in the walk - delete them from UNREACHABLE_BY_ARROWS so the ratchet can tighten")
