"""Offscreen proof for the app-nav-pages wave: real pages, real `QTest.keyClick`.

The app cannot be started from a cell (no venv, no window server), so every assertion drives the widgets the app
actually builds. The shell's single `ToolbarRowsSection` is recreated here from each page's `nav_rows()` provider and
`decorate_navigation(section)` hook — the same two declarations the shell reads. The two hand-offs the owner called
out (the deck's edge and the tab strip's Down) are pinned with real key presses; the live window walk is left to the
supervisor (`LIVE-PROOF WANTED:` in DONE.md).
"""

from __future__ import annotations

import os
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

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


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
    return "" if widget is None else f"{type(widget).__name__}:{widget.objectName()}"


def _focusable(parent):
    from PySide6.QtWidgets import QWidget
    from sli_ui_toolkit.ui.managers.nav_rows import accepts_keyboard_focus

    return [w for w in parent.findChildren(QWidget) if accepts_keyboard_focus(w)]


def _focus():
    from PySide6.QtWidgets import QApplication

    return QApplication.focusWidget()


@pytest.fixture
def nav_cleanup(qapp):
    """Remove only the sections these tests add — the manager is a process-wide singleton.

    It also CLOSES every page a test built. Red-before (measured 2026-12-04): the three builders below show a
    top-level page and never close it, so the ten tests of this file left ten SHOWN pages alive for the rest of the
    session; a later test's event pump then delivered through app-level filters bound to them and the FULL
    single-process suite died with `INTERNALERROR ... EnumType.__call__ returned a result with an exception set` at the
    1773rd test. Sharded runs hid it: the poison and its victim land in different processes (4 shards green, 2455
    passed, on the same tree). A test file that builds a window owes the process its deletion.
    """
    from sli_ui_toolkit.managers import NavigationManager

    manager = NavigationManager.get_instance()
    before = [owner for owner, _ in manager._sections]
    yield manager
    for owner, _ in list(manager._sections):
        if owner not in before:
            manager.unregister(owner)
    while _BUILT_ROOTS:
        root = _BUILT_ROOTS.pop()
        root.close()
        root.deleteLater()
    qapp.processEvents()


_BUILT_ROOTS: list = []


def _register_page(manager, page, root, *, tag: str):
    """What `AppNavigation.register_page` does: one section over the page's provider, decorated once."""
    from sli_ui_toolkit.managers import ToolbarRowsSection

    section = ToolbarRowsSection(page.nav_rows, tag=tag)
    decorate = getattr(page, "decorate_navigation", None)
    if callable(decorate):
        decorate(section)
    manager.register(root, section)
    return section


def _general(qapp, nav_cleanup):
    from src.ui.text import i18n
    from src.ui.pages.general_settings import GeneralSettingsPage

    _toolkit(qapp)
    page = GeneralSettingsPage()
    root = page.build()
    i18n.install(root)
    root.resize(900, 1200)
    root.show()
    _settle(qapp)
    page._section = _register_page(nav_cleanup, page, root, tag="general")
    page._test_root = root
    _BUILT_ROOTS.append(root)
    return page


def _proc(qapp, nav_cleanup):
    from src.ui.text import i18n
    from src.ui.pages.proc_page import ProcPagePage

    _toolkit(qapp)
    page = ProcPagePage()
    root = page.build()
    i18n.install(root)
    root.resize(900, 900)
    root.show()
    _settle(qapp)
    page._section = _register_page(nav_cleanup, page, root, tag="page-proc")
    page._test_root = root
    _BUILT_ROOTS.append(root)
    return page


def _settings(qapp, nav_cleanup):
    from src.ui.text import i18n
    from src.ui.pages.settings_page import SettingsPagePage

    _toolkit(qapp)
    page = SettingsPagePage()
    root = page.build()
    i18n.install(root)
    root.resize(900, 900)
    root.show()
    _settle(qapp)
    page._section = _register_page(nav_cleanup, page, root, tag="page-settings")
    page._test_root = root
    _BUILT_ROOTS.append(root)
    return page


def _tab_button(host):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QWidget

    return [w for w in host.tab_bar.findChildren(QWidget) if w.focusPolicy() & Qt.FocusPolicy.StrongFocus][0]


# --- General: one ordered section, nested islands, every control once -------------------------------------


def test_general_rows_are_visual_order_and_each_control_once(qapp, nav_cleanup):
    page = _general(qapp, nav_cleanup)
    spec = page._section
    declared = [row for row in page.nav_rows() if row is not None and row.isVisible()]
    assert list(spec._rows()) == declared, "the walk must follow the page's visual declaration"

    seen: dict[int, object] = {}
    for row in declared:
        for widget in _focusable(row):
            key = id(widget)
            assert key not in seen, f"{_label(widget)} is a control in two rows ({_label(seen[key])}, {_label(row)})"
            seen[key] = row
    assert page.inputFileSelectButton in _focusable(page.inputFileContainer)
    assert page.addToRenderQueueButton in _focusable(page.widget_25)

    walk = dict(spec._walk())
    for row, nested_widget in page.nav_nested():
        nested = walk.get(row)
        assert nested is not None, f"{_label(row)} lost its nested slot"
        assert nested.owns(nested_widget), f"{_label(nested_widget)} is no longer owned by its slot"
        assert nested._yield_at_edges is True, "a nested island must decline at its edges"


def test_deck_edge_hands_out_to_the_add_row(qapp, nav_cleanup):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from sli_ui_toolkit.ui.managers.nav_graph import focus_reason

    page = _general(qapp, nav_cleanup)
    deck = page.pipelineDeck
    # The deck's own layout decides which tile is at the bottom, not a remembered id: with the cards' fixed design box
    # (190x200, 2026-12-04) a 485 px column holds two per row, so the bottom row is no longer the first tile.
    rects = deck.target_rects()
    bottom_id = max(rects, key=lambda name: (rects[name].y(), rects[name].x()))
    tile = deck.tile(bottom_id)
    assert tile is not None
    tile.setFocus(focus_reason())
    QTest.keyClick(tile, Qt.Key.Key_Down)
    focused = _focus()
    assert not deck.isAncestorOf(focused), "Down at the deck's edge still lands inside the deck"
    assert focused is page.addToRenderQueueButton or page.widget_25.isAncestorOf(focused), (
        f"the deck's edge must hand to the next row, landed on {_label(focused)}")

    QTest.keyClick(focused, Qt.Key.Key_Up)
    assert deck.isAncestorOf(_focus()), "Up from the following row did not re-enter the deck"


def test_the_startup_page_answers_arrows_without_a_switch(qapp, nav_cleanup):
    """A fresh launch registers the page it SHOWS, not only the rail.

    The owner's log (2026-12-04) shows `[nav-debug] Down stays on Button#kofiBtn NO-MOVE` twenty times: before any page
    switch only `app-rail` was in the graph, so every arrow on the page did nothing. The graph now registers the startup
    page at install.
    """
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QMainWindow, QWidget

    from src.ui.navigation.app_navigation import install as install_navigation
    from src.ui.shell.window import MainWindowShell

    _toolkit(qapp)
    window = QMainWindow()
    MainWindowShell().build(window)
    window.resize(1280, 900)
    window.show()
    window.activateWindow()
    from PySide6.QtWidgets import QApplication

    QApplication.setActiveWindow(window)
    _settle(qapp, 10)
    install_navigation(window)            # NO switch_page: this is the startup state
    _settle(qapp, 6)
    try:
        section_tags = [getattr(spec, "_tag", "") for _owner, spec in
                        __import__("sli_ui_toolkit.managers", fromlist=["NavigationManager"])
                        .NavigationManager.get_instance()._sections]
        assert any(tag.startswith("page-") for tag in section_tags), (
            f"the startup page has no section, arrows are dead: {section_tags}")

        button = window.findChild(QWidget, "inputFileSelectButton")
        assert button is not None
        button.setFocus(Qt.FocusReason.OtherFocusReason)
        _settle(qapp, 4)
        QTest.keyClick(window.windowHandle() or window, Qt.Key.Key_Down)
        _settle(qapp, 6)
        assert window.focusWidget() is not button, "Down on the startup page did not move"
    finally:
        window.close()


def test_entering_the_open_card_lands_on_its_first_control(qapp, nav_cleanup):
    """Review 10.2: the entry is the card's first CONTENT control, not its close button.

    The tile's chrome (the close button, the plate) is focusable and sorts first by y, so the island's first row used to
    be `deckClose_*` - entering the card landed on "close". They stay reachable by Tab and Escape closes; the walk starts
    at the content.
    """
    page = _general(qapp, nav_cleanup)
    deck = page.pipelineDeck
    deck.open("upscale")
    _settle(qapp, 10)

    rows = deck.nav_rows()
    assert rows, "the open card has no rows"
    first = rows[0][0] if isinstance(rows[0], (list, tuple)) else rows[0]
    name = first.objectName() or type(first).__name__
    assert not name.startswith("deckClose_"), f"the entry is the tile's chrome ({name})"
    assert name == "upscaleCheckBox", f"the first row must be the card's enable switch, got {name}"


def test_queue_card_is_a_nested_island_with_an_exit(qapp, nav_cleanup):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from sli_ui_toolkit.ui.managers.nav_graph import focus_reason

    page = _general(qapp, nav_cleanup)
    table = page.infoQueueRows
    table.set_rows(["one.mkv", "two.mkv"])
    _settle(qapp)
    row_widgets = _focusable(table)
    assert row_widgets, "a queue with two jobs has no focusable row"

    pin = next(w for w in row_widgets if w.objectName() == "videoInfoQueuePin")
    last_row = next(w for w in row_widgets if w.objectName() == f"queueRow{len(row_widgets) - 1 - 1}")
    pin.setFocus(focus_reason())
    QTest.keyClick(pin, Qt.Key.Key_Up)
    focused = _focus()
    assert not table.isAncestorOf(focused), "Up at the queue's top edge stayed inside the island"
    assert page.widget_25.isAncestorOf(focused), f"the card's exit missed the row above: {_label(focused)}"

    QTest.keyClick(focused, Qt.Key.Key_Down)
    assert table.isAncestorOf(_focus()), "Down from the row above did not re-enter the queue island"

    last_row.setFocus(focus_reason())
    QTest.keyClick(last_row, Qt.Key.Key_Down)
    assert _focus() is last_row, "Down at the bottom wrapped inside the island instead of declining"


def test_arrival_is_not_activation(qapp, nav_cleanup):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from sli_ui_toolkit.ui.managers.nav_graph import focus_reason

    page = _general(qapp, nav_cleanup)
    before = page.denoiseCheckBox.isChecked()
    page.denoiseCheckBox.setFocus(focus_reason())
    assert page.denoiseCheckBox.isChecked() == before, "focus alone changed a setting"
    QTest.keyClick(page.denoiseCheckBox, Qt.Key.Key_Down)
    assert page.denoiseCheckBox.isChecked() == before, "a navigation arrow changed a setting"


# --- The process column: strip row, current body rows, transport row ---------------------------------------


def test_process_strip_row_down_enters_body_and_up_returns(qapp, nav_cleanup):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from sli_ui_toolkit.ui.managers.nav_graph import focus_reason

    page = _proc(qapp, nav_cleanup)
    host = page.processSettingsContainer
    rows = list(page._section._rows())
    assert rows[0] is host.tab_bar, "the tab strip must be the first row"
    # The page's own declaration puts the PREVIEW COLUMN after the transport (`nav_rows`: strip, body, transport,
    # preview). The transport is therefore the last row of the settings column, not of the page (measured 2026-12-04:
    # `rows[-1]` is the preview band's container the page declares last).
    transport = page.renderRowFooter if page.renderRowFooter.isVisible() else page.renderRow
    assert transport in rows, "the transport row must be in the walk"
    assert rows.index(transport) < len(rows) - 1, "the preview column must come after the transport"
    assert rows[-1] is page.previewColumn, (
        f"the page's last row must be the preview column, not {_label(rows[-1])}")
    assert rows[1] is page.generalSettings_page.nav_rows()[0], "the body rows are missing"

    button = _tab_button(host)
    button.setFocus(focus_reason())
    QTest.keyClick(button, Qt.Key.Key_Down)
    focused = _focus()
    assert page.generalSettings.isAncestorOf(focused), f"Down from the strip missed the body: {_label(focused)}"
    assert host.currentIndex() == 0, "arriving in the body must not switch tabs"

    QTest.keyClick(focused, Qt.Key.Key_Up)
    assert host.tab_bar.isAncestorOf(_focus()), "Up from the body's first row must return to the strip"
    assert host.currentIndex() == 0, "returning to the strip must not switch tabs"


def test_switching_tab_changes_the_same_sections_rows(qapp, nav_cleanup):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from sli_ui_toolkit.ui.managers.nav_graph import focus_reason

    page = _proc(qapp, nav_cleanup)
    host = page.processSettingsContainer
    page.renderQueueTab_page.renderQueueListWidget.set_rows(["clip.mkv"])
    _settle(qapp)
    section = page._section

    host.setCurrentIndex(2)
    _settle(qapp)
    rows = list(section._rows())
    assert rows[1] is page.renderQueueTab_page.nav_rows()[0], "the new tab's rows did not enter the provider"
    assert not any(page.generalSettings.isAncestorOf(row) for row in rows), "the left tab's rows remained"

    button = _tab_button(host)
    button.setFocus(focus_reason())
    QTest.keyClick(button, Qt.Key.Key_Down)
    focused = _focus()
    assert page.renderQueueTab.isAncestorOf(focused), f"Down entered the wrong body: {_label(focused)}"

    host.setCurrentIndex(0)
    _settle(qapp)
    assert page.generalSettings_page.nav_rows()[0] in list(section._rows())
    assert not any(page.renderQueueTab.isAncestorOf(row) for row in section._rows())


def test_tab_bar_keys_still_move_activate_and_request_close(qapp, nav_cleanup):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from sli_ui_toolkit.ui.managers.nav_graph import focus_reason

    page = _proc(qapp, nav_cleanup)
    host = page.processSettingsContainer
    buttons = _tab_buttons(host)
    assert len(buttons) >= 3

    buttons[0].setFocus(focus_reason())
    QTest.keyClick(buttons[0], Qt.Key.Key_Right)
    focused = _focus()
    assert focused in buttons[1:], f"Right did not move across the tabs: {_label(focused)}"

    # Enter on a focused tab button is the bar's ONE activation path (Button emits clicked -> _on_tab_clicked).
    QTest.keyClick(focused, Qt.Key.Key_Return)
    assert host.currentIndex() == buttons.index(focused), "Enter did not activate the focused tab"

    before = host.currentIndex()
    requested: list[int] = []
    host.tab_bar.tabCloseRequested.connect(requested.append)
    # Drive the bar's own Delete filter directly and BLOCK the host's relayed signal: an unhandled close request in
    # the shared QApplication event loop corrupts a LATER test in this process (measured: -q full suite died in a
    # toolkit event-filter chain after this test). The wiring under test is the bar filter itself.
    from PySide6.QtCore import QEvent, QSignalBlocker
    from PySide6.QtGui import QKeyEvent

    event = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Delete, Qt.KeyboardModifier.NoModifier)
    with QSignalBlocker(host):
        assert host.tab_bar.eventFilter(_focus(), event) is True
    assert requested == [before], f"Delete did not request the focused tab's close: {requested}"
    host.tab_bar.tabCloseRequested.disconnect(requested.append)


def _tab_buttons(host):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QWidget

    return [w for w in host.tab_bar.findChildren(QWidget) if w.focusPolicy() & Qt.FocusPolicy.StrongFocus]


# --- Settings: strip row, active tab rows, reset button ------------------------------------------------------


def test_settings_strip_row_enters_tab_and_reset_is_last_row(qapp, nav_cleanup):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from sli_ui_toolkit.ui.managers.nav_graph import focus_reason

    page = _settings(qapp, nav_cleanup)
    host = page.tabWidget
    rows = list(page._section._rows())
    assert rows[0] is host.tab_bar, "the settings strip must be the first row"
    assert rows[-1] is page.widget_4 and page.resetSettingsBtn in _focusable(page.widget_4)
    assert page._tab_rows(0)[0] in rows

    button = _tab_button(host)
    button.setFocus(focus_reason())
    QTest.keyClick(button, Qt.Key.Key_Down)
    assert page.rveSettings.isAncestorOf(_focus()), "Down from the settings strip missed the active tab"
    assert host.currentIndex() == 0

    page.resetSettingsBtn.setFocus(focus_reason())
    QTest.keyClick(page.resetSettingsBtn, Qt.Key.Key_Up)
    assert page.rveSettings.isAncestorOf(_focus()), "Up from the last row must return to the active tab"

    host.setCurrentIndex(2)
    _settle(qapp)
    rows = list(page._section._rows())
    assert page._tab_rows(2)[0] in rows and page._tab_rows(0)[0] not in rows, (
        "the active tab's rows did not follow currentChanged")


# --- The shell seam and the steer follow-ups -----------------------------------------------------------------


def test_page_widgets_declare_rows_for_the_shell(qapp, nav_cleanup):
    """The shell reads `nav_rows` off the page WIDGET it registers, not off the discarded page builder."""
    from sli_ui_toolkit.ui.managers.navigation_sections import ToolbarRowsSection

    proc = _proc(qapp, nav_cleanup)
    settings = _settings(qapp, nav_cleanup)
    for widget in (proc.procPage, proc.generalSettings, proc.encoderOptions, proc.renderQueueTab,
                   proc.logs, settings.settingsPage):
        getter = getattr(widget, "nav_rows", None)
        assert callable(getter), f"{_label(widget)} does not declare nav_rows"
        assert [row for row in getter() if row is not None], f"{_label(widget)} declares no row"

    from src.ui.pages.render_queue_tab import RenderQueueTabPage

    queue_page = RenderQueueTabPage()
    standalone_queue = queue_page.build()
    standalone_queue.show()
    _settle(qapp)
    # The nav declaration lives on the PAGE objects (`generalSettings_page`), which the shell registers; the WIDGETS
    # (`generalSettings`, `procPage`) only answer the rows build handed them. Using the widgets here made the test
    # assert islands on objects that never declared any (pre-existing red at b2199ea2, measured 2026-12-04).
    for widget in (proc.generalSettings_page, queue_page, proc):
        decorate = getattr(widget, "decorate_navigation", None)
        assert callable(decorate), f"{_label(widget)} does not declare decorate_navigation"
        section = ToolbarRowsSection(getattr(widget, "nav_rows"), tag="probe")
        decorate(section)
        # The islands are bound to their ROW WIDGET (`set_row_sub_sections`), not to an index: a host provider that
        # re-reads live state can add or hide a row between two reads, and an index binding then walks the neighbour
        # row (measured 2026-12-04). Assert the BEHAVIOUR - the walk hands each declared island its own row slot - so
        # the test does not care which binding the seam uses.
        walk = dict(section._walk())
        declared = getattr(widget, "nav_nested", None)
        islands = list(declared()) if callable(declared) else []
        assert islands, f"{_label(widget)} declares no nested island"
        for row, island_owner in islands:
            assert walk.get(row) is not None, f"{_label(row)} lost its nested slot"
            assert walk[row].owns(island_owner), f"{_label(island_owner)} is no longer owned by its slot"


def test_log_pane_owns_its_scroll_keys_when_the_islands_helper_is_merged(qapp, nav_cleanup):
    """Steer follow-up: logs_page.py installs `ReadOnlyScrollKeys` when the islands cell's module is present."""
    from src.ui.pages import logs_page

    page = _proc(qapp, nav_cleanup)
    if getattr(logs_page, "ReadOnlyScrollKeys", None) is not None:
        assert page.logs_page._render_output_keys is not None
    else:
        assert not hasattr(page.logs_page, "_render_output_keys")
