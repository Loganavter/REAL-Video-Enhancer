"""Offscreen proof for the app-nav-pages wave: real pages, real `QTest.keyClick`.

The app cannot be started from a cell (no venv, no window server), so every assertion here drives the widgets the app
actually builds. The two hand-offs the owner called out — the deck's edge and the tab strip's Down — are pinned with
real key presses; the live window walk itself is left to the supervisor (`LIVE-PROOF WANTED:` in DONE.md).
"""

from __future__ import annotations

import sys
import types

import pytest

if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")

_ROOT = __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.dirname(
    __import__("os").path.abspath(__file__))))


def _toolkit(qapp) -> None:
    from src.ui import i18n, toolkit_boot, toolkit_theme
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


@pytest.fixture
def nav_cleanup(qapp):
    """Remove only the sections these tests add — the manager is a process-wide singleton."""
    from sli_ui_toolkit.managers import NavigationManager

    manager = NavigationManager.get_instance()
    before = [owner for owner, _ in manager._sections]
    yield manager
    for owner, _ in list(manager._sections):
        if owner not in before:
            manager.unregister(owner)


def _general(qapp, nav_cleanup):
    from src.ui import i18n
    from src.core.page_navigation import bind_page_rows
    from src.ui.pages.general_settings import GeneralSettingsPage

    _toolkit(qapp)
    page = GeneralSettingsPage()
    root = page.build()
    i18n.install(root)
    root.resize(900, 1200)
    root.show()
    _settle(qapp)
    bind_page_rows(root, page.nav_rows, tag="general", nested=page.nav_nested())
    _settle(qapp)
    page._test_root = root
    return page


def _proc(qapp, nav_cleanup):
    from src.ui import i18n
    from src.ui.pages.proc_page import ProcPagePage

    _toolkit(qapp)
    page = ProcPagePage()
    root = page.build()
    i18n.install(root)
    root.resize(900, 900)
    root.show()
    _settle(qapp)
    page._test_root = root
    return page


def _settings(qapp, nav_cleanup):
    from src.ui import i18n
    from src.ui.pages.settings_page import SettingsPagePage

    _toolkit(qapp)
    page = SettingsPagePage()
    root = page.build()
    i18n.install(root)
    root.resize(900, 900)
    root.show()
    _settle(qapp)
    page._test_root = root
    return page


def _section(manager, owner):
    for registered, spec in manager._sections:
        if registered is owner:
            return spec
    return None


def _tab_button(host):
    return [w for w in host.tab_bar.findChildren(__import__("PySide6.QtWidgets", fromlist=["QWidget"]).QWidget)
            if w.focusPolicy() & __import__("PySide6.QtCore", fromlist=["Qt"]).Qt.FocusPolicy.StrongFocus][0]


# --- General: one ordered section, nested islands, every control once -------------------------------------


def test_general_rows_are_visual_order_and_each_control_once(qapp, nav_cleanup):
    page = _general(qapp, nav_cleanup)
    from src.core.page_navigation import PageRowsSection, _registered_section
    from src.ui.pages.general_settings import GeneralSettingsPage

    spec = _registered_section(page.generalSettings)
    assert isinstance(spec, PageRowsSection)
    declared = [row for row in page.nav_rows() if row is not None and row.isVisible()]
    assert [row for row, _ in spec._walk()] == declared, "the walk must follow the page's visual declaration"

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
    tile = deck.tile("interpolate")
    assert tile is not None
    tile.setFocus(focus_reason())
    QTest.keyClick(tile, Qt.Key.Key_Down)
    focused = QApplicationFocus()
    assert not deck.isAncestorOf(focused), "Down at the deck's edge still lands inside the deck"
    assert focused is page.addToRenderQueueButton or page.widget_25.isAncestorOf(focused), (
        f"the deck's edge must hand to the next row, landed on {_label(focused)}")

    # Up from the row below must find the deck again — the island's exit is symmetric.
    QTest.keyClick(focused, Qt.Key.Key_Up)
    assert deck.isAncestorOf(QApplicationFocus()), "Up from the following row did not re-enter the deck"


# --- The process column: the strip's Down, tab swaps, the transport row ------------------------------------


def test_process_strip_down_enters_body_and_up_returns(qapp, nav_cleanup):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from sli_ui_toolkit.ui.managers.nav_graph import focus_reason

    page = _proc(qapp, nav_cleanup)
    host = page.processSettingsContainer
    assert _section(nav_cleanup, host.tab_bar) is not None, "the strip is not in the graph"
    assert _section(nav_cleanup, page.generalSettings) is not None, "the current tab body is not in the graph"
    # Native Left/Right belong to TopTabBar; only a section that does not claim them keeps that true.
    assert not (_section(nav_cleanup, host.tab_bar).extra_keys & {Qt.Key.Key_Left, Qt.Key.Key_Right})

    button = _tab_button(host)
    button.setFocus(focus_reason())
    QTest.keyClick(button, Qt.Key.Key_Down)
    focused = QApplicationFocus()
    assert page.generalSettings.isAncestorOf(focused) or focused is page.generalSettings, (
        f"Down from the strip must land in the tab body, landed on {_label(focused)}")
    assert host.currentIndex() == 0, "arriving in the body must not switch tabs"

    QTest.keyClick(focused, Qt.Key.Key_Up)
    assert host.tab_bar.isAncestorOf(QApplicationFocus()), "Up from the body's first row must return to the strip"
    assert host.currentIndex() == 0, "returning to the strip must not switch tabs"


def test_switching_tab_swaps_the_registered_rows(qapp, nav_cleanup):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from sli_ui_toolkit.ui.managers.nav_graph import focus_reason
    from src.core.page_navigation import PageRowsSection

    page = _proc(qapp, nav_cleanup)
    host = page.processSettingsContainer
    page.renderQueueTab_page.renderQueueListWidget.set_rows(["clip.mkv"])
    _settle(qapp)

    host.setCurrentIndex(2)
    _settle(qapp)
    assert _section(nav_cleanup, page.generalSettings) is None, "the left tab's rows stayed registered"
    queue_section = _section(nav_cleanup, page.renderQueueTab)
    assert isinstance(queue_section, PageRowsSection), "the new tab's rows were not registered"
    assert queue_section._nested_by_row, "the queue table lost its nested slot"

    button = _tab_button(host)
    button.setFocus(focus_reason())
    QTest.keyClick(button, Qt.Key.Key_Down)
    focused = QApplicationFocus()
    assert page.renderQueueTab.isAncestorOf(focused), f"Down entered the wrong body: {_label(focused)}"

    host.setCurrentIndex(0)
    _settle(qapp)
    assert _section(nav_cleanup, page.renderQueueTab) is None
    assert _section(nav_cleanup, page.generalSettings) is not None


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

    # The table is one slot of the card, not a second registered section: Up at its first row yields to the row
    # above (there is no region below the card, so its bottom edge declines instead of wrapping to row one).
    pin = next(w for w in row_widgets if w.objectName() == "videoInfoQueuePin")
    last_row = next(w for w in row_widgets if w.objectName() == f"queueRow{len(row_widgets) - 1 - 1}")
    pin.setFocus(focus_reason())
    QTest.keyClick(pin, Qt.Key.Key_Up)
    focused = QApplicationFocus()
    assert not table.isAncestorOf(focused), "Up at the queue's top edge stayed inside the island"
    assert page.widget_25.isAncestorOf(focused), f"the card's exit missed the row above: {_label(focused)}"

    QTest.keyClick(focused, Qt.Key.Key_Down)
    assert table.isAncestorOf(QApplicationFocus()), "Down from the row above did not re-enter the queue island"

    last_row.setFocus(focus_reason())
    QTest.keyClick(last_row, Qt.Key.Key_Down)
    assert QApplicationFocus() is last_row, "Down at the bottom wrapped inside the island instead of declining"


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


def test_transport_row_is_one_bottom_section(qapp, nav_cleanup):
    page = _proc(qapp, nav_cleanup)
    row = page.renderRow if not page.renderRowFooter.isVisible() else page.renderRowFooter
    section = _section(nav_cleanup, row)
    assert section is not None, "the transport row is not registered"
    assert any(w is page.startRenderButton or w is page.killRenderButton for w in _focusable(row))


# --- Settings: three tab sections and the reset button as the last row -------------------------------------


def test_settings_strip_enters_tab_and_reset_is_last_row(qapp, nav_cleanup):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from sli_ui_toolkit.ui.managers.nav_graph import focus_reason

    page = _settings(qapp, nav_cleanup)
    host = page.tabWidget
    strip = _section(nav_cleanup, host.tab_bar)
    assert strip is not None and not (strip.extra_keys & {Qt.Key.Key_Left, Qt.Key.Key_Right})
    assert _section(nav_cleanup, page.tab_2) is not None
    assert _section(nav_cleanup, page.widget_4) is not None, "the reset button's row is not registered"
    assert page.resetSettingsBtn in _focusable(page.widget_4)

    button = _tab_button(host)
    button.setFocus(focus_reason())
    QTest.keyClick(button, Qt.Key.Key_Down)
    assert page.tab_2.isAncestorOf(QApplicationFocus()), "Down from the settings strip missed the active tab"
    assert host.currentIndex() == 0

    page.resetSettingsBtn.setFocus(focus_reason())
    QTest.keyClick(page.resetSettingsBtn, Qt.Key.Key_Up)
    assert page.tab_2.isAncestorOf(QApplicationFocus()), "Up from the last row must return to the active tab"

    host.setCurrentIndex(2)
    _settle(qapp)
    assert _section(nav_cleanup, page.tab_2) is None
    assert _section(nav_cleanup, page.tab_4) is not None


def test_page_widgets_declare_rows_for_the_shell(qapp, nav_cleanup):
    """The shell reads `nav_rows` off the page WIDGET it registers, not off the discarded page builder."""
    from sli_ui_toolkit.ui.managers.navigation_sections import ToolbarRowsSection

    proc = _proc(qapp, nav_cleanup)
    settings = _settings(qapp, nav_cleanup)
    for widget in (proc.procPage, proc.generalSettings, proc.tab_6, proc.renderQueueTab,
                   proc.advancedSettings, proc.tab_5, settings.settingsPage):
        getter = getattr(widget, "nav_rows", None)
        assert callable(getter), f"{_label(widget)} does not declare nav_rows"
        assert [row for row in getter() if row is not None], f"{_label(widget)} declares no row"
        if widget in (proc.procPage, proc.generalSettings, settings.settingsPage, settings.tab_2):
            assert any(row is not None and row.isVisible() for row in getter()), (
                f"the current page {_label(widget)} declares no visible row")

    from src.ui.pages.render_queue_tab import RenderQueueTabPage

    standalone_queue = RenderQueueTabPage().build()
    standalone_queue.show()
    _settle(qapp)
    for widget in (proc.generalSettings, standalone_queue):
        decorate = getattr(widget, "decorate_navigation", None)
        assert callable(decorate), f"{_label(widget)} does not declare decorate_navigation"
        section = ToolbarRowsSection(lambda: list(getattr(widget, "nav_rows")()), tag="probe")
        decorate(section)
        assert section._sub_sections, f"{_label(widget)} declared no nested island"


def test_log_pane_owns_its_scroll_keys_when_the_islands_helper_is_merged(qapp, nav_cleanup):
    """Steer follow-up: tab_5.py installs `ReadOnlyScrollKeys` when the islands cell's module is present."""
    from src.ui.pages import tab_5

    page = _proc(qapp, nav_cleanup)
    if getattr(tab_5, "ReadOnlyScrollKeys", None) is not None:
        assert page.tab_5_page._render_output_keys is not None
    else:
        assert not hasattr(page.tab_5_page, "_render_output_keys")


def QApplicationFocus():
    from PySide6.QtWidgets import QApplication

    return QApplication.focusWidget()
