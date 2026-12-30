"""Offscreen proof for the app-nav-pages wave: real pages, real `QTest.keyClick`.

The app cannot be started from a cell (no venv, no window server), so every assertion drives the widgets the app
actually builds. The shell's single `ToolbarRowsSection` is recreated here from each page's `nav_rows()` provider and
`decorate_navigation(section)` hook — the same two declarations the shell reads. The two hand-offs the user called
out (the deck's edge and the tab strip's Down) are pinned with real key presses; the live window walk is left to the
supervisor (`LIVE-PROOF WANTED:` in DONE.md).
"""

from __future__ import annotations

import sys
import types

import pytest


if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")


from qt_test_helpers import install_toolkit as _toolkit


from qt_test_helpers import settle_rounds_8 as _settle


from qt_test_helpers import widget_type_label as _label


def _focusable(parent):
    from PySide6.QtWidgets import QWidget
    from sli_ui_toolkit.managers import accepts_keyboard_focus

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
    """The strip's single keyboard focus stop: the painted bar itself (no per-tab child buttons)."""
    from PySide6.QtCore import Qt

    bar = host.tab_bar
    assert bar.focusPolicy() & Qt.FocusPolicy.StrongFocus
    return bar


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
    from src.ui.navigation.page_navigation import DeckNavigationSection, YieldingAutoSection

    for row, nested_widget in page.nav_nested():
        nested = walk.get(row)
        assert nested is not None, f"{_label(row)} lost its nested slot"
        assert nested.owns(nested_widget), f"{_label(nested_widget)} is no longer owned by its slot"
        assert nested._yield_at_edges is True, "a nested island must decline at its edges"
    assert isinstance(walk.get(page.pipelineDeck), DeckNavigationSection), (
        "the deck island must be the single-owner DeckNavigationSection")
    assert isinstance(walk.get(page.infoQueueCard), YieldingAutoSection)
    assert not any(owner is page.pipelineDeck for owner, _spec in nav_cleanup._sections), (
        "the deck island must not be registered as a second NavigationManager section")


def test_deck_edge_hands_out_to_the_add_row(qapp, nav_cleanup):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from sli_ui_toolkit.managers import focus_reason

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

    The user's log (2026-12-04) shows `[nav-debug] Down stays on Button#kofiBtn NO-MOVE` twenty times: before any page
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
    """Review 10.2 + §2.4: Enter/Space opens the card and actual focus lands on its first CONTENT control.

    The close button is now a normal declared header row (row 0, reachable by arrows/Tab), but opening still lands on
    the first CONTENT control (row 1), never the close row or the panel wrapper.
    """
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from sli_ui_toolkit.managers import focus_reason

    page = _general(qapp, nav_cleanup)
    deck = page.pipelineDeck
    tile = deck.tile("upscale")
    for key in (Qt.Key.Key_Return, Qt.Key.Key_Space):
        tile.setFocus(focus_reason())
        _settle(qapp, 4)
        QTest.keyClick(tile, key)
        _settle(qapp, 10)
        assert deck.current() == "upscale", f"{key} did not open the stage"

        rows = deck.nav_rows()
        assert rows, "the open card has no rows"
        close = getattr(tile, "_close", None)
        assert close is not None
        assert list(rows[0]) == [close], "row 0 is the card's close-button header row"
        first = rows[1][0] if isinstance(rows[1], (list, tuple)) else rows[1]
        name = first.objectName() or type(first).__name__
        assert name == "upscaleCheckBox", f"the first content row must be the card's enable switch, got {name}"
        assert QApplication.focusWidget() is first, (
            f"opening via {key} focused {_label(QApplication.focusWidget())}, not the first content control")
        assert QApplication.focusWidget() is not tile.panel()
        assert QApplication.focusWidget() is not close, "opening must not focus the close header row"

        deck.close()
        _settle(qapp, 10)


def test_closed_deck_grid_walks_by_geometry_and_yields_at_the_page_edge(qapp, nav_cleanup):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from sli_ui_toolkit.managers import focus_reason

    page = _general(qapp, nav_cleanup)
    deck = page.pipelineDeck
    rects = deck.target_rects()
    tops = sorted({rect.top() for rect in rects.values()})
    assert len(tops) >= 2, "the general deck must wrap onto a second visual row"
    by_row = sorted((sorted((key for key, rect in rects.items() if rect.top() == top),
                            key=lambda key: rects[key].left()) for top in tops))
    upper, lower = by_row[0], by_row[-1]

    first = deck.tile(upper[0])
    first.setFocus(focus_reason())
    _settle(qapp, 4)
    QTest.keyClick(first, Qt.Key.Key_Right)
    assert _focus() is deck.tile(upper[1]), "Right walks inside the visual row"
    QTest.keyClick(_focus(), Qt.Key.Key_Down)
    expected = min(lower, key=lambda key: abs(rects[key].center().x()
                                              - rects[upper[1]].center().x()))
    assert _focus() is deck.tile(expected), "Down lands on the nearest-x tile of the next row"
    QTest.keyClick(_focus(), Qt.Key.Key_Home)
    assert _focus() is deck.tile(upper[0]), "Home is the first tile of the grid"
    QTest.keyClick(_focus(), Qt.Key.Key_End)
    assert _focus() is deck.tile(lower[-1]), "End is the last tile of the grid"
    assert deck.current() is None, "walking the grid never opens a stage"

    QTest.keyClick(_focus(), Qt.Key.Key_Home)
    QTest.keyClick(_focus(), Qt.Key.Key_Up)
    assert not deck.isAncestorOf(_focus()), "Up at the grid's top edge yields to the page row above"
    QTest.keyClick(_focus(), Qt.Key.Key_Down)
    assert deck.isAncestorOf(_focus()), "Down from that page row re-enters the deck"


def test_open_deck_panel_is_inline_and_zones_yield_to_page(qapp, nav_cleanup):
    from PySide6.QtCore import QPoint, QRect, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from sli_ui_toolkit.managers import focus_reason

    page = _general(qapp, nav_cleanup)
    deck = page.pipelineDeck
    tile = deck.tile("upscale")
    tile.setFocus(focus_reason())
    _settle(qapp, 4)
    QTest.keyClick(tile, Qt.Key.Key_Return)
    _settle(qapp, 10)
    assert deck.current() == "upscale"
    panel = tile.panel()
    close = tile._close
    assert close is not None
    rows = deck.nav_rows()
    declared = [member for row in rows
                for member in (row if isinstance(row, (list, tuple)) else [row])]
    assert declared, "the open card declares rows"
    assert list(rows[0]) == [close], "row 0 is the open card's close-button header row"
    content = [member for member in declared if member is not close]
    assert content, "the open card declares content rows"
    assert _focus() is content[0]
    assert _focus() is not close

    rail = [t for t in deck.tiles() if t.tile_id() != "upscale" and t.isVisible() and t.isEnabled()]

    def deck_rect(widget):
        return QRect(widget.mapTo(deck, QPoint(0, 0)), widget.size())

    def overlap_y(a, b):
        return min(a.bottom(), b.bottom()) >= max(a.top(), b.top())

    def spatial_pick(reference, candidates):
        ref = deck_rect(reference)
        rects = [(candidate, deck_rect(candidate)) for candidate in candidates]
        overlapping = [(candidate, rect) for candidate, rect in rects if overlap_y(ref, rect)]
        pool = overlapping or rects
        return min(
            pool,
            key=lambda pair: (abs(pair[1].center().y() - ref.center().y()), pair[1].top(), pair[1].left()),
        )[0]

    def nearest_rail(widget):
        return spatial_pick(widget, rail)

    def nearest_control(mini):
        candidates = [m for m in declared if m.isVisible() and m.isEnabled()]
        return spatial_pick(mini, candidates)

    def rail_order():
        return sorted(rail, key=lambda mini: (deck_rect(mini).top(), deck_rect(mini).left()))

    def press(widget, key):
        widget.setFocus(focus_reason())
        _settle(qapp, 2)
        QTest.keyClick(_focus(), key)
        _settle(qapp, 4)
        return _focus()

    # Open content is inline: Right at a row edge consumes; Left at a row's left edge reaches the nearest
    # visible closed rail mini; Up from first content reaches the close header row; Up from close yields
    # to the page row above; Down from the last content yields to the page row below.
    left_from_first = press(content[0], Qt.Key.Key_Left)
    assert left_from_first is nearest_rail(content[0])
    assert left_from_first in rail
    assert press(content[0], Qt.Key.Key_Right) is content[0]
    assert press(content[0], Qt.Key.Key_Up) is close
    assert press(close, Qt.Key.Key_Up) is page.backendComboBox, (
        "Up at the close header row must hand off to the page row above")
    assert press(close, Qt.Key.Key_Down) is content[0]
    assert press(content[-1], Qt.Key.Key_Down) is page.addToRenderQueueButton, (
        "Down at the deck's bottom edge must hand off to the page row below")

    # Close header row: Left reaches nearest rail mini, Right consumes.
    close_left = press(close, Qt.Key.Key_Left)
    assert close_left is nearest_rail(close) and close_left in rail
    assert press(close, Qt.Key.Key_Right) is close

    # Custom-model pair is one left/right row: Right edge consumes, Left edge reaches the nearest rail mini.
    pair_row = next(row for row in rows if page.selectPytorchCustomModel in row)
    pair_first, pair_second = pair_row
    assert press(pair_first, Qt.Key.Key_Right) is pair_second
    assert press(pair_second, Qt.Key.Key_Right) is pair_second
    assert press(pair_first, Qt.Key.Key_Left) is nearest_rail(pair_first)
    assert press(pair_second, Qt.Key.Key_Left) is pair_first

    # Home/End own the stack endpoints: first close row / last content.
    assert press(content[-1], Qt.Key.Key_Home) is close
    assert press(close, Qt.Key.Key_End) is content[-1]

    # Rail minis route by geometry: Left consumes, Right enters the nearest visible declared row control,
    # Up/Down walk the rail minis top-to-bottom and hand off to the page rows above/below at the ends.
    ordered_rail = rail_order()
    assert ordered_rail == rail
    for mini in ordered_rail:
        assert press(mini, Qt.Key.Key_Left) is mini, "Left on a rail mini is consumed"
        expected = nearest_control(mini)
        assert expected in declared
        assert press(mini, Qt.Key.Key_Right) is expected, (
            "Right on a rail mini enters the nearest declared row control")
    for upper, lower in zip(ordered_rail, ordered_rail[1:]):
        assert press(upper, Qt.Key.Key_Down) is lower, "Down walks the rail minis top-to-bottom"
        assert press(lower, Qt.Key.Key_Up) is upper, "Up walks the rail minis bottom-to-top"
    assert press(ordered_rail[0], Qt.Key.Key_Up) is page.backendComboBox, (
        "Up at the rail top yields to the page row above")
    assert press(ordered_rail[-1], Qt.Key.Key_Down) is page.addToRenderQueueButton, (
        "Down at the rail bottom yields to the page row below")

    # Open tile/panel chrome keeps the toolkit bootstrap (first declared row is now the close header).
    for chrome in (tile, panel):
        assert press(chrome, Qt.Key.Key_Left) is chrome, (
            f"Left on {_label(chrome)} must be consumed, not jump to the rail")
        assert press(chrome, Qt.Key.Key_Right) is close, (
            f"Right on {_label(chrome)} enters the first declared row (close)")
        assert press(chrome, Qt.Key.Key_Down) is close, (
            f"Down on {_label(chrome)} enters the first declared row (close)")
        assert press(chrome, Qt.Key.Key_Up) is content[-1], (
            f"Up on {_label(chrome)} enters the last declared row")
    assert QApplication.focusWidget() is not None
    assert deck.open_stages() == ["upscale"], "arrow navigation on inline open content never closes a card"


def test_queue_card_is_a_nested_island_with_an_exit(qapp, nav_cleanup):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from sli_ui_toolkit.managers import focus_reason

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
    from sli_ui_toolkit.managers import focus_reason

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
    from sli_ui_toolkit.managers import focus_reason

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
    assert _focus() is host.tab_bar, "Up from the body's first row must return to the painted strip"
    assert host.currentIndex() == 0, "returning to the strip must not switch tabs"


def test_switching_tab_changes_the_same_sections_rows(qapp, nav_cleanup):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from sli_ui_toolkit.managers import focus_reason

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
    from PySide6.QtCore import QSignalBlocker, Qt
    from PySide6.QtTest import QTest
    from sli_ui_toolkit.managers import focus_reason

    page = _proc(qapp, nav_cleanup)
    host = page.processSettingsContainer
    bar = host.tab_bar
    assert bar.painted_tabs, "the process strip uses the painted-tab path"
    assert host.count() >= 3

    bar.setFocus(focus_reason())
    QTest.keyClick(bar, Qt.Key.Key_Right)
    assert bar._focused_index == 1, "Right must move the painted focus cursor across the tabs"
    assert host.currentIndex() == 0, "moving focus must not switch the current page"

    QTest.keyClick(bar, Qt.Key.Key_Return)
    assert host.currentIndex() == 1, "Enter did not activate the focused tab"

    before = host.currentIndex()
    requested: list[int] = []
    bar.tabCloseRequested.connect(requested.append)
    # BLOCK the host's relayed signal: an unhandled close request in the shared QApplication event loop corrupts a
    # LATER test in this process (measured: -q full suite died in a toolkit event-filter chain after this test).
    with QSignalBlocker(host):
        QTest.keyClick(bar, Qt.Key.Key_Delete)
    assert requested == [before], f"Delete did not request the focused tab's close: {requested}"
    bar.tabCloseRequested.disconnect(requested.append)


# --- Settings: strip row, active tab rows, reset button ------------------------------------------------------


def test_settings_strip_row_enters_tab_and_reset_is_last_row(qapp, nav_cleanup):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from sli_ui_toolkit.managers import focus_reason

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
    from sli_ui_toolkit.managers import ToolbarRowsSection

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
