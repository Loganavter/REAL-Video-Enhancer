"""The preview column as ONE row of the process page: real key presses on the real page.

Red-before (measured 2026-12-04): with focus on `renderPreviewBtn`, `startTimeSpinBox`, `endTimeSpinBox` or
`procPageScroll`, the arrows either did nothing (the controls were the page's last declared rows and `Down` yielded
into a graph with no neighbour) or were eaten by a scroll pane. The column was a vertical island with no way in from
the queue and no way out by Left - "зашёл и не смог вернуться".

What this file pins, with `QTest.keyClick` on the widgets `ProcPagePage` builds:

* Right at the queue's right edge enters the preview column (its bar) and Left returns to the queue;
* Down from the bar lands on the pane's scrubber and Up returns;
* the time-code fields are typed fields: Up/Down are NAVIGATION (the toolkit's value-edit contract, NAVIGATION.md
  §1.1), stepping is PageUp/PageDown and a navigation arrow never changes the value;
* `procPageScroll` hands its arrows to the page's rows instead of scrolling itself into a dead end;
* every focus stop the column declares was already a Tab stop - the wave adds rows, not focusability.

The live focus ring needs a window and is left to the supervisor (`LIVE-PROOF WANTED:` in DONE.md).
"""

from __future__ import annotations

import os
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

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QWidget  # noqa: E402

from sli_ui_toolkit.managers import NavigationManager  # noqa: E402
from sli_ui_toolkit.managers import accepts_keyboard_focus  # noqa: E402
from sli_ui_toolkit.managers import ToolbarRowsSection  # noqa: E402


def _toolkit(qapp) -> None:
    from src.ui.text import i18n
    from src.ui.theme import toolkit_boot
    from src.ui.theme import toolkit_theme
    from sli_ui_toolkit.managers import UiScale

    UiScale.get_instance().set_factor(1.0)
    i18n.configure_i18n("en")
    toolkit_boot.ensure()
    toolkit_theme.install(qapp)


def _settle(qapp, rounds: int = 8) -> None:
    for _ in range(rounds):
        qapp.processEvents()


def _label(widget) -> str:
    return "" if widget is None else f"{type(widget).__name__}:{widget.objectName()}"


def _focus():
    return QApplication.focusWidget()


def _inside(container, widget) -> bool:
    return widget is not None and (widget is container or container.isAncestorOf(widget))


def _press(widget, key: int) -> None:
    QTest.keyClick(widget, key)
    _settle(QApplication.instance(), 6)


@pytest.fixture
def preview_page(qapp):
    """A shown process page on the Render Queue tab, with the real preview bars built over its pane.

    `PreviewControls` is built by `ProcessTab` in the running app; the page builder is instantiated directly here, so
    the test builds the same widget on the same pane (`page.previewLabel`), exactly as the islands test does for a bare
    pane. The page's `nav_rows`/`decorate_navigation` are the two declarations the shell reads, and the fixture
    registers one section over them - what `AppNavigation.register_page` does.
    """
    from src.ui.text import i18n
    from src.ui.pages.proc_page import ProcPagePage
    from src.preview.widgets.controls import PreviewControls
    from src.preview.state import PreviewPhase, PreviewState

    _toolkit(qapp)
    manager = NavigationManager.get_instance()
    before = [owner for owner, _ in manager._sections]
    builder = ProcPagePage()
    root = builder.build()
    i18n.install(root)
    root.resize(1280, 900)
    root.show()
    _settle(qapp)

    # The queue tab: one page row (`widget_22`) with the table as its nested island - the region the user walks.
    host = builder.processSettingsContainer
    host.setCurrentIndex(2)
    builder.renderQueueTab_page.renderQueueListWidget.set_rows(["clip-a.mkv", "clip-b.mkv", "clip-c.mkv"])
    _settle(qapp)

    controls = PreviewControls(builder.previewLabel, pane=builder.previewLabel)
    controls.set_state(PreviewState(phase=PreviewPhase.READY, duration=20.0, produced=10.0, playhead=4.0,
                                    source_frames=480, frames_done=120, output_frames=480, fps=24.0,
                                    has_pair=True))
    _settle(qapp)
    controls._place()          # the overlay's own placement pass (a pane resize does this in the window)

    section = ToolbarRowsSection(root.nav_rows, tag="preview-column")
    root.decorate_navigation(section)
    manager.register(root, section)
    _settle(qapp)

    try:
        yield builder, controls
    finally:
        for owner, _ in list(manager._sections):
            if owner not in before:
                manager.unregister(owner)
        root.close()
        root.deleteLater()
        _settle(qapp)


def _queue_rows(page):
    rows = page.renderQueueTab_page.renderQueueListWidget.body().rows()
    assert rows, "the queue tab must have focusable rows for this test"
    return rows


def _page_rows(page) -> list:
    return [row for row in page.procPage.nav_rows() if row is not None and row.isVisible()]


# -- the horizontal hand-off: queue <-> preview column --------------------------------------------------------


def test_right_from_the_queues_last_row_enters_the_preview_column_and_left_returns(qapp, preview_page):
    page, controls = preview_page
    rows = _queue_rows(page)
    last = rows[-1]
    last.setFocus(Qt.FocusReason.OtherFocusReason)
    _settle(qapp)
    assert _focus() is last

    _press(last, Qt.Key.Key_Right)
    focused = _focus()
    assert page.previewColumn.isAncestorOf(focused), (
        f"Right at the queue's last row did not enter the preview column: {_label(focused)}")
    bar = controls.focus_chain()
    assert focused in bar, f"the column must be entered on its bar row, landed on {_label(focused)}"

    bar[0].setFocus(Qt.FocusReason.OtherFocusReason)
    _settle(qapp)
    _press(bar[0], Qt.Key.Key_Left)
    focused = _focus()
    assert page.renderQueueTab_page.renderQueueListWidget.isAncestorOf(focused), (
        f"Left at the column's edge did not return to the queue: {_label(focused)}")
    assert focused in _queue_rows(page), f"Left landed on a non-row inside the queue: {_label(focused)}"


# -- the vertical walk inside the column ---------------------------------------------------------------------


def test_down_from_the_bar_reaches_the_scrubber_and_up_returns(qapp, preview_page):
    page, controls = preview_page
    bar = controls.focus_chain()
    bar[0].setFocus(Qt.FocusReason.OtherFocusReason)
    _settle(qapp)

    _press(bar[0], Qt.Key.Key_Down)
    assert _focus() is controls.timeline, (
        f"Down from the bar must land on the pane's scrubber, got {_label(_focus())}")

    _press(controls.timeline, Qt.Key.Key_Up)
    assert _focus() in bar, f"Up from the scrubber must return to the bar, got {_label(_focus())}"


def test_up_and_down_walk_every_row_of_the_column(qapp, preview_page):
    page, controls = preview_page
    bar = controls.focus_chain()
    bar[0].setFocus(Qt.FocusReason.OtherFocusReason)
    _settle(qapp)

    _press(bar[0], Qt.Key.Key_Down)                     # bar -> scrubber
    assert _focus() is controls.timeline
    _press(controls.timeline, Qt.Key.Key_Down)          # scrubber -> time codes
    focused = _focus()
    assert page.widget_30.isAncestorOf(focused), (
        f"Down from the scrubber must reach the time-code band, got {_label(focused)}")

    _press(focused, Qt.Key.Key_Up)                      # time codes -> scrubber
    assert _focus() is controls.timeline, f"Up from the time codes missed the scrubber: {_label(_focus())}"
    _press(controls.timeline, Qt.Key.Key_Up)            # scrubber -> bar
    assert _focus() in bar, f"Up from the scrubber missed the bar: {_label(_focus())}"


def test_left_right_on_the_scrubber_seek_through_the_navigation_section(qapp, preview_page):
    """The focused scrubber's arrows seek and stay on the timeline; Shift keeps its 10 s jump.

    This goes through the real page section + NavigationManager (ToolbarRowsSection trial-dispatch), not a direct
    widget call: before the `accepts_idle_arrows` hook the section kept Left/Right for row navigation and the
    timeline never saw them; without the modifier-preserving trial dispatch Shift+Right would read as Right.
    """
    from src.preview.state import PreviewCommand

    page, controls = preview_page
    timeline = controls.timeline
    timeline.setFocus(Qt.FocusReason.OtherFocusReason)
    _settle(qapp)
    assert _focus() is timeline
    emitted: list[tuple[object, object]] = []
    controls.commandRequested.connect(lambda command, value: emitted.append((command, value)))

    _press(timeline, Qt.Key.Key_Right)
    assert _focus() is timeline, f"Right left the focused scrubber: {_label(_focus())}"
    QTest.keyClick(timeline, Qt.Key.Key_Right, Qt.KeyboardModifier.ShiftModifier)
    _settle(qapp)
    assert _focus() is timeline, f"Shift+Right left the focused scrubber: {_label(_focus())}"
    _press(timeline, Qt.Key.Key_Space)
    assert _focus() is timeline
    assert emitted == [
        (PreviewCommand.SEEK_TO, pytest.approx(5.0)),
        (PreviewCommand.SEEK_TO, pytest.approx(15.0)),
        (PreviewCommand.PLAY_PAUSE, None),
    ]
    _press(timeline, Qt.Key.Key_Up)
    assert _focus() in controls.focus_chain(), "Up must still return to the bar"


# -- the typed fields are not arrow sinks ---------------------------------------------------------------------


def test_a_time_field_hands_up_down_to_the_row_and_steps_with_page_keys(qapp, preview_page):
    page, controls = preview_page
    field = page.startTimeSpinBox
    field.setFocus(Qt.FocusReason.OtherFocusReason)
    _settle(qapp)
    assert _focus() is field
    before = field.value()

    # The toolkit contract itself (NAVIGATION.md §1.1): a typed spin field ignores Up/Down, so the row keeps them.
    assert ToolbarRowsSection._widget_handles(Qt.Key.Key_Up, field) is False
    assert ToolbarRowsSection._widget_handles(Qt.Key.Key_Down, field) is False

    _press(field, Qt.Key.Key_Up)
    assert _focus() is controls.timeline, f"Up on a time field must navigate, got {_label(_focus())}"
    assert field.value() == before, "a navigation arrow changed the field's value"

    # Down is the page's bottom edge (the time-code band is the column's last row); what is asserted here is that the
    # FIELD did not claim the key to step its value - the row model owns it.
    field.setFocus(Qt.FocusReason.OtherFocusReason)
    _settle(qapp)
    _press(field, Qt.Key.Key_Down)
    assert field.value() == before, "Down on a time field stepped the value instead of navigating"
    assert page.widget_30.isAncestorOf(_focus()), "Down left the time-code row without navigating"

    # Stepping is PageUp/PageDown - keys no navigation section claims.
    _press(field, Qt.Key.Key_PageUp)
    assert field.value() != before, "PageUp did not step the field"
    assert _focus() is field, "stepping moved the focus"


# -- the page scroller is a stop, never an arrow sink ---------------------------------------------------------


def test_the_page_scroller_hands_its_arrows_to_the_rows(qapp, preview_page):
    page, _controls = preview_page
    scroller = page.pageScroll
    assert scroller.objectName() == "procPageScroll"
    assert accepts_keyboard_focus(scroller), "the page scroller is still the Tab stop the shell exposes"

    scroller.setFocus(Qt.FocusReason.OtherFocusReason)
    _settle(qapp)
    assert _focus() is scroller

    _press(scroller, Qt.Key.Key_Down)
    focused = _focus()
    assert focused is not scroller, "Down on the page scroller was still swallowed by the scroll pane"
    assert any(_inside(row, focused) for row in _page_rows(page)), (
        f"Down from the scroller did not land in the page's rows: {_label(focused)}")

    scroller.setFocus(Qt.FocusReason.OtherFocusReason)
    _settle(qapp)
    _press(scroller, Qt.Key.Key_Up)
    focused = _focus()
    assert focused is not scroller, "Up on the page scroller was still swallowed by the scroll pane"
    assert page.previewColumn.isAncestorOf(focused), (
        f"Up from the scroller must reach the last row (the preview column), got {_label(focused)}")


# -- the row model adds no focus stop -------------------------------------------------------------------------


def test_the_preview_rows_use_only_controls_that_were_already_tab_stops(qapp, preview_page):
    page, _controls = preview_page
    declared = page.preview_nav_rows()
    assert declared, "the preview column declares no row"

    declared_members = {widget for row in declared for widget in row}
    inside = {widget for widget in page.previewColumn.findChildren(QWidget)
              if accepts_keyboard_focus(widget) and widget.isVisible()}
    assert declared_members == inside, (
        "the declared rows and the column's Tab stops disagree: "
        f"missing={[w.objectName() or type(w).__name__ for w in inside - declared_members]}, "
        f"extra={[w.objectName() or type(w).__name__ for w in declared_members - inside]}")
    for widget in declared_members:
        assert accepts_keyboard_focus(widget), f"{_label(widget)} is not a Tab stop - the row invented focusability"

    # Containers are not focus stops: the wave adds rows over controls that already existed.
    assert not accepts_keyboard_focus(page.previewColumn)
    assert not accepts_keyboard_focus(page.previewSubContainer)
    assert not accepts_keyboard_focus(page.widget_30)
