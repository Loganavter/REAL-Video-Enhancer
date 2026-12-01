"""The preview splitter is LIVE: nothing is frozen or pinned for a gesture (owner, 2026-12-01).

*"нужно убрать подход фриза и обновлять постоянно"* - the freeze approach goes away. Every pane keeps painting, the
two column strips follow the splitter's pane on each pixel, and the General tab and its ribbon reflow from the Resize
events that follow. The old cut froze the QRhi preview and pinned the tab host and ribbon; the owner saw the QRhi pane
die mid-drag. This file pins the absence of that machinery, not a speedup (the cost is recorded in
`test_splitter_drag_cost.py`).

**Fixture, not a measurement.** Every width below is read from a real `MainWindowShell` built in an offscreen
`QApplication` at factor 1.0/1163x900 - synthetic geometry for the assertions, never a timing or a claim about a
machine. The compiled resource blob is stubbed because a test tree has no build step for it.
"""

from __future__ import annotations

import sys
import types

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QMainWindow  # noqa: E402

if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")

from src.ui.layout_policy import BODY_INSET_PX, PANE_FLOOR_PX  # noqa: E402

WINDOW_SIZE = (1163, 900)


@pytest.fixture()
def process_state():
    """Leave the process-wide factor and language where they were: the singletons outlive a test."""
    from src.ui import i18n
    from sli_ui_toolkit.ui.managers.ui_scale import UiScale

    scale = UiScale.get_instance()
    factor_before = scale.factor()
    language_before = i18n.current_language()
    yield scale
    scale.set_factor(factor_before)
    i18n.configure_i18n(language_before)


def _settle(qapp, turns: int = 10) -> None:
    for _ in range(turns):
        qapp.processEvents()


def _shell(qapp, factor: float = 1.0, *, size=WINDOW_SIZE):
    """The real window on the process page, General tab current - the pane geometry is a fixture, not a measurement."""
    from PySide6.QtWidgets import QStackedWidget

    from src.ui import i18n, toolkit_boot, toolkit_theme
    from src.ui.shell.window import MainWindowShell
    from sli_ui_toolkit.ui.managers.ui_scale import UiScale

    UiScale.get_instance().set_factor(factor)
    i18n.configure_i18n("en")
    toolkit_boot.ensure()
    toolkit_theme.install(qapp)
    window = QMainWindow()
    shell = MainWindowShell()
    shell.build(window)
    window.resize(*size)
    window.show()
    _settle(qapp)
    window.resize(*size)
    _settle(qapp)
    stack = window.findChild(QStackedWidget, "stackedWidget")
    assert stack is not None, "the nav page stack is missing"
    stack.setCurrentIndex(("home", "more", "proc", "settings", "download").index("proc"))
    page = shell.procPage_page
    page.processSettingsContainer.setCurrentIndex(0)
    _settle(qapp)
    return shell, window, page


def _range(page) -> tuple[int, int]:
    """The side drag's range, from the page's floors: the column's content floor to the preview's pane floor."""
    body = page.pageScroll.viewport().width() - BODY_INSET_PX
    return page._column_floor_px(), body - page.preview_splitter.handleWidth() - PANE_FLOOR_PX


def _geometry(page) -> tuple:
    """Everything a deferred reflow could leave behind at an intermediate value (fixture geometry)."""
    splitter = page.preview_splitter
    content = page.generalSettings.findChild(type(page.pageScrollBody), "scrollAreaWidgetContents_4")
    return (
        tuple(splitter.sizes()),
        page.processContainer.width(),
        page.bottomMenuSubContainer.width(),
        page.renderRow.width(),
        page.processSettingsContainer.width(),
        page.generalSettings.width(),
        None if content is None else content.width(),
    )


def _move_to(page, qapp, target: int) -> None:
    page.preview_splitter.moveSplitter(target, 1)
    qapp.processEvents()


def test_nothing_is_frozen_or_pinned_across_the_whole_gesture(qapp, process_state):
    """Begin, moves and end: updates stay on, no host/size/ribbon pin, no dead freeze state, strips follow the pane."""
    general_before = None
    shell, window, page = _shell(qapp)
    try:
        general = page.generalSettings_page
        general_before = general
        # No residue of the removed machinery - not merely "off", the attributes are gone.
        assert not hasattr(page, "_split_frozen"), "a dead _split_frozen state survived the removal"
        assert not hasattr(page, "_split_host_size"), "a dead _split_host_size state survived the removal"
        assert getattr(general, "_ribbon_pinned", False) is False, "the ribbon pin must not be set at rest"

        handle = page.preview_splitter.handle(1)
        lo, hi = _range(page)
        QTest.mousePress(handle, Qt.MouseButton.LeftButton, pos=handle.rect().center())
        _settle(qapp)
        assert page._split_drag is True, "the persistence bracket must still open"
        assert page.processInfoContainer.updatesEnabled() is True, "the preview must keep painting from the press"
        assert page.processSettingsContainer.minimumWidth() == 0
        assert page.processSettingsContainer.maximumWidth() == 16777215, "the tab host must not be size-pinned"
        assert page.bottomMenuSubContainer.maximumWidth() == 16777215, "the strip must follow the pane"
        assert page.widget_13.maximumWidth() == 16777215, "the render-row strip must follow the pane"
        assert general._ribbon_pinned is False, "the ribbon pin must stay off during the drag"

        for step in range(1, 6):
            target = int(round(lo + (hi - lo) * step / 5))
            _move_to(page, qapp, target)
            assert page.processInfoContainer.updatesEnabled() is True, "a move must not disable preview updates"
            assert page.bottomMenuSubContainer.width() == page.processContainer.width(), (
                "the strip must track the applied pane width on every move")
            assert getattr(general, "_ribbon_pinned", False) is False, "a move must not pin the ribbon"

        QTest.mouseRelease(handle, Qt.MouseButton.LeftButton, pos=handle.rect().center())
        _settle(qapp)
        assert page._split_drag is False, "the persistence bracket must close on release"
        assert page.processInfoContainer.updatesEnabled() is True, "the preview must still paint after the release"
        assert page.bottomMenuSubContainer.maximumWidth() == hi, "the release must re-state the fixed strip width"
        assert getattr(general, "_ribbon_pinned", False) is False, "the ribbon must not be pinned after the release"
        assert general is general_before, "the page must keep the same General pane across the gesture"
    finally:
        window.close()


def test_final_width_equals_a_single_move_to_the_end(qapp, process_state):
    """The live gesture ends on exactly the geometry one `moveSplitter` to the end position produces."""
    shell, window, page = _shell(qapp)
    try:
        handle = page.preview_splitter.handle(1)
        lo, hi = _range(page)
        QTest.mousePress(handle, Qt.MouseButton.LeftButton, pos=handle.rect().center())
        _settle(qapp)
        for step in range(1, 7):
            _move_to(page, qapp, int(round(lo + (hi - lo) * step / 6)))
        QTest.mouseRelease(handle, Qt.MouseButton.LeftButton, pos=handle.rect().center())
        _settle(qapp)
        landed = _geometry(page)
        assert page.processContainer.width() == hi, "the gesture did not reach its own end position"
        assert page.bottomMenuSubContainer.width() == hi, "the release did not state the final strip width"

        # Drive away and back with ONE move: the live path's answer must match the immediate path exactly.
        _move_to(page, qapp, lo)
        _settle(qapp)
        _move_to(page, qapp, hi)
        _settle(qapp)
        assert _geometry(page) == landed, (
            f"the gesture landed on {landed}, a single move on {_geometry(page)} - final geometry diverged")
    finally:
        window.close()
