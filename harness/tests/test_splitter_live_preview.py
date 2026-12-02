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
from PySide6.QtWidgets import QMainWindow, QWidget  # noqa: E402

if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")

from src.ui.layout_policy import BODY_INSET_PX, PANE_FLOOR_PX  # noqa: E402
from src.ui.pages.general_settings import (  # noqa: E402
    INFO_ARROW_COLUMN_PX,
    INFO_STAGE_ORDER,
    ribbon_columns_for,
)
from src.ui.pages.proc_page import SPLIT_SAVE_DELAY_MS  # noqa: E402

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



def _facts(page, qapp) -> None:
    """Give the pane the real pipeline the owner's screenshots show.

    The ribbon card is HIDDEN while the pane has no facts (`set_pipeline(None)`); a hidden card has no real width
    (100 px placeholder) and `_ribbon_width_known` stays False, so a fixture that skips this measures an empty pane
    and every width assertion is meaningless.
    """
    from src.ui.pages.general_settings import PipelineFacts, PipelineStage

    page.generalSettings_page.set_pipeline(PipelineFacts(
        stages=(
            PipelineStage("Interpolate", True, "", 2),
            PipelineStage("Decompress", False),
            PipelineStage("Denoise", True, "drunet_color.pth"),
            PipelineStage("Deblur", False),
            PipelineStage("Upscale", True, "2x-Futsuu-Anime(1).pth", 2),
        ),
        backend="tensorrt", preset="fast", reuse=True, by_cel=True,
    ))
    _settle(qapp)


def _geometry(page) -> tuple:
    """Everything a deferred reflow could leave behind at an intermediate value (fixture geometry)."""
    splitter = page.preview_splitter
    content = _content(page)
    return (
        tuple(splitter.sizes()),
        page.processContainer.width(),
        page.bottomMenuSubContainer.width(),
        page.renderRow.width(),
        page.processSettingsContainer.width(),
        page.generalSettings.width(),
        None if content is None else content.width(),
    )


def _content(page):
    """The General tab's scroll content: its width IS the settings reflow's answer.

    The old check searched for `scrollAreaWidgetContents_4` under `page.pageScrollBody`'s type (`SurfaceScrollArea`), so
    `findChild` answered `None` and the content width was never compared - the final-geometry gate was blind exactly
    where a stale column lands. The content is a plain `QWidget` (the scroll area's `widget()`), so ask by name under
    the General page and fall back to the area's own widget.
    """
    content = page.generalSettings.findChild(QWidget, "scrollAreaWidgetContents_4")
    if content is None:
        general = page.generalSettings_page
        area = getattr(general, "scrollArea_4", None)
        content = area.widget() if area is not None else None
    return content


def _ribbon_state(page) -> dict:
    """The ribbon's arrangement next to the width that actually clips it - the pair a stale reflow separates."""
    general = page.generalSettings_page
    margins = general.infoRibbonLayout.contentsMargins()
    available = general._ribbon_effective_width() - margins.left() - margins.right()
    arrow = general.infoArrows[0].width() if general.infoArrows else INFO_ARROW_COLUMN_PX
    expected = ribbon_columns_for(available, general._ribbon_minimum_px(), max(1, arrow), len(INFO_STAGE_ORDER))
    return {"available": available, "expected": expected, "columns": general._ribbon_columns,
            "rebuilds": general._ribbon_rebuilds}


def _elided(page) -> list[str]:
    """The stage names painted ELIDED at the current arrangement."""
    general = page.generalSettings_page
    out = []
    for key, _share in INFO_STAGE_ORDER:
        name = general.infoStages[key]["name"]
        original = getattr(name, "get_original_text", None)
        painted = original() if callable(original) else name.text()
        if painted != name.text() or name.width() < name.sizeHint().width():
            out.append(f"{key} ({name.width()} px for {name.sizeHint().width()} px: {painted!r})")
    return out


def _move_to(page, qapp, target: int) -> None:
    page.preview_splitter.moveSplitter(target, 1)
    qapp.processEvents()


def _drag(page, qapp, start: int, end: int, steps: int, wait_ms: int = 0) -> None:
    """A gesture on the real handle from `start` to `end`, then the save debounce's own settle.

    `wait_ms` above `SPLIT_SAVE_DELAY_MS` is what makes it SLOW in the owner's sense: every move gets its own
    event-loop turn AND the page's save debounce fires between moves. The fast case is the same gesture with no wait,
    which Qt delivers as one batch.
    """
    handle = page.preview_splitter.handle(1)
    QTest.mousePress(handle, Qt.MouseButton.LeftButton, pos=handle.rect().center())
    _settle(qapp)
    for step in range(1, steps + 1):
        _move_to(page, qapp, int(round(start + (end - start) * step / steps)))
        if wait_ms:
            QTest.qWait(wait_ms)
            qapp.processEvents()
    QTest.mouseRelease(handle, Qt.MouseButton.LeftButton, pos=handle.rect().center())
    _settle(qapp)
    QTest.qWait(SPLIT_SAVE_DELAY_MS + 60)      # the deferred settings write, and anything it schedules
    _settle(qapp)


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


def _settled(page) -> dict:
    """The state the owner judges: the tab's own boxes, the strip that states them, and the ribbon's arrangement."""
    content = _content(page)
    strip = page.bottomMenuSubContainer
    ribbon = _ribbon_state(page)
    assert content is not None, "the General tab's scroll content was not found - the gate would be blind"
    return {
        "pane": page.processContainer.width(),
        "strip": strip.width(),
        "strip_fixed": (strip.minimumWidth(), strip.maximumWidth()),
        "tab_host": page.processSettingsContainer.width(),
        "content": content.width(),
        "viewport": page.generalSettings_page.scrollArea_4.viewport().width(),
        "card": page.generalSettings_page.infoPipelineCard.width(),
        "ribbon": ribbon,
        "elided": _elided(page),
    }


def test_a_slow_gesture_settles_where_a_fast_one_does(qapp, process_state):
    """A SLOW drag to the left must land on the same tab, ribbon and rows as a FAST drag to the same side.

    Owner report, 2026-12-02 (two screenshots of the same gesture): dragging the preview splitter slowly left with
    Upscale on left the General tab at its press width - the ribbon still five wide with elided stage names and the
    Backend / Quality Preset rows cut at the pane's edge - while a fast drag to the same side settled at 4+1 with
    nothing clipped. The state that produces it is measured here: `bottomMenuSubContainer` is an ANCESTOR of the
    card, so a strip left fixed at a width the pane no longer has lays the whole tab out at that width and the pane
    clips its right edge (that is the "painted at its press width" screenshot).

    The slow gesture is the owner's: every move gets its own event-loop turn and the page's save debounce
    (`SPLIT_SAVE_DELAY_MS`) fires between moves. The fast one is the same path with no wait. Both end at the narrow
    side; the settled state must be identical, and it must be the state the visible width allows:
    the content fits its viewport, the tab host fits the pane, the strips state the pane's own width, and the ribbon
    is arranged for the width that clips it with every stage name whole.
    """
    lo, hi = None, None

    def settle_of(wait_ms: int, steps: int) -> tuple[dict, dict]:
        nonlocal lo, hi
        shell, window, page = _shell(qapp)
        try:
            _facts(page, qapp)
            lo, hi = _range(page)
            _move_to(page, qapp, hi)      # press at the wide column: the owner's five-wide ribbon
            _settle(qapp)
            assert page.generalSettings_page._ribbon_columns == len(INFO_STAGE_ORDER), (
                "the fixture did not start from the five-wide arrangement")
            pressed = _settled(page)
            _drag(page, qapp, page.processContainer.width(), lo, steps, wait_ms)
            assert page.processContainer.width() == lo, "the gesture did not reach its own end position"
            return pressed, _settled(page)
        finally:
            window.close()

    fast_pressed, fast = settle_of(0, 2)
    slow_pressed, slow = settle_of(SPLIT_SAVE_DELAY_MS + 60, 6)

    assert fast_pressed["ribbon"]["columns"] == slow_pressed["ribbon"]["columns"] == len(INFO_STAGE_ORDER)
    assert slow == fast, (
        f"the slow gesture settled on {slow}, the fast one on {fast} - the tab (or its ribbon) is left at the width "
        f"of a statement the pane no longer has")

    # The settled state, stated against the box a user can see.
    assert slow["content"] <= slow["viewport"], (
        f"the settings content is {slow['content']} px in a {slow['viewport']} px viewport - rows are cut at the edge")
    assert slow["tab_host"] <= slow["pane"], (
        f"the tab host is {slow['tab_host']} px inside a {slow['pane']} px pane")
    assert slow["content"] <= slow["strip"], "the settings content is wider than the strip that states the column"
    assert slow["strip_fixed"] == (slow["pane"], slow["pane"]), (
        f"the release left the strip at {slow['strip_fixed']} instead of the {slow['pane']} px pane")
    assert slow["card"] <= slow["tab_host"], "the pipeline card is wider than the tab it is clipped by"
    assert slow["ribbon"]["columns"] == slow["ribbon"]["expected"], (
        f"the ribbon lays out {slow['ribbon']['columns']} stages per row for {slow['ribbon']['available']} px of "
        f"available width (the arithmetic says {slow['ribbon']['expected']})")
    assert slow["elided"] == [], f"the settled arrangement elides stage names: {slow['elided']}"


def test_a_gesture_that_comes_back_to_its_press_width_re_pins_the_strips(qapp, process_state):
    """A gesture that ends where it started must still leave the strips stating the pane's width.

    `_begin_split_drag` releases the two strips (`min 0` / `max unbounded`) so Qt lays the tab out live, and the
    release owes the width statement back. The no-op guard used to compare the width to the LAST STATED number only:
    a drag that widened and came back to the press width produced no pending width, its statement re-stated a number
    equal to `_applied_column`, and the guard skipped it - the strips stayed free. A free strip answers its own
    `sizeHint` (measured 668 px at 1.0) instead of the pane, which is the tab-wide box a later layout (or a narrower
    pane) turns into the clipped "press width" tab. The invariant is the one the release already promises: after the
    gesture the strips are FIXED at the pane.
    """
    shell, window, page = _shell(qapp)
    try:
        _facts(page, qapp)
        press = page.processContainer.width()
        wide = _range(page)[1]
        plate = max(0, press - page._transport_plate_pad_px())

        handle = page.preview_splitter.handle(1)
        QTest.mousePress(handle, Qt.MouseButton.LeftButton, pos=handle.rect().center())
        _settle(qapp)
        for target in (press + 40, wide, wide, press + 60, press):
            _move_to(page, qapp, target)
            QTest.qWait(SPLIT_SAVE_DELAY_MS + 40)          # the owner's slow gesture: the debounce fires in between
            qapp.processEvents()
        QTest.mouseRelease(handle, Qt.MouseButton.LeftButton, pos=handle.rect().center())
        _settle(qapp)
        QTest.qWait(SPLIT_SAVE_DELAY_MS + 60)
        _settle(qapp)

        assert page.processContainer.width() == press, "the gesture did not come back to its press width"
        assert page._split_drag is False, "the release did not close the gesture"
        strip = page.bottomMenuSubContainer
        assert (strip.minimumWidth(), strip.maximumWidth()) == (press, press), (
            f"the release left the strip at {strip.minimumWidth()}..{strip.maximumWidth()} px for a {press} px pane: "
            f"the width statement was skipped as a repeat, so the tab's box is the strip's own size hint")
        assert (page.widget_13.minimumWidth(), page.widget_13.maximumWidth()) == (plate, plate), (
            f"the plate strip is left at {page.widget_13.minimumWidth()}..{page.widget_13.maximumWidth()} px")
        settled = _settled(page)
        assert settled["content"] <= settled["viewport"], "the settings content does not fit the viewport it is shown in"
        assert settled["ribbon"]["columns"] == settled["ribbon"]["expected"]
    finally:
        window.close()
