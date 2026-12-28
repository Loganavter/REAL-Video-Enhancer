"""What one LIVE drag of the preview splitter costs (2026-12-01).

The user saw the freeze build and decided: "нужно убрать подход фриза и обновлять постоянно" - remove the freeze
approach and update constantly. The old cut froze the preview's updates and pinned the tab host and ribbon for the
gesture: it measured 1.96x faster, but the frozen QRhi pane died mid-drag and the column blanked. Speed bought that way
is not a usable drag, so the freeze is gone. The two strips that carry the fixed width are unpinned for the gesture,
Qt resizes them with the pane on every pixel, and their Resize events reflow the General tab and its ribbon live; the
explicit width statement is still deferred to release, so the final geometry is unchanged.

**Recorded on this tree, offscreen, the real `MainWindowShell` at 1.0/1163x900 with the General tab current and the
upscale section open, the splitter dragged over its whole range in 60 steps (`moveSplitter` + `processEvents` per
step), medians of 3 rounds, this host (fixture, not a claim about another machine):**

* one reflow per pixel (no handle pressed): **738 ms per gesture (~12.3 ms/step)**;
* the same 60 moves with the handle held, live: **720 ms per gesture (~12.0 ms/step)** - ratio 0.97, i.e. the same
  work. The earlier freeze reached ~487 ms only by not doing the reflow at all; that is the behaviour being removed.

There is therefore no speedup to pin any more. This file's ceiling is a floor for this host (`GESTURE_COST_CEILING_MS`)
that scales with the same-run per-pixel median (`GESTURE_COST_RATIO`), so a slower machine is not misread as a
regression: live updates must stay in the same cost class as per-pixel, while a genuine runaway reflow loop (live over
1.25x per-pixel) still trips the gate. It also checks the thing that actually matters: **the strips follow the
applied width during the drag**, the preview keeps painting, and the gesture lands on exactly the geometry a single
`moveSplitter` produces. `stack` drags move heights, so no width is written per pixel there.

What each pin proves:

* **the live gesture is recorded under `max(GESTURE_COST_CEILING_MS, baseline * GESTURE_COST_RATIO)` and its strips
  track the pane** - `bottomMenuSubContainer` equals `processContainer` mid-gesture, and the tab host keeps its
  updates enabled;
* **the gesture lands on the geometry a single move produces** - the classic deferred-reflow bug is a page left at an
  intermediate width, so the split, the strips, the tab host and the General tab's scroll content are compared against
  a fresh single `moveSplitter` to the same position;
* **a move that changes nothing writes nothing** - a move to the width already in force posts no layout request at
  all, which is what makes a drag held at a floor free.

Everything is offscreen and builds the real shell; the compiled resource blob is stubbed because a test tree has no
build step for it.
"""

from __future__ import annotations

import statistics
import sys
import time
import types

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

from PySide6.QtCore import QEvent, QObject, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QMainWindow  # noqa: E402

if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")

from src.ui.layout.layout_policy import BODY_INSET_PX, PANE_FLOOR_PX  # noqa: E402

#: The size every other layout gate measures the shell at (`test_preview_splitter.py`, `test_page_fit_box.py`).
WINDOW_SIZE = (1163, 900)

#: One gesture, in steps: the whole range of the 1.0 splitter (500 px column floor -> preview floor) in 60 moves.
STEPS = 60

#: Rounds per path; the comparison uses the medians, so one scheduling hiccup cannot fail the pin.
ROUNDS = 3

#: Recorded live cost: 720 ms for 60 moves (median of 3 rounds, this host). The ceiling is ~1.7x that figure - it
#: catches a runaway reflow loop, not a speedup: the user chose constant updates over the frozen, faster drag.
#: It is a floor for this host: the effective gate is max(this, same-run per-pixel baseline * GESTURE_COST_RATIO)
#: so a slower machine (both paths scale together) is not misread as a regression.
GESTURE_COST_CEILING_MS = 1200.0

#: How far the live gesture may run above the same-run per-pixel path. The two paths do the same reflow work (ratio
#: ~1.0 on the host), so this still catches a genuine runaway loop while scaling with machine speed.
GESTURE_COST_RATIO = 1.25


@pytest.fixture()
def process_state():
    """Leave the process-wide factor and language where they were: the singleton outlives a test."""
    from src.ui.text import i18n
    from sli_ui_toolkit.managers import UiScale

    scale = UiScale.get_instance()
    factor_before = scale.factor()
    language_before = i18n.current_language()
    yield scale
    scale.set_factor(factor_before)
    i18n.configure_i18n(language_before)


from qt_test_helpers import settle_turns_10 as _settle


def _shell(qapp, factor: float, *, size=WINDOW_SIZE):
    """The real window at `factor`, on the process page, with the General tab current and upscale OPEN.

    Upscale open is the state with the most rows in the tab (`test_general_tab_fit.py` opens it the same way): the
    cost being pinned is the settings reflow, so the measurement asks for the heaviest one.
    """
    from PySide6.QtWidgets import QStackedWidget

    from src.ui.text import i18n
    from src.ui.theme import toolkit_boot
    from src.ui.theme import toolkit_theme
    from src.ui.shell.window import MainWindowShell
    from sli_ui_toolkit.managers import UiScale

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
    page.generalSettings_page.generalUpscaleContainer.setVisible(True)
    page.processSettingsContainer.setCurrentIndex(0)
    _settle(qapp)
    return shell, window, page


def _range(page) -> tuple[int, int]:
    """The side drag's own range, from the page's floors: the column's content floor to the preview's 320 px floor."""
    body = page.pageScroll.viewport().width() - BODY_INSET_PX
    return page._column_floor_px(), body - page.preview_splitter.handleWidth() - PANE_FLOOR_PX


def _drag(page, qapp, *, press: bool, steps: int = STEPS) -> tuple[list[float], int]:
    """Move the boundary across its range in `steps`, `processEvents()` after each move - what a drag does.

    `press` is the only difference between the two paths: with it the handle is under the mouse, so the page freezes
    its contents for the gesture (what a user does); without it every move is an immediate reflow (what the old slot
    did, and what a programmatic `setSizes` still does). Returns the per-step milliseconds and the width the last move
    landed on.
    """
    splitter = page.preview_splitter
    handle = splitter.handle(1)
    lo, hi = _range(page)
    if press:
        QTest.mousePress(handle, Qt.MouseButton.LeftButton, pos=handle.rect().center())
        qapp.processEvents()
    times: list[float] = []
    target = lo
    try:
        for step in range(steps):
            target = int(round(lo + (hi - lo) * (step + 1) / steps))
            started = time.perf_counter()
            splitter.moveSplitter(target, 1)
            qapp.processEvents()
            times.append((time.perf_counter() - started) * 1000.0)
    finally:
        if press:
            QTest.mouseRelease(handle, Qt.MouseButton.LeftButton, pos=handle.rect().center())
            qapp.processEvents()
    return times, target


def _geometry(page) -> tuple:
    """Everything a deferred reflow could leave behind at an intermediate value."""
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


def _reset(page, qapp) -> None:
    """Back to the range's start without a press (so the strips are applied immediately), then settle."""
    page.preview_splitter.moveSplitter(_range(page)[0], 1)
    _settle(qapp)


# --- the cost ----------------------------------------------------------------------------------------------------


def test_a_live_gesture_records_its_cost_and_follows_the_handle(qapp, process_state):
    """A held drag is recorded under a same-run-scaled ceiling and its strips follow the applied pane width.

    There is no speedup to claim: the user removed the freeze (2026-12-01), so the held handle does the same reflow
    work as the per-pixel path (recorded 720 ms vs 738 ms on this host, medians of 3 rounds). The ceiling is
    `max(GESTURE_COST_CEILING_MS, baseline * GESTURE_COST_RATIO)` - a floor for this host that scales with the
    same-run per-pixel median, so a slower machine is not misread as a regression while a live path over 1.25x
    per-pixel (a runaway reflow loop) still fails. The correctness check is the live strip width, which would stay
    at the press width if the freeze came back.
    """
    shell, window, page = _shell(qapp, 1.0)
    try:
        frozen_start = page.bottomMenuSubContainer.width()
        per_pixel, gesture = [], []

        # One throwaway round each: the first gesture pays for whatever is still cold (fonts, the tab's first pass).
        _drag(page, qapp, press=False)
        _reset(page, qapp)
        _drag(page, qapp, press=True)
        _reset(page, qapp)

        for _ in range(ROUNDS):
            per_pixel.append(sum(_drag(page, qapp, press=False)[0]))
            _reset(page, qapp)
            gesture.append(sum(_drag(page, qapp, press=True)[0]))
            _reset(page, qapp)

        baseline = statistics.median(per_pixel)
        after = statistics.median(gesture)
        ceiling = max(GESTURE_COST_CEILING_MS, baseline * GESTURE_COST_RATIO)
        assert after < ceiling, (
            f"a live 60-step gesture took {after:.0f} ms (ceiling {ceiling:.0f} ms = "
            f"max({GESTURE_COST_CEILING_MS:.0f} ms, {GESTURE_COST_RATIO:g} x {baseline:.0f} ms)); "
            f"the per-pixel path on the same run is {baseline:.0f} ms - "
            f"live updates must stay in the same cost class as per-pixel, the ceiling catches a runaway reflow loop")

        # The live truth: mid-gesture the column's settings strip FOLLOWS the pane the splitter just applied, and the
        # tab host is still painted. A strip left at the press width means the fixed-width freeze came back.
        handle = page.preview_splitter.handle(1)
        QTest.mousePress(handle, Qt.MouseButton.LeftButton, pos=handle.rect().center())
        _settle(qapp)
        lo, hi = _range(page)
        for step in range(STEPS):
            page.preview_splitter.moveSplitter(int(round(lo + (hi - lo) * (step + 1) / STEPS)), 1)
            qapp.processEvents()
        assert page.processSettingsContainer.updatesEnabled() is True, (
            "the tab host must stay PAINTED during a drag: freezing its updates blanks the column (2026-11-28: "
            "\"при движении сплиттера весь контент таба скрывается\")")
        mid = (page.processContainer.width(), page.bottomMenuSubContainer.width())
        assert mid == (hi, hi), (
            f"mid-gesture the pane is {mid[0]} px but its strip is {mid[1]} px (press width {frozen_start}); a live "
            f"drag reflows both to {hi} px - a strip stuck at the press width is the removed freeze")
        QTest.mouseRelease(handle, Qt.MouseButton.LeftButton, pos=handle.rect().center())
        _settle(qapp)
    finally:
        window.close()


# --- the deferred reflow lands where a single move lands ----------------------------------------------------------


def test_the_gesture_lands_on_the_geometry_a_single_move_produces(qapp, process_state):
    """A live drag must not leave the page at an intermediate width - the classic deferred-reflow bug.

    The gesture repaints every pixel; the explicit width is still stated once, on release. The same position reached
    with one programmatic `moveSplitter` must give the identical page: the split, both strips, the tab host, the
    General tab and
    its scroll content (the last one is the settings reflow's own answer - the value that would stay stale if the
    release forgot to flush).
    """
    shell, window, page = _shell(qapp, 1.0)
    try:
        _drag(page, qapp, press=True)
        _settle(qapp)
        landed = _geometry(page)
        lo, hi = _range(page)
        assert page.processContainer.width() == hi, "the gesture did not reach the end of its own range"
        assert page.bottomMenuSubContainer.width() == hi, "the release did not state the final width on the strip"

        # Drive away and back with ONE move: the deferred path's answer has to match the immediate one exactly.
        page.preview_splitter.moveSplitter(lo, 1)
        _settle(qapp)
        page.preview_splitter.moveSplitter(hi, 1)
        _settle(qapp)
        assert _geometry(page) == landed, (
            f"the gesture landed on {landed}, a single move on {_geometry(page)} - a deferred reflow left the page at "
            "an intermediate width")
    finally:
        window.close()


# --- a repeat is not a reflow ------------------------------------------------------------------------------------


class _LayoutRequests(QObject):
    """Count `LayoutRequest` events on the column's settings strip."""

    def __init__(self, parent: QObject) -> None:
        super().__init__(parent)
        self.count = 0

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 - Qt API
        if event.type() == QEvent.Type.LayoutRequest:
            self.count += 1
        return False


def test_a_move_that_changes_nothing_writes_nothing(qapp, process_state):
    """A move onto the width already in force posts no layout request at all.

    The old slot re-stated both widths on every `splitterMoved`, and a drag held against a floor keeps emitting moves
    with the same position - a write whose value did not change is still a layout request, so the strip is watched
    directly. Since 2026-12-02 there is nothing to re-state (the strip answers its layout), and the invariant survives
    in the stronger form: repeating the move itself must not post one either.
    """
    shell, window, page = _shell(qapp, 1.0)
    try:
        page.preview_splitter.moveSplitter(600, 1)
        _settle(qapp)
        column = page.processContainer.width()
        assert page.bottomMenuSubContainer.width() == column

        counter = _LayoutRequests(page.bottomMenuSubContainer)
        page.bottomMenuSubContainer.installEventFilter(counter)
        try:
            # Drain what the layout pass above already queued: the count below is about the repeats only.
            _settle(qapp)
            counter.count = 0
            for _ in range(5):
                page.preview_splitter.moveSplitter(column, 1)
                _settle(qapp)
            assert counter.count == 0, (
                f"{counter.count} layout request(s) for a width already in force ({column} px)")
        finally:
            page.bottomMenuSubContainer.removeEventFilter(counter)
    finally:
        window.close()
