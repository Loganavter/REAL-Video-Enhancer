"""The preview splitter is LIVE: nothing is frozen or pinned for a gesture (2026-12-01).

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

from src.ui.layout.layout_policy import BODY_INSET_PX, PANE_FLOOR_PX  # noqa: E402
from src.ui.pages.general_settings import (  # noqa: E402
    INFO_ARROW_COLUMN_PX,
    INFO_STAGE_ORDER,
    ribbon_columns_for,
)
from src.ui.pages.proc_page import SPLIT_SAVE_DELAY_MS  # noqa: E402
from sli_ui_toolkit.ui.managers.ui_scale import scaled_px  # noqa: E402

WINDOW_SIZE = (1163, 900)


@pytest.fixture()
def process_state():
    """Leave the process-wide factor and language where they were: the singletons outlive a test."""
    from src.ui.text import i18n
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

    from src.ui.text import i18n
    from src.ui.theme import toolkit_boot
    from src.ui.theme import toolkit_theme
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
    """The ribbon's arrangement next to the width that actually clips it - the pair a stale reflow separates.

    The width is the CARD's own (`_ribbon_width_px`): the ribbon is a grid inside it with zero margins, so the card is
    the box that can clip a stage. The retired `_ribbon_effective_width` took the smallest width on the ancestor chain
    because a pinned tab host made the card's own box a lie; nothing is pinned now, and a second answer would only
    disagree with the one the card's Resize delivered.
    """
    general = page.generalSettings_page
    margins = general.infoRibbonLayout.contentsMargins()
    available = general._ribbon_width_px() - margins.left() - margins.right()
    # Every cell owns its chevron column now, so the decision charges the text floor plus that column per stage (no
    # shared chevron between two neighbours: the page calls the decision with arrow=0).
    cell = general._ribbon_minimum_px() + scaled_px(INFO_ARROW_COLUMN_PX)
    expected = ribbon_columns_for(available, max(1, cell), 0, len(INFO_STAGE_ORDER))
    return {"available": available, "expected": expected, "columns": general._ribbon_columns,
            "rebuilds": general._ribbon_rebuilds}


def _elided(page) -> list[str]:
    """The stage names painted ELIDED at the current arrangement."""
    from PySide6.QtGui import QFontMetrics

    from sli_ui_toolkit.ui.managers.ui_font import ui_font

    general = page.generalSettings_page
    out = []
    for key, _share in INFO_STAGE_ORDER:
        button = general.infoStages[key]["button"]
        row = general.infoStageRows[key][0]
        needed = QFontMetrics(ui_font(pixel_size=row.size, family=row.family)).horizontalAdvance(row.text or "")
        room = button.region_rect("main").width()      # the caption's own column: the cell minus its chevron
        if needed > room:
            out.append(f"{key} ({room} px for {needed} px: {row.text!r})")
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


def test_the_gesture_pins_nothing_and_states_no_width(qapp, process_state):
    """Press, moves and release: no size pin, no width statement, no second reflow trigger anywhere in it.

    (2026-12-02) the four mechanisms are the defect, not the splitter call - (1) the strips pinned with
    `setFixedWidth`, (2) a debounce deciding WHEN the width is stated, (3) `reflow_ribbon()` called by hand, (4) the
    page width derived by walking the ancestor chain. This test names the first three by their API, so a
    re-introduction is a red line here instead of a silent second path, and it measures the property they were there
    for: the strip IS the pane's width, on every move and after the release, and the plate is one pane gap narrower
    than the strip because that gap is the row layout's margin.

    The fourth (the chain read) is pinned in `test_ribbon_reflow.py::test_a_card_resize_reflows_even_when_the_ribbon_
    host_width_is_pinned`: a narrowed card reflows the ribbon even when the host above it keeps its box.
    """
    shell, window, page = _shell(qapp)
    try:
        general = page.generalSettings_page
        # (1) and (2): the gesture's geometry machinery, by name - not "off", absent.
        for dead in ("_split_frozen", "_split_host_size", "_split_apply", "_applied_column", "_applied_pad",
                     "_strips_pinned", "_apply_column_widths", "_flush_column_width", "_pending_column"):
            assert not hasattr(page, dead), f"the removed width mechanism `{dead}` is back"
        # (3) and (4): the ribbon's own hand-cranked trigger and its chain-derived width.
        for dead in ("reflow_ribbon", "set_ribbon_pin", "_ribbon_pinned", "_ribbon_effective_width"):
            assert not hasattr(general, dead), f"the removed ribbon mechanism `{dead}` is back"

        handle = page.preview_splitter.handle(1)
        lo, hi = _range(page)
        pad = page._transport_plate_pad_px()
        QTest.mousePress(handle, Qt.MouseButton.LeftButton, pos=handle.rect().center())
        _settle(qapp)
        assert page._split_drag is True, "the persistence bracket must still open"
        assert page.processInfoContainer.updatesEnabled() is True, "the preview must keep painting from the press"
        for name in ("bottomMenuSubContainer", "widget_13"):
            strip = getattr(page, name)
            assert (strip.minimumWidth(), strip.maximumWidth()) == (0, 16777215), (
                f"{name} is size-pinned at {strip.minimumWidth()}..{strip.maximumWidth()} px: the column must follow "
                "the pane through its policy, never through a width copied from it")

        for step in range(1, 6):
            target = int(round(lo + (hi - lo) * step / 5))
            _move_to(page, qapp, target)
            assert page.processInfoContainer.updatesEnabled() is True, "a move must not disable preview updates"
            assert page.bottomMenuSubContainer.width() == page.processContainer.width(), (
                "the strip must track the applied pane width on every move")
            assert page.widget_13.width() == page.bottomMenuSubContainer.width() - pad, (
                "the plate must be one pane gap narrower than the strip it lives in")

        QTest.mouseRelease(handle, Qt.MouseButton.LeftButton, pos=handle.rect().center())
        _settle(qapp)
        assert page._split_drag is False, "the persistence bracket must close on release"
        assert page.processInfoContainer.updatesEnabled() is True, "the preview must still paint after the release"
        strip = page.bottomMenuSubContainer
        assert (strip.minimumWidth(), strip.maximumWidth()) == (0, 16777215), (
            "the release re-pinned the strip: the width must stay the layout's, not a number stated after a gesture")
        assert strip.width() == page.processContainer.width(), "the settled strip is not the pane's width"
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


def _oversized(page) -> list[str]:
    """Painted parts that are wider than the box that clips them - a line drawn past its own frame.

    The ribbon's stages are grid children of the card: a stage cell wider than the card is a stage painted under the
    splitter, which is what the owner's screenshot showed. The scroll content has its own box (its viewport) and is
    checked separately in `_settled`.
    """
    general = page.generalSettings_page
    card = general.infoPipelineCard
    oversize = []
    for key, _share in INFO_STAGE_ORDER:
        for part, widget in general.infoStages[key].items():
            if widget.width() > card.width() or widget.x() + widget.width() > card.width():
                oversize.append(f"{key}.{part} spans {widget.x()}..{widget.x() + widget.width()} in a {card.width()} px "
                                f"card")
    return oversize


def _settled(page) -> dict:
    """The state the owner judges: the tab's own boxes, the strip that states them, and the ribbon's arrangement."""
    content = _content(page)
    strip = page.bottomMenuSubContainer
    ribbon = _ribbon_state(page)
    assert content is not None, "the General tab's scroll content was not found - the gate would be blind"
    return {
        "pane": page.processContainer.width(),
        "strip": strip.width(),
        #: The strip's own constraints: `(0, unbounded)` means its width comes from the layout, not from a statement.
        "strip_constraint": (strip.minimumWidth(), strip.maximumWidth()),
        "tab_host": page.processSettingsContainer.width(),
        "content": content.width(),
        "viewport": page.generalSettings_page.scrollArea_4.viewport().width(),
        "card": page.generalSettings_page.infoPipelineCard.width(),
        "ribbon": ribbon,
        "elided": _elided(page),
        "oversized": _oversized(page),
    }


def test_a_slow_gesture_settles_where_a_fast_one_does(qapp, process_state):
    """A SLOW gesture must settle where a FAST one does, and both on the state the visible width allows.

    Owner report, 2026-12-02 (two screenshots of the same gesture): dragging the preview splitter slowly left with
    Upscale on left the General tab at its press width - the ribbon still five wide with elided stage names and the
    Backend / Quality Preset rows cut at the pane's edge - while a fast drag to the same side settled at 4+1 with
    nothing clipped. The state that produced it: `bottomMenuSubContainer` was an ANCESTOR of the card and carried a
    width `setFixedWidth` had copied from the pane, so a strip whose number the pane had outgrown laid the whole tab
    out at that number and the pane clipped its right edge.

    The gesture is driven on the REAL handle: the press and the release go through `QSplitterHandle`, so the page's
    drag bracket, the splitter's own resize of its pane and every resulting Resize are the shipped ones. The moves
    themselves call `QSplitter::moveSplitter`, which is what the handle's own `mouseMoveEvent` calls - an offscreen
    handle cannot resolve the global cursor, so a `QTest.mouseMove` never moves it (measured). Moves, not
    `moveSplitter` alone, are what make the slow case: every one gets its own event-loop turn and the page's save
    debounce (`SPLIT_SAVE_DELAY_MS`) fires between them, while the fast case delivers the same positions in one batch.
    The drag also comes BACK to the wide side, because that restore is the second half of the same bug (a cached
    number that survived the gesture).

    Settled state, asserted against the box a user can see: the content fits its viewport, the strip is the pane's
    width with no constraint of its own, the plate is one pane gap narrower, the ribbon's columns are exactly what the
    card's width allows, no stage name is elided and no painted part extends past the card.
    """
    lo, hi = None, None

    def settle_of(wait_ms: int, steps: int) -> tuple[dict, dict, dict]:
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
            narrow = _settled(page)
            _drag(page, qapp, lo, hi, steps, wait_ms)
            assert page.processContainer.width() == hi, "the gesture did not come back to the wide side"
            restored = _settled(page)
            return pressed, narrow, restored
        finally:
            window.close()

    fast_pressed, fast, fast_back = settle_of(0, 2)
    slow_pressed, slow, slow_back = settle_of(SPLIT_SAVE_DELAY_MS + 60, 6)

    assert fast_pressed["ribbon"]["columns"] == slow_pressed["ribbon"]["columns"] == len(INFO_STAGE_ORDER)
    for name, slow_state, fast_state in (("narrow", slow, fast), ("restored", slow_back, fast_back)):
        assert slow_state == fast_state, (
            f"the {name} state of the slow gesture is {slow_state}, the fast one's is {fast_state} - the tab (or its "
            "ribbon) is left at the width of a statement the pane no longer has")

    # The narrowed state, stated against the box a user can see.
    assert slow["content"] <= slow["viewport"], (
        f"the settings content is {slow['content']} px in a {slow['viewport']} px viewport - rows are cut at the edge")
    assert slow["tab_host"] <= slow["pane"], (
        f"the tab host is {slow['tab_host']} px inside a {slow['pane']} px pane")
    assert slow["content"] <= slow["strip"], "the settings content is wider than the strip that states the column"
    assert slow["strip_constraint"] == (0, 16777215), (
        f"the settled strip carries the constraint {slow['strip_constraint']} - a fixed width is a statement the pane "
        "can outgrow, which is the defect: the width must be the layout's")
    assert slow["strip"] == slow["pane"], (
        f"the strip settled at {slow['strip']} px for a {slow['pane']} px pane")
    assert slow["card"] <= slow["tab_host"], "the pipeline card is wider than the tab it is clipped by"
    assert slow["ribbon"]["columns"] == slow["ribbon"]["expected"], (
        f"the ribbon lays out {slow['ribbon']['columns']} stages per row for {slow['ribbon']['available']} px of "
        f"available width (the arithmetic says {slow['ribbon']['expected']})")
    assert slow["elided"] == [], f"the settled arrangement elides stage names: {slow['elided']}"
    assert slow["oversized"] == [], f"the settled arrangement paints a line past its box: {slow['oversized']}"

    # The restored state: the wide column is back, and the ribbon with it - no residue of the narrow arrangement.
    assert slow_back["strip"] == slow_back["pane"] == hi
    assert slow_back["content"] <= slow_back["viewport"]
    assert slow_back["ribbon"]["columns"] == slow_back["ribbon"]["expected"] == len(INFO_STAGE_ORDER)
    assert slow_back["oversized"] == [], f"the restored arrangement paints a line past its box: {slow_back['oversized']}"


def test_a_gesture_that_comes_back_to_its_press_width_leaves_the_tab_at_the_pane(qapp, process_state):
    """A gesture that ends where it started must still leave the tab laid out at the pane's own width.

    The bug this replaces: `_begin_split_drag` released the strip's fixed width so Qt could lay the tab out live, and
    the release owed the pin back - a gesture that widened and came back to the press width could skip the re-pin, and
    a free strip answers its own `sizeHint` (measured 668 px at 1.0) instead of the 500 px pane. There is nothing to
    release and nothing to re-pin now: the strip takes the layout's width on every pane size, so the answer cannot be
    "the last number stated" and cannot be stale. The gesture below is the one that used to break it - five moves with
    the save debounce firing between them, ending where it started.
    """
    shell, window, page = _shell(qapp)
    try:
        _facts(page, qapp)
        press = page.processContainer.width()
        wide = _range(page)[1]
        pad = page._transport_plate_pad_px()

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
        assert (strip.minimumWidth(), strip.maximumWidth()) == (0, 16777215), (
            f"the strip came out of the gesture at {strip.minimumWidth()}..{strip.maximumWidth()} px: the width must "
            "stay the layout's, not a number a release wrote")
        assert strip.width() == press, (
            f"the strip is {strip.width()} px for a {press} px pane - the tab's box is not the pane's")
        assert page.widget_13.width() == press - pad, (
            f"the plate is {page.widget_13.width()} px for a {press} px pane and a {pad} px pad")
        settled = _settled(page)
        assert settled["content"] <= settled["viewport"], "the settings content does not fit the viewport it is shown in"
        assert settled["ribbon"]["columns"] == settled["ribbon"]["expected"]
        assert settled["oversized"] == [], f"a line is painted past its box: {settled['oversized']}"
    finally:
        window.close()
