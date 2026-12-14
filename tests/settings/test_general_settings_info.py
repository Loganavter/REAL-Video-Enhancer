"""The General page's video-info pane: variant A (transition headline, facts grid, run card).

The pane used to be one `RichTextView` document. It is now three toolkit blocks in the page's own column, and the
contract that matters did not change with the shape:

* `GeneralSettingsPage.set_video_info(values)` fills it from the nine `INFO_LABELS` keys, `None` restores the
  nine-row placeholder;
* `video_info_text()` is what the capture probe reads (`FPS: 24.0 -> 24.0` per line, `""` when empty), so the probe
  stops depending on a control;
* a language switch rebuilds the block from the STORED values - names follow the catalogue, values stay byte-identical
  (the regression the old line-rewriting relabel guarded);
* the pane's height is its content's: no 190 px floor, and a filled pane is taller than the empty placeholder.

This module supersedes `test_info_pane_language.py` and `test_info_pane_fit.py`: both pinned the internals of the
removed `RichTextView` (`._markup`, `.label`, `._scroll`) and had nothing left to measure once the widget was gone.

Runs offscreen only. The look at 1.5/2.0 and the live language switch on a real window are `LIVE-PROOF WANTED` in
`DONE.md`.
"""

from __future__ import annotations

import sys
import time
import types
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")

#: The app checkout root: `ProcessTab` pulls `src.constants`, and the suite's conftest puts the backend's `src`
#: first (the same seam `test_preview_state_tick.py` resolves). The app's optional runtime imports are stubbed only
#: when this interpreter lacks them.
_ROOT = str(Path(__file__).resolve().parents[2])
for _name, _attrs in (("cpuinfo", {"get_cpu_info": lambda *a, **k: {}}),
                      ("pypresence", {"Presence": object})):
    try:  # pragma: no cover - the branch depends on the interpreter
        __import__(_name)
    except ModuleNotFoundError:  # pragma: no cover
        _module = types.ModuleType(_name)
        for _attr, _value in _attrs.items():
            setattr(_module, _attr, _value)
        sys.modules[_name] = _module

from src.ui.text import i18n
from src.ui.pages.general_settings import INFO_LABELS, GeneralSettingsPage  # noqa: E402

#: A loaded clip in the app's own shape, keyed by the catalogue names the page lists. The values are formatted by
#: `MainWindow.updateVideoGUIText` (input, output); the pane treats them as opaque strings.
VALUES: dict[str, tuple[str, str]] = {
    "FPS:": ("24.0", "48.0"),
    "Resolution:": ("1440x1080", "2880x2160"),
    "Frame Count:": ("493", "986"),
    "Encoder:": ("hevc", "libx264"),
    "Container:": ("mkv", "mkv"),
    "Color Space:": ("bt709", "bt709"),
    "Pixel Format:": ("yuv420p10le", "yuv420p10le"),
    "Is HDR:": ("False", "False"),
    "Bit Depth:": ("10 bit", "10 bit"),
}

#: The facts grid's six names in Russian (the catalogue's own lines, minus the trailing colon the cells drop).
RU_FACT_NAMES = {
    "Encoder:": "Кодировщик",
    "Container:": "Контейнер",
    "Color Space:": "Цветовое пространство",
    "Pixel Format:": "Формат пикселей",
    "Bit Depth:": "Глубина цвета",
    "Is HDR:": "Поддержка HDR",
}


@pytest.fixture()
def language(qapp):
    """The real i18n module, configured in English and restored afterwards."""
    before = i18n.current_language()
    i18n.configure_i18n("en")
    yield i18n
    i18n.emit_language_changed(before)
    i18n.configure_i18n(before)


def _page(qapp) -> GeneralSettingsPage:
    """A real General Settings page, shown at factor 1.0 with the translator installed on its root."""
    from src.ui.theme import toolkit_boot
    from src.ui.theme import toolkit_theme
    from sli_ui_toolkit.ui.managers.ui_scale import UiScale

    UiScale.get_instance().set_factor(1.0)
    toolkit_boot.ensure()
    toolkit_theme.install(qapp)
    page = GeneralSettingsPage()
    root = page.build()
    i18n.install(root)
    root.resize(900, 1200)
    root.show()
    _settle(qapp)
    page._test_root = root  # keep the root alive for the duration of the test
    return page


def _settle(qapp, rounds: int = 8) -> None:
    for _ in range(rounds):
        qapp.processEvents()


# --- 1. the values, and the placeholder they replace ----------------------------------------------


def test_set_video_info_fills_every_block_and_none_empties_the_pane(language, qapp):
    """No video selected -> NO pane at all. A labelled skeleton with no values was a leftover (measured 2026-11-26)."""
    page = _page(qapp)
    assert not page.infoFilled.isVisible(), "an empty pane must not be painted"

    page.set_video_info(VALUES)
    _settle(qapp)

    assert page.infoFilled.isVisible()
    # transition headline: both sizes, each with its own muted fps/frames line, and the upscale tag
    assert page.infoSizeIn.text() == "1440x1080"
    assert page.infoSizeOut.text() == "2880x2160"
    assert "24.0" in page.infoMetaIn.text() and "493" in page.infoMetaIn.text()
    assert "48.0" in page.infoMetaOut.text() and "986" in page.infoMetaOut.text()
    # The "Nx upscale" tag is gone (owner, 2026-12-09): the row states both resolutions and the tag restated one of
    # them. The two attributes stay None so a caller that asks gets "there is no tag", not an AttributeError.
    assert page.infoTag is None and page.infoTagPlate is None
    # facts grid: the Encoder row states the PAIR (source codec -> encoder) exactly as Container states `mov -> mkv`;
    # the full command lives in its tooltip (measured 2026-12-09). The other rows keep the output value.
    assert page.infoFactValues["Encoder:"].text() == "hevc \u2192 libx264"
    assert page.infoFactValues["Container:"].text() == "mkv"
    assert page.infoFactValues["Color Space:"].text() == "bt709"
    assert page.infoFactValues["Pixel Format:"].text() == "yuv420p10le"
    assert page.infoFactValues["Bit Depth:"].text() == "10 bit"
    assert page.infoFactValues["Is HDR:"].text() == "False"
    # run card: the frame counter, the bar's range, the footer
    assert page.infoFrameLine.text() == "frame 0 / 986"
    assert (page.infoProgress.minimum(), page.infoProgress.maximum()) == (0, 986)
    assert page.infoProgress.value() == 0
    # The label and the number are separate now: the word is the plate's left half, the value its right.
    assert page.infoFpsLabel.text() == "fps"
    assert page.infoFps.text() == "\u2014"
    assert "elapsed" in page.infoElapsed.text()

    page.set_video_info(None)
    _settle(qapp)
    assert not page.infoFilled.isVisible(), "the pane goes away with the video"


# --- 2. the text the capture probe reads ----------------------------------------------------------


def test_video_info_text_round_trips_and_is_empty_for_the_placeholder(language, qapp):
    page = _page(qapp)
    assert page.video_info_text() == ""

    page.set_video_info(VALUES)
    lines = page.video_info_text().split("\n")
    assert len(lines) == len(INFO_LABELS) == 9
    for key, line in zip(INFO_LABELS, lines):
        value_in, value_out = VALUES[key]
        assert line == f"{key} {value_in} -> {value_out}", line
    assert lines[0] == "FPS: 24.0 -> 48.0"
    assert lines[1] == "Resolution: 1440x1080 -> 2880x2160"

    page.set_video_info(None)
    assert page.video_info_text() == ""


# --- 3. a language switch: names turn, values do not ----------------------------------------------


def test_a_language_switch_changes_row_names_but_keeps_values(language, qapp):
    page = _page(qapp)
    page.set_video_info(VALUES)
    _settle(qapp)
    values_before = {key: widget.text() for key, widget in page.infoFactValues.items()}
    sizes_before = (page.infoSizeIn.text(), page.infoSizeOut.text())
    probe_before = page.video_info_text()

    language.emit_language_changed("ru")
    _settle(qapp)

    for key, russian in RU_FACT_NAMES.items():
        assert page.infoFactLabels[key].text() == russian
    assert {key: widget.text() for key, widget in page.infoFactValues.items()} == values_before
    assert (page.infoSizeIn.text(), page.infoSizeOut.text()) == sizes_before
    # the probe's plain text is language-independent: it is a value record, not a painted line
    assert page.video_info_text() == probe_before

    language.emit_language_changed("en")
    _settle(qapp)
    assert page.infoFactLabels["Encoder:"].text() == "Encoder"
    assert page.infoFactValues["Encoder:"].text() == "hevc \u2192 libx264"

    # with no video the pane is gone, and a language switch must not resurrect it
    page.set_video_info(None)
    language.emit_language_changed("ru")
    _settle(qapp)
    assert not page.infoFilled.isVisible(), "a language switch does not bring an empty pane back"


# --- 4. the height is the content's ---------------------------------------------------------------


def test_the_pane_height_is_its_content(language, qapp):
    page = _page(qapp)
    empty_height = page.videoInfoPane.height()
    empty_hint = page.videoInfoPane.sizeHint().height()
    assert empty_height == empty_hint, (
        f"the empty pane is {empty_height} px against a {empty_hint} px hint - something pins its height")

    page.set_video_info(VALUES)
    _settle(qapp)
    filled_height = page.videoInfoPane.height()
    filled_hint = page.videoInfoPane.sizeHint().height()

    assert filled_height == filled_hint, (
        f"the filled pane is {filled_height} px against a {filled_hint} px hint")
    assert filled_height > empty_height, (
        f"the filled pane ({filled_height} px) is not taller than the placeholder ({empty_height} px)")
    assert empty_height != 190 and filled_height != 190, (
        "the retired 190 px floor is back: the pane is always that tall whatever its content")


# --- 5. the process tick feeds the card, and idle returns it to the placeholder --------------------


def test_the_tick_feeds_the_run_card_and_idle_returns_it_to_the_placeholder(language, qapp):
    """The seam is the real 100 ms tick (`updateProcessTab`), not a hand-picked setter.

    The tick's other seven calls own live feeds, press deadlines and the picture clock - none of that exists without
    a window, so they are no-ops here; `_update_run_card` (the tick's last line) is left real, which is what pins the
    wiring: the page's card carries exactly the numbers the tab already holds, and a tick with no live render returns
    it to its idle state instead of freezing the last job's numbers.
    """
    # `ProcessTab` needs the APP's `src.constants`; the suite's conftest puts the backend's `src` first (the same
    # dance `test_preview_state_tick.py` does), and the ordering is restored so later modules are untouched.
    _path_before = list(sys.path)
    if _ROOT in sys.path:
        sys.path.remove(_ROOT)
    sys.path.insert(0, _ROOT)
    sys.modules.pop("src.constants", None)
    try:
        from src.ui.tabs.ProcessTab import ProcessTab
    finally:
        sys.path[:] = _path_before

    page = _page(qapp)
    page.set_video_info(VALUES)

    tab = object.__new__(ProcessTab)
    tab.parent = types.SimpleNamespace(shell=types.SimpleNamespace(
        procPage_page=types.SimpleNamespace(generalSettings_page=page)))
    for name in ("_ensure_live_tail", "_tick_press_deadline",
                 "_sync_preview_transport", "_refresh_held_progress", "_push_preview_state",
                 "_ensure_picture_timer"):
        setattr(tab, name, lambda: None)
    tab.renderTextOutputList = None

    tab.currentFrame = 44
    tab.max_value = 493
    tab.fps = 19
    tab.eta = "0:00:23"
    tab.status = "Rendering"
    tab._render_started_mono = time.monotonic() - 8.2

    tab.updateProcessTab()
    _settle(qapp)

    assert page.infoFrameLine.text() == "frame 44 / 493"
    assert page.infoRemainingLine.text() == "9% · 0:00:23 left"
    assert (page.infoProgress.minimum(), page.infoProgress.maximum()) == (0, 493)
    assert page.infoProgress.value() == 44
    assert page.infoFps.text() == "19.0"
    assert page.infoFpsLabel.text() == "fps", "the label stays in the plate, the number alone moves"
    # The number's column reserves THREE digits from the first paint (2026-12-02), so a render climbing into
    # three digits cannot widen the plate or shift the status beside it.
    from PySide6.QtGui import QFontMetrics

    three = QFontMetrics(page.infoFps.font()).horizontalAdvance("999")
    assert page.infoFps.minimumWidth() >= three, (
        f"the fps column reserves {page.infoFps.minimumWidth()} px, three digits need {three}")
    assert page.infoStatus.text() == "Rendering"
    assert page.infoElapsed.text() == "0:00:08 elapsed"

    # the change gate: a second tick with the same numbers paints nothing ...
    calls = []
    page.set_run_status = lambda **kwargs: calls.append(kwargs)
    tab.updateProcessTab()
    assert calls == [], f"an unchanged card was repainted: {calls}"

    # ... and a moved number repaints with the new value
    tab.currentFrame = 45
    tab.updateProcessTab()
    assert calls and calls[-1]["frame"] == 45

    # idle: no render is live -> the card is the placeholder again, not the last job's numbers
    tab._render_started_mono = None
    tab.updateProcessTab()
    _settle(qapp)
    assert page.infoFrameLine.text() == "frame 0 / 986"
    assert page.infoRemainingLine.text() == "0% · \u2014 left"
    assert page.infoProgress.value() == 0
    assert page.infoFps.text() == "\u2014"
    assert page.infoStatus.text() == "Idle"
    assert page.infoElapsed.text() == "0:00:00 elapsed"


def test_the_fps_plate_does_not_move_when_the_number_grows(language, qapp):
    """1 -> 19 -> 100 must not resize the plate: the column is reserved, not fitted to the current text.

    Owner 2026-12-02: "нужно изначально иметь запас у подложки на 3 цифры". A plate that fits '9' and grows at '19'
    moves the status beside it on the very tick the render starts producing numbers.
    """
    from PySide6.QtGui import QFontMetrics

    page = _page(qapp)
    _settle(qapp)
    reserve = QFontMetrics(page.infoFps.font()).horizontalAdvance("99.9")

    widths = []
    for fps in ("9.0", "19.0", "100.0", "99.9"):
        page.set_run_status(fps=fps, status="Rendering")
        _settle(qapp)
        assert page.infoFps.text() == fps
        widths.append(page.infoFpsPlate.width())
        assert page.infoFps.width() >= reserve, f"the number's column shrank below the reserve at {fps!r}"

    assert len(set(widths)) == 1, f"the plate resized as the number grew: {widths}"
    # And the label is always on the left of the number, never behind it.
    assert page.infoFpsLabel.x() < page.infoFps.x()


# --- 6. the queue card's columns: the NARROW case is the one that is defined -------------------------
# Owner (2026-12-02): *"только над пропорциями надо поработать, ибо у нас не полная ширина доступна обычно"*. The
# compact card lives in the video-info column: ~448 px in the shipped window, and narrower after a splitter drag. So
# the row's decision is stated narrow-first (`queue_row_columns`), and these are its numbers at 1.0:
#
#   row width   thumbnail   title      properties      path            status/badge/menu
#   480         64          133        125            109              50 / 38 / 22
#   400         64           96        (dropped)       66              50 / 38 / 22
#   340         64          126        (dropped)     (dropped)         50 / 38 / 22
#
# The fixed parts are the same at every width: they never shrink and never elide. The middle is split by ONE rule: the
# title takes `title_share` of it (half, and never less than `title_min`), the properties column takes the REST - no cap,
# so the tab's ~880 px row gives the pipeline and the path 325 px where the card's 480 px row gives 125 - and the column
# is dropped when that rest is narrower than `path_min`. Inside the column the path line survives one step longer than
# the pipeline line, because it says where the job reads from and the pipeline only repeats the plan the card shows
# above it. `QUEUE_PROPS_MIN`/`QUEUE_TITLE_MIN`/`QUEUE_PATH_MIN` in `src/ui/queue/queue_rows.py` are the three thresholds.

NARROW_WIDTHS = (480, 400, 340)


def _queue_card_page(qapp):
    """The page plus a real `RenderQueue` mirrored into the card - no `ProcessTab` needed for geometry."""
    from sli_ui_toolkit.widgets import TextListWidget

    from src.ui.render.RenderQueue import RenderQueue
    from src.ui.queue.queue_rows import QueueRowSource

    page = _page(qapp)
    queue = RenderQueue(TextListWidget(row_height=20))
    job = types.SimpleNamespace(inputFile="D:/vIDEOS/Untitled_project.mkv", outputPath="D:/out/o.mov",
                                videoFrameCount=6900, videoFps=60, videoWidth=1944, videoHeight=2160,
                                modelScale=2, interpolateTimes=2, upscaleModelFile="m.pth",
                                interpolateModelFile="i.pth", debounce=None)
    queue.add(job)
    page.infoQueueRows.attach(QueueRowSource(queue))
    page.set_queue_preview_names([job.inputFile])
    _settle(qapp)
    return page, queue


def test_the_queue_row_columns_keep_their_fixed_parts_at_every_width(language, qapp):
    """480 -> 400 -> 340: the thumbnail, the status, the badge and the menu do not move a pixel."""
    from src.ui.queue.queue_rows import QueueRowMetrics, queue_row_columns

    metrics = QueueRowMetrics.resolve()
    for width in NARROW_WIDTHS:
        columns = queue_row_columns(width, metrics.height, metrics)
        assert columns.thumb.width() == metrics.thumb_w, f"the thumbnail shrank at {width}"
        assert columns.thumb.x() == metrics.inset
        assert columns.status.width() == metrics.status_w, f"the status column shrank at {width}"
        assert columns.badge.width() == metrics.badge_w, f"the badge shrank at {width}"
        assert columns.menu.width() == metrics.menu_w, f"the menu shrank at {width}"
        # the right block ends at the row's inset: nothing is pushed past the edge
        assert columns.menu.right() == width - metrics.inset
        # the title block always starts right after the thumbnail
        assert columns.title.x() == metrics.inset + metrics.thumb_w + metrics.gap


@pytest.fixture()
def unit_factor():
    """Pin the UI factor at 1.0 for a test that states design widths (480/400/340).

    `QueueRowMetrics.resolve()` multiplies by the LIVE `UiScale` factor, so a sibling test that leaves the factor at 1.5
    makes every literal width in these tests a different number - measured 2026-12-02: both queue-row tests pass alone
    and in their own file, and fail inside a shard that ran a factor test first. The fixture is the honest fix: a test
    that names 480 px means 480 design px.
    """
    from sli_ui_toolkit.ui.managers.ui_scale import UiScale

    scale = UiScale.get_instance()
    before = scale.factor()
    scale.set_factor(1.0)
    yield scale
    scale.set_factor(before)


def test_the_queue_row_columns_drop_the_properties_column_before_the_title(language, qapp, unit_factor):
    """The title takes its share of the middle and the properties column takes the REST - the drops are the only cap.

    (2026-12-02) the properties column is FLEXIBLE now. The old rule gave it a fixed share capped at 120 px, so a
    wide row left a hole between the path and the status; the new one states the title's half (never below `title_min`)
    and hands the properties column everything else. This test restates the arithmetic that follows - it does NOT bend
    the row back to the old share: at 480 px the column is 125 px, already past the old 120 px cap.
    """
    from src.ui.queue.queue_rows import QueueRowMetrics, queue_row_columns

    metrics = QueueRowMetrics.resolve()
    wide = queue_row_columns(480, metrics.height, metrics)
    middle = queue_row_columns(400, metrics.height, metrics)
    narrow = queue_row_columns(340, metrics.height, metrics)
    tab = queue_row_columns(880, metrics.height, metrics)

    # 480: the pipeline line AND the path, and the column is the title's share's leftover - not a capped 120 px.
    assert wide.properties and wide.source, "480 px must state the pipeline AND the path"
    assert wide.title.width() >= metrics.title_min
    assert wide.props.width() >= metrics.props_min, "the pipeline line is kept only where the column can hold it"
    assert wide.props.width() > 120, (
        f"the properties column is {wide.props.width()} px at 480 - the old props_max cap is back")
    assert wide.path.width() >= metrics.path_min

    # the column is FLEXIBLE: it grows with the row (the tab is ~880 px) instead of stopping at the old cap
    assert tab.properties and tab.source, "the tab's wide row must keep both lines"
    assert tab.props.width() > wide.props.width() > 120, (
        f"the properties column stopped growing: {tab.props.width()} at 880 vs {wide.props.width()} at 480")
    assert tab.title.width() >= metrics.title_min
    # ... and the two columns still split the middle between them, with only the column gap in between
    assert wide.title.width() + metrics.gap + wide.props.width() == 480 - metrics.fixed_w
    assert tab.title.width() + metrics.gap + tab.props.width() == 880 - metrics.fixed_w

    assert not middle.properties and middle.source, "400 px keeps the path, drops the pipeline line"
    assert middle.title.width() == metrics.title_min, "the properties column may not eat the title's floor"
    assert middle.path.width() >= metrics.path_min
    assert middle.title.width() + metrics.gap + middle.path_icon.width() + metrics.path_gap \
        + middle.path.width() == 400 - metrics.fixed_w, "the kept column must fill the rest of the middle"

    assert not narrow.properties and not narrow.source, "340 px keeps only the fixed parts and the title"
    assert narrow.title.width() == 340 - metrics.fixed_w, (
        f"at 340 the title must take the whole middle ({340 - metrics.fixed_w} px), got {narrow.title.width()}")
    assert narrow.title.width() > middle.title.width() == metrics.title_min, (
        "dropping the columns must widen the title, not shrink it")


def test_the_rows_on_screen_follow_that_decision(language, qapp, unit_factor):
    """The live row's REGIONS are the arithmetic: what is dropped has an empty rect, what is kept is exact."""
    from src.ui.queue.queue_rows import (QUEUE_REGION_BADGE, QUEUE_REGION_MENU, QUEUE_REGION_PROPS, QUEUE_REGION_STATUS,
                                   QUEUE_REGION_THUMB, QUEUE_REGION_TITLE, QueueRowMetrics, queue_row_columns)

    page, _queue = _queue_card_page(qapp)
    view = page.infoQueueRows
    row = view.row_widget(0)
    assert row is not None, "the card built no row for a queue with one job"
    metrics = QueueRowMetrics.resolve()
    assert row.height() == metrics.height

    # The column DECISION is thresholded on the ROW's width (410 px keeps the properties line, 374 px the path line),
    # and the row is narrower than the card by the air on both sides plus the scrollbar strip. The card widths that sit
    # exactly on those thresholds are therefore derived here, not stamped: hard numbers were true only while the air
    # was the row's own 6 px inset (2026-12-10 the content inset became 10).
    from sli_ui_toolkit.ui.managers.ui_scale import scaled_px

    from src.ui.queue.queue_rows import QUEUE_CONTENT_INSET_PX

    # The column decision is thresholded on the ROW's width (410 px keeps the properties line, 374 px the path), and
    # the row is narrower than the card by the air on both sides. Where that boundary lands depends on the chrome
    # (content inset 10 each side plus the scrollbar strip), so this test pins the LADDER and its MONOTONICITY: a wider
    # card never keeps less, and all three states are reachable. The air itself is pinned as a number by
    # `test_queue_layout_insets.py`; a literal boundary here would be a second, drifting copy of it.
    widths = sorted({*NARROW_WIDTHS, 420, 438, 452})

    kept = {}
    for width in widths:
        view.setFixedWidth(width)
        _settle(qapp)
        expected = queue_row_columns(row.width(), row.height(), metrics)
        live = row.region_rects()
        assert live[QUEUE_REGION_THUMB].width() == metrics.thumb_w
        assert live[QUEUE_REGION_STATUS].width() == metrics.status_w
        assert live[QUEUE_REGION_BADGE].width() == metrics.badge_w
        assert live[QUEUE_REGION_MENU].width() == metrics.menu_w
        assert live[QUEUE_REGION_TITLE].width() == expected.title.width(), (
            f"at card width {width} the row's title region is {live[QUEUE_REGION_TITLE].width()} px, the decision "
            f"says {expected.title.width()}")
        kept[width] = (expected.properties, expected.source)
        if expected.properties:
            assert live[QUEUE_REGION_PROPS].width() == expected.props.width()
        else:
            assert live[QUEUE_REGION_PROPS].width() == 0, "a dropped column still has a region to paint in"
        assert row.columns().title.width() > 0, "the title is never dropped"

    # A wider card never keeps LESS: on an ascending width list each column may only move from dropped to kept.
    ordered = [(width, kept[width]) for width in sorted(kept)]
    for (narrow_w, narrow), (wide_w, wide) in zip(ordered, ordered[1:]):
        assert not (narrow[0] and not wide[0]), f"the properties line vanished between {narrow_w} and {wide_w} px"
        assert not (narrow[1] and not wide[1]), f"the path line vanished between {narrow_w} and {wide_w} px"

    states = {kept[width] for width in kept}
    assert states == {(False, False), (False, True), (True, True)}, (
        f"the ladder lost a step at the sampled widths {widths}: {states}")


def test_the_row_paints_a_thumbnail_the_size_of_its_region(language, qapp, unit_factor):
    """The mockup's tile is a 64x36 rounded crop, so the region must be FILLED - not a 16 px glyph in its middle.

    Owner 2026-12-02: the captured row showed a small placeholder glyph where the design draws a thumbnail. A queued job
    has no frame yet, so the placeholder is a plate of the region's own size; the assertion is on the painted pixmap,
    because a rect of the right size with a tiny glyph inside is exactly the failure that shipped.
    """
    from src.ui.queue.queue_rows import QUEUE_REGION_THUMB, QueueRowMetrics

    page, _queue = _queue_card_page(qapp)
    view = page.infoQueueRows
    row = view.row_widget(0)
    assert row is not None
    metrics = QueueRowMetrics.resolve()

    region = next(r for r in row.regions() if r.id == QUEUE_REGION_THUMB)
    assert region.pixmap is not None, "the thumbnail is a pixmap, not an icon small enough to leave the plate empty"
    assert (region.pixmap.width(), region.pixmap.height()) == (metrics.thumb_w, metrics.thumb_h)
    assert region.image_fill == "cover", "a crop, not a letterboxed icon"
    live = row.region_rects()[QUEUE_REGION_THUMB]
    assert (live.width(), live.height()) == (metrics.thumb_w, metrics.thumb_h)


# --- 5. the compact queue card's own plate: radius and the inset above the band --------------------


def test_the_queue_card_states_its_own_radius_and_top_inset(language, qapp, unit_factor):
    """The card is ONE rounded plate and its band sits one design inset below the rounded top edge.

    Owner 2026-12-02, over the compact queue widget: *"сделать закругления у окна и отступ сверху"*. The page already
    stated `INFO_CARD_RADIUS_PX` through `scaled_px` and `_apply_info_scale` already set the inset, so the defect was
    not the numbers: measured on the built page, the card painted its 6 px radius and held its 12 px margins, but the
    table's body painted an OPAQUE SQUARE `dialog.background` block 12 px inside it, and that block - not the card - is
    what reads as the mini widget (zoom of the grab: the card's arc, then a right angle 12 px in). The card's table now
    paints no plate of its own (`surface_token=None`), so the pixmap below has the card's fill where the square block
    used to be. The radius, the margins and the row box are pinned together because they are one geometry: since
    2026-12-04 the box is grown by the items (this fixture has one) and capped by `INFO_QUEUE_ROWS`.
    """
    from PySide6.QtCore import QPoint

    from sli_ui_toolkit.ui.managers.ui_scale import scaled_px

    from src.ui.pages.general_settings import INFO_CARD_INSET_PX, INFO_CARD_RADIUS_PX, INFO_QUEUE_ROWS

    page, _queue = _queue_card_page(qapp)
    card, view, band = page.infoQueueCard, page.infoQueueRows, page.infoQueueStrip
    margins = page.infoQueueLayout.contentsMargins()

    assert card.radius() == scaled_px(INFO_CARD_RADIUS_PX) > 0, "the card lost its plate radius"
    inset = scaled_px(INFO_CARD_INSET_PX)
    assert (margins.left(), margins.top(), margins.right(), margins.bottom()) == (inset,) * 4, (
        f"the card's insets are {margins}, the page states {inset} px on every side")
    assert margins.top() > 0, "the band sat flush against the rounded top edge"
    # the band begins at the top inset: the margin is ABOVE it, not swallowed by it
    assert band.mapTo(card, QPoint(0, 0)).y() == margins.top()
    assert view.mapTo(card, QPoint(0, 0)).y() == margins.top()

    # the row box holds the one item this fixture queued, capped by INFO_QUEUE_ROWS; the card is that box + band
    assert page.queue_preview_rows() == INFO_QUEUE_ROWS == 4
    rows = min(view.count(), INFO_QUEUE_ROWS)
    assert rows == 1
    assert view.body().height() == view.body().content_height_for(rows)
    assert view.height() == band.height() + view.body().content_height_for(rows)
    if not page.infoQueueEmpty.isVisible():
        assert card.height() == view.height() + margins.top() + margins.bottom()

    # ONE plate, measured on the pixels: the corner is rounded (it is not the opaque rectangle an inset child was),
    # and the empty area below the rows wears the CARD's fill instead of a second, square one inside it.
    image = card.grab().toImage()
    fill = image.pixelColor(margins.left() // 2, margins.top() // 2)
    assert fill.alpha() == 255, "the card's plate is not opaque behind its band"
    assert image.pixelColor(0, 0).alpha() < 255, "the card's corner is square: no rounded plate at the edge"
    empty_area = image.pixelColor(view.width() // 2, view.height() + margins.top() - 2)
    assert empty_area == fill, (
        f"the table's row area paints its own plate {empty_area.getRgb()} inside the card's {fill.getRgb()} - the "
        "mini widget is a plate inside a plate again")


def test_the_fps_plate_is_as_wide_as_its_label_and_three_digits(language, qapp):
    """The plate is TIGHT - label + gap + three reserved digits + insets - not the row's leftover width.

(2026-12-02) The plate was a `Preferred` panel in
    the run row and absorbed its spare width, so the label sat at one end, "32" at the other and the gap between them
    read like a huge reserve. The width is now computed from the pieces it holds and restated with the label.
    """
    from PySide6.QtGui import QFontMetrics

    page = _page(qapp)
    page.set_run_status(fps="32", status="Rendering")
    _settle(qapp)

    margins = page.infoFpsLayout.contentsMargins()
    metrics = QFontMetrics(page.infoFpsLabel.font())
    expected = (margins.left() + metrics.horizontalAdvance(page.infoFpsLabel.text())
                + page.infoFpsLayout.spacing() + page.infoFps.minimumWidth() + margins.right())
    assert abs(page.infoFpsPlate.width() - expected) <= 2, (
        f"the plate is {page.infoFpsPlate.width()} px wide where its pieces need {expected}: it is absorbing the row's "
        "spare width")
    # ... and the number's reserve (one decimal, capped at 99.9) is what makes the width stable, not the plate growing.
    assert page.infoFps.minimumWidth() == QFontMetrics(page.infoFps.font()).horizontalAdvance("99.9")


def test_the_pipeline_is_a_deck_of_five_stages(qapp):
    """The inference stages are TILES, not ten stacked rows (2026-12-03).

    Each tile owns the SAME widgets the form had - its row (the checkbox) and its parameter container - so every
    handle, signal and connection the app already made keeps working. Red before: the five stages were
    `verticalLayout_32` rows and the parameters were always visible.
    """
    from PySide6.QtWidgets import QWidget

    page = _page(qapp)
    deck = page.pipelineDeck
    ids = [tile.tile_id() for tile in deck.tiles()]
    assert ids == ["interpolate", "decompress", "denoise", "deblur", "upscale"], ids

    # The panel holds the stage's own controls: identity, not a copy.
    upscale = deck.tile("upscale")
    panel = upscale.panel()
    assert panel is not None
    assert panel.isAncestorOf(page.upscaleModelComboBox), "the model combo left the stage the tile opens"
    assert panel.isAncestorOf(page.upscaleScaleSpinBox)
    assert isinstance(panel, QWidget)


def test_opening_a_stage_shows_its_controls_and_closing_hides_them(qapp):
    page = _page(qapp)
    deck = page.pipelineDeck
    model = page.upscaleModelComboBox

    assert model.isVisible() is False, "a closed stage hides its controls"

    deck.open("upscale")
    _settle(qapp)

    assert page.generalUpscaleContainer.isVisible() is True, "the opened stage did not show its parameters"
    assert model.isVisible() is True
    assert deck.tile("upscale").state() == "open"
    assert [tile.state() for tile in deck.tiles()].count("mini") == 4

    deck.close()
    # The body is hidden at the END of the close (2026-12-05: a closing card keeps its content until it has
    # almost arrived), so a settled deck is what "closed" means; `_settle` only pumps a few event turns.
    while deck.isAnimating():
        qapp.processEvents()
    assert model.isVisible() is False
    assert deck.current() is None
