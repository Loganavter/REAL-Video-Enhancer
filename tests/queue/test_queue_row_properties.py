"""The queue row's PROPERTIES line, its badge, its path band and its resolution line - the user's 2026-12-02 batch.

Three crops, one row. What this file pins, each against a real `QueueRowButton` built by the production table:

* **the pipeline line states what the job will DO.** A job queued at 2x with a custom model tabled at 4x printed
  "Upscale 4x": `queue_row_properties` read `modelScale` (the model's native factor, a placeholder for a custom entry)
  while the render command passes `overrideUpscaleScale` (2). The row prints the override when it is set and the
  native factor otherwise - the number the properties dialog states for the entry.
* **the percentage badge is a SQUARE with its text centred.** It was a pill (`badge_w=38, badge_h=18, radius=9`) whose
  text was drawn into the top half of the plate, because the single `ButtonRow` kept the default `ratio=0.5` of a
  region that is one line tall.
* **the folder glyph and the path line share one centre.** The glyph is centred in its band; the text row took the top
  half of the half-height path band (`ratio=0.5`), so it sat ~5 px above the glyph.
* **the resolution line wraps to two lines at the card's column.** `1440 × 1080px, 23.976 FPS` elided while two lines
  fit the band; the title block now carries one name row plus up to two resolution rows, and only elides when even two
  would not fit.

Runs offscreen: the painted result of the square badge and the centring is `LIVE-PROOF WANTED` in `DONE.md`; the
geometry assertions here are the toolkit's own row layout (`RowsContent._row_layout`), which is what a paint pass
consumes.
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

for _name, _attrs in (("cpuinfo", {"get_cpu_info": lambda *a, **k: {}}),
                      ("pypresence", {"Presence": object})):
    try:  # pragma: no cover - the branch depends on the interpreter
        __import__(_name)
    except ModuleNotFoundError:  # pragma: no cover
        _module = types.ModuleType(_name)
        for _attr, _value in _attrs.items():
            setattr(_module, _attr, _value)
        sys.modules[_name] = _module

ROOT = str(Path(__file__).resolve().parents[2])

from PySide6.QtCore import QRect, QRectF, Qt  # noqa: E402

from src.ui.text import i18n
from src.ui.render.RenderQueue import RenderQueue  # noqa: E402
from src.ui.widgets.queue_table import (  # noqa: E402
    QUEUE_REGION_BADGE,
    QUEUE_REGION_MENU,
    QUEUE_REGION_PATH,
    QUEUE_REGION_PATH_ICON,
    QUEUE_REGION_PROPS,
    QUEUE_REGION_STATUS,
    QUEUE_REGION_TITLE,
    QueueRowMetrics,
    QueueRowSource,
    RenderQueueTable,
    queue_row_properties,
    queue_row_text,
)
from src.ui.widgets.queue_table.text import _line_height  # noqa: E402


def _settle(qapp, rounds: int = 8) -> None:
    for _ in range(rounds):
        qapp.processEvents()


def _toolkit(qapp):
    from src.ui.theme import toolkit_boot
    from src.ui.theme import toolkit_theme

    toolkit_boot.ensure()
    toolkit_theme.install(qapp)
    i18n.configure_i18n("en")


def _job(**overrides):
    """One queued job with the fields a row states; a custom entry is tabled at a 4x placeholder (the user's case)."""
    job = types.SimpleNamespace(
        inputFile="D:/videos/clip1440_20s.mkv",
        outputPath="D:/out/clip1440_20s.mkv",
        videoWidth=1440,
        videoHeight=1080,
        videoFps=23.976,
        videoFrameCount=900,
        modelScale=4,
        interpolateTimes=2,
        upscaleModelFile="upscale.pth",
        upscaleModelArch="custom",
        interpolateModelFile="interp.pth",
        overrideUpscaleScale=None,
        state=None,
    )
    for name, value in overrides.items():
        setattr(job, name, value)
    return job


def _table_row(qapp, width: int = 480, *, rendering: bool = False, **overrides):
    """The production table with one queued job: the tab's and the card's own widget, resized to `width`."""
    _toolkit(qapp)
    table = RenderQueueTable(visible_rows=4)
    queue = RenderQueue(table)
    table.bind(QueueRowSource(queue))
    job = _job(**overrides)
    queue.add(job)
    if rendering:
        job.state.status = "rendering"
        job.state.progress = 0.5
        job.state.started_mono = time.monotonic() - 10.0
    table.refresh()
    table.resize(width, 260)
    table.show()
    _settle(qapp)
    row = table.row_at(0)
    assert row is not None, "the table built no row for its one-job queue"
    return table, queue, row, job


def _row_rects(row, region_id: str) -> list[QRect]:
    """The rects a region's `ButtonRow`s occupy, in ROW coordinates, from the toolkit's own layout."""
    from sli_ui_toolkit.widgets import RowsContent

    rect = row.region_rect(region_id)
    width, height = int(rect.width()), int(rect.height())
    assert width > 0 and height > 0, f"{region_id} has no area to lay text out in"
    content = RowsContent(rows=row.region_rows(region_id))
    return [QRect(int(rect.x()), int(rect.y()) + int(y), width, int(box_h)) for _row, y, box_h in
            content._row_layout(QRect(0, 0, width, height), height)]


# --- 1. the pipeline line: the override the render command will pass, not the model's table value ------------------


def test_the_pipeline_line_prints_the_override_the_render_will_use(qapp):
    """2x override on a 4x-native model prints 2x - the number `render_command` passes as `--override_upscale_scale`.

    (2026-12-02) The properties text lied: an upscale of 2x was reported as 4x.
    """
    queued_at_2x = _job(overrideUpscaleScale=2)
    assert (queue_row_properties(queued_at_2x)
            == "● Interpolate 2x (interp.pth)  ● Upscale 2x (upscale.pth) · MKV"), (
        "the row prints the model's native 4x while the job renders at 2x")

    native_4x = _job(overrideUpscaleScale=None)
    assert (queue_row_properties(native_4x)
            == "● Interpolate 2x (interp.pth)  ● Upscale 4x (upscale.pth) · MKV"), (
        "with no override the model's own factor is the job's factor")

    _table, _queue, row, _job_ = _table_row(qapp, overrideUpscaleScale=2)
    assert (row.row_text().props
            == "● Interpolate 2x (interp.pth)  ● Upscale 2x (upscale.pth) · MKV"), (
        "the live row still states the model's placeholder instead of the queued 2x")


def test_a_zero_or_missing_override_falls_back_to_the_native_factor():
    """An override of 0/None means "the model's own scale is the request" - `render_command` omits the flag then."""
    assert (queue_row_properties(_job(overrideUpscaleScale=0))
            == "● Interpolate 2x (interp.pth)  ● Upscale 4x (upscale.pth) · MKV")
    assert (queue_row_properties(_job(overrideUpscaleScale=None, modelScale=2))
            == "● Interpolate 2x (interp.pth)  ● Upscale 2x (upscale.pth) · MKV")


def test_the_properties_tooltip_names_the_model_file_the_job_will_run(qapp):
    """Defect 12 (2026-12-08): the cell stated `Upscale 2x, MKV` and never WHICH model runs.

    Two entries can share the factor; the file name is the only identity the job carries. The tooltip region the
    pointer lands on (the properties column) must carry it, and so must the painted line - both are `text.props`.
    """
    job = _job(overrideUpscaleScale=2, upscaleModelFile="D:/models/Custom-Anime-Compact.pth")
    text = queue_row_text(job)

    assert text.props == "● Interpolate 2x (interp.pth)  ● Upscale 2x (Custom-Anime-Compact.pth) · MKV", text.props
    facts = dict(text.region_tooltips)
    assert "(Custom-Anime-Compact.pth)" in facts[QUEUE_REGION_PROPS], facts

    _table, _queue, row, _job_ = _table_row(qapp, overrideUpscaleScale=2,
                                            upscaleModelFile="D:/models/Custom-Anime-Compact.pth")
    assert "Custom-Anime-Compact.pth" in row.tooltip_for_region(QUEUE_REGION_PROPS), (
        "the row's own hover for the properties column dropped the model")


def test_a_model_path_with_a_windows_separator_states_only_the_file_name(qapp):
    """The job carries `\\` paths on Windows; the tooltip states the file, never the whole path."""
    job = _job(upscaleModelFile="C:\\models\\4x-UltraSharp.pth")
    assert "Upscale 4x (4x-UltraSharp.pth)" in queue_row_properties(job)


# --- 2. the percentage badge: a square plate with the text centred in it -------------------------------------------


def test_the_percentage_badge_is_square_and_its_text_is_centred(qapp):
    """Crop 1: the text was off-centre and the plate a pill. A square plate, and the text owns the whole of it."""
    _table, _queue, row, _job_ = _table_row(qapp, rendering=True)
    assert row.row_text().percent == "50%", "the row has no percentage to paint"

    rect = row.region_rect(QUEUE_REGION_BADGE)
    assert rect.width() > 0 and rect.height() > 0
    assert abs(rect.width() - rect.height()) <= 1, (
        f"the badge plate is {rect.width()}x{rect.height()} - a pill, not a square")

    rows = row.region_rows(QUEUE_REGION_BADGE)
    assert len(rows) == 1 and rows[0].text == "50%"
    assert rows[0].ratio == 1.0, "the badge text takes half the plate's height again"
    assert rows[0].h_align & Qt.AlignmentFlag.AlignHCenter, "the badge text is not horizontally centred"

    box = _row_rects(row, QUEUE_REGION_BADGE)[0]
    text_centre = box.y() + box.height() / 2.0
    assert abs(text_centre - rect.center().y()) <= 1.0, (
        f"the badge text is centred at {text_centre} in a plate centred at {rect.center().y()}")

    # its own radius, not the row's: the plate is a rounded square, and the constant is the badge's own
    from src.ui.widgets.queue_table import QUEUE_BADGE_RADIUS_PX, QUEUE_ROW_RADIUS_PX

    badge = next(region for region in row.regions() if region.id == QUEUE_REGION_BADGE)
    assert tuple(badge.corner_radii or ()) == (QUEUE_BADGE_RADIUS_PX,) * 4
    assert QUEUE_BADGE_RADIUS_PX != QUEUE_ROW_RADIUS_PX, "the badge took the row's radius"


# --- 2b. every text line in the cell elides when it does not fit --------------------------------------------


def test_every_text_line_in_the_cell_elides(qapp):
    """Title, properties, path, status and badge rows all truncate with an ellipsis.

    Measured 2026-12-13: the status and badge rows were the only `elide=False`
    lines in the cell, so at the status column's floor width (or a narrow
    row, or a long localized state word) their text was hard-clipped
    mid-glyph at the region edge instead of ending in an ellipsis like the
    title, properties and path lines beside them.
    """
    _table, _queue, row, _job_ = _table_row(qapp, rendering=True)
    text = row.row_text()
    assert text.status_top and text.percent, "the row has no status/badge text to paint"

    seen = {}
    for region_id in (QUEUE_REGION_TITLE, QUEUE_REGION_PROPS, QUEUE_REGION_PATH,
                      QUEUE_REGION_STATUS, QUEUE_REGION_BADGE):
        rows = row.region_rows(region_id)
        seen[region_id] = rows
        for item in rows:
            assert item.elide, f"{region_id}: {item.text!r} does not elide at the region edge"
    assert seen[QUEUE_REGION_STATUS], "the status region paints no text rows"
    assert seen[QUEUE_REGION_BADGE], "the badge region paints no text rows"


# --- 3. the folder glyph and the path line share one vertical centre -----------------------------------------------


def test_the_folder_glyph_and_the_path_text_share_a_vertical_centre(qapp):
    """Crop 2: the glyph was centred in its band while the text sat in the band's top half (`ratio=0.5`)."""
    _table, _queue, row, _job_ = _table_row(qapp, 480)
    columns = row.columns()
    assert columns.source, "at the card's width the row must still paint its path line"

    rows = row.region_rows(QUEUE_REGION_PATH)
    assert len(rows) == 1 and rows[0].ratio == 1.0, "the path text takes half the band's height again"
    glyph = row.region_rect(QUEUE_REGION_PATH_ICON)
    box = _row_rects(row, QUEUE_REGION_PATH)[0]
    text_centre = box.y() + box.height() / 2.0
    assert abs(glyph.center().y() - text_centre) <= 1.0, (
        f"the glyph is centred at {glyph.center().y()} and the path text at {text_centre}")


# --- 4. the resolution line wraps to two lines before it elides ----------------------------------------------------


def test_the_meta_line_wraps_to_two_rows_at_the_cards_narrow_column(qapp):
    """Crop 3: `1440 x 1080px, 23.976...` elided while the 44 px band holds both facts on two lines."""
    # The COLUMN is decided by the ROW's width, and the row is the card minus the scrollbar strip the body holds in
    # every state (since 2026-12-09). The card is therefore stated as "the row width this case is about" plus that
    # strip: a literal card width silently left the narrow band when the table's side air went away (2026-12-10).
    from sli_ui_toolkit.managers import scaled_px

    from src.ui.widgets.queue_table import QUEUE_ROW_SPAN_PX

    span = int(scaled_px(QUEUE_ROW_SPAN_PX))
    probe_table, _q, _r, _j = _table_row(qapp, 428)
    strip = probe_table.body().scrollbar_width()
    table, _queue, row, _job_ = _table_row(qapp, 400 + 2 * span + strip)
    metrics = QueueRowMetrics.resolve()
    assert 396 < row.width() < 415, f"the card's row is {row.width()} px, not the narrow case"

    rows = row.region_rows(QUEUE_REGION_TITLE)
    assert len(rows) == 3, f"the title block paints {len(rows)} rows: {[item.text for item in rows]}"
    assert rows[0].text == "clip1440_20s", "the name is not the first row"
    assert [item.text for item in rows[1:]] == ["1440 × 1080px,", "23.976 FPS"], (
        f"the resolution line broke as {[item.text for item in rows[1:]]}")
    for item in rows[1:]:
        assert not item.elide or item.text != "1440 × 1080px, 23.976 FPS", "the meta line is still one elided row"

    # both meta rows really occupy a line each of the band, not a sliver of the name's share
    rects = _row_rects(row, QUEUE_REGION_TITLE)
    line = _line_height(metrics.meta_font)
    assert abs(rects[1].height() - line) <= 1 and abs(rects[2].height() - line) <= 1, (
        f"the two meta rows are {[item.height() for item in rects]} px for a {line} px line")

    # the wide case goes back to ONE row: wrapping is a narrow-column decision, not a permanent two-line block
    table.resize(900, 260)
    _settle(qapp)
    wide_rows = table.row_at(0).region_rows(QUEUE_REGION_TITLE)
    assert len(wide_rows) == 2, f"a wide row still paints {len(wide_rows)} title rows"
    assert wide_rows[1].text == "1440 × 1080px, 23.976 FPS", "the wide row split a line that fits"


# --- 5. the air between the regions, and the row's two edges -------------------------------------------------------


def test_the_regions_keep_the_stated_air_between_each_other(qapp):
    """Every neighbouring pair keeps `region_gap` or more, and the "..." keeps it from the row's right edge.

    (2026-12-02) The row had no padding between its widgets: the cell sat flush against the controls. The numbers are `queue_row_columns()`'s: `inset` (6) at both edges, `gap` (8) around the flexible
    columns, `status_gap`/`badge_gap` (6) inside the fixed block - all >= `QUEUE_REGION_GAP_PX` - and the controls are
    inset vertically by `QUEUE_REGION_PAD_PX` so their plates have air top and bottom.
    """
    _table, _queue, row, _job_ = _table_row(qapp, 480)
    metrics = QueueRowMetrics.resolve()
    columns = row.columns()
    assert columns.properties and columns.source

    pairs = [
        ("thumbnail", columns.thumb.right(), "title", columns.title.left()),
        ("title", columns.title.right(), "properties", columns.props.left()),
        ("properties", columns.props.right(), "status", columns.status.left()),
        ("status", columns.status.right(), "badge", columns.badge.left()),
        ("badge", columns.badge.right(), "menu", columns.menu.left()),
    ]
    for left_name, left_edge, right_name, right_edge in pairs:
        air = right_edge - left_edge
        assert air >= metrics.region_gap, (
            f"{left_name} and {right_name} are {air} px apart, the row states {metrics.region_gap}")

    right_air = row.width() - columns.menu.right()
    assert right_air >= metrics.region_gap, (
        f"the \"...\" ends {right_air} px from the row's right edge, the row states {metrics.region_gap}")
    assert columns.thumb.x() >= metrics.region_gap, "the thumbnail touches the row's left edge"

    # the three fixed controls and the folder glyph keep their vertical air; the thumbnail keeps its own crop
    for name, rect in (("status", columns.status), ("menu", columns.menu), ("path.icon", columns.path_icon)):
        assert rect.top() >= metrics.pad, f"{name} touches the row's top edge"
        assert rect.bottom() <= row.height() - metrics.pad + 1, f"{name} touches the row's bottom edge"
    assert (columns.thumb.width(), columns.thumb.height()) == (metrics.thumb_w, metrics.thumb_h), (
        "the thumbnail lost its 64x36 crop")


# --- 6. thumbnails: the glue's decoder, one frame per path, off the GUI thread ---------------------------------------


def _wait_for_decodes(qapp, timeout_ms: int = 5000) -> None:
    """Wait for the pool's decode jobs and let their queued `frame_ready` signals reach the table."""
    from PySide6.QtCore import QThreadPool

    assert QThreadPool.globalInstance().waitForDone(timeout_ms), "a thumbnail decode never finished"
    _settle(qapp)


def test_a_real_middle_frame_replaces_the_thumbnail_plate(qapp):
    """The user's 2026-12-02 follow-up: *"нужно убрать заглушки ... и ставить реальное превью-кадр ... из середины"*.

    The provider is the glue's decoder; the cache calls it ONCE per path, on a pool thread (never the GUI thread that
    paints), and the row's 64x36 region paints the returned frame with `image_fill="cover"` instead of the plate.
    """
    import threading

    from PySide6.QtGui import QColor, QImage

    from src.ui.widgets.queue_table import QUEUE_REGION_THUMB

    calls: list[str] = []
    caller_threads: list[int] = []
    paint_thread = threading.get_ident()
    frame = QImage(64, 36, QImage.Format.Format_RGB32)
    frame.fill(QColor("#c0392b"))

    def provider(path: str):
        calls.append(path)
        caller_threads.append(threading.get_ident())
        return frame

    _toolkit(qapp)
    table = RenderQueueTable(visible_rows=4)
    table.set_thumb_provider(provider)
    queue = RenderQueue(table)
    table.bind(QueueRowSource(queue))
    job = _job()
    queue.add(job)
    table.refresh()
    table.resize(480, 260)
    table.show()
    _settle(qapp)
    _wait_for_decodes(qapp)

    row = table.row_at(0)
    thumb = next(region for region in row.regions() if region.id == QUEUE_REGION_THUMB)
    assert isinstance(thumb.pixmap, QImage), f"the thumbnail region paints {type(thumb.pixmap)} instead of the frame"
    assert thumb.pixmap is frame, "the row paints a copy instead of the decoded frame"
    assert calls == [job.inputFile], f"the decoder was asked {calls} for one queued path"
    assert caller_threads and caller_threads[0] != paint_thread, "the frame was decoded on the GUI thread"

    # a refresh is not a reason to decode the same path again; the cache answers it
    for _ in range(3):
        table.refresh()
        _settle(qapp)
    assert calls == [job.inputFile], f"a refresh re-decoded the path: {calls}"


def test_a_missing_frame_keeps_the_plate_and_is_asked_once(qapp):
    """No frame (a file that is gone, or a decoder that has nothing): the film-glyph plate stays, asked once."""
    from PySide6.QtGui import QPixmap

    from src.ui.widgets.queue_table import QUEUE_REGION_THUMB

    calls: list[str] = []

    def provider(path: str):
        calls.append(path)
        return None

    _toolkit(qapp)
    table = RenderQueueTable(visible_rows=4)
    table.set_thumb_provider(provider)
    queue = RenderQueue(table)
    table.bind(QueueRowSource(queue))
    job = _job()
    queue.add(job)
    table.refresh()
    table.resize(480, 260)
    table.show()
    _settle(qapp)
    _wait_for_decodes(qapp)

    row = table.row_at(0)
    thumb = next(region for region in row.regions() if region.id == QUEUE_REGION_THUMB)
    assert isinstance(thumb.pixmap, QPixmap), "a row with no frame must keep the placeholder plate"
    assert row.thumbnail_frame() is None
    for _ in range(3):
        table.refresh()
        _settle(qapp)
    _wait_for_decodes(qapp)
    assert calls == [job.inputFile], f"a missing frame was decoded again: {calls}"


# --- 7. the badge exists once, inside its own row -------------------------------------------------------------------


def test_the_badge_exists_once_inside_its_own_row(qapp):
    """One badge region per row, inside the row's box - and no second one painted over the row.

    (2026-12-02) A SECOND "100%" pill appeared bottom-right, off the plate, beside the row's own
    badge. A region whose rect was laid out beyond the row (a narrow column puts the fixed block past the row's right
    edge) is exactly that shape, so `queue_row_columns` now clamps every rect to the cell - and this test counts the
    badge regions the widget tree actually reports, in the row's own coordinates, after a refresh.
    """
    from PySide6.QtCore import QPoint

    table, _queue, row, _job_ = _table_row(qapp, 480, rendering=True)
    for index in range(3):
        _queue.add(_job(inputFile=f"D:/videos/next_{index}.mkv"))
    table.refresh()
    _settle(qapp)
    row = table.row_at(0)
    assert row is not None and row.row_text().percent == "50%"

    def badge_in_table(frame) -> "QRectF":
        offset = frame.mapTo(table, QPoint(0, 0))
        return QRectF(frame.region_rect(QUEUE_REGION_BADGE)).translated(offset.x(), offset.y())

    def assert_one_badge() -> None:
        rows = table.rows()
        assert rows, "the table has no rows to count a badge on"
        for frame in rows:
            own = [region for region in frame.regions() if region.id == QUEUE_REGION_BADGE]
            assert len(own) == 1, f"{frame.objectName()} reports {len(own)} badge regions"
            assert QRectF(frame.rect()).contains(frame.region_rect(QUEUE_REGION_BADGE)), (
                f"{frame.objectName()}'s badge lies outside the row")
        offset = row.mapTo(table, QPoint(0, 0))
        row_rect = QRectF(row.rect()).translated(offset.x(), offset.y())
        inside = [frame.objectName() for frame in rows if badge_in_table(frame).intersects(row_rect)]
        assert inside == [row.objectName()], f"badges inside {row.objectName()}: {inside}"

    assert_one_badge()
    table.refresh()
    _settle(qapp)
    assert_one_badge()

    # a column narrower than the fixed block: the clamp keeps the badge inside the cell instead of past its edge
    from src.ui.widgets.queue_table import queue_row_columns

    metrics = QueueRowMetrics.resolve()
    cramped = queue_row_columns(80, metrics.height, metrics)
    row_box = QRectF(0, 0, 80, metrics.height)
    for region_id in (QUEUE_REGION_BADGE, QUEUE_REGION_MENU, QUEUE_REGION_STATUS):
        rect = cramped.rect(region_id)
        assert rect.left() >= 0 and rect.top() >= 0, f"at 80 px the {region_id} rect {rect} starts outside the row"
        assert rect.right() <= 80 and rect.bottom() <= metrics.height, (
            f"at 80 px the {region_id} rect {rect} leaves the row")
        assert rect.isEmpty() or row_box.contains(rect), f"at 80 px the {region_id} rect {rect} leaves the row"
    assert cramped.badge.width() > 0 and cramped.badge.height() > 0, "the badge vanished instead of clamping"



def test_a_finished_count_states_no_rate_while_the_backend_finalises():
    """At 100 % no frame is produced, so no rate is measured - the row states the elapsed time instead.

    (2026-12-02) The rate stayed on screen after 100 % and kept counting.
    The row divided a FROZEN frame count by a clock that kept running, so `progress * frames / elapsed` decayed for the
    whole finalise. It now states the elapsed time and no rate - the shape a finished row already uses.
    """
    import types

    from src.ui.widgets.queue_table import queue_row_status

    job = types.SimpleNamespace(videoFrameCount=493, interpolateTimes=1)
    first = queue_row_status(job, types.SimpleNamespace(
        status="rendering", progress=1.0, elapsed=lambda: 24.0, source_seconds=20.0))
    later = queue_row_status(job, types.SimpleNamespace(
        status="rendering", progress=1.0, elapsed=lambda: 29.0, source_seconds=20.0))
    assert first[1] == "" and later[1] == "", f"the finalising row states a rate: {first} then {later}"
    assert first[0] == "24s" and later[0] == "29s", f"the finalising row must state the elapsed time: {first}, {later}"

    # Below 100 % a rate IS a measurement of frames - the CORE's, published on the state: the row only spells it.
    measuring = queue_row_status(job, types.SimpleNamespace(
        status="rendering", progress=0.5, elapsed=lambda: 10.0, source_seconds=20.0, fps=24.65))
    assert measuring[1].endswith("fps"), f"a running row lost its rate: {measuring}"
    assert measuring[1] == "24.6fps", measuring


def test_no_rate_is_stated_before_the_first_frame():
    """A row at 0 % must not state a rate: the engine is still building and no frame exists to measure.

    (2026-12-02) A row at "frame 0 / 493, Building engine..." with `99.9fps`: the row divided the job's WHOLE frame
    count by the few seconds since the start. A rate is a measurement of produced frames.
    """
    import types

    from src.ui.widgets.queue_table import queue_row_status

    job = types.SimpleNamespace(videoFrameCount=493, interpolateTimes=1)
    building = queue_row_status(job, types.SimpleNamespace(
        status="rendering", progress=0.0, elapsed=lambda: 4.9, source_seconds=20.0))
    assert building[1] == "", f"the row states a rate before any frame exists: {building}"
    assert building[0] == "5s", f"the row must state the elapsed time instead: {building}"


# --- the pipeline line: every stage names its model; names elide one by one, extensions never paint ------------

def _job_with_models(**overrides):
    """A job running denoise, deblur, interpolate and upscale - the pipeline the screenshot showed half-named."""
    return _job(decompressModelFile="",
                denoiseModelFile="D:/models/drunet_color.pth",
                deblurModelFile="D:/models/deblur-anime.pth",
                interpolateModelFile="D:/models/rife-4.25.pth",
                upscaleModelFile="D:/models/2x-Custom-Anime(1).pth",
                overrideUpscaleScale=2, **overrides)


def test_every_stage_that_runs_names_its_own_model():
    """REPORTED 2026-12-11: the line read `Denoise, Deblur, Upscale 2x (2x-Custom-Anime(1...` - only the upscaler
    named its model, so the row said nothing about WHICH denoiser or deblurrer the job will run.

    Every enabled stage now states its model FILE (the identity the job carries), and the container keeps its place.
    """
    text = queue_row_text(_job_with_models())

    assert text.props == ("● Denoise (drunet_color.pth)  ● Deblur (deblur-anime.pth)  "
                          "● Interpolate 2x (rife-4.25.pth)  ● Upscale 2x (2x-Custom-Anime(1).pth) · MKV"), text.props
    assert text.props_short == ("● Denoise  ● Deblur  ● Interpolate 2x  "
                                "● Upscale 2x · MKV"), text.props_short
    facts = dict(text.region_tooltips)
    assert facts[QUEUE_REGION_PROPS] == text.props, "the tooltip states the full line, models included"


def test_the_model_names_fall_back_when_even_cut_names_do_not_fit(qapp):
    """The last-resort fallback: a compact column where even the stage words leave no room for a cut name.

    Stage names and factors paint, the model files live in the tooltip, which the pointer can open. Anything
    wider gets the per-model elision of the next test instead of this wholesale drop.
    """
    table, _queue, row, _job_ = _table_row(qapp, width=480, **_job_with_models().__dict__)
    painted = [row_.text for row_ in row.region_rows(QUEUE_REGION_PROPS)]
    assert painted == ["● Denoise  ● Deblur  ● Interpolate 2x  ● Upscale 2x · MKV"], (
        f"a narrow column painted the model names anyway: {painted}")
    assert "2x-Custom-Anime(1).pth" in row.tooltip_for_region(QUEUE_REGION_PROPS), (
        "the tooltip must still name the model the row could not print")


def _tight_props_width(qapp, job, *, probe_width: int = 1340) -> int:
    """The table width whose properties column leaves room for one whole model and an elided second one.

    Derived from the row's own font metrics (`QFontMetrics` of the toolkit's `ui_font` at `meta_font`, the same
    instrument `_fit_props_line` uses) and the row's measured column geometry, so the elision point does not
    depend on the host's font widths. Two probe rows give the column's linear response to the table width and
    the column width where the greedy budget reaches the second model.
    """
    import os

    from PySide6.QtGui import QFontMetrics
    from sli_ui_toolkit.managers import ui_font

    from src.ui.widgets.queue_table.text import _props_join, _props_parts

    full = queue_row_properties(job)
    stages, container = _props_parts(full)
    names = [os.path.splitext(name)[0] if name is not None else None for _head, name in stages]
    assert len(names) >= 3 and names[0] and names[1], f"unexpected pipeline shape: {full!r}"

    _t, _q, probe, _j = _table_row(qapp, width=probe_width, **job.__dict__)
    fm = QFontMetrics(ui_font(pixel_size=probe._metrics.meta_font))
    fixed = _props_join([f"{head} ()" if name is not None else head
                         for (head, _model), name in zip(stages, names)], container)
    first_w = fm.horizontalAdvance(names[0])
    second_w = fm.horizontalAdvance(names[1])
    ellipsis_w = fm.horizontalAdvance("…")
    # An elided name needs more than a bare ellipsis (see `_fit_props_line`), and must not reach the whole name.
    lo = first_w + ellipsis_w + fm.horizontalAdvance(names[1].strip()[:1])
    hi = first_w + second_w - 1
    assert lo <= hi, f"host font cannot elide the second model into the column: {full!r}"
    budget = (lo + hi) // 2
    desired_col = fm.horizontalAdvance(fixed) + budget + 2  # `_fit_props_line`'s 2px slack

    _t2, _q2, probe2, _j2 = _table_row(qapp, width=probe_width + 100, **job.__dict__)
    slope = (probe2._props_column_width() - probe._props_column_width()) / 100
    assert slope > 0, "the properties column does not respond to the table width"
    return int(round(probe_width + (desired_col - probe._props_column_width()) / slope))


def test_model_names_are_elided_one_by_one_when_the_column_is_tight(qapp):
    """Reported 2026-12-13: the names were deleted wholesale - one not fitting took every model with it.

    At a width where the stage words and container fit but the full names do not, the width is spent greedily
    left to right: a model that fits whole keeps its full name, only the one the budget runs out on is cut with
    an ellipsis, stages after it keep their stage word (and the container) without a model. No `.pth`
    extension is painted (the tooltip still states the full file names).

    The tight width is derived from measured font/column metrics (2026-12-27): a fixed pixel width picked the
    fourth model for elision on a host with narrower fonts, still within the same greedy contract.
    """
    import re

    from src.ui.widgets.queue_table.text import _props_line_fits

    job = _job_with_models()
    width = _tight_props_width(qapp, job)
    table, _queue, row, _job_ = _table_row(qapp, width=width, **job.__dict__)
    painted = [row_.text for row_ in row.region_rows(QUEUE_REGION_PROPS)]
    assert len(painted) == 1, painted
    line = painted[0]
    assert "Denoise (drunet_color)" in line, f"the first model was cut although it fits whole: {line!r}"
    elided = re.search(r"● Deblur \(([^)]*…)\)", line)
    assert elided and elided.group(1).endswith("…") and "deblur-anime".startswith(elided.group(1)[:-1]), (
        f"the model the width ran out on was not elided with an ellipsis: {line!r}")
    assert "Interpolate 2x  ● Upscale 2x · MKV" in line, f"later stages/container lost: {line!r}"
    assert ".pth" not in line, f"the painted line still spends width on extensions: {line!r}"
    assert _props_line_fits(line, row._props_column_width(), row._metrics.meta_font), (
        f"the fitted line does not fit its column ({row._props_column_width()}px): {line!r}")
    assert "2x-Custom-Anime(1).pth" in row.tooltip_for_region(QUEUE_REGION_PROPS)


def test_stage_dots_are_coloured_on_the_left_without_arrows(qapp):
    """Each stage entry starts with an HTML accent-coloured dot span, and the line carries no arrow separator."""
    from src.ui.theme.stage_accents import stage_accent

    table, _queue, row, _job_ = _table_row(qapp, width=1400, **_job_with_models().__dict__)
    painted = row.region_rows(QUEUE_REGION_PROPS)[0]
    line = painted.text
    assert "\u2192" not in line, "the arrow separator is gone"
    assert line.startswith("\u25cf "), line
    expected = tuple(stage_accent(k) for k in ("Denoise", "Deblur", "Interpolate", "Upscale"))
    assert row.row_text().props_accents == expected
    assert painted.html is not None
    for accent in expected:
        assert f'<span style="color:{accent}">\u25cf</span>' in painted.html, painted.html
    image = row.grab().toImage()
    seen = {
        image.pixelColor(x, y).name().lower()
        for y in range(image.height())
        for x in range(image.width())
    }
    for accent in expected:
        assert accent.lower() in seen, f"the rendered row has no {accent} stage dot"


def test_the_fitted_line_never_paints_a_bare_ellipsis_model(qapp):
    """A tight column drops a model whose name would render as only `(…)` - no empty-parenthesis artifact."""
    from src.ui.widgets.queue_table import QueueRowMetrics, queue_row_properties
    from src.ui.widgets.queue_table.text import _fit_props_line

    job = _job_with_models()
    full = queue_row_properties(job)
    font = QueueRowMetrics.resolve().meta_font
    for width in range(250, 700, 6):
        fitted = _fit_props_line(full, width, font)
        if fitted is not None:
            assert "(…)" not in fitted, f"a {width}px column painted a bare ellipsis model: {fitted!r}"


def test_a_wide_column_paints_the_model_names(qapp):
    """The other side: when the column holds the full line, the row prints it - the names are not reserved for hover.

    Without the `.pth` extensions: the painted line drops them (2026-12-13), the tooltip keeps the file names.
    """
    table, _queue, row, _job_ = _table_row(qapp, width=1750, **_job_with_models().__dict__)
    painted = [row_.text for row_ in row.region_rows(QUEUE_REGION_PROPS)]
    assert painted == ["● Denoise (drunet_color)  ● Deblur (deblur-anime)  "
                       "● Interpolate 2x (rife-4.25)  ● Upscale 2x (2x-Custom-Anime(1)) · MKV"], painted
