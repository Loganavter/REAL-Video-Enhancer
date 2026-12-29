"""One queue job as a toolkit Button row: regions, text builders and row-level key handling."""

from __future__ import annotations

import dataclasses
from typing import Any, Callable

from PySide6.QtCore import QEvent, QPointF, QRectF, Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QSizePolicy, QWidget
from sli_ui_toolkit.widgets import Button, ButtonRegion, ButtonRow

from ...queue import queue_trace
from ...theme.icons import themed_icon, themed_lazy
from ...theme.toolkit_theme import BARE_VARIANT
from . import adapter
from .adapter import QueueRowSource
from .colors import QueueRowColors
from .constants import (
    QUEUE_BADGE_RADIUS_PX,
    QUEUE_FOLDER_ICON,
    QUEUE_ICON_PLATE_RADIUS_PX,
    QUEUE_MENU_ICON,
    QUEUE_MENU_ICON_PX,
    QUEUE_PATH_ICON_PX,
    QUEUE_REGION_BADGE,
    QUEUE_REGION_MENU,
    QUEUE_REGION_META,
    QUEUE_REGION_PATH,
    QUEUE_REGION_PATH_ICON,
    QUEUE_REGION_PLATE,
    QUEUE_REGION_PROPS,
    QUEUE_REGION_STATUS,
    QUEUE_REGION_THUMB,
    QUEUE_REGION_TITLE,
    QUEUE_ROW_GROUP,
    QUEUE_ROW_RADIUS_PX,
    QUEUE_THUMB_ICON,
    QUEUE_THUMB_RADIUS_PX,
)
from .metrics import QueueRowColumns, QueueRowMetrics, queue_row_columns
from .text import (
    QueueRowText,
    _fit_props_line,
    _line_height,
    _meta_lines,
    _props_html,
    _props_line_fits,
    _strip_model_extensions,
)

def _thumb_pixmap(metrics: "QueueRowMetrics", colors: "QueueRowColors", frame: Any = None):
    """The row's thumbnail: the decoded frame when there is one, else a plate the SIZE OF THE REGION.

    The mockup draws a 64 px rounded crop of the frame, and the user (2026-12-02) wants the REAL middle frame of the
    row's own input file, not a placeholder: *"нужно убрать заглушки на ячейках очереди и ставить реальное превью-кадр
    из например середины оригинального видео"*. `frame` is that decode (a `QImage`/`QPixmap` from the injected
    provider); the region paints it with `image_fill="cover"`, so the 64x36 crop stays exact. While there is none - a
    job whose frame has not arrived yet, or whose path is gone - the same-size plate with the film glyph is painted
    instead, which is what makes a row read as a row at a glance.
    """
    from PySide6.QtCore import QRectF
    from PySide6.QtGui import QColor, QPainter, QPixmap

    if frame is not None:
        return frame
    width = max(1, int(metrics.thumb_w))
    height = max(1, int(metrics.thumb_h))
    from PySide6.QtGui import QPen

    pixmap = QPixmap(width, height)
    plate = colors.thumb_bg if isinstance(colors.thumb_bg, QColor) else QColor(0, 0, 0, 0)
    pixmap.fill(plate)
    icon = themed_icon(QUEUE_THUMB_ICON)
    size = max(1, int(round(height * 0.8)))
    glyph = icon.pixmap(size, size)
    painter = QPainter(pixmap)
    try:
        # The plate's token is close to the card's own surface (both are dark), so on its own the 64x36 area was
        # invisible and the row read as a floating glyph (measured live 2026-12-02). The outline states the tile; the
        # radius matches the region's corner_radii so the border and the clip agree.
        edge = QColor(colors.muted) if isinstance(colors.muted, QColor) else QColor(120, 120, 120)
        edge.setAlpha(90)
        painter.setPen(QPen(edge, 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(QRectF(0.5, 0.5, width - 1, height - 1),
                                QUEUE_THUMB_RADIUS_PX, QUEUE_THUMB_RADIUS_PX)
        painter.setOpacity(0.6)
        target = QRectF((width - size) / 2.0, (height - size) / 2.0, size, size)
        painter.drawPixmap(target, glyph, QRectF(glyph.rect()))
    finally:
        painter.end()
    return pixmap


def _row(region_id: str, metrics: QueueRowMetrics,
         split: tuple[float | None, float | None] = (None, None)) -> Callable[[QRectF], QRectF]:
    """The `rect_fn` that puts `region_id` where `queue_row_columns()` says, for the row's CURRENT size.

    `split` is the table's `(a, b)` share pair; the default `(None, None)` is the shipped arithmetic.
    """

    def rect_fn(rect: QRectF) -> QRectF:
        return queue_row_columns(int(rect.width()), int(rect.height()), metrics, split[0], split[1]).rect(region_id)

    return rect_fn


def _full_row(rect: QRectF) -> QRectF:
    """The plate's rect: the row's WHOLE box, not a column - one background for the cell."""
    return QRectF(rect)


def _title_rows(text: QueueRowText, metrics: QueueRowMetrics, colors: QueueRowColors,
                width: int = 0) -> list[ButtonRow]:
    """The job's name over its resolution line - the row's identity, and the only column that takes what is left.

    The resolution line is `_meta_lines`' decision: ONE row when the text fits the column, TWO when the words break
    into two lines that both fit (the card's ~110 px title column is where `1440 × 1080px, 23.976 FPS` needs two), and
    a single elided row when even two would not. `ratio` is each line's share of the band, measured from the faces the
    rows paint in - not 0.5/0.5, which clipped a 17 px name into a 22 px half and pushed the 10 px line down.
    """
    lines = _meta_lines(text.meta, width, metrics.meta_font) if text.meta else []
    title_h = _line_height(metrics.title_font)
    meta_h = _line_height(metrics.meta_font)
    total = title_h + len(lines) * meta_h
    title_ratio = (title_h / total) if total else 0.5
    meta_ratio = (meta_h / total) if total else 0.5
    rows = [ButtonRow(text=text.title, size=metrics.title_font, elide=True, ratio=title_ratio,
                      h_align=Qt.AlignmentFlag.AlignLeft, color=colors.label)]
    for line in lines:
        rows.append(ButtonRow(text=line, size=metrics.meta_font, elide=True, ratio=meta_ratio,
                              h_align=Qt.AlignmentFlag.AlignLeft, color=colors.muted))
    return rows


def _props_rows(text: QueueRowText, metrics: QueueRowMetrics, colors: QueueRowColors,
                width: int | None = None) -> list[ButtonRow]:
    """The pipeline line, over the path inside the properties column.

    When the full line does not fit the column, the model names are elided
    greedily left to right (`_fit_props_line`): every stage and the container
    stay, a model that fits whole keeps its full name, and only the one the
    width runs out on is cut with an ellipsis - deleting every name because
    one did not fit was reported 2026-12-13. Only when
    even the stage words alone do not fit does the row fall back to the
    short form (stage names, factors, container; the model files stay in
    the region's tooltip, which always states the full line).
    """
    full = text.props
    if not full:
        return []
    # Painted without the model files' extensions (see `_fit_props_line`); the tooltip states `text.props` whole.
    line = _strip_model_extensions(full)
    if width is not None and not _props_line_fits(line, width, metrics.meta_font):
        fitted = _fit_props_line(full, width, metrics.meta_font)
        if fitted is not None:
            line = fitted
        elif text.props_short:
            line = text.props_short
    return [ButtonRow(text=line, html=_props_html(line, text.props_accents),
                      size=metrics.meta_font, elide=True, ratio=1.0,
                      h_align=Qt.AlignmentFlag.AlignLeft, color=colors.muted)]


def _path_rows(text: QueueRowText, metrics: QueueRowMetrics, colors: QueueRowColors) -> list[ButtonRow]:
    """The source path, under the folder glyph - elided right, as the mockup draws it ("D:/vIDEOS/...").

    `ratio=1.0` is what centres the text in the path band: the default 0.5 gave the single row the TOP HALF of a
    half-height region, so the text sat ~5 px above the folder glyph beside it (measured 2026-12-02).
    """
    if not text.path:
        return []
    return [ButtonRow(text=text.path, size=metrics.meta_font, elide=True, ratio=1.0,
                      h_align=Qt.AlignmentFlag.AlignLeft, color=colors.muted)]


def _status_rows(text: QueueRowText, metrics: QueueRowMetrics, colors: QueueRowColors) -> list[ButtonRow]:
    """The estimate over the rate, right-aligned in the status column - two short rows, one narrow column.

    Both rows elide like every other text line in the cell: the column is flexible (the `b` splitter is its left
    edge), but at its floor width - or on a narrow row, or in a language whose state word is long ("Cancelled",
    «Отменено») - a non-eliding row was hard-clipped mid-glyph at the region edge with no ellipsis to say so.
    """
    from ...theme.toolkit_boot import MONO_ROLE

    rows = [ButtonRow(text=text.status_top, size=metrics.status_font, elide=True,
                      h_align=Qt.AlignmentFlag.AlignRight, color=colors.label, family=MONO_ROLE)]
    if text.status_bottom:
        rows.append(ButtonRow(text=text.status_bottom, size=metrics.status_font, elide=True,
                              h_align=Qt.AlignmentFlag.AlignRight, color=colors.muted, family=MONO_ROLE))
    return rows


def _badge_rows(text: QueueRowText, metrics: QueueRowMetrics, colors: QueueRowColors) -> list[ButtonRow]:
    """The percentage badge's own text - empty (and unpainted) when the job has nothing to report.

    `ratio=1.0` + `AlignHCenter`: the single row owns the whole square and is centred in it, both ways. With the
    default 0.5 the text was drawn into the top half of the plate, which is the "text is off-centre" in crop 1.
    """
    from ...theme.toolkit_boot import MONO_ROLE

    if not text.percent:
        return []
    return [ButtonRow(text=text.percent, size=metrics.badge_font, elide=True, ratio=1.0,
                      h_align=Qt.AlignmentFlag.AlignHCenter, color=colors.accent, family=MONO_ROLE)]


def _queue_row_key(row: "QueueRowButton", event) -> bool:
    """The row's key map. True means this function answered the key (accept OR ignore); False asks the base.

    One path for click and keyboard: the ROW is the leaf that holds focus after a click, so it is also the leaf that
    walks the rows. The table used to answer Up/Down/Escape itself, which made the click outcome (focus on a row) and
    the key outcome (a private cursor on the table) disagree. An edge arrow and Escape with no selection are
    explicitly IGNORED, so a nesting section above/below - or the page - can still receive them (NAVIGATION.md §1).
    """
    owner = getattr(row, "_key_owner", None)
    if owner is None:
        return False
    key = event.key()
    modifiers = event.modifiers()
    count = int(owner.count())
    if not count:
        return False
    index = int(row._index)

    if (modifiers & Qt.KeyboardModifier.ControlModifier) and key == Qt.Key.Key_A:
        if owner.selectionMode() != "single":
            owner.selectAll()
            event.accept()
            return True
        return False
    if key == Qt.Key.Key_Escape:
        if owner.selectedRows():
            owner.clearSelection()
            event.accept()
        else:
            event.ignore()          # nothing to clear: this region has no answer, let the section leave it
        return True
    if key in (Qt.Key.Key_Space, Qt.Key.Key_Return, Qt.Key.Key_Enter):
        if not event.isAutoRepeat():
            # Activation is the click path, not a second selection mechanism: select THIS row, then announce the
            # activation a double click would announce. The toolkit button's own `clicked` is not wired to selection.
            owner.select(index)
            owner.row_activated.emit(index)
        event.accept()
        return True

    if key in (Qt.Key.Key_Up, Qt.Key.Key_Down):
        target = index + (-1 if key == Qt.Key.Key_Up else 1)
        if not 0 <= target < count:
            event.ignore()          # the first/last row yields to the section above/below
            return True
    elif key == Qt.Key.Key_Home:
        target = 0
    elif key == Qt.Key.Key_End:
        target = count - 1
    elif key in (Qt.Key.Key_PageUp, Qt.Key.Key_PageDown):
        page = max(1, int(owner.visible_rows()))
        step = page if key == Qt.Key.Key_PageDown else -page
        target = index + step
    else:
        return False
    target = max(0, min(count - 1, target))
    owner.move_current(target, extend=bool(modifiers & Qt.KeyboardModifier.ShiftModifier))
    # Focus follows the key: the next arrow starts from the row that now carries the selection, which is what makes
    # a click (focus) and a keyboard walk (focus) the same path.
    next_row = owner.row_at(target)
    if next_row is not None:
        body = getattr(owner, "_body", None)
        if body is not None and callable(getattr(body, "is_painted", None)) and body.is_painted():
            # The painted path's rows are hidden renderers, so a hidden widget cannot hold keyboard focus; the view
            # owns the focus and tracks the active row for the next key.
            body.set_active_row(target)
        else:
            next_row.setFocus(Qt.FocusReason.OtherFocusReason)
    event.accept()
    return True


class QueueRowButton(Button):
    """ONE job as a toolkit `Button`: thumbnail, title block, properties column, status, badge, "...".

    Why a Button and not a painted row (measured 2026-12-02): the row is a control - it selects, it opens the queue's
    menu, its "..." and folder open things - and every part of it is a REGION of that one control. The geometry is
    `queue_row_columns()`; this class only states what each region paints, and re-states it when the text, the palette
    or the width moved.

    The row wears RVE's `bare` variant, not the toolkit's `ghost`: a ghost hover washes a plate over the whole control,
    content included. `QUEUE_REGION_PLATE` is the full-row plate BEHIND the content and it carries ONLY the selection
    colour. The pointer paints nothing on the cell ((measured 2026-12-02)
    отрисовывался"*): the two sub-controls - the folder glyph and the "..." - own a hover plate each instead, which is
    the only hover the row has. Each is its own region group, so pointing at the title or the status never lights them,
    and the group's HOVERED state on the rest of the row resolves to no background at all.
    """

    def __init__(self, parent: QWidget, *, index: int, metrics: QueueRowMetrics, text: QueueRowText,
                 colors: QueueRowColors, source: QueueRowSource | None,
                 split: tuple[float | None, float | None] = (None, None)):
        # The regions are built from the ARGUMENTS (not from `self`): the base constructor already asks the rect
        # functions for a rect, so nothing here may depend on state that only exists after it returns.
        # NOTE: `_col_split` (not `_split` - the toolkit Button owns that name for its SplitLayout).
        self._col_split = (split[0], split[1])
        regions = [
            # THE plate: the row's whole box, painted before every content region (`z_index=-1`) and the only region
            # that carries the selection colour. NO hover colour: the cell paints nothing under the pointer (owner,
            # 2026-12-02). It is also what a press in a GAP between regions hits, so a click anywhere in the cell
            # selects the row.
            ButtonRegion(id=QUEUE_REGION_PLATE, rect_fn=_full_row,
                         override_bg_color=colors.selected if text.selected else None,
                         hover_color=None,
                         corner_radii=(QUEUE_ROW_RADIUS_PX,) * 4, group=QUEUE_ROW_GROUP, z_index=-1,
                         # NO press wash: it is drawn over the GROUP's united rect, i.e. over the whole row and
                         # everything in it - the percentage chip included - and on fast clicks that read as a
                         # flicker of the chip's plate (measured 2026-12-03). The row selects on the press instead.
                         ripple=False, clip_content=True),
            ButtonRegion(id=QUEUE_REGION_THUMB, rect_fn=_row(QUEUE_REGION_THUMB, metrics, split),
                         # A PIXMAP, not a 16 px icon in the middle of a 64x36 box: the region is a thumbnail of that
                         # size (measured 2026-12-02), so the plate it paints must
                         # fill it. `_thumb_pixmap` composes the frame when the job has one and a same-size plate with
                         # the film glyph otherwise; `image_fill="cover"` keeps the crop exact at any factor.
                         pixmap=_thumb_pixmap(metrics, colors),
                         image_fill="cover",
                         override_bg_color=colors.thumb_bg, corner_radii=(QUEUE_THUMB_RADIUS_PX,) * 4,
                         group=QUEUE_ROW_GROUP, ripple=False, clip_content=True),
            ButtonRegion(id=QUEUE_REGION_TITLE, rect_fn=_row(QUEUE_REGION_TITLE, metrics, split),
                         rows=_title_rows(text, metrics, colors),
                         group=QUEUE_ROW_GROUP, ripple=False, clip_content=True),
            ButtonRegion(id=QUEUE_REGION_PROPS, rect_fn=_row(QUEUE_REGION_PROPS, metrics, split),
                         rows=_props_rows(text, metrics, colors),
                         group=QUEUE_ROW_GROUP, ripple=False, clip_content=True),
            ButtonRegion(id=QUEUE_REGION_PATH_ICON, rect_fn=_row(QUEUE_REGION_PATH_ICON, metrics, split),
                         # A paint-time handle: `set_row_colors` restates the row's QColors on a theme switch but does
                         # not rebuild every region, so an eager glyph here kept the old theme's ink (the same defect
                         # the bar had before `themed_lazy`). The toolkit resolves it per paint.
                         icon=themed_lazy(QUEUE_FOLDER_ICON), icon_size_px=QUEUE_PATH_ICON_PX,
                         # A pressable sub-control (reveal the file) WITH its own hover plate - one of the row's two
                         # (measured 2026-12-02). It is NOT in
                         # the row's group, so the pointer elsewhere on the cell cannot light it, and its radii keep
                         # the small rounded shape the press ripple had.
                         hover_color=colors.hover,
                         corner_radii=(QUEUE_ICON_PLATE_RADIUS_PX,) * 4,
                         group=None, clip_content=True),
            ButtonRegion(id=QUEUE_REGION_PATH, rect_fn=_row(QUEUE_REGION_PATH, metrics, split),
                         rows=_path_rows(text, metrics, colors),
                         group=QUEUE_ROW_GROUP, ripple=False, clip_content=True),
            ButtonRegion(id=QUEUE_REGION_STATUS, rect_fn=_row(QUEUE_REGION_STATUS, metrics, split),
                         rows=_status_rows(text, metrics, colors),
                         group=QUEUE_ROW_GROUP, ripple=False, clip_content=True),
            ButtonRegion(id=QUEUE_REGION_BADGE, rect_fn=_row(QUEUE_REGION_BADGE, metrics, split),
                         rows=_badge_rows(text, metrics, colors),
                         override_bg_color=colors.badge_bg if text.percent else None,
                         corner_radii=(QUEUE_BADGE_RADIUS_PX,) * 4,
                         group=QUEUE_ROW_GROUP, ripple=False, clip_content=True),
            ButtonRegion(id=QUEUE_REGION_MENU, rect_fn=_row(QUEUE_REGION_MENU, metrics, split),
                         icon=themed_lazy(QUEUE_MENU_ICON), icon_size_px=QUEUE_MENU_ICON_PX,
                         # A NORMAL button's plate at rest (measured 2026-12-03) - the "..." is a control, not a ghost
                         # glyph - and its own hover plate, in a group of its own so only a pointer ON it lights it.
                         override_bg_color=colors.menu_bg,
                         hover_color=colors.hover,
                         corner_radii=(QUEUE_ICON_PLATE_RADIUS_PX,) * 4,
                         group=None, clip_content=True),
        ]
        super().__init__(parent=parent, variant=BARE_VARIANT, size=(0, metrics.height), content_padding=0.0,
                         content_align=Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                         corner_radius=QUEUE_ROW_RADIUS_PX, regions=regions)
        # A stable name per row: the control channel is point-free where it can be, and a live probe has to address
        # ONE row to read its hover/regions (`hover:queueRow0@x,y`, `probe:` over the inventory). Named after the
        # model position, never the title, so a restate keeps the same widget answerable.
        self.setObjectName(f"queueRow{int(index)}")
        self._metrics = metrics
        self._text = text
        self._colors = colors
        self._source = source
        self._index = int(index)
        #: The `(percent, plate)` the badge region was last stated with, so `_restate_badge` can skip a no-op and
        #: still catch a palette move at an unchanged percent.
        self._stated_badge: tuple[str, QColor | None] | None = (text.percent, colors.badge_bg if text.percent else None)
        #: The decoded middle frame the table handed over (None until the provider answers) - the thumbnail region
        #: paints it with `image_fill="cover"`, and the film-glyph plate stays while it is None.
        self._thumb_frame: Any = None
        #: The content key this row's file was last looked up under (`QueuePreviewCache.key`). The key is two `stat`
        #: calls, and a scroll asks every visible row for it on EVERY event: on a mounted folder those calls cost
        #: milliseconds, and the flick in the measured log spent 3 ms a pass in them alone (measured 2026-12-10). A
        #: rebound row stands for another file, so `rebind` drops this and the key is looked up once per binding.
        self._preview_key: Any = None
        #: Which of the two optional columns were painted last: a dropped column's rows are cleared, because Qt
        #: answers a zero-width elide with an ellipsis - a stray glyph in a column the row does not show.
        self._shown = (True, True)
        # `Ignored` horizontally: a title is long and the row must take the width the card gives it, never vote on it
        # (`test_general_settings_info` / `test_pipeline_pane_fit` both measure the column's minimum width).
        self.setSizePolicy(QSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed))
        self.setMinimumWidth(0)
        self.setFixedHeight(metrics.height)
        self.regionClicked.connect(self._on_region)
        self.setToolTip(text.tooltip)
        #: The table that owns the selection and the row widgets. Set by `RenderQueueTable._on_rows_rebuilt`; a row
        #: built alone has no owner and simply leaves keys to Qt, which is the honest answer for a detached leaf.
        self._key_owner = None
        #: The local point of the last right-button press/release on this row; the table's context-menu handler reads
        #: it instead of asking the process-wide cursor where the pointer is.
        self._right_click_local: QPointF | None = None
        self._restate(force=True)

    def set_key_owner(self, owner) -> None:
        """Hand the row the table it belongs to (the one place its Up/Down/Escape keys can be answered)."""
        self._key_owner = owner

    def row_index(self) -> int:
        """This row's model index (updated by `rebind` when the pool moves it to another job)."""
        return int(self._index)

    def last_right_click_position(self) -> QPointF | None:
        """The point of the last right-button event on this row, in row-local coordinates, or None before one."""
        return None if self._right_click_local is None else QPointF(self._right_click_local)

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt API
        if event.button() == Qt.MouseButton.RightButton:
            self._right_click_local = QPointF(event.position())
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - Qt API
        if event.button() == Qt.MouseButton.RightButton:
            self._right_click_local = QPointF(event.position())
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt API
        """Walk the rows from the FOCUSED row; Up/Down at an edge and Escape with no selection leave."""
        if _queue_row_key(self, event):
            return
        super().keyPressEvent(event)

    # -- what the regions paint (module-level builders, so the pre-constructor build and a repaint agree) ---------

    def _rows_for(self, region_id: str):
        text, metrics, colors = self._text, self._metrics, self._colors
        return {
            QUEUE_REGION_PROPS: lambda: _props_rows(text, metrics, colors, self._props_column_width()),
            QUEUE_REGION_TITLE: lambda: _title_rows(text, metrics, colors, self._title_column_width()),
            QUEUE_REGION_PATH: lambda: _path_rows(text, metrics, colors),
            QUEUE_REGION_STATUS: lambda: _status_rows(text, metrics, colors),
            QUEUE_REGION_BADGE: lambda: _badge_rows(text, metrics, colors),
        }.get(region_id, list)()

    def region_rows(self, region_id: str) -> list[ButtonRow]:
        """The rows one region paints right now - the title block's meta lines included (a test/probe reads this)."""
        return list(self._rows_for(region_id))

    # -- state ------------------------------------------------------------------------------------

    def columns(self) -> QueueRowColumns:
        """The live column geometry of this row (what a test reads instead of re-deriving it)."""
        return queue_row_columns(self.width(), self.height(), self._metrics, self._col_split[0], self._col_split[1])

    def split(self) -> tuple[float | None, float | None]:
        """This row's `(a, b)` share pair - the table's choice, not a per-row one."""
        return self._col_split

    def set_split(self, a: float | None, b: float | None) -> None:
        """Restate the two boundaries: new `rect_fn`s on every column region, in ONE region pass.

        A drag moves the boundary on every mouse move, so this is the live row repaint - the header re-places its
        captions from the same shares, and neither can drift from the other.
        """
        split = (a, b)
        if split == self._col_split:
            return
        self._col_split = split
        ids = (QUEUE_REGION_THUMB, QUEUE_REGION_TITLE, QUEUE_REGION_PROPS, QUEUE_REGION_PATH_ICON,
               QUEUE_REGION_PATH, QUEUE_REGION_STATUS, QUEUE_REGION_BADGE, QUEUE_REGION_MENU)
        changes: dict[str, dict] = {region: {"rect_fn": _row(region, self._metrics, split)} for region in ids}
        # Merge FIELD-wise, not by region key: _restate's rows for TITLE/
        # PROPS/PATH used to overwrite the rect_fn just staged here, pinning
        # those regions to the shipped (None, None) geometry forever - the
        # folder glyph (not restated) followed the drag, the text columns
        # did not (measured 2026-12-13 on a live drag).
        for region_id, fields in self._restate_changes(force=True).items():
            changes.setdefault(region_id, {}).update(fields)
        self._replace_regions(changes)

    def _props_column_width(self) -> int:
        """The properties column's live width, or 0 before the row has one (then the full line is kept unmeasured)."""
        try:
            return max(0, int(self.columns().props.width()))
        except Exception:  # pragma: no cover - a row before its first layout
            return 0

    def _title_column_width(self) -> int:
        """The title column's live width: what `_meta_lines` measures the resolution line against."""
        try:
            return max(0, int(self.columns().title.width()))
        except Exception:  # pragma: no cover - a row before its first layout
            return 0

    def scrub_report(self) -> dict:
        """This row's own coordinates for a probe: where its "..." region actually is, and its size.

        `state:queueRow0` used to answer only size/global; a live check of the "..." needs the POINT the row itself
        would have hit-tested, because the trailing regions are computed from the row's width and a click a few pixels
        off lands on the title instead (measured 2026-12-04).
        """
        try:
            centre = self.region_rect(QUEUE_REGION_MENU).center()
            return {"index": int(self._index), "size": [self.width(), self.height()],
                    "menu": [round(float(centre.x())), round(float(centre.y()))]}
        except Exception:  # pragma: no cover - a row double without the region map
            return {"index": int(getattr(self, "_index", -1))}

    def row_text(self) -> QueueRowText:
        """The text this row currently paints ("Untitled" and the state line included, unelided)."""
        return self._text

    def thumbnail_frame(self):
        """The decoded middle frame this row paints, or None while the plate stands in for it."""
        return self._thumb_frame

    def set_thumbnail(self, frame) -> None:
        """Paint the decoded middle frame in the 64x36 region; None puts the film-glyph plate back."""
        if frame is self._thumb_frame:
            return
        self._thumb_frame = frame
        self.update_region(QUEUE_REGION_THUMB, pixmap=_thumb_pixmap(self._metrics, self._colors, frame))

    # -- the pool: one widget, many model rows ---------------------------------------------------------

    def rebind(self, *, index: int, text: QueueRowText, source: QueueRowSource | None = None,
               frame: Any = None) -> None:
        """Point a POOLED row at another model index: no new widget, no new regions.

        The row is a VIEW of the model, so nothing it shows belongs to it: the title block, the properties and path
        columns, the status, the badge and its plate, the tooltip and the selection wash are all restated from `text`,
        and the picture is the one the table hands over for the NEW row (`frame`, `None` for the placeholder). That
        last part is what makes recycling safe - a row that leaves the window and comes back as another file must not
        carry the previous file's frame into its thumbnail region.

        The two width-dependent caches are dropped rather than diffed: a recycled row's previous column widths say
        nothing about this row's, and a stale `_shown`/`_title_width` would keep a dropped column painting into an
        empty rect.
        """
        self._index = int(index)
        self.setObjectName(f"queueRow{self._index}")
        self._text = text
        self._source = source
        self._thumb_frame = frame
        self._preview_key = None
        self._shown = None
        self._title_width = None
        self._stated_badge = None
        self._right_click_local = None
        self.setToolTip(text.tooltip)
        self._restate_all()

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API
        """A row's own paint, timed by the trace: the widget path repaints every row the scroll moves."""
        with queue_trace.span("paints"):
            super().paintEvent(event)

    def _restate_all(self) -> None:
        """State every region from `_text`/`_colors`/`_thumb_frame` - the one entry point a rebind uses.

        ONE reconcile, not twelve. `Button.update_region` rebuilds every region's geometry, paths and capabilities on
        each call, so restating the nine regions one by one cost nine full passes: a jump from one end of the queue to
        the other measured 0.53 ms per call and 114 ms of a 150 ms stall (measured 2026-12-10), of which the text
        shaping itself was 6 ms. The changes are collected here and handed over as one list, which is the same set of
        fields `set_regions` would have seen twelve times.
        """
        queue_trace.count("restates")
        colors = self._colors
        changes = {
            QUEUE_REGION_STATUS: {"rows": self._rows_for(QUEUE_REGION_STATUS)},
            QUEUE_REGION_THUMB: {"pixmap": _thumb_pixmap(self._metrics, colors, self._thumb_frame),
                                 "override_bg_color": colors.thumb_bg},
            # The row's plate owns ONLY the selection fill; the two sub-controls own the row's only hover plates (the
            # `ButtonRow.color` and `hover_color` are QColors taken once, not read from tokens at paint time).
            QUEUE_REGION_PLATE: {"override_bg_color": self._plate_override(bool(self._text.selected)),
                                 "hover_color": None},
            QUEUE_REGION_PATH_ICON: {"hover_color": colors.hover},
            QUEUE_REGION_MENU: {"override_bg_color": colors.menu_bg, "hover_color": colors.hover},
        }
        changes.update(self._badge_changes())
        # The width-driven regions (the title block and the two columns) come from the ONE derivation `_restate` uses,
        # with `force`: a recycled row's previous column widths say nothing about this row's.
        changes.update(self._restate_changes(force=True))
        with queue_trace.span("restate"):
            self._replace_regions(changes)


    def _plate_override(self, selected: bool) -> QColor | None:
        """The plate's base fill: the exact selection colour, or nothing at all."""
        return self._colors.selected if selected else None

    # -- the badge's plate: stated with its text, from ONE place ---------------------------------------

    def _badge_plate(self) -> QColor | None:
        """The badge's own plate colour - and None exactly while the row states no percentage.

        The plate and the text are one fact: `_badge_rows` is empty without a percent and the chip is not painted
        without one either, so a row that has nothing to report shows neither.
        """
        text = getattr(self, "_text", None)
        colors = getattr(self, "_colors", None)
        if text is None or colors is None or not text.percent:
            return None
        return colors.badge_bg

    def _restate_badge(self) -> None:
        """State the badge's text AND its plate together, whenever either could have moved.

        Why one writer ((measured 2026-12-02)
        целиком выделением"*): the plate used to be written in two places that each knew only half the fact - the
        constructor (`override_bg_color=colors.badge_bg if text.percent else None`) and the percent-CHANGE branch of
        `set_row_text`. A row built while its job was pending therefore carried `None`, and every later restate that
        did not change the percent string (a selection, a resize, a scale pass) left it at `None`. The text and the
        plate now come from this one call, so the chip appears the moment a percent exists - including the first
        restate after the row is built - and a percent that does not move does not drop it.
        """
        percent = getattr(getattr(self, "_text", None), "percent", "")
        plate = self._badge_plate()
        if getattr(self, "_stated_badge", None) == (percent, plate):
            return
        self._stated_badge = (percent, plate)
        self.update_region(QUEUE_REGION_BADGE, rows=self._rows_for(QUEUE_REGION_BADGE), override_bg_color=plate)

    def _badge_changes(self) -> dict:
        """`_restate_badge` as data, so a batch can carry the chip along with the rest of the row."""
        percent = getattr(getattr(self, "_text", None), "percent", "")
        plate = self._badge_plate()
        if getattr(self, "_stated_badge", None) == (percent, plate):
            return {}
        self._stated_badge = (percent, plate)
        return {QUEUE_REGION_BADGE: {"rows": self._rows_for(QUEUE_REGION_BADGE), "override_bg_color": plate}}

    # -- tooltips: one fact per region -----------------------------------------------------------------

    def tooltip_for_region(self, region_id: str | None) -> str:
        """What `region_id` states under the pointer: its own fact, or the row's line when it has none.

        The row carries ONE widget tooltip (`QueueRowText.tooltip`, the job's state line) and a map of per-region
        facts. The folder glyph says what it does and the "..." says what it opens - both translated HERE, at display
        time, so a language switch changes the tooltip without rewriting the row's text. The path states the full
        path, the resolution line states the resolution and rate, the name states the file's name.
        """
        from ...text import i18n

        if region_id == QUEUE_REGION_PATH_ICON:
            return i18n.tr("ui.queue.rows.tooltip_open_folder")
        if region_id == QUEUE_REGION_MENU:
            return i18n.tr("ui.queue.rows.tooltip_queue_menu")
        facts = dict(self._text.region_tooltips)
        if region_id in facts:
            return facts[region_id]
        return self._text.tooltip

    def _title_meta_boundary(self) -> float:
        """The y where the title block's name row ends and its resolution line begins, from the rows' own ratios."""
        rect = self.region_rect(QUEUE_REGION_TITLE)
        rows = self._rows_for(QUEUE_REGION_TITLE)
        ratio = rows[0].ratio if len(rows) > 1 else 1.0
        return float(rect.y()) + int(rect.height() * ratio)

    def tooltip_at(self, point) -> str:
        """The fact a point in the row states: the title block splits into name and resolution line."""
        if isinstance(point, (tuple, list)):
            point = QPointF(float(point[0]), float(point[1]))
        else:
            point = QPointF(point)
        region_id = self._region_at(point)
        if region_id == QUEUE_REGION_TITLE and self._text.meta:
            region_id = QUEUE_REGION_META if point.y() >= self._title_meta_boundary() else QUEUE_REGION_TITLE
        return self.tooltip_for_region(region_id)

    def event(self, event) -> bool:
        """Per-REGION tooltips: one button, one tooltip per fact (the toolkit's tooltip is per widget)."""
        if event.type() == QEvent.Type.ToolTip:
            text = self.tooltip_at(QPointF(event.pos()))
            if text:
                adapter._show_tooltip(self, event.globalPos(), text)
                return True
            return False
        return super().event(event)

    def set_row_text(self, text: QueueRowText) -> bool:
        """Restate the row from a new `QueueRowText` - only the parts that moved are rebuilt.

        Answers whether anything moved: the painted path re-renders exactly the rows whose text changed, and a widget
        path ignores the answer (its own `update()` is what repaints).
        """
        previous = self._text
        if text == previous and text.tooltip == previous.tooltip:
            return False
        self._text = text
        changes: dict = {}
        if (previous.title, previous.meta) != (text.title, text.meta):
            changes[QUEUE_REGION_TITLE] = {"rows": self._rows_for(QUEUE_REGION_TITLE)}
        if previous.props != text.props:
            changes[QUEUE_REGION_PROPS] = {"rows": self._rows_for(QUEUE_REGION_PROPS)}
        if previous.path != text.path:
            changes[QUEUE_REGION_PATH] = {"rows": self._rows_for(QUEUE_REGION_PATH)}
        if (previous.status_top, previous.status_bottom) != (text.status_top, text.status_bottom):
            changes[QUEUE_REGION_STATUS] = {"rows": self._rows_for(QUEUE_REGION_STATUS)}
        # The percent is the badge's text AND its plate (see `_restate_badge`): one call states both, and the plate
        # survives a restate that leaves the number alone.
        changes.update(self._badge_changes())
        if previous.selected != text.selected:
            # ONE region changes: the plate. A button-level override would be inherited by every region of the row.
            changes[QUEUE_REGION_PLATE] = {"override_bg_color": self._plate_override(text.selected)}
        if previous.tooltip != text.tooltip:
            self.setToolTip(text.tooltip)
        changes.update(self._restate_changes())
        # One reconcile for everything that moved: a scroll event used to pay a full region pass per field.
        with queue_trace.span("set_row_text"):
            self._replace_regions(changes)
        return True

    def set_row_colors(self, colors: QueueRowColors) -> None:
        """Re-resolve the palette: the rows carry QColors, so a theme switch has to restate them.

        One reconcile, like `_restate_all`: every region takes the new colours in the same pass (measured 2026-12-10 -
        nine separate `set_regions` calls per row per theme switch).
        """
        self._colors = colors
        # A new palette restates the badge's text AND its chip, even at an unchanged percent.
        self._stated_badge = None
        changes = {
            QUEUE_REGION_TITLE: {"rows": self._rows_for(QUEUE_REGION_TITLE)},
            QUEUE_REGION_PROPS: {"rows": self._rows_for(QUEUE_REGION_PROPS)},
            QUEUE_REGION_PATH: {"rows": self._rows_for(QUEUE_REGION_PATH)},
            QUEUE_REGION_STATUS: {"rows": self._rows_for(QUEUE_REGION_STATUS)},
            QUEUE_REGION_THUMB: {"override_bg_color": colors.thumb_bg,
                                 "pixmap": _thumb_pixmap(self._metrics, colors, self._thumb_frame)},
            # The row's plate owns ONLY the selection fill; the two sub-controls own the row's only hover plates (the
            # `ButtonRow.color` and `hover_color` are QColors taken once, not read from tokens at paint time).
            QUEUE_REGION_PLATE: {"override_bg_color": self._plate_override(bool(self._text.selected)),
                                 "hover_color": None},
            QUEUE_REGION_PATH_ICON: {"hover_color": colors.hover},
            QUEUE_REGION_MENU: {"override_bg_color": colors.menu_bg, "hover_color": colors.hover},
        }
        changes.update(self._badge_changes())
        self._replace_regions(changes)

    def set_metrics(self, metrics: QueueRowMetrics) -> None:
        """A scale change: the row's height moves, and every column with it."""
        self._metrics = metrics
        self.setFixedHeight(metrics.height)
        self.set_row_colors(self._colors)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._restate()

    def _replace_regions(self, changes: dict) -> None:
        """Apply several regions' field changes in ONE `set_regions` (see `_restate_all` for why).

        `changes` is `{region id: {field: value, ...}}`; an id this row does not have is ignored, exactly as a
        `dataclasses.replace` over the row's own list would.
        """
        if not changes:
            return
        regions = list(self._controller.regions)
        replaced = False
        for index, region in enumerate(regions):
            replacement = changes.get(region.id)
            if replacement:
                regions[index] = dataclasses.replace(region, **replacement)
                replaced = True
        if replaced:
            self.set_regions(regions)

    def _restate(self, force: bool = False) -> None:
        """Re-state what the CURRENT width decides: a dropped column must not paint into its empty rect.

        The title block is width-dependent as well: the resolution line wraps to a second row only where the column
        is short enough to need it, so a resize re-splits it (and a `force` re-split on a scale change).
        """
        self._replace_regions(self._restate_changes(force))

    def _restate_changes(self, force: bool = False) -> dict:
        """The region changes `_restate` applies, as data - so a caller with more to state can batch them into one.

        The caches (`_shown`, `_title_width`) are written HERE, not by the applier: they answer "what does this row
        already state", which is the same question whichever pass asks it.
        """
        changes: dict = {}
        try:
            columns = self.columns()
        except Exception:  # pragma: no cover - a row before its first layout
            return changes
        shown = (columns.properties, columns.source)
        if shown != self._shown or force:
            self._shown = shown
            changes[QUEUE_REGION_PROPS] = {"rows": self._rows_for(QUEUE_REGION_PROPS) if shown[0] else []}
            changes[QUEUE_REGION_PATH] = {"rows": self._rows_for(QUEUE_REGION_PATH) if shown[1] else []}
        title_width = int(columns.title.width())
        if title_width != getattr(self, "_title_width", None) or force:
            self._title_width = title_width
            changes[QUEUE_REGION_TITLE] = {"rows": self._rows_for(QUEUE_REGION_TITLE)}
        # The badge's plate is part of the badge's text, so every restate (a resize, a scale pass, the FIRST one after
        # the row was built) re-states it - a no-op unless the percent or the palette moved.
        changes.update(self._badge_changes())
        return changes

    def _toggles_selection(self) -> bool:
        """Whether a press on this row's own area TOGGLES: in the single-selection card the second click clears.

        The row asks the table that owns it (`_key_owner`, set by `RenderQueueTable._on_rows_rebuilt`) rather than the
        model, because the MODEL's list is always the Render Queue tab's `"extended"` table even when this row belongs
        to the card: reading the model's mode would put the toggle on the tab as well, where a plain click must keep
        collapsing the selection to one row.
        """
        owner = getattr(self, "_key_owner", None)
        if owner is None:
            return False
        # A MODIFIED press is a range/toggle gesture, never the card's clear-on-second-click: with Shift held the
        # press must extend, and Ctrl must toggle one row (measured 2026-12-09: a shift-click on the card cleared it).
        mods = getattr(owner, "_press_modifiers", Qt.KeyboardModifier.NoModifier)
        if mods & (Qt.KeyboardModifier.ShiftModifier | Qt.KeyboardModifier.ControlModifier):
            return False
        try:
            return owner is not None and owner.selectionMode() == "single"
        except Exception:  # pragma: no cover - an owner double without the selection mode
            return False

    def _on_region(self, region_id: str) -> None:
        """A press on a region: the row's job is selection, except the two sub-controls it carries.

        The "..." asks the queue for its menu and the folder glyph reveals the file's folder ((measured 2026-12-02)
        папки (её надо будет настроить чтобы по клику отправляло в папку с видео)"). Both are presses on the ROW, which is
        one control: the sub-control's job is decided here, by its region, not by a second widget. `QUEUE_REGION_PLATE`
        is the row's own background, so a press in a GAP between the columns lands on it and selects the row too -
        which is what makes a click anywhere in the cell one gesture.

        The row's own regions are also where the card's toggle lives: on a `"single"` table a press on the row that is
        already the only selected one CLEARS the selection (measured 2026-12-07). It is deliberately not in `select()` -
        the "..." asks for the menu through `open_menu`, which selects the row the menu acts on before emitting, so a
        toggle there would remove the menu's own subject.
        """
        if self._source is None:
            return
        if region_id == QUEUE_REGION_MENU:
            # The REGION is the anchor: its centre is where the menu must open from (see `open_menu`).
            self._source.open_menu(self._index, self, self.region_rect(QUEUE_REGION_MENU).center())
        elif region_id == QUEUE_REGION_PATH_ICON:
            self._source.open_folder(self._index)
        else:
            # The plate and every content region: the row is one selectable cell. The press's MODIFIERS travel with it
            # (Shift extends, Ctrl toggles) - a press that reaches the model's list without them is a plain click.
            owner = getattr(self, "_key_owner", None)
            mods = Qt.KeyboardModifier.NoModifier if owner is None else getattr(
                owner, "_press_modifiers", Qt.KeyboardModifier.NoModifier)
            self._source.select(self._index, toggle=self._toggles_selection(), modifiers=mods)
