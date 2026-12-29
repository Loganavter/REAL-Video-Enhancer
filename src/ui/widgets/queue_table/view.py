"""Scrolling row area: virtualised QueueRowButton pool, pointer/keyboard routing and painted path."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Callable

from PySide6.QtCore import QEvent, QPoint, QPointF, QRect, QTimer, Qt, Signal
from PySide6.QtGui import QRegion
from PySide6.QtWidgets import QFrame, QSizePolicy, QWidget
from sli_ui_toolkit.widgets import SurfaceScrollArea

from ...queue import queue_trace
from ...queue.gui_thread import on_gui_thread
from . import adapter
from .adapter import QueueRowSource
from .colors import QueueRowColors, queue_row_colors
from .constants import (
    QUEUE_CONTENT_INSET_PX,
    QUEUE_ROW_GAP_PX,
    QUEUE_ROW_SPAN_PX,
    QUEUE_SCROLLBAR_W_PX,
    QUEUE_UNTITLED,
)
from .metrics import QueueRowMetrics
from .row import QueueRowButton, _queue_row_key
from .text import QueueRowText, queue_row_text

#: One screen of OVERSCAN around the visible rows: the rows just outside the viewport are built too, so a one-row
#: scroll builds nothing. Measured 2026-12-10: one row costs ~21 ms to build (16 Button children, the profile dominated
#: by `queue_row_columns` through `_row`'s `rect_fn`), and the table used to build EVERY row of the model in both hosts -
#: a folder add of 300 files therefore spent ~10 s of GUI time on rows nobody was looking at.
VISIBLE_RANGE_OVERSCAN_SCREENS = 0.5

#: Whether the list PAINTS its rows instead of compositing one widget per row, DEFAULT OFF.
#:
#: Measured 2026-12-10 (300 rows, 1200x700, offscreen): a scroll event cost ~22.4 ms, ~12-16 ms of it paint, and Button's
#: `paintEvent` ran 14.2 times per event - even when the scroll moved the window not at all. The cause is structural: the
#: rows are child widgets of a content widget as tall as the model, and `QScrollArea` scrolls by MOVING that widget, which
#: cannot be blitted, so the whole viewport repaints.
#:
#: The painted path keeps the same row widgets (so the look, the geometry and every text builder stay one answer) but
#: never shows them: they are renderers, and the VIEW paints them into one canvas pixmap that it blits on scroll, so an
#: event repaints one exposed strip. A host chooses it at construction (`QueueRowsView(painted=True)` /
#: `RenderQueueTable(painted=True)`); the shipped widget path is untouched while this is False.
#:
#: The hidden rows are not pointer/focus targets, so the view forwards the pointer, hover, per-region tooltips and the
#: keyboard walk to the row under the point (the rows stay the ONE gesture implementation; see `QueueRowsView`). It is
#: still off by default until the real-window drag and focus-ring look are proven live.
PAINTED_ROWS = False


class QueueRowsView(SurfaceScrollArea):
    """The table's BODY: the queued jobs the viewport shows, as `QueueRowButton`s, inside the table's row box.

    Four things are worth stating because they are what the table must not lose:

    * **the model is the user.** Rows are built from `QueueRowSource.jobs()` and refreshed from it; nothing is parsed
      back out of a painted line, and no row stores a status of its own.
    * **selection goes through the model.** A press selects the row in `RenderQueue`'s own list, so `selectedRows()` -
      what the context menu's Properties/Pause/Cancel/Remove read - answers for a click on the card too.
    * **the render thread never writes a widget.** `refresh()` may arrive from the render pass (`refreshQueueRows`);
      off the GUI thread it only posts `refresh_requested`, and the queued slot does the restating.
    * **only what is in view exists.** The body is as tall as the MODEL (`content_height()` is
      `count * row_height`, so the bar reaches the last of 300 rows), and the widgets inside it cover the visible page
      plus one screen of overscan (`window_range()`). A scroll REBINDS the rows that left to the indices that arrived
      (`QueueRowButton.rebind`), so the same objects are reused instead of rebuilt - one row costs ~21 ms to build
      (measured 2026-12-10) and a folder add used to pay it for every file in the folder.

    Model index and widget position are therefore different facts: a row is placed at `index * row_height` in the
    body's own coordinate space, which is what keeps a press hit-test (`_index_at`), a drag band, `content_height()`
    and every index-addressed answer (`row_at`, `currentRow`, `itemText`, `selectedRows`) reading MODEL indices.

    THE PAINTED PATH (`PAINTED_ROWS`, `painted=True` at construction; measured 2026-12-10) keeps the same rows but never
    shows them: the body is a hidden extent carrier, the rows are renderers, and this view paints them into one canvas
    pixmap that it BLITS on scroll (`scrollContentsBy`), so a scroll event renders one exposed strip (0.9 row paints and
    ~2.6 ms against the widget path's 14.2 and ~21 ms on the same box). The pixel contract is the row's own: the same
    `QueueRowButton`, rendered onto the host's grabbed backdrop, is identical to the composited row within 8 levels in
    both looks (`tests/queue/test_queue_virtualisation.py`).

    The painted path forwards the pointer, hover, per-region tooltips and the keyboard walk from the viewport to the
    hidden Renderer row under the pointer (the view owns keyboard focus on this path, since a hidden widget cannot).
    The row widgets stay the ONE implementation of each gesture; the view only maps viewport coordinates to the row
    and marks its canvas cell dirty. Wheel scrolling is the scroll area's own.
    """


    refresh_requested = Signal()

    def __init__(self, parent: QWidget | None = None, *, metrics: QueueRowMetrics | None = None,
                 surface_token: str = "dialog.background", fade_token: str | None = None,
                 corner_radius: int = 0, reserve_scrollbar: bool = True, painted: bool | None = None):
        # Stated BEFORE the base constructor: the base installs this widget as its viewport's event filter, and a paint
        # or resize event can reach `eventFilter` while `super().__init__` is still running.
        #: The painted path (`PAINTED_ROWS`): this view paints the rows into ONE canvas and blits it on scroll. The row
        #: widgets still exist and still own their text, geometry and look - they are just never shown, so Qt never
        #: composites them into the window.
        self._painted = PAINTED_ROWS if painted is None else bool(painted)
        #: The canvas the painted path blits: viewport-sized pixels, transparent where nothing is painted. `_canvas_key`
        #: is the (width, height, scroll value) it was built for - a mismatch means it must be rebuilt from scratch.
        self._canvas: Any = None
        self._canvas_key: tuple[int, int, int] | None = None
        #: Model indices whose pixels in `_canvas` are stale; empty means the canvas already states them.
        self._dirty: set[int] = set()
        #: A full canvas pass is owed (a rebuild, a resize, a restate of every row).
        self._canvas_full = True
        #: The host's own pixels behind the viewport (the plate a row sits on), grabbed once per canvas rebuild; the
        #: rows' cells start from it so their antialiasing sees the surface they will actually be composited onto.
        self._backdrop: Any = None
        #: Set while the backdrop is being grabbed: the viewport's own paint produces nothing then, which is what makes
        #: the grab a picture of the HOST and not of the rows.
        self._grabbing_backdrop = False
        #: The table's logical "the rows area is shown" answer: the painted path keeps its extent widget hidden and
        #: records the answer here instead (`rows_area_visible`).
        self._rows_shown = True
        #: Painted-path input state: the row under the pointer (hover), the row that took the press, and the row the
        #: keyboard walk is on (the view itself owns focus; hidden row widgets cannot hold it).
        self._hover_index: int | None = None
        self._pressed_index: int | None = None
        self._active_index: int | None = None
        super().__init__(parent, surface_token=surface_token, fade_token=fade_token,
                         corner_radius=corner_radius,
                         reserve_scrollbar_space=reserve_scrollbar,
                         scrollbar_width=QUEUE_SCROLLBAR_W_PX, widget_resizable=True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        if self._painted:
            # The host's backdrop is grabbed between paints, on a timer that dies with this widget.
            self._backdrop_timer = QTimer(self)
            self._backdrop_timer.setSingleShot(True)
            self._backdrop_timer.timeout.connect(self._refresh_backdrop)
            # The view is the pointer/keyboard target on this path: its rows are hidden renderers. A non-empty
            # placeholder tooltip makes Qt deliver the ToolTip event here; the viewport filter answers it per region.
            self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            self.viewport().setMouseTracking(True)
            self.viewport().setToolTip("queue")
            # The app's own tooltip interceptor (`install_application_tooltips`) reads this per-point hook off the
            # widget it is about to show a tooltip for; the viewport is that widget on this path, so it answers with
            # the hidden row's region fact.
            self.viewport().tooltip_at = self._tooltip_at_viewport
        #: The table's answer to "which rows are selected": a table that OWNS the model's list answers from its own
        #: selection, the mirrored one reads the model. Set by `RenderQueueTable`; a body built alone reads its source.
        self.selection_provider: Callable[[], set[int]] | None = None
        #: Called whenever a row WIDGET was created - the table hooks its own event filters there (and nowhere else: a
        #: filter or a `rightClicked` connection installed on every scroll would double up).
        self.row_hook: Callable[[], None] | None = None
        #: Called whenever the WINDOW of built rows changed - the table re-asks the preview cache there, so a picture
        #: is fetched for the rows a person can see and for nothing else.
        self.window_hook: Callable[[], None] | None = None
        self._metrics = metrics or QueueRowMetrics.resolve()
        #: The table's `(a, b)` share pair, passed to every row it builds. `(None, None)` is the shipped arithmetic.
        self._col_split: tuple[float | None, float | None] = (None, None)
        # A body built on its own (a probe or a test) resolves the app's palette too; the table overrides it through
        # `set_colors` with the same answer.
        self._colors = queue_row_colors(surface_token=surface_token)
        self._source: QueueRowSource | None = None
        self._jobs: list[Any] = []
        self._keys: list[str] = []
        self._language: str | None = None
        #: The model index -> widget map of the rows that EXIST right now. It is the only row list: `rows()` is this
        #: map in model order, and a model index with no widget has no row on screen.
        self._bound: dict[int, QueueRowButton] = {}
        #: Rows taken out of the window, kept for the next index (`rebind`) instead of being destroyed.
        self._pool: list[QueueRowButton] = []
        #: The `(first, last)` model indices the built rows stand for; `(-1, -1)` while there are none.
        self._window: tuple[int, int] = (-1, -1)
        self._body = QWidget()
        # NO layout: the rows are children of the body, placed by `_layout_rows` at `index * row_height` in the MODEL's
        # own coordinate space. That is what keeps the band, the press hit-test and the scroll extent answering in
        # model indices instead of in widget positions.
        self.setWidget(self._body)
        if self._painted:
            # The body is the EXTENT CARRIER only: it keeps the scrollbar's range (`content_height()`), and it stays
            # hidden because a visible child of the viewport is moved by the scroll area - the repaint-per-event this
            # path exists to remove. The rows are its children too, held as renderers (`_render_row`).
            self._body.hide()
            self.viewport().installEventFilter(self)
        self.verticalScrollBar().valueChanged.connect(self._on_scrolled)
        self.refresh_requested.connect(self._apply)
        self.setSizePolicy(QSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed))


    # -- the painted path: ONE canvas, blitted on scroll -------------------------------------------------

    def is_painted(self) -> bool:
        """Whether this view paints its rows itself (`PAINTED_ROWS`, or the host's construction choice)."""
        return bool(getattr(self, "_painted", False))

    def set_rows_visible(self, visible: bool) -> None:
        """The table's "there is something to show" switch - without showing the painted path's extent carrier."""
        self._rows_shown = bool(visible)
        if self._painted:
            self._body.setHidden(True)
        else:
            self._body.setVisible(self._rows_shown)

    def rows_area_visible(self) -> bool:
        """Whether the rows area is logically shown (the painted path keeps its carrier hidden by construction)."""
        return bool(getattr(self, "_rows_shown", True))

    def invalidate_row(self, index: int) -> None:
        """Ask the painted path to re-render one row (a landed thumbnail, a restated text). No-op on the widget path."""
        if not self._painted:
            return
        index = int(index)
        self._dirty.add(index)
        rect = self._row_viewport_rect(index).intersected(self.viewport().rect())
        if not rect.isEmpty():
            self.viewport().update(rect)

    def _row_hit(self, pos):
        """`(index, row, row_local)` for a viewport point on the painted path, or None over the air."""
        if not self._painted:
            return None
        point = QPointF(pos)
        content_y = point.y() + int(self.verticalScrollBar().value())
        index = self.index_at(int(content_y))
        if index is None:
            return None
        row = self._bound.get(index)
        if row is None:
            return None
        local = QPointF(point.x() - row.x(), content_y - row.y())
        if not row.rect().contains(local.toPoint()):
            return None
        return index, row, local

    def _dispatch_mouse(self, hit, event) -> None:
        """Deliver a pointer event to the hidden renderer row, in its own local coordinates.

        Dispatched to the row's own handler rather than through `sendEvent`: Qt drops a synthetic MouseMove for a hidden
        widget before its `mouseMoveEvent` runs, while the handler is the same one the widget path uses. A move
        invalidates the WHOLE row cell; the view never reads toolkit-private hover state to decide repainting.
        """
        from PySide6.QtGui import QMouseEvent

        index, row, local = hit
        forwarded = QMouseEvent(event.type(), local, QPointF(event.globalPosition()),
                                event.button(), event.buttons(), event.modifiers())
        kind = event.type()
        if kind == QEvent.Type.MouseMove:
            row.mouseMoveEvent(forwarded)
            self.invalidate_row(index)
        elif kind == QEvent.Type.MouseButtonPress:
            row.mousePressEvent(forwarded)
        elif kind == QEvent.Type.MouseButtonRelease:
            row.mouseReleaseEvent(forwarded)
        elif kind == QEvent.Type.MouseButtonDblClick:
            row.mouseDoubleClickEvent(forwarded)

    def _send_row_enter(self, row, local) -> None:
        """Forward the synthetic Enter to a newly hovered hidden row (paired with its Leave on exit)."""
        from PySide6.QtGui import QEnterEvent

        point = QPointF(local)
        global_point = QPointF(row.mapToGlobal(point.toPoint()))
        row.enterEvent(QEnterEvent(point, point, global_point))

    def _set_hover(self, hit) -> None:
        """Move the row hover to the row under the pointer (or clear it over the air).

        Symmetric synthetic input: the previous row gets Leave once, the new row gets Enter once; repeated moves on the
        same row or in the gap send neither again. The view's `_hover_index` is the single hover source of truth.
        """
        new_index = hit[0] if hit is not None else None
        if new_index == self._hover_index:
            return
        old_index, self._hover_index = self._hover_index, new_index
        if old_index is not None:
            old = self._bound.get(old_index)
            if old is not None:
                old.leaveEvent(QEvent(QEvent.Type.Leave))
                self.invalidate_row(old_index)
        if hit is not None:
            index, row, local = hit
            self._send_row_enter(row, local)
            self.invalidate_row(index)

    def _handle_pointer(self, event) -> bool:
        """Forward the painted path's pointer events to the row under the pointer; False lets the viewport have it."""
        kind = event.type()
        if kind == QEvent.Type.Leave:
            self._set_hover(None)
            return False
        hit = self._row_hit(event.position())
        if kind == QEvent.Type.MouseMove:
            self._set_hover(hit)
            if hit is not None:
                self._dispatch_mouse(hit, event)
            return False
        if kind == QEvent.Type.MouseButtonPress:
            if hit is None:
                return False
            self._set_hover(hit)
            self._pressed_index = hit[0]
            self._active_index = hit[0]
            self.setFocus(Qt.FocusReason.MouseFocusReason)
            self._dispatch_mouse(hit, event)
            self.invalidate_row(hit[0])
            return True
        if kind == QEvent.Type.MouseButtonRelease:
            pressed = self._pressed_index
            self._pressed_index = None
            if pressed is not None:
                row = self._bound.get(pressed)
                if row is None:
                    return False
                point = QPointF(event.position())
                content_y = point.y() + int(self.verticalScrollBar().value())
                hit = (pressed, row, QPointF(point.x() - row.x(), content_y - row.y()))
            if hit is None:
                return False
            self._dispatch_mouse(hit, event)
            self.invalidate_row(hit[0])
            return True
        if kind == QEvent.Type.MouseButtonDblClick:
            if hit is None:
                return False
            self._dispatch_mouse(hit, event)
            self.invalidate_row(hit[0])
            return True
        return False

    def _tooltip_at_viewport(self, point) -> str:
        """The per-region tooltip fact for a viewport point (what the app tooltip interceptor and the event use)."""
        hit = self._row_hit(QPointF(point))
        if hit is None:
            return ""
        _index, row, local = hit
        return str(row.tooltip_at(local) or "")

    def _handle_tooltip(self, event) -> bool:
        """Answer the viewport's ToolTip event with the hidden row's per-region fact."""
        text = self._tooltip_at_viewport(QPointF(event.pos()))
        if text:
            hit = self._row_hit(QPointF(event.pos()))
            adapter._show_tooltip(hit[1], event.globalPos(), text)
        return True

    def set_active_row(self, index: int) -> None:
        """The painted keyboard walk's current row (the view owns focus because the row widgets are hidden)."""
        self._active_index = int(index)

    def _keyboard_row(self):
        """The hidden renderer the painted keyboard walk starts from: active row, else model cursor, else the page."""
        total = len(self._keys)
        if total <= 0:
            return None
        candidates: list[int] = []
        if self._active_index is not None:
            candidates.append(self._active_index)
        owner = self.parentWidget()
        current = getattr(owner, "currentRow", None)
        if callable(current):
            try:
                candidates.append(int(current()))
            except Exception:
                pass
        selected = sorted(self.selected_rows()) if callable(getattr(self, "selected_rows", None)) else []
        candidates.extend(selected)
        first, _last = self.visible_range()
        if first >= 0:
            candidates.append(int(first))
        candidates.append(0)
        for index in candidates:
            row = self._bound.get(int(index))
            if row is not None:
                return row
        for index in sorted(self._bound):
            return self._bound[index]
        return None

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 - Qt API
        """Paint the viewport from the canvas and route its input to the row under the pointer (painted path only)."""
        if self._painted and watched is self.viewport():
            kind = event.type()
            if kind == QEvent.Type.Paint:
                if self._grabbing_backdrop:
                    return True
                self._paint_viewport(event)
                return True
            if kind == QEvent.Type.Resize:
                # The canvas is viewport-sized: a new size means a new canvas (and a full pass).
                self._canvas = None
                self._canvas_key = None
                self._backdrop = None
                self._canvas_full = True
                return super().eventFilter(watched, event)
            if kind == QEvent.Type.ToolTip:
                return self._handle_tooltip(event)
            if kind in (QEvent.Type.MouseMove, QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease,
                        QEvent.Type.MouseButtonDblClick, QEvent.Type.Leave):
                if self._handle_pointer(event):
                    return True
        return super().eventFilter(watched, event)

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API
        """No op on the painted path: the rows are painted into the canvas, not into this widget's own backing store."""
        if self._painted:
            return
        super().paintEvent(event)

    def scrollContentsBy(self, dx: int, dy: int) -> None:  # noqa: N802 - Qt API
        """The painted path BLITS: the canvas moves with the content, and only the exposed strip is repainted.

        `QScrollArea`'s own handler moves the content widget, and a widget move cannot be blitted - which is the measured
        reason one scroll event repainted 14 row widgets whatever the scroll did. Here the widget carrying the extent is
        never shown, so the pixels are the canvas's: one row-height strip is re-rendered per event and the rest is a
        shift of the pixmap.
        """
        if not self._painted:
            super().scrollContentsBy(dx, dy)
            return
        value = int(self.verticalScrollBar().value())
        # The body keeps stating CONTENT space (it is what `mapFromGlobal`, the band and `row_top` read), placed exactly
        # where the scroll area would have placed it; a hidden widget's move paints nothing.
        self._body.move(0, -value)
        changed = self._refresh_window()
        self._invalidate_for_scroll(dy, changed)
        self.viewport().update()

    def _invalidate_for_scroll(self, dy: int, changed: set[int]) -> None:
        """State what the scroll made stale: the rows that changed widget, plus the strip the blit exposed."""
        self._dirty.update(changed)
        canvas = self._canvas
        if canvas is None or self._canvas_key is None or not dy or abs(int(dy)) > self.row_height():
            # No canvas yet, a jump of more than a row, or a scroll that is not a scroll of the canvas: render it all.
            self._canvas_full = True
            return
        width, height, old = self._canvas_key
        if old != int(self.verticalScrollBar().value()) + int(dy):
            self._canvas_full = True
            return
        canvas.scroll(0, int(dy), QRect(0, 0, width, height))
        strip = (QRect(0, height + int(dy), width, -int(dy)) if dy < 0
                 else QRect(0, 0, width, int(dy)))
        self._canvas_key = (width, height, int(self.verticalScrollBar().value()))
        self._dirty.update(self._indices_touching(strip))

    def _paint_viewport(self, event) -> None:
        """The painted path's ONE paint: bring the canvas up to date, then blit the damaged region out of it."""
        from PySide6.QtGui import QPainter

        canvas = self._ensure_canvas()
        if canvas is None:
            return
        self._flush_canvas()
        painter = QPainter(self.viewport())
        try:
            rect = QRect(event.rect()).intersected(self.viewport().rect())
            if not rect.isEmpty():
                painter.drawPixmap(rect, canvas, rect)
        finally:
            painter.end()

    def _ensure_canvas(self):
        """The canvas for the CURRENT viewport size and scroll offset, built (and cleared) when either moved."""
        from PySide6.QtGui import QPixmap

        size = self.viewport().size()
        if size.width() <= 0 or size.height() <= 0:
            return None
        key = (int(size.width()), int(size.height()), int(self.verticalScrollBar().value()))
        if self._canvas is not None and self._canvas_key == key:
            return self._canvas
        if self._canvas is None or self._canvas.size() != size:
            self._canvas = QPixmap(size)
            self._canvas.fill(Qt.GlobalColor.transparent)
            # The backdrop is the HOST's pixels, and a grab cannot run inside this paint (`host.grab()` re-enters the
            # paint machinery: "Recursive repaint detected", measured 2026-12-10). It is asked for on the next turn and
            # the cells paint on plain transparency until it lands - one frame, on a resize, not a steady state.
            self._backdrop = None
            self._request_backdrop()
        else:
            # The offset moved without a `scrollContentsBy` (a bar write inside a layout pass): nothing was blitted.
            self._canvas_full = True
        self._canvas_key = key
        return self._canvas

    def _request_backdrop(self) -> None:
        """Ask for the host's pixels on the next event-loop turn (never inside a paint)."""
        timer = getattr(self, "_backdrop_timer", None)
        if timer is not None:
            timer.start(0)

    def _refresh_backdrop(self) -> None:
        """Grab (again) the pixels the host paints behind the viewport, and repaint the page onto them."""
        if not self._painted:
            return
        try:
            size = self.viewport().size()
            if size.width() <= 0 or size.height() <= 0:
                return
            backdrop = self._grab_backdrop(size)
            if backdrop is None:
                return
            self._backdrop = backdrop
            self._canvas_full = True
            self.viewport().update()
        except RuntimeError:  # pragma: no cover - a timer that outlived its widget
            return

    def _grab_backdrop(self, size):
        """The pixels the host paints BEHIND the viewport, once per rebuild - what a row is composited onto.

        A row paints transparent where it has nothing to say, and its text is antialiased against whatever sits under
        it; rendering it onto an empty canvas therefore produces the wrong fringes (measured 2026-12-10: ~9.5k pixels,
        up to 70 levels, all of them on glyph edges). The host's own plate is that "whatever", so it is grabbed rather
        than guessed from a token: the painted path has no second opinion about the page's palette. Only the rows' own
        cells read it (`_render_row`), so an overlay the host paints above the viewport (a floating scrollbar) never
        enters the canvas.
        """
        host = self.parentWidget()
        viewport = self.viewport()
        if host is None or viewport is None:
            return None
        try:
            region = QRect(viewport.mapTo(host, QPoint(0, 0)), size)
            self._grabbing_backdrop = True
            try:
                pixmap = host.grab(region)
            finally:
                self._grabbing_backdrop = False
            return pixmap if pixmap is not None and pixmap.size() == size else None
        except Exception:  # pragma: no cover - a host that cannot be rendered (a probe with no window)
            return None

    def _flush_canvas(self) -> None:
        """Render the stale rows into the canvas - the visible page after a rebuild, the damaged rows after a scroll."""
        if self._canvas is None or (not self._dirty and not self._canvas_full):
            return
        from PySide6.QtGui import QPainter

        indices = self._visible_indices() if self._canvas_full else sorted(self._dirty)
        painter = QPainter(self._canvas)
        try:
            for index in indices:
                self._render_row(painter, index)
        finally:
            painter.end()
        self._dirty.clear()
        self._canvas_full = False

    def _render_row(self, painter, index: int) -> None:
        """Paint MODEL row `index` where the widget path puts it: the cell's span, at its content offset minus the scroll.

        The row is the SAME `QueueRowButton` the widget path builds, rendered rather than composited: `render()` runs its
        own `paintEvent` into `painter`, so the row's look, its regions and its texts are one implementation. The cell
        starts as the HOST's own pixels rather than as an empty square: a row paints nothing where it has nothing to
        say, and its glyph antialiasing has to see the surface it will actually sit on (measured 2026-12-10: an empty
        cell cost ~9.5k pixels of difference on glyph edges in each look, up to 70 levels).
        """
        from PySide6.QtGui import QPainter

        row = self._bound.get(int(index))
        if row is None:
            return
        box = self._row_viewport_rect(index)
        if not box.intersects(self.viewport().rect()):
            return
        painter.save()
        try:
            painter.setClipRect(box)
            backdrop = self._backdrop
            if backdrop is not None:
                painter.drawPixmap(box, backdrop, box)
            else:
                painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Clear)
                painter.fillRect(box, Qt.GlobalColor.transparent)
                painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
            # `DrawChildren` only: the default `DrawWindowBackground` fills the cell with the widget's palette colour,
            # which a live row never paints - the row is bare and the plate behind it shows through.
            row.render(painter, box.topLeft(), QRegion(), QWidget.RenderFlag.DrawChildren)
        finally:
            painter.restore()

    def _row_viewport_rect(self, index: int) -> QRect:
        """A MODEL row's box in VIEWPORT pixels: the span, and its content offset minus the current scroll value."""
        top = self.row_top(index) - int(self.verticalScrollBar().value())
        return QRect(self.span(), top, self._row_width_px(), self.row_height())

    def _visible_indices(self) -> list[int]:
        """The built rows the viewport shows right now."""
        view = self.viewport().rect()
        return [index for index in sorted(self._bound) if self._row_viewport_rect(index).intersects(view)]

    def _indices_touching(self, rect: QRect) -> set[int]:
        """The built rows whose viewport box overlaps `rect` (the strip a blit exposed)."""
        return {index for index in self._bound if self._row_viewport_rect(index).intersects(rect)}

    def _invalidate_all(self) -> None:
        """Every built row's pixels are stale (a palette, a scale or a language pass): render the page again."""
        if not self._painted:
            return
        self._canvas_full = True
        self._dirty.update(self._bound)
        # A palette or a scale pass moves what the HOST paints behind the rows too, so the backdrop is re-grabbed.
        self._request_backdrop()
        self.viewport().update()

    # -- wiring ------------------------------------------------------------------------------------

    def set_row_painter(self, painter) -> None:
        """The glue's ONE painter (built for the tab's list) is this card's handle on the model as well.

        `ProcessTab.installQueueRows` builds one painter and hands it to both views of the queue. The tab still calls
        it to paint its rows; the card does not paint with it - its rows are toolkit Buttons - but the painter carries
        the queue it draws from (`QueueRowPainter.source`), and binding to that handle is what makes the card a view
        of the SAME model instead of a second reader of the tab's painted text.
        """
        self._row_painter = painter
        source = getattr(painter, "source", None)
        if source is not None:
            self.attach(source)

    def row_painter(self):
        """The painter object the glue handed over (one factory call feeds both views)."""
        return getattr(self, "_row_painter", None)

    def set_row_tooltip_provider(self, provider) -> None:
        """The tab's tooltip provider - one provider for both views, like the painter."""
        self._tooltip_provider = provider
        self._apply()

    def row_tooltip(self, index: int) -> str:
        """The state line the tab's provider states for `index` (empty when the glue did not hand one over)."""
        provider = getattr(self, "_tooltip_provider", None)
        if provider is None:
            return ""
        try:
            return provider(int(index))
        except Exception:  # pragma: no cover - a provider double
            return ""

    def attach(self, source: QueueRowSource | None, *, selected_handler: bool = True) -> None:
        """Bind (or unbind) the model: the SAME `QueueRowSource` the tab's painter carries."""
        if source is self._source:
            return
        self._source = source
        widget = source.list_widget() if source is not None else None
        if selected_handler and widget is not None:
            signal = getattr(widget, "currentRowChanged", None)
            if signal is not None:
                try:
                    signal.connect(self._on_model_selection)
                except Exception:  # pragma: no cover - a list double without the signal
                    pass
        self.set_names([str(getattr(job, "inputFile", "") or "") for job in (source.jobs() if source else [])])

    def detach(self) -> None:
        """Drop the model handle but KEEP the rows: the names belong to the model's own writes, not to the painter."""
        self._source = None

    def set_colors(self, colors: QueueRowColors) -> None:
        self._colors = colors
        for row in self._bound.values():
            row.set_row_colors(colors)
        self._invalidate_all()

    def set_split(self, a: float | None, b: float | None) -> None:
        """Move both boundaries on every built row (and give pooled rows the same pair when they rebind)."""
        split = (a, b)
        if split == self._col_split:
            return
        self._col_split = split
        for row in self._bound.values():
            row.set_split(a, b)
        self._invalidate_all()

    def set_metrics(self, metrics: QueueRowMetrics) -> None:
        self._metrics = metrics
        for row in self._bound.values():
            row.set_metrics(metrics)
        self._sync_extent()
        self._refresh_window(force=True)
        self._invalidate_all()


    def set_language(self, language: str | None) -> None:
        self._language = language
        self._apply(force=True)

    # -- the model ---------------------------------------------------------------------------------

    def set_names(self, names) -> None:
        """The glue's one content writer: the model's names, in order.

        The names are what the caller has (they are the tab's rows too); the JOBS come from the attached model, so a
        row's resolution, properties and status are the queue's own fields and not a re-parse of a painted line. With
        no model attached (a card built alone) the names are all there is, and a row states its title and path.
        """
        names = [str(name) for name in (names or ())]
        in_gui = self._on_gui_thread()
        if not in_gui:
            self.refresh_requested.emit()
            return
        if names == list(self._keys):
            self._apply()
            return
        jobs = self._source.jobs() if self._source is not None else []
        if [str(getattr(job, "inputFile", "") or "") for job in jobs] != names:
            jobs = [SimpleNamespace(inputFile=name) for name in names]
        self._set_jobs(jobs)

    def refresh(self) -> None:
        """Repaint the card's rows from the model - GUI thread applies now, anything else posts."""
        if not self._on_gui_thread():
            self.refresh_requested.emit()
            return
        if self._source is not None:
            jobs = self._source.jobs()
            if [str(getattr(job, "inputFile", "") or "") for job in jobs] != list(self._keys):
                self._set_jobs(jobs)
                return
            self._jobs = jobs
        self._apply()

    def count(self) -> int:
        """The MODEL's row count: rows are built for the window on screen, and the model is the list's length."""
        return len(self._keys)

    def rows(self) -> list["QueueRowButton"]:
        """The row widgets that EXIST right now, in model order (the table's own rows are the same objects).

        This is the window, not the model: with 300 queued files a 20-row box answers ~20 (a page plus its overscan).
        `count()` is the model's length; `row_at(i)` answers by MODEL index and is None for a row that is not built.
        """
        return [self._bound[index] for index in sorted(self._bound)]

    def row_widget(self, index: int) -> QueueRowButton | None:
        """The built row standing for MODEL index `index`, or None while that row is outside the window."""
        return self._bound.get(int(index))

    def indexed_rows(self) -> list[tuple[int, "QueueRowButton"]]:
        """The built rows as `(model index, widget)` pairs, in model order - what a priority lane needs."""
        return [(index, self._bound[index]) for index in sorted(self._bound)]

    def row_at(self, index: int) -> QueueRowButton | None:
        """`row_widget` under the table API's name: the row at `index`, index-addressed, never a y coordinate."""
        return self.row_widget(index)

    def row_height(self) -> int:
        return int(self._metrics.height)

    def content_inset(self) -> int:
        """The air the rows keep from the plate's edges, on every side (design px, scaled)."""
        from sli_ui_toolkit.managers import scaled_px

        return max(0, int(scaled_px(QUEUE_CONTENT_INSET_PX)))

    def row_gap(self) -> int:
        """The gap two neighbouring rows keep from each other (design px, scaled)."""
        from sli_ui_toolkit.managers import scaled_px

        return max(0, int(scaled_px(QUEUE_ROW_GAP_PX)))

    def row_pitch(self) -> int:
        """One row plus its gap: the distance between two row TOPS."""
        return max(1, self.row_height() + self.row_gap())

    def row_top(self, index: int) -> int:
        """Where MODEL row `index` starts in content space: the inset, then one pitch per row."""
        return self.content_inset() + max(0, int(index)) * self.row_pitch()

    def row_rect(self, index: int) -> "QRect":
        """The box of MODEL row `index` in the body's content space: the span, then the content box."""
        return QRect(self.span(), self.row_top(index), self._row_width_px(), self.row_height())

    def index_at(self, y: int) -> int | None:
        """The MODEL row under a content-space `y`; None in the inset above the first row and in every gap."""
        total = len(self._keys)
        if total <= 0:
            return None
        local = int(y) - self.content_inset()
        if local < 0:
            return None
        index = local // self.row_pitch()
        if index < 0 or index >= total:
            return None
        if local - index * self.row_pitch() >= self.row_height():
            return None                      # between two cards
        return index

    def content_height_for(self, count: int) -> int:
        """The height `count` rows occupy in content space, air included: the ONE formula (see `content_height`).

        The air is part of the extent on purpose: a bottom inset that is not in the height is air the scrollbar cannot
        reach, i.e. a last row the viewport can never fully show.
        """
        count = max(0, int(count))
        if count <= 0:
            return 0                      # no rows, no air: an empty list has nothing to keep it away from
        return (2 * self.content_inset() + count * self.row_height()
                + (count - 1) * self.row_gap())

    def content_height(self) -> int:
        """The scroll extent: the MODEL's height plus the air it holds - the bar must reach the last of 300 rows."""
        return self.content_height_for(len(self._keys))

    def rows_height(self) -> int:
        """The row BOX height: how much of the body the rows ask for (the host may fix it lower to scroll)."""
        return self.content_height()

    def visible_rows(self) -> int:
        """How many whole rows the box holds - FOUR unless the card is laid out smaller."""
        height = self.viewport().height()
        return max(0, height // self.row_height()) if height > 0 else 0

    def page_rows(self) -> int:
        """The rows one screen needs, rounded UP: a row scrolled half out of the viewport still needs a widget."""
        height = self.viewport().height()
        if height <= 0:
            return 1
        return max(1, -(-int(height) // max(1, self.row_height())))

    def overscan_rows(self) -> int:
        """How many rows of overscan the window adds around the page (one screen, split above and below)."""
        return max(0, int(round(self.page_rows() * VISIBLE_RANGE_OVERSCAN_SCREENS)))

    def visible_range(self) -> tuple[int, int]:
        """The MODEL indices of the rows the viewport shows, `(first, last)` inclusive; `(-1, -1)` when empty."""
        total = len(self._keys)
        if not total:
            return (-1, -1)
        # The scroll offset is in CONTENT space, so the inset above the first row has to come off before the pitch is
        # divided out; without it every index is short by the inset's worth of pixels after the first screen.
        offset = max(0, int(self.verticalScrollBar().value()) - self.content_inset())
        top = offset // self.row_pitch()
        first = min(total - 1, top)
        last = min(total - 1, first + self.page_rows() - 1)
        return (first, last)

    def window_range(self) -> tuple[int, int]:
        """The MODEL indices that get a widget: the visible page plus one screen of overscan, clipped to the list."""
        total = len(self._keys)
        first, last = self.visible_range()
        if total <= 0 or first < 0:
            return (-1, -1)
        overscan = self.overscan_rows()
        above = overscan // 2
        below = overscan - above
        return (max(0, first - above), min(total - 1, last + below))

    def scroll_maximum(self) -> int:
        return int(self.verticalScrollBar().maximum())

    def scroll_to(self, index: int) -> None:
        """Bring MODEL index `index` into the viewport by moving the BAR (its row may not exist yet).

        `ensureWidgetVisible` needs a widget, and a row outside the window has none - asking for one would mean
        building it, which is exactly what the window exists to avoid. The bar is the model's, so its value is what
        decides which rows are built next.
        """
        index = int(index)
        if not 0 <= index < len(self._keys):
            return
        height = self.row_height()
        bar = self.verticalScrollBar()
        top = self.row_top(index)
        bottom = top + height
        value = int(bar.value())
        view = max(1, int(self.viewport().height()))
        if top < value:
            bar.setValue(top)
        elif bottom > value + view:
            bar.setValue(min(int(bar.maximum()), bottom - view))


    def selected_rows(self) -> set[int]:
        provider = getattr(self, "selection_provider", None)
        if provider is not None:
            try:
                return {int(row) for row in provider()}
            except Exception:  # pragma: no cover - a provider double
                return set()
        return self._source.selected() if self._source is not None else set()

    def restate(self) -> None:
        """Re-state the rows' text and plates from the current model state, WITHOUT rebuilding them."""
        self._apply()

    # -- internals ---------------------------------------------------------------------------------

    def _set_jobs(self, jobs: list[Any]) -> None:
        """The model changed: keep the pool, hand every bound row back, and build the new window.

        A pooled row is REBOUND, never rebuilt (`rebind` restates text, plate and picture), so a folder of 300 files
        builds at most one window's worth of widgets and a scroll reuses the same objects.
        """
        with queue_trace.span("set_jobs"):
            self._jobs = list(jobs)
            self._keys = [str(getattr(job, "inputFile", "") or "") for job in self._jobs]
            for index in list(self._bound):
                self._release(self._bound.pop(index))
            self._window = (-1, -1)
            self._sync_extent()
            self._refresh_window(force=True)
        # Every row is a NEW binding: the canvas cannot keep a single pixel of the previous list.
        self._invalidate_all()
        if self.row_hook is not None:
            self.row_hook()
        self._apply()

    def _sync_extent(self) -> None:
        """State the body's MINIMUM height as the model's: the scroll area grows the widget past it, never below."""
        self._body.setMinimumHeight(self.content_height())

    def span(self) -> int:
        """The span a CELL keeps from the plate's left and right edges (design px, scaled)."""
        from sli_ui_toolkit.managers import scaled_px

        return max(0, int(scaled_px(QUEUE_ROW_SPAN_PX)))

    def _row_width_px(self) -> int:
        """The width a row is laid out at: the body's, less the span it keeps on both sides."""
        width = int(self._body.width())
        if width <= 1:
            width = int(self.viewport().width())
        return max(1, width - 2 * self.span())

    def _job_at(self, index: int) -> Any:
        if 0 <= index < len(self._jobs):
            return self._jobs[index]
        return SimpleNamespace(inputFile=self._keys[index])

    def _release(self, row: "QueueRowButton") -> None:
        """Take a row out of the window without destroying it: it is hidden and offered to the next index."""
        row.hide()
        self._pool.append(row)

    def _trim_pool(self) -> None:
        """Keep the pool no larger than the window: a rebuilt queue does not accumulate dead widgets."""
        cap = max(1, self.page_rows() + self.overscan_rows())
        while len(self._pool) > cap:
            row = self._pool.pop()
            row.setParent(None)
            row.deleteLater()

    def _bind(self, index: int) -> tuple["QueueRowButton", bool]:
        """The widget for MODEL index `index`: a pooled row rebound, else a new one. Answers (row, created)."""
        selected = index in self.selected_rows()
        text = self._row_text(index, self._job_at(index), selected)
        if self._pool:
            row = self._pool.pop()
            row.rebind(index=index, text=text, source=self._source)
            return row, False
        with queue_trace.span("create"):
            row = QueueRowButton(self._body, index=index, metrics=self._metrics, text=text, colors=self._colors,
                                 source=self._source, split=self._col_split)
        if self._painted:
            # Painted-path rows are hidden renderers: the view forwards pointer moves to them itself, so the
            # app-wide hover coordinator must not also reconcile (and clear) them as hidden widgets on every move.
            from sli_ui_toolkit.ui.widgets.helpers import unregister_hover_widget

            unregister_hover_widget(row)
        return row, True

    def _layout_rows(self) -> None:
        """Place the bound rows at their MODEL offsets: the inset, then one pitch per row, in the content box."""
        width = self._row_width_px()
        height = self.row_height()
        span = self.span()
        with queue_trace.span("layouts"):
            for index, row in self._bound.items():
                row.setGeometry(span, self.row_top(index), width, height)

    def _refresh_window(self, force: bool = False) -> set[int]:
        """`_rebuild_window`, with the trace's timer around it and its row count on the burst.

        Split for the instrument only: `RVE_QUEUE_TRACE=1` makes this module answer "where did the milliseconds go" from
        one line per interaction (see `queue_trace`), and the pass that rebuilds the window is the first of its phases.
        """
        with queue_trace.span("refresh"):
            changed = self._rebuild_window(force)
        if changed:
            # Only a pass that MOVED rows extends the burst: `_refresh_window` runs on every scroll event, and a
            # mark that always fires held the burst open through idle seconds - the user's own log carried an
            # 11-second burst with `bound=0` (measured 2026-12-10).
            queue_trace.mark()
        # Bound and released apart: `changed` holds both, and "how many rows now state a file" is the denominator a
        # millisecond figure needs (a jump releases the page it leaves as well as binding the one it enters).
        bound = sum(1 for index in changed if index in self._bound)
        queue_trace.count("bound", bound)
        queue_trace.count("released", len(changed) - bound)
        return changed

    def _rebuild_window(self, force: bool = False) -> set[int]:
        """Bring the built rows in line with the window: release what left, bind what arrived, place them all.

        Answers the MODEL indices whose widget the pass created or rebound. The painted path re-renders exactly those
        (their pixels are the ones the canvas cannot keep while the row stands for another file).
        """
        if not self._on_gui_thread():
            self.refresh_requested.emit()
            return set()
        first, last = self.window_range()
        if (first, last) == self._window and not force:
            return set()
        self._window = (first, last)
        changed: set[int] = set()
        wanted = set(range(first, last + 1)) if first >= 0 else set()
        # The phases the trace splits this pass into (`RVE_QUEUE_TRACE=1`): a released row, a bound row, the placement,
        # the visibility sweep and the hooks each answer differently, and "the window pass costs 600 ms" is not an
        # answer (measured 2026-12-10 on the user's own flick).
        with queue_trace.span("release"):
            for index in [index for index in self._bound if index not in wanted]:
                self._release(self._bound.pop(index))
                changed.add(index)
        created = False
        with queue_trace.span("bind"):
            for index in sorted(wanted):
                if index in self._bound:
                    continue
                row, is_new = self._bind(index)
                self._bound[index] = row
                changed.add(index)
                created = created or is_new
        self._layout_rows()
        with queue_trace.span("show"):
            for row in self._bound.values():
                if self._painted:
                    # A renderer, never a composited widget: a shown row is exactly the repaint this path removes.
                    row.hide()
                else:
                    row.show()
        with queue_trace.span("trim"):
            self._trim_pool()
        if created and self.row_hook is not None:
            # ONLY a new widget needs its filters and its `rightClicked`: a rebound one keeps both.
            with queue_trace.span("row_hook"):
                self.row_hook()
        if self.window_hook is not None:
            with queue_trace.span("window_hook"):
                self.window_hook()
        if self._painted and changed:
            # A rebound row stands for another file: its canvas pixels are stale even where the strip did not move.
            self._dirty.update(changed)
            self.viewport().update()
        return changed

    def _on_scrolled(self, *_args) -> None:
        """The bar moved: the window moved with it."""
        queue_trace.count("scrolls")
        self._refresh_window()

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        """A resize changes the page and the row width: re-place the built rows and re-decide the window."""
        super().resizeEvent(event)
        self._layout_rows()
        self._refresh_window()
        if self.window_hook is not None:
            self.window_hook()

    def showEvent(self, event) -> None:  # noqa: N802 - Qt API
        """The first show is when the viewport finally has a height: the window exists from here."""
        super().showEvent(event)
        self._layout_rows()
        self._refresh_window()

    def _apply(self, force: bool = False) -> None:
        if not self._on_gui_thread():
            self.refresh_requested.emit()
            return
        if self._source is not None and not self._jobs:
            self._jobs = self._source.jobs()
        selected = self.selected_rows()
        restated: set[int] = set()
        for index, row in self._bound.items():
            if row.set_row_text(self._row_text(index, self._job_at(index), index in selected)):
                restated.add(index)
        if force:
            for row in self._bound.values():
                row.set_row_colors(self._colors)
            # A forced pass restates the palette on EVERY row: the whole page is stale, not just `restated`.
            self._invalidate_all()
            return
        if self._painted and restated:
            self._dirty.update(restated)
            self.viewport().update()


    def _on_model_selection(self, _row: int = -1) -> None:
        """The model's own list moved its cursor: restate the card's plates (cheap - only `selected` differs)."""
        if not self._on_gui_thread():
            self.refresh_requested.emit()
            return
        self._apply()

    #: The method name stays the class's protocol; the check lives in `queue.gui_thread.on_gui_thread`.
    _on_gui_thread = on_gui_thread

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt API
        """Never let the scroll area turn a yielded row key into a scroll.

        QAbstractScrollArea accepts Up/Down/Home/End/Page keys itself. With focusable row Buttons, an ignored edge
        arrow travels through the viewport to THIS widget, so its native handler was what actually scrolled the list -
        the second, key-only path the rows replaced. Yield them all; the focused row has already answered the ones it
        owns, and everything left belongs to the surrounding navigation section.
        """
        if self._painted:
            row = self._keyboard_row()
            if row is not None and _queue_row_key(row, event):
                return
        if event.key() in (Qt.Key.Key_Up, Qt.Key.Key_Down, Qt.Key.Key_Home, Qt.Key.Key_End,
                           Qt.Key.Key_PageUp, Qt.Key.Key_PageDown):
            event.ignore()
            return
        super().keyPressEvent(event)

    def _row_text(self, index: int, job: Any, selected: bool) -> QueueRowText:
        """One row's text with the tab's own tooltip line - one provider, so the two views cannot disagree."""
        provider = getattr(self, "_tooltip_provider", None)
        tooltip = None
        if provider is not None:
            try:
                tooltip = provider(int(index))
            except Exception:  # pragma: no cover - a provider double
                tooltip = None
        return queue_row_text(job, untitled=self._translate(QUEUE_UNTITLED), translate=self._translate,
                              selected=selected, tooltip=tooltip, tr=self._translate,
                              trf=self._translate_template)


    def _translate(self, key: str) -> str:
        from ...text import i18n

        return i18n.translate(key, self._language)

    def _translate_template(self, template: str, **fields) -> str:
        from ...text import i18n

        translated = i18n.translate(template, self._language)
        try:
            return translated.format(**fields)
        except (KeyError, IndexError, ValueError):
            try:
                return template.format(**fields)
            except (KeyError, IndexError, ValueError):
                return template
