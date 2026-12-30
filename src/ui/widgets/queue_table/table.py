"""RenderQueueTable: the shared queue table widget composing header, scrolling rows, drag/drop and API."""

from __future__ import annotations

from typing import Any, cast

from PySide6.QtCore import QEvent, QPoint, QRect, QRectF, Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QSizePolicy, QVBoxLayout, QWidget
from sli_ui_toolkit.widgets import MarqueeBandWidget, MarqueeState

from ...queue import queue_trace
from ...queue.queue_previews import PREVIEW_PRIORITY_BACKGROUND, PREVIEW_PRIORITY_VISIBLE, QueuePreviewCache
from ...layout.layout_metrics import scale_layout
from ...theme.weak_signals import connect_weak_slot
from .adapter import QueueRowSource
from .colors import QueueRowColors, queue_row_colors
from .constants import QUEUE_DRAG_EDGE_PX, QUEUE_DROP_LINE_PX, QUEUE_ROW_RADIUS_PX, QUEUE_THUMB_H_PX, QUEUE_THUMB_W_PX
from .header import QueueHeaderStrip
from .metrics import QueueRowMetrics
from .overlays import _QueueDragGhost, _QueueDropLine, _queue_drag_ghost_pixmap
from .row import QueueRowButton
from .text import _row_file_name
from .view import QueueRowsView

#: Authoritative rows providers: never fall back to auto-scanning a container when a region is empty.
_NAV_NO_SCAN = cast(QWidget, object())

# =====================================================================================================================
# the app widget: ONE queue table, for the Render Queue tab and the video-info pane's compact card
# =====================================================================================================================


class RenderQueueTable(QWidget):
    """The queue as ONE widget: a column band, a scrolling row area and one `QueueRowButton` per job.

    The user (2026-12-02): the Render Queue tab still painted `TextListWidget` rows while the video-info card drew
    Buttons - *"Это что за выполнение двойной работы? Нужно исправлять и выделять это в отдельный виджет в аппе с апи
    каким-никаким"*. This is that widget, and both hosts build it: the tab passes a size policy and nothing else, the
    card fixes it to four visible rows. There is one row layout (`queue_row_columns()`), so the 480 px card and the
    full-width tab are the same table at two widths, not two renderers.

    The API a host uses (and nothing else):

    ``bind(source)``                 the `QueueRowSource` the glue already carries;
    ``set_rows(names)``              mirror the model's names; an unchanged list is a no-op;
    ``refresh()``                    restate progress/status in place, never rebuild the rows;
    ``select(i)`` / ``selection()``  move the selection (the model's own list reads it back);
    ``set_selection_mode(mode)``     ``"single"`` (the card) or ``"extended"`` (the tab);
    ``set_colors`` / ``set_metrics`` / ``set_language``;
    ``count()`` / ``row_at(i)`` / ``row_height()``.

    Signals: ``selection_changed(int)``, ``context_menu_requested(QPoint)``, ``row_activated(int)``.

    Selection is always the MODEL's: a row press in the card asks the model's own list (`QueueRowSource.select`), and
    in a `"single"` table a plain press on the row that is ALREADY the only selected one clears the selection instead
    (`QueueRowButton._on_region` passes ``toggle=True``; `QueueRowSource.clear_selection` also clears the model's
    cursor, so the pane has no stale row to follow). The tab's ``"extended"`` selection keeps plain/Ctrl/Shift.

    It also KEEPS the `TextListWidget` call surface the app grew around the old tab list - `count`, `selectedRows`,
    `setSelectedRows`, `setItems`, `addItem`, `insertItem`, `clear`, `currentRow`, `setCurrentRow`, `itemText`,
    `currentRowChanged`, `customContextMenuRequested`, `update`, `set_row_painter` - because the model writes its rows
    straight into this widget (`RenderQueue.qlistwidget`) and the capture channel reads them back by that name. Keeping
    the surface is what makes the model, `move:`, `select:renderQueueListWidget@…` and the probes work unchanged; a
    second adapter widget would have been a third renderer of one model.

    THE FRAME ((measured 2026-12-02), a tall crop of the tab's table: the plate is square and the rows sit flush against
    its edges). Two decisions, both here and nowhere else:

    * **who paints the plate.** This widget does, and only when a host asked for one (`surface_token` not None). The
      BODY is a `SurfaceScrollArea`, whose own square stylesheet fill is exactly what read as a hard-cornered frame;
      it is handed `surface_token=None` so the ancestor's plate shows through, which is the same mechanism the card
      already used for its `SurfacePanel`. The plate is a ROUNDED fill at the card's own radius
      (`INFO_CARD_RADIUS_PX` through `scaled_px`, the number every card on the General page uses) - not a new number.
      The card passes `surface_token=None`, so it keeps its single plate (a plate inside a plate is what the previous
      wave removed).
    * **the rows sit INSIDE the frame.** The layout keeps `metrics.inset` of air on the left and right, and the band
      shares that inset, so the captions stay on the columns they name: both the band and the rows compute
      `queue_row_columns()` from the SAME narrowed width. The inset narrows the row box; it never shifts a region.
    """

    #: The one selection announcement a host listens to. `int` is the current row (-1 when nothing is current).
    selection_changed = Signal(int)
    #: A context menu was asked for at this table-local point (a right press on a row, or the row's "..." region).
    context_menu_requested = Signal(QPoint)
    #: A row was activated by a double click.
    row_activated = Signal(int)
    #: The old list's spelling, kept because `ProcessTab.QConnect` connects to it and the model relies on it.
    currentRowChanged = Signal(int)
    #: The old list's selection announcement (`TextListWidget.selectionChanged`).
    selectionChanged = Signal()
    #: The two column shares after ONE completed header drag `(a, b)`. A host writes settings on this, never on motion.
    split_changed = Signal(float, float)

    def __init__(self, parent: QWidget | None = None, *, metrics: QueueRowMetrics | None = None,
                 header: bool = True, selection_mode: str = "single", visible_rows: int | None = None,
                 surface_token: str = "dialog.background", fade_token: str | None = None,
                 painted: bool | None = None, settings: Any = None):
        super().__init__(parent)
        self._metrics = metrics or QueueRowMetrics.resolve()
        # Resolved here, not by the host: the tab and the card are the same widget and must not depend on one of them
        # remembering to hand the palette over. A host may still `set_colors(...)` an explicit snapshot. The
        # surface is this table's own ground (the card's `None` selects its plate-relative steps).
        self._colors = queue_row_colors(surface_token=surface_token)
        self._items: list[str] = []
        self._current = -1
        self._selected: set[int] = set()
        self._anchor: int | None = None
        self._selection_mode = "single"
        self._visible_rows = visible_rows
        self._language: str | None = None
        #: The two column boundaries as shares of the ROW width; `(None, None)` is the shipped arithmetic.
        self._split_a: float | None = None
        self._split_b: float | None = None
        #: The settings owner a host handed over (or found on its window at first show). None = no persistence.
        self._settings: Any = None
        self._source: QueueRowSource | None = None
        self._model_list: Any = None
        self._foreign_list: Any = None
        self._press_modifiers = Qt.KeyboardModifier.NoModifier
        self._suppress_click = False
        self._band_base: set[int] = set()
        self._band_additive = False
        self._refreshing = False
        self._action: QWidget | None = None
        #: True for a bare table: it declares its own canonical base surface on show. A page host calls
        #: `defer_navigation_to_host()` so the page surface is the only declaration.
        self._owns_navigation_surface = True
        # The table is a SELECTABLE control: it takes focus for the keyboard selection and it states its own plate, so
        # the empty area below the rows is the table's, not whatever sits behind it.
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        # ONE context-menu path, stated below: the rows' `rightClicked` signal. Leaving the policy at Custom would let
        # the platform's own ContextMenu event emit `customContextMenuRequested` a second time and open two menus.
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.PreventContextMenu)
        self.setSizePolicy(QSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred))
        # One context-menu emission, two spellings: the old list's signal is what the app connects to, and the table's
        # API mirrors it, so `QueueRowSource.open_menu` and a right press reach a host by either name.
        self.customContextMenuRequested.connect(self.context_menu_requested.emit)

        self._layout = QVBoxLayout(self)
        # The frame's own air: the rows (and the captions band above them) keep `metrics.inset` from the left and right
        # edges, so the row box is INSIDE the plate instead of flush against it. The band shares it, so both compute
        # `queue_row_columns()` from the same narrowed width and the captions stay on their columns.
        self._layout.setContentsMargins(self._inset(), 0, self._inset(), 0)
        scale_layout(self._layout, spacing=0)
        self._header = QueueHeaderStrip(self, metrics=self._metrics) if header else None
        if self._header is not None:
            self._layout.addWidget(self._header)
            # The band owns the gesture; the table owns the shares, the rows and the persistence.
            self._header.set_split_controller(self)
            self._header.split_changed.connect(self._on_split_drag_end)
            self._header.destroyed.connect(self._on_header_destroyed)
        # The plate is THIS widget's (see the class docstring): the body is transparent so one rounded fill shows
        # behind the band and the rows instead of the body's own square one.
        self._surface_token = surface_token
        #: The body is transparent over this table's rounded plate. It derives the edge ramp's colour through the
        #: toolkit helper's ancestor walk (`painted_surface_colour()` below returns the exact colour `paintEvent`
        #: fills), so no colour is threaded down here and a theme switch restates automatically. `fade_token` stays
        #: an optional host escape hatch for a plate the walk cannot see.
        self._body = QueueRowsView(self, metrics=self._metrics, surface_token=None,
                                   fade_token=fade_token,
                                   corner_radius=self.plate_radius(), painted=painted)
        if self._header is not None:
            # The band reads the ROWS' width (the body owns the scrollbar strip), so a caption stands over its own
            # column by construction; the reserve is only the fallback while no row exists.
            try:
                self._header.set_reserve(self._body.scrollbar_width() + self._body.scrollbar_gap())
                self._header.set_row_width_source(self._row_width)
                self._header.set_row_span(self._body.span())
            except Exception:
                pass
        # A QObject receiver: the connection is dropped with the widget, so a test that builds tables in a loop does not
        # accumulate callbacks on the theme singleton. A theme switch re-resolves the tokens the rows took as QColors.
        try:
            from sli_ui_toolkit.theme import ThemeManager

            connect_weak_slot(ThemeManager.get_instance().theme_changed, self, "_on_theme_changed")
        except Exception:  # pragma: no cover - a double without a theme
            pass
        self._layout.addWidget(self._body, 1)
        self._body.selection_provider = self._rows_selection
        self._body.row_hook = self._on_rows_rebuilt
        # A WINDOW change (a scroll, a resize) is not a rebuild: the rows are the same objects, only WHICH model rows
        # they stand for moved - so the previews follow the window, and the filters stay where they were installed.
        self._body.window_hook = self._on_window_changed
        # One frame cache per table: the glue injects the decoder (`set_thumb_provider`), the cache runs it on its own
        # pool and only for the rows in view. No decoder is imported here.
        self._thumbnails = QueuePreviewCache(parent=self, size=(QUEUE_THUMB_W_PX, QUEUE_THUMB_H_PX))
        self._thumbnails.key_ready.connect(self._on_preview_ready)
        self._thumbnails.key_resolved.connect(self._on_key_resolved)

        # The drag: the toolkit's ONE marquee mechanism tracks the band, the table hit-tests the rows and owns the
        # selection (the file-manager gesture the user asked for on 2026-11-22, kept because the rows are Buttons and
        # a Button's own press would otherwise be the only thing a drag did).
        self._marquee = MarqueeState(self._body.widget(), on_update=self._on_band_update,
                                     on_finish=self._on_band_finish)
        self._band = MarqueeBandWidget(self._body.viewport())
        self._band.hide()

        # The ROW DRAG (reorder): a press on a card arms it, the platform's drag distance starts it, and then the
        # ghost follows the cursor while the line states the landing. Both visuals are children (the ghost of this
        # table's window, the line of the body's viewport), never popup windows.
        self._drag_row: int | None = None
        self._drag_origin = QPoint()
        self._drag_travel: set[int] = set()
        self._dragging = False
        self._drag_landing: int | None = None
        self._ghost: _QueueDragGhost | None = None
        self._drop_line = _QueueDropLine(self._body.viewport())
        self._drop_line.set_accent(self._colors.accent)
        self._drop_line.hide()

        # The BODY keeps its own palette and builds every row from it, so the table's palette has to reach it before the
        # first row exists - a row built from the body's defaults wore no colours at all (measured 2026-12-02: the tab's
        # rows had no `hover` plate on the "..." and the folder while the card's did). After the band exists, because
        # `set_colors` restates the band's accent too.
        self.set_colors(self._colors)
        self._install_filters()
        self.setSelectionMode(selection_mode)
        self.set_visible_rows(visible_rows)
        # Restored AFTER the body exists: `set_column_split` restates every built row through it.
        if settings is not None:
            self.set_settings(settings)

    # -- the two draggable boundaries: state, restore, persistence --------------------------------------

    def set_settings(self, settings: Any) -> None:
        """Hand the table the settings owner, and restore the two saved shares on the spot.

        A host (the Render Queue tab) hands the same `Settings` the window uses; a table built bare finds it on its
        window at first show (`showEvent`), which is how the app's tab restores without the page builder having to
        thread a new argument through it.
        """
        self._settings = settings
        values = getattr(settings, "settings", None) or {}
        from ....core.settings_store import (QUEUE_COL_SHARE_A_KEY, QUEUE_COL_SHARE_B_KEY,
                                               queue_col_share)

        a = queue_col_share(values.get(QUEUE_COL_SHARE_A_KEY, ""), QUEUE_COL_SHARE_A_KEY)
        b = queue_col_share(values.get(QUEUE_COL_SHARE_B_KEY, ""), QUEUE_COL_SHARE_B_KEY)
        if a is not None or b is not None:
            self.set_column_split(a, b)

    def settings(self) -> Any:
        """The settings owner this table reads/writes, or None (no persistence)."""
        return self._settings

    def set_column_split(self, a: float | None, b: float | None) -> None:
        """Move both boundaries without announcing or writing - the API a host or a test drives with no mouse.

        The rows and the captions both read these shares through `queue_row_columns()`, so neither can drift from the
        other, and a call during a drag (every mouse move) costs one region pass per row and no file write.
        """
        self._split_a = a
        self._split_b = b
        self._body.set_split(a, b)
        if self._header is not None:
            self._header.set_column_split(a, b)

    def column_split(self) -> tuple[float | None, float | None]:
        """The current `(a, b)` shares; `(None, None)` means the shipped geometry (never dragged)."""
        return self._split_a, self._split_b

    def _on_split_drag_end(self, a: float, b: float) -> None:
        """One completed drag: write both keys in ONE file write, then announce it to the host.

        The announced shares are ROUNDED to the four decimals written to the file, so memory and a restart agree
        exactly - no "0.338445..." here against "0.3384" in `settings.txt`.
        """
        a, b = round(float(a), 4), round(float(b), 4)
        self.set_column_split(a, b)
        settings = self._settings
        if settings is not None:
            from ....core.settings_store import (QUEUE_COL_SHARE_A_KEY, QUEUE_COL_SHARE_B_KEY)

            settings.writeSetting(QUEUE_COL_SHARE_A_KEY, f"{a:.4f}", save=False)
            settings.writeSetting(QUEUE_COL_SHARE_B_KEY, f"{b:.4f}", save=False)
            settings.writeOutCurrentSettings()
        self.split_changed.emit(a, b)

    def showEvent(self, event) -> None:  # noqa: N802 - Qt API
        """The window owns the settings; find them once when this full-width table first becomes visible.

        The four-row card (`visible_rows` is a number) deliberately does NOT discover them: it stays on the design
        geometry, as too narrow for a saved drag to mean anything. The tab fixes its height from the layout
        (`visible_rows is None`), which is the other host.
        """
        super().showEvent(event)
        self._ensure_navigation_surface()
        if self._settings is None and self._visible_rows is None:
            window = self.window()
            # A bare table's `window()` is ITSELF, which has a `settings()` accessor of its own: never mistake that
            # for the app's settings owner. The real owner is a separate object with a `writeOutCurrentSettings`.
            candidate = getattr(window, "settings", None) if window is not self else None
            if candidate is not None and not callable(candidate) and hasattr(candidate, "writeOutCurrentSettings"):
                self.set_settings(candidate)

    # -- the two parts a host may reach for -------------------------------------------------------------

    def _row_width(self) -> int:
        """The width a row is built at (the body's content width), or 0 while there is no row yet."""
        try:
            rows = self._body.rows()
        except Exception:
            rows = []
        for row in rows:
            width = int(row.width())
            if width > 1:
                return width
        # NO row to ask (an empty queue): 0, and the band places its captions on its own width. `body.width()` and the
        # viewport were both tried and both lie before the first layout (100 px and 90 px against a 966 px band), which
        # left the captions zero-width and unmeasurable (2026-12-09).
        return 0

    def header(self) -> "QueueHeaderStrip | None":
        """The captions band - the card puts its "all" pin on it (`set_action`)."""
        return self._header

    def body(self) -> QueueRowsView:
        """The scrolling row area (only a probe should need it; hosts use `refresh`/`set_rows`)."""
        return self._body

    # -- the frame: one rounded plate, and the air between it and the rows -----------------------------

    def _inset(self) -> int:
        """The frame's horizontal air: NONE. The span belongs to the CELLS, not to the content box.

        Narrowing the table's layout took the scrollbar's strip and the captions band in with the rows, so the bar no
        longer sat on the plate's edge (reported 2026-12-10). The body and the band keep the plate's width; the rows
        are what step in by `QUEUE_ROW_SPAN_PX`, and the band shifts its captions by the same span (its own
        `set_row_span`).
        """
        return 0

    def plate_radius(self) -> int:
        """The radius of the table's plate: THE CONTENT PLATE's number (`CONTENT_PLATE_RADIUS_PX`), scaled.

        The plate wraps content, so it takes the same corner as the log's console frame - two tabs' content plates
        read as one object (2026-12-10: the queue derived 6 from the row card while the console carried 10, and the
        corners disagreed by eye). The ROWS keep their own card radius; the plate's corners sit outside the row inset.
        """
        from sli_ui_toolkit.managers import scaled_px

        from ...layout.layout_metrics import CONTENT_PLATE_RADIUS_PX

        try:
            return max(0, int(scaled_px(CONTENT_PLATE_RADIUS_PX)))
        except Exception:  # pragma: no cover - no scale manager under a stubbed toolkit
            return max(0, int(QUEUE_ROW_RADIUS_PX))

    def _plate_colour(self) -> "QColor | None":
        """The exact colour ``paintEvent`` fills the table's rounded plate with, or ``None`` without a plate.

        Shared by the paint pass and the toolkit's edge-fade resolver
        (`painted_surface_colour`), so the ramp can never end in a
        different colour from the plate the rows sit on.
        """
        if self._surface_token is None:
            return None
        try:
            from PySide6.QtGui import QColor
            from sli_ui_toolkit.theme import ThemeManager

            colour = QColor(ThemeManager.get_instance().get_color(self._surface_token))
        except Exception:  # pragma: no cover - a table built before a palette is installed
            return None
        return colour if colour.isValid() else None

    def painted_surface_colour(self) -> "QColor | None":
        """Surface protocol consumed by the toolkit edge-fade helper.

        The transparent body's ancestor walk asks the nearest painting
        ancestor for its actual fill; this table paints its rounded plate
        itself, or is transparent (`surface_token=None`) so the walk continues
        to the card/page that paints one.
        """
        return self._plate_colour()

    def paints_plate(self) -> bool:
        """Whether this table paints its own frame (`surface_token`): the card lets ITS card paint one instead."""
        return self._surface_token is not None

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API
        """The table's frame: ONE rounded fill at the card's radius, behind the band and the rows.

        A `QAbstractScrollArea` cannot paint in its own paint event (Qt special-cases it), which is why the body used to
        carry the fill as a stylesheet - a SQUARE plate. This widget is a plain `QWidget`, so the plate can be the
        rounded shape the rest of the page uses, and the body is transparent over it.
        """
        super().paintEvent(event)
        colour = self._plate_colour()
        if colour is None:
            return
        from PySide6.QtGui import QPainter

        radius = self.plate_radius()
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(colour)
            painter.drawRoundedRect(QRectF(self.rect()), float(radius), float(radius))
        finally:
            painter.end()

    @property
    def strip(self) -> "QueueHeaderStrip | None":
        """`header()` under the card's old attribute name (`infoQueueStrip`)."""
        return self._header

    # -- wiring ----------------------------------------------------------------------------------------

    def bind(self, source: QueueRowSource | None) -> None:
        """Bind the model: the SAME `QueueRowSource` the tab's painter carries.

        Two cases, one widget: the table that IS the model's own list (`RenderQueue.qlistwidget`) answers selection
        from itself, because it is where the model writes its rows; the mirrored one (the card) follows the model's
        list, so a click on either view lights both. Binding the source is also what gives a row its resolution,
        properties and status - a row never re-parses a painted line.

        `None` unbinds the model WITHOUT touching the rows: a painter that carries no source must not wipe the tab's
        names (the model writes those, not the painter).
        """
        if source is None:
            self._source = None
            self._model_list = None
            self._foreign_list = None
            self._body.detach()
            return
        self._source = source
        model_list = source.list_widget()
        foreign = model_list is not None and model_list is not self
        self._model_list = model_list
        self._body.attach(source, selected_handler=foreign)
        self._body.selection_provider = self._rows_selection
        signal = getattr(model_list, "currentRowChanged", None) if foreign else None
        if signal is not None and model_list is not self._foreign_list:
            try:
                signal.connect(self._on_foreign_selection)
                self._foreign_list = model_list
            except Exception:  # pragma: no cover - a list double without the signal
                pass
        elif not foreign:
            self._foreign_list = None
        self._body.restate()

    def attach(self, source: QueueRowSource | None) -> None:
        """`bind()` under the glue's old name (`QueueRowsView.attach`)."""
        self.bind(source)

    def source(self) -> QueueRowSource | None:
        """The model this table reads, or None - the page's handle on the task state the card describes."""
        return self._source

    def set_row_painter(self, painter) -> None:
        """A SHIM that carries the model, never a second painting path.

        The glue builds ONE painter and hands the same object to both hosts (`ProcessTab.installQueueRows`); the painter
        carries the queue it draws from (`QueueRowPainter.source`). This method takes that handle and `bind()`s it - it
        does not call the painter, does not store a paint callback and has no code path that draws a row with it. The
        object itself is kept so `row_painter()` can prove both hosts were handed the SAME one. A painter with no
        `source` binds None (see `bind`).
        """
        self._row_painter = painter
        self.bind(getattr(painter, "source", None))

    def row_painter(self):
        """The painter object the glue handed over (one factory call feeds both views)."""
        return getattr(self, "_row_painter", None)

    def set_row_tooltip_provider(self, provider) -> None:
        """The tab's tooltip provider - one provider for both views, like the painter."""
        self._body.set_row_tooltip_provider(provider)

    def row_tooltip(self, index: int) -> str:
        """The state line the glue's provider states for `index`."""
        return self._body.row_tooltip(int(index))

    # -- the thumbnails: the glue's decoder, one frame per path, off the GUI thread ---------------------

    def set_thumb_provider(self, provider) -> None:
        """Hand the rows the glue's middle-frame decoder: ``provider(path) -> QImage | None``.

        The provider is injected, never imported: a video decode needs the app's `VideoDecoder`/media imports, and a
        widget module that pulled them in at import time would drag them into every widget test. The contract is the
        frame at the file's middle (`duration / 2` in the implementing glue), capped to the row's 64x36 box, or None
        when the file is gone. Each path is decoded ONCE (the cache keeps the answer, None included), on a pool
        thread, and the row repaints its thumbnail region when the frame arrives ((measured 2026-12-02)
        while a real middle frame is available).
        """
        self._thumbnails.set_provider(provider)
        self._apply_thumbnails()

    def thumb_provider(self):
        """The decoder the glue handed over, if any."""
        return self._thumbnails.provider()

    def thumbnail_cache(self) -> "QueuePreviewCache":
        """The frame cache (a probe/test reads `frame`/`cached`; hosts only use `set_thumb_provider`)."""
        return self._thumbnails

    def _apply_thumbnails(self) -> None:
        """Ask for the picture of every row IN VIEW, and of no other row.

        `begin_window` is what makes this "on demand": the cache remembers which rows are current, so a decode queued
        for a row that scrolled away is dropped before it spends an ffmpeg call (measured 2026-12-10: the table used
        to ask for every queued file the moment the folder was added).

        The rows are asked in TWO lanes: the ones the viewport actually shows go out at the visible priority, and the
        overscan rows the window built - they are one scroll away, so they are worth a picture, but only after the
        screen is filled. One `QueuePreviewCache` serves both hosts, so the lanes are what keeps a fast scroll from
        starving the rows a person is looking at.
        """
        body = self._body
        pairs = body.indexed_rows()
        first, last = body.visible_range()
        on_screen = set(range(first, last + 1)) if first >= 0 else set()

        # ONE content lookup per row per window. The key carries `(path, mtime_ns, size)`, i.e. two stats; asking it for
        # the window and again for each frame made a 24-row window cost 232 lookups on a single scroll event (measured
        # 2026-12-10). The map built here is also what a landed frame reads: `_on_preview_ready` then costs NO lookup.
        triples = []
        window_paths = []
        for index, row in pairs:
            name = str(row.row_text().key or "")
            window_paths.append(name)
            # ONE lookup per BINDING, not per scroll: the row remembers the key its file got, and `rebind` is what
            # invalidates it (it is another file then). The key's own promise - a re-encoded file gets a new key - holds
            # for the moment the row was bound, which is when its picture is decided.
            key = getattr(row, "_preview_key", None)
            if key is None:
                # The content key is two `stat` calls. They run on the preview pool, NEVER on the GUI thread: on a
                # mounted/network input a stalled stat froze add/refresh and tab activation (the reason the key task
                # exists). A row whose key is still resolving is skipped this pass and painted when `key_resolved`
                # brings the table back here.
                key = self._thumbnails.known_key(name)
                if key is None:
                    self._thumbnails.request_key_for_path(
                        name,
                        priority=(PREVIEW_PRIORITY_VISIBLE if index in on_screen
                                  else PREVIEW_PRIORITY_BACKGROUND),
                    )
                else:
                    row._preview_key = key
            if key is not None:
                triples.append((index, row, key))
        window_index: dict[Any, list[int]] = {}
        for index, _row, key in triples:
            window_index.setdefault(key, []).append(index)
        self._window_index = window_index
        self._thumbnails.begin_window_keys([key for _index, _row, key in triples], paths=window_paths)

        # The VIEWPORT's rows are asked for now; the overscan rows one screen away only take a picture that is already
        # decoded. A decode is hundreds of milliseconds of CPU on a real file, so a first display that queued the whole
        # window at once was seconds of the machine for pictures nobody was looking at yet (see
        # `QueuePreviewCache.cached_frame_for`); they are asked for as soon as a scroll puts them on screen.
        with queue_trace.span("thumbnails"):
            for index, row, key in triples:
                if index in on_screen:
                    row.set_thumbnail(self._thumbnails.frame_for(key, priority=PREVIEW_PRIORITY_VISIBLE))
                else:
                    row.set_thumbnail(self._thumbnails.cached_frame_for(key))


    def _on_window_changed(self) -> None:
        """The built window moved (a scroll or a resize): the pictures follow the rows that are actually on screen."""
        self._apply_thumbnails()
        if self._header is not None:
            # The band's own resize ran before the rows took their new width,
            # so its captions still stand at the pre-resize columns; re-place
            # them now that `_layout_rows` has run (memoised - a pure scroll
            # re-asks with the same key and costs one comparison).
            self._header.relayout()

    def _on_key_resolved(self, key) -> None:
        """A row's content key landed off the GUI thread: remember it on the bound row and paint what can be painted."""
        try:
            path = str(getattr(key, "path", "") or "")
            for row in self._body.rows():
                if row._preview_key is None and str(row.row_text().key or "") == path:
                    row._preview_key = key
            self._apply_thumbnails()
        except Exception:  # pragma: no cover - a table torn down with a key task in flight
            pass

    def _on_preview_ready(self, key, frame) -> None:
        """A decode landed: paint the row(s) whose CURRENT content is exactly this key, drop everything else.

        The comparison is on the content key, not on the path: a row that scrolled away has been rebound to another
        file (its key differs), and a file replaced on disk has a new key. Either way the arrival is stale, and the
        row must keep showing its placeholder rather than another file's frame.
        """
        queue_trace.count("arrivals")
        queue_trace.mark()
        with queue_trace.span("arrivals"):
            for index in getattr(self, "_window_index", {}).get(key, ()):
                row = self._body.row_at(index)
                if row is not None:
                    row.set_thumbnail(frame)
                    self._body.invalidate_row(index)


    # -- the content -----------------------------------------------------------------------------------

    def set_rows(self, names) -> None:
        """The glue's one content writer: the model's names, in order. An unchanged list is a NO-OP.

        A progress tick calls this on every pass, so it must not reset the scroll position or rebuild the rows; the
        row text/status is restated by `refresh()` from the model. The names are what the caller already has (they are
        the model's own rows); a table bound to a source reads the jobs from that source.
        """
        names = [str(name) for name in (names or ())]
        if names == self._items:
            self._body.set_names(names)
            self._place_band()
            return
        self._replace_items(names, announce=False)
        self._place_band()

    def refresh(self) -> None:
        """Restate every row's live state (progress, ETA, status) WITHOUT rebuilding the rows.

        Safe from the render thread: the body posts the restating to the GUI thread instead of writing a widget from a
        worker (the old painted list only needed `update()`, which was thread-safe by construction).
        """
        self._body.refresh()

    def _place_band(self) -> None:
        """Re-place the captions on the rows' CURRENT width (the body owns the scrollbar strip).

        The band reads the row width rather than a copy of it, and the width changes when rows are rebuilt, when the
        table resizes or when the queue grows past the visible box - every one of those ends with a content write, so
        the band is re-placed from the same three places (measured 2026-12-09: the "all" pin stood six pixels right of
        the column it sits above until a rebuild happened to follow).
        """
        band = getattr(self, "_header", None)
        if band is None:
            return
        placer = getattr(band, "set_row_width_source", None)
        if callable(placer):
            try:
                placer(self._row_width)
            except Exception:
                pass

    def count(self) -> int:
        return len(self._items)

    def row_at(self, index: int) -> QueueRowButton | None:
        """The row widget at `index` (the model's position), or None."""
        return self._body.row_at(int(index))

    def row_widget(self, index: int) -> QueueRowButton | None:
        """`row_at` under the card's old name (`infoQueueRows.row_widget(i)`)."""
        return self._body.row_widget(int(index))

    def rows(self) -> list[QueueRowButton]:
        return self._body.rows()

    def row_height(self) -> int:
        return int(self._metrics.height)

    def rows_height(self) -> int:
        """The row BOX: the rows themselves plus the air they hold (four rows in the card, whatever fits in the tab)."""
        return self._body.content_height_for(len(self._items))

    def visible_rows(self) -> int:
        return self._body.visible_rows()

    def scroll_maximum(self) -> int:
        return self._body.scroll_maximum()

    def scroll_to(self, index: int) -> None:
        self._body.scroll_to(int(index))

    def rows_visible(self) -> bool:
        """Whether the rows area is shown - a table with no rows hides it and leaves the band (and the pin)."""
        return self._body.rows_area_visible()

    def itemText(self, index: int) -> str:  # noqa: N802 - QListWidget spelling
        return self._items[index] if 0 <= index < len(self._items) else ""

    # -- selection -------------------------------------------------------------------------------------

    def select(self, index: int, *, modifiers=None) -> None:
        """Select `index` the way the press that caused it meant: plain, Ctrl (toggle) or Shift (extend).

        A mirrored table (the card) does not own the model's selection: it asks the model's own list, which is what
        every context-menu action reads back.
        """
        index = int(index)
        if not 0 <= index < len(self._items) or self._suppress_click:
            return
        if self._model_list is not None and self._model_list is not self and self._source is not None:
            self._source.select(index)
            return
        mods = self._press_modifiers if modifiers is None else modifiers
        additive = bool(mods & Qt.KeyboardModifier.ControlModifier) and self._selection_mode != "single"
        extend = (bool(mods & Qt.KeyboardModifier.ShiftModifier)
                  and self._anchor is not None and self._selection_mode != "single")
        previous = self._current
        self._current = index
        if additive:
            toggled = set(self._selected)
            toggled.symmetric_difference_update({index})
            self._set_selected(toggled)
            self._anchor = index
        elif extend:
            low, high = sorted((self._anchor, index))
            self._set_selected(set(range(low, high + 1)))
        else:
            self._set_selected({index})
            self._anchor = index
        self._body.scroll_to(index)
        # A press on the row that is already current changes NOTHING, and the pane follows currentRowChanged by seeking
        # its decoder: re-emitting here made every left click on a row - the "..." included - advance the picture a
        # frame or two (measured live 2026-12-02). Only a real move is a selection.
        if index != previous:
            self.currentRowChanged.emit(index)
            self.selection_changed.emit(index)

    def selection(self) -> list[int]:
        """The selected rows, ascending - the same answer the model's `selectedRows()` gives."""
        return self.selectedRows()

    def set_selection_mode(self, mode) -> None:
        """``"single"`` (the card) or ``"extended"`` (the tab): Ctrl toggles and Shift extends in extended only;
        an air drag draws the selection band in both (the band is the widget's, the mode is the host's click policy)."""
        self.setSelectionMode(mode)

    # -- the palette / the scale / the catalogue -------------------------------------------------------

    def _on_theme_changed(self, *_args) -> None:
        """Restate the row palette from the new tokens (the rows carry QColors, not token names)."""
        self.set_colors(queue_row_colors(surface_token=getattr(self, "_surface_token", "dialog.background")))

    def set_colors(self, colors: QueueRowColors) -> None:
        self._colors = colors
        self._body.set_colors(colors)
        accent = getattr(colors, "accent", None)
        if isinstance(accent, QColor):
            self._band.set_accent(accent)
            self._marquee.set_accent(accent)
            drop_line = getattr(self, "_drop_line", None)
            if drop_line is not None:
                drop_line.set_accent(accent)

    def set_metrics(self, metrics: QueueRowMetrics) -> None:
        self._metrics = metrics
        # The frame's air is a metric too: a scale change moves the inset, and the band follows the same margin.
        self._layout.setContentsMargins(self._inset(), 0, self._inset(), 0)
        if self._header is not None:
            self._header.set_metrics(metrics)
        self._body.set_metrics(metrics)
        self._sync_height()

    def set_language(self, language: str | None) -> None:
        self._language = language
        if self._header is not None:
            self._header.set_language(language)
        self._body.set_language(language)

    def language(self) -> str | None:
        return self._language

    # -- the band and the fixed-height box -------------------------------------------------------------

    def set_action(self, action: QWidget | None) -> None:
        """Hand the band its action widget (the card's "all" pin): it is placed at the band's right edge."""
        self._action = action
        if self._header is not None:
            self._header.set_action(action)
        self._sync_height()

    def set_captions_visible(self, visible: bool) -> None:
        """The card's old switch; the table derives it from its own rows and keeps it for the page."""
        if self._header is not None:
            self._header.set_captions_visible(bool(visible) and bool(self._items))

    def captions_visible(self) -> bool:
        return bool(self._header is not None and self._header.captions_visible())

    def set_visible_rows(self, rows: int | None) -> None:
        """Fix the row box to `rows` rows (the card's four); `None` lets the layout hand it the whole height."""
        self._visible_rows = None if rows is None else max(0, int(rows))
        self._body.setSizePolicy(QSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding
                                             if self._visible_rows is None else QSizePolicy.Policy.Fixed))
        if self._visible_rows is None:
            # Back to the layout's hand: undo a fixed box a previous host decision left on this widget.
            self.setMinimumHeight(0)
            self.setMaximumHeight(16777215)
        self._sync_height()

    def header_height(self) -> int:
        if self._header is None or self._header.isHidden():
            return 0
        return max(1, int(self._header.height() or self._header.heightHint()))

    def _sync_height(self) -> None:
        """Keep the parts and the host's box in step: hidden rows, the band, and a card grown by its items.

        The box is `min(items, visible_rows)` rows - grown by what the queue actually holds, capped by the
        host's limit, never padded out to the cap ((measured 2026-12-04)
        plate). The body and the card's own fixed height read the SAME number, so an overflow scrolls
        inside a box the rows fill instead of leaving a hole below the last row.
        """
        has_rows = bool(self._items)
        rows = min(len(self._items), self._visible_rows) if self._visible_rows is not None and has_rows else 0
        self._body.set_rows_visible(has_rows)
        if self._visible_rows is not None:
            if has_rows:
                self._body.setFixedHeight(self._body.content_height_for(rows))
            else:
                self._body.setMinimumHeight(0)
        if self._header is not None:
            self._header.set_captions_visible(has_rows)
            self._header.setVisible(has_rows or self._action is not None)
        if self._visible_rows is not None:
            total = self.header_height()
            if has_rows:
                total += self._body.content_height_for(rows)
            self.setFixedHeight(total)

    # -- the model's own list surface (`RenderQueue.qlistwidget`) --------------------------------------

    def setItems(self, items) -> None:  # noqa: N802 - QListWidget spelling
        """Replace the rows from the model: a `-1` announcement, exactly like the list this replaced."""
        self._replace_items([str(item) for item in items], announce=True)

    def addItem(self, text: str) -> None:  # noqa: N802
        self.insertItem(len(self._items), text)

    def addItems(self, texts) -> None:  # noqa: N802 - QListWidget spelling
        """Append several rows with ONE rebuild (`RenderQueue.add_many`).

        `insertItem` restates the body's names, and the body rebuilds every row widget when the list changes - correct
        for a single interactive insert, quadratic for a folder. Appending keeps the cursor, the selection and the
        anchor where they are, so nothing but the tail changes.
        """
        names = [str(text) for text in (texts or ())]
        if not names:
            return
        self._items.extend(names)
        self._body.set_names(self._items)
        self._sync_height()

    def insertItem(self, index: int, text: str) -> None:  # noqa: N802
        index = max(0, min(int(index), len(self._items)))
        self._items.insert(index, str(text))
        if self._current >= index:
            self._current += 1
        self._selected = {row + 1 if row >= index else row for row in self._selected}
        if self._anchor is not None and self._anchor >= index:
            self._anchor += 1
        self._body.set_names(self._items)
        self._sync_height()

    def takeItem(self, index: int) -> str | None:  # noqa: N802
        index = int(index)
        if not 0 <= index < len(self._items):
            return None
        removed = self._items.pop(index)
        self._selected.discard(index)
        self._selected = {row - 1 if row > index else row for row in self._selected}
        if self._anchor is not None and self._anchor > index:
            self._anchor -= 1
        if self._current == index:
            self._current = -1
            self.currentRowChanged.emit(-1)
        elif self._current > index:
            self._current -= 1
        self._body.set_names(self._items)
        self._sync_height()
        return removed

    def clear(self) -> None:
        self._items.clear()
        self._current = -1
        self._selected.clear()
        self._anchor = None
        self._body.set_names([])
        self._sync_height()
        self.currentRowChanged.emit(-1)

    def currentRow(self) -> int:  # noqa: N802 - QListWidget spelling
        return self._current

    def setCurrentRow(self, index: int) -> None:  # noqa: N802
        index = int(index)
        if index < -1 or index >= len(self._items):
            return
        previous_current = self._current
        self._current = index
        if index >= 0:
            self._set_selected({index})
            self._anchor = index
            self._body.scroll_to(index)
        else:
            self._set_selected(set())
            self._anchor = None
        self._body.restate()
        if index != previous_current:
            self.currentRowChanged.emit(index)

    def selectedRows(self) -> list[int]:  # noqa: N802 - QListWidget spelling
        if self._model_list is not None and self._model_list is not self and self._source is not None:
            return sorted(self._source.selected())
        return sorted(self._selected)

    def setSelectedRows(self, rows) -> None:
        wanted = {int(row) for row in rows if 0 <= int(row) < len(self._items)}
        if wanted == self._selected:
            return
        self._selected = wanted
        self._body.restate()
        self.selectionChanged.emit()
        self.selection_changed.emit(self._current)

    def selectAll(self) -> None:  # noqa: N802 - QListWidget spelling
        self.setSelectedRows(range(len(self._items)))

    def clearSelection(self) -> None:  # noqa: N802 - QListWidget spelling
        """Clear the selection where it LIVES: the MODEL's list when this table mirrors one.

        A card's rows paint what `QueueRowSource.selected()` answers, so emptying the card's own `_selected` would leave
        the selection plate on screen. The model's list is the user, and this is its own call - the same one the tab's
        Escape key makes - not a second selection mechanism.
        """
        self._anchor = None
        model_list = getattr(self, "_model_list", None)
        if model_list is not None and model_list is not self:
            clearer = getattr(model_list, "clearSelection", None)
            if callable(clearer):
                try:
                    clearer()
                except Exception:  # pragma: no cover - a list double without the call
                    pass
            self._selected = set()
            self._body.restate()
            self.selectionChanged.emit()
            self.selection_changed.emit(self._current)
            return
        self.setSelectedRows(())


    def selectedCount(self) -> int:  # noqa: N802 - QListWidget spelling
        return len(self.selectedRows())

    def selectionMode(self) -> str:  # noqa: N802 - QListWidget spelling
        return self._selection_mode

    def setSelectionMode(self, mode) -> None:  # noqa: N802 - QListWidget spelling
        """``Single``/``Multi``/``Extended`` as Qt enums or strings; anything unrecognised means single."""
        name = getattr(mode, "name", None) or str(mode)
        name = name.lower().replace("selection", "")
        self._selection_mode = name if name in ("single", "multi", "extended") else "single"
        if self._selection_mode == "single" and len(self._selected) > 1:
            keep = self._current if self._current in self._selected else max(self._selected)
            self._selected = {keep}
        self._body.restate()

    def update(self, *args) -> None:
        """`QWidget.update()` is the app's "repaint the queue" call (`ProcessTab.refreshQueueRows`, `job:` in the
        capture channel). A painted list re-read the model on a repaint; Button rows carry their own text, so an
        explicit repaint restates them first - otherwise the state the model just changed would not reach the plate.
        """
        if not args and not getattr(self, "_refreshing", True) and getattr(self, "_body", None) is not None:
            self._refreshing = True
            try:
                self.refresh()
            finally:
                self._refreshing = False
        super().update(*args)

    # -- internals -------------------------------------------------------------------------------------

    def _replace_items(self, names: list[str], *, announce: bool) -> None:
        changed = names != self._items
        self._items = list(names)
        self._current = -1
        self._selected.clear()
        self._anchor = None
        if changed or announce:
            self._body.set_names(self._items)
        self._sync_height()
        if announce:
            self.currentRowChanged.emit(-1)

    def _rows_selection(self) -> set[int]:
        """What the rows paint as selected: this table's own when it IS the model's list, the model's otherwise."""
        model_list = getattr(self, "_model_list", None)
        if model_list is None or model_list is self:
            return set(self._selected)
        if self._source is None:
            return set()
        return {int(row) for row in self._source.selected()}

    def _set_selected(self, rows) -> None:
        wanted = {int(row) for row in rows if 0 <= int(row) < len(self._items)}
        if wanted == self._selected:
            return
        self._selected = wanted
        self._body.restate()
        self.selectionChanged.emit()

    def _on_foreign_selection(self, row: int = -1) -> None:
        """The model's own list moved its cursor: restate the mirrored rows and announce it under the table's API."""
        self._body.restate()
        self.selection_changed.emit(int(row))

    def _install_filters(self) -> None:
        for target in (self._body, self._body.viewport(), self._body.widget()):
            if target is not None:
                target.installEventFilter(self)

    def _on_rows_rebuilt(self) -> None:
        """A row WIDGET was created: watch it for the press that starts a band, and for its right click.

        Called only when the view created a widget (never on a scroll: a rebound row keeps its filters), and idempotent
        anyway - the view may announce a batch that still contains rows wired by an earlier batch, and a second
        `rightClicked` connection would emit the queue menu twice for one press.
        """
        for row in self._body.rows():
            if getattr(row, "_queue_wired", False):
                continue
            row.installEventFilter(self)
            # A pooled row keeps its owner across a rebind; a fresh one needs it before its arrow keys can answer.
            row.set_key_owner(self)
            try:
                row.rightClicked.connect(self._on_row_right_clicked)
            except Exception:  # pragma: no cover - a row double without the signal
                pass
            row._queue_wired = True
        # The pictures are asked for by the WINDOW hook, which runs on every window refresh - including this one
        # (`_refresh_window` calls it after `row_hook`). Asking here as well built the same window twice per scroll
        # (measured 2026-12-10), for the same answer.
        # ... and a new row has a new WIDTH: the captions band reads the rows' width, so it must re-place after a
        # rebuild or it keeps the width of the row that is gone (measured 2026-12-09: the "all" pin stood six pixels
        # right of the column it sits above).
        band = getattr(self, "_header", None)
        if band is not None and callable(getattr(band, "set_row_width_source", None)):
            band.set_row_width_source(self._row_width)


    # -- the gestures (press / band / context menu / keyboard) ----------------------------------------

    def eventFilter(self, watched, event) -> bool:
        etype = event.type()
        if etype == QEvent.Type.Resize:
            # The body owns the scrollbar strip, so its width is the row's width: a resize re-places the captions.
            self._place_band()
            return False
        if etype == QEvent.Type.MouseButtonPress:
            self._press_modifiers = event.modifiers()
            self._suppress_click = False
            if event.button() == Qt.MouseButton.LeftButton:
                pos = self._content_pos(event)
                index = self._index_at(pos)
                additive = bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier)
                # The WHOLE air is the list's "click nothing" - the gap between two cards, the cells' span, the inset
                # above the first one and the empty tail - so one press there takes the selection off (reported
                # 2026-12-10). Only the empty tail below the rows did that before, and a click between two cards left
                # the plate behind. Ctrl keeps it: an additive press in the air is still a press on the list.
                if index is None and not additive:
                    # `clearSelection()` is the model's own call - see its docstring.
                    self.clearSelection()
                # A press ON a row belongs to that row (select it, open it, drag it as a file) - the ruler only starts
                # in the air: the cells' span, the gap between two cards, the inset above the first one or the empty
                # tail (reported 2026-12-10: a drag from a cell painted a band over its neighbours). The band itself
                # is mode-independent (the card is the same widget as the tab; only its click semantics are single),
                # so an air drag draws the selection band on the card too (2026-12-13).
                if index is None:
                    self._band_base = set(self._selected) if additive else set()
                    self._band_additive = additive
                    self._marquee.start(pos)
                # ... and a press ON a card ARMS the row drag: the platform's distance decides whether it was a click.
                self._arm_drag(index, pos)
            return False
        if etype == QEvent.Type.MouseButtonDblClick:
            index = self._index_at(self._content_pos(event))
            if index is not None:
                self.row_activated.emit(index)
                return True
            return False
        if etype == QEvent.Type.ContextMenu:
            # Consumed: the row's own `rightClicked` is the ONE path that emits the menu, so the platform event
            # cannot produce a second one.
            return True
        if etype == QEvent.Type.MouseMove:
            # The move events of the PRESSED row arrive here (the table filters every row), so the drag costs no second
            # mechanism: the press armed it, the platform's distance starts it, and from then on the ghost follows the
            # cursor and the line states the landing. The move is NOT swallowed - the card still paints its hover.
            if self._drag_row is not None and (event.buttons() & Qt.MouseButton.LeftButton):
                if not self._dragging:
                    self._maybe_start_drag(event.globalPosition().toPoint())
                if self._dragging:
                    self._update_drag(event.globalPosition().toPoint())
            return False
        if etype == QEvent.Type.MouseButtonRelease:
            if self._dragging:
                self._finish_drag()
            self._drag_row = None
            return False
        return False

    # -- the row drag: a ghost under the cursor and a line at the landing ---------------------------------

    def _arm_drag(self, index: int | None, pos: QPoint) -> None:
        """Remember what a press could drag; nothing is shown until the pointer leaves the click."""
        self._drag_row = index
        self._drag_origin = QPoint(pos)
        self._drag_travel = set()
        self._dragging = False
        self._drag_landing = None

    def _drag_rows(self) -> set[int]:
        """What travels: the whole selection when the press landed inside it, else only the pressed row."""
        row = self._drag_row
        if row is None:
            return set()
        selection = {int(item) for item in self._rows_selection()}
        if row in selection and len(selection) > 1:
            return selection
        return {int(row)}

    def _can_reorder(self) -> bool:
        """Rows move even while a pass runs - except the rendering row itself, which is
        anchored while its pass runs (the model refuses it too, so no ghost for a no-op)."""
        queue = getattr(self._source, "queue", None) if self._source is not None else None
        try:
            items = queue.getQueue() if queue is not None else []
            return not any(
                0 <= row < len(items)
                and getattr(getattr(items[row], "state", None), "status", "pending") == "rendering"
                for row in self._drag_rows()
            )
        except Exception:  # pragma: no cover - a model double without the queue surface
            return True

    def _maybe_start_drag(self, global_pos: QPoint) -> None:
        if self._drag_row is None or self._dragging or not self._can_reorder():
            return
        from PySide6.QtWidgets import QApplication as _QA

        content = self._body.widget()
        origin = content.mapToGlobal(self._drag_origin) if content is not None else QPoint()
        if (QPoint(global_pos) - origin).manhattanLength() < int(_QA.startDragDistance()):
            return
        self._dragging = True
        self._drag_travel = self._drag_rows()
        # The release of a real drag must not collapse the selection to the row it started on (the row would handle it
        # as a plain click), and a band that was still on screen belongs to the gesture that already ended.
        self._suppress_click = True
        self._band.set_active(False)
        self._show_ghost(global_pos)

    def _show_ghost(self, global_pos: QPoint) -> None:
        rows = sorted(self._drag_travel)
        host = self.window() or self
        if self._ghost is None or self._ghost.parentWidget() is not host:
            self._drop_ghost()
            self._ghost = _QueueDragGhost(host)
        count = len(rows)
        title = ""
        if count == 1:
            index = rows[0]
            title = _row_file_name(self._items[index]) if 0 <= index < len(self._items) else ""
        pixmap = _queue_drag_ghost_pixmap(title, max(1, count), self._metrics, self._colors)
        self._ghost.set_pixmap(pixmap)
        self._ghost.place(global_pos)

    def _update_drag(self, global_pos: QPoint) -> None:
        self._autoscroll_drag(global_pos)
        if self._ghost is not None:
            self._ghost.place(global_pos)
        viewport = self._body.viewport()
        self._show_drop_line(viewport.mapFromGlobal(QPoint(global_pos)))

    def _autoscroll_drag(self, global_pos: QPoint) -> None:
        """Scroll when the cursor reaches the list's edge: a row dragged past the window must keep travelling."""
        from sli_ui_toolkit.managers import scaled_px

        bar = self._body.verticalScrollBar()
        viewport = self._body.viewport()
        local = viewport.mapFromGlobal(QPoint(global_pos))
        edge = max(1, int(scaled_px(QUEUE_DRAG_EDGE_PX)))
        step = max(1, self._body.row_pitch() // 2)
        if local.y() < edge:
            bar.setValue(max(bar.minimum(), int(bar.value()) - step))
        elif local.y() > viewport.height() - edge:
            bar.setValue(min(bar.maximum(), int(bar.value()) + step))

    def _landing_index(self, viewport_y: int) -> int:
        """The insertion slot under a VIEWPORT y: the number of cards whose vertical middle is above the cursor.

        Slot `i` means "in front of row i", `len(items)` means "behind the last row" - the same convention the model's
        `move_rows_to` takes, so no arithmetic happens between the picture and the move.
        """
        content_y = int(viewport_y) + int(self._body.verticalScrollBar().value())
        body = self._body
        half = self.row_height() // 2
        total = len(self._items)
        landing = 0
        while landing < total and content_y > body.row_top(landing) + half:
            landing += 1
        return landing

    def _show_drop_line(self, viewport_pos: QPoint) -> None:
        """Paint the landing as a line in the GAP it belongs to; hide it when the block would not move."""
        from sli_ui_toolkit.managers import scaled_px

        total = len(self._items)
        if total <= 0 or not self._drag_travel:
            self._drag_landing = None
            self._drop_line.hide()
            return
        landing = self._landing_index(viewport_pos.y())
        block = sorted(int(row) for row in self._drag_travel)
        # A landing at either end of the block's own span leaves every row where it is: show nothing, because a line
        # there would promise a move the release does not make.
        if block[0] <= landing <= block[-1] + 1:
            self._drag_landing = None
            self._drop_line.hide()
            return
        self._drag_landing = landing
        gap = max(1, self._body.row_gap())
        if landing < total:
            top = self._body.row_top(landing) - gap // 2
        else:
            top = self._body.row_top(total - 1) + self.row_height() + gap // 2
        thickness = max(1, int(scaled_px(QUEUE_DROP_LINE_PX)))
        span = self._body.span()
        width = max(0, self._body._row_width_px())
        y = top - int(self._body.verticalScrollBar().value())
        self._drop_line.set_line(QRect(span, y - thickness // 2, width, thickness))

    def _finish_drag(self) -> None:
        """Drop: the block lands where the line stood, through the MODEL's own order (never a second list)."""
        landing = self._drag_landing
        rows = sorted(self._drag_travel)
        self._drop_ghost()
        self._drop_line.hide()
        self._dragging = False
        self._drag_row = None
        self._drag_travel = set()
        self._drag_landing = None
        if landing is None or not rows or self._source is None:
            return
        mover = getattr(self._source, "move_rows", None)
        if not callable(mover):
            return
        try:
            mover(rows, int(landing))
        except Exception:  # pragma: no cover - a model that refuses the gesture
            pass

    def _drop_ghost(self) -> None:
        ghost, self._ghost = self._ghost, None
        if ghost is not None:
            try:
                ghost.hide()
                ghost.deleteLater()
            except RuntimeError:  # pragma: no cover - a ghost already collected with its window
                pass

    def _cancel_header_split_drag(self, *_args) -> None:
        header = getattr(self, "_header", None)
        if header is not None and callable(getattr(header, "cancel_split_drag", None)):
            header.cancel_split_drag()

    def _on_header_destroyed(self, *_args) -> None:
        # The header's own `destroyed` hook has already restored its process cursor state; drop the dead reference so
        # later relayout hooks cannot touch the deleted widget.
        self._header = None

    def hideEvent(self, event) -> None:  # noqa: N802 - Qt API
        # A page that goes away mid-drag must not leave the ghost, the line or the splitter override cursor behind.
        self._cancel_header_split_drag()
        if self._dragging:
            self._drop_ghost()
            self._drop_line.hide()
            self._dragging = False
            self._drag_row = None
            self._drag_travel = set()
            self._drag_landing = None
        super().hideEvent(event)

    def _select_row_for_menu(self, index: int | None) -> None:
        """The ONE right-click selection rule: move the subject to `index` unless it is already in the selection.

        A right click outside the selection moves it to the clicked row (file-manager behaviour), without announcing
        a selection: a menu opens, it does not activate the row. A right click inside a multi-selection keeps the
        block, because Pause/Cancel/Remove read `selectedRows` (defect 5, measured 2026-12-08).
        """
        if index is None or not 0 <= int(index) < len(self._items):
            return
        index = int(index)
        if index in self.selectedRows():
            return
        if self._model_list is not None and self._model_list is not self and self._source is not None:
            self._source.select(index)
            return
        self._current = index
        self._anchor = index
        self._selected = {index}
        self._body.restate()

    def _on_row_right_clicked(self, row=None, point: QPoint | None = None) -> None:
        """A right click on a row opens the menu for THAT row, using the emitting row's event point.

        The row's `rightClicked` signal carries no arguments, so the connection is delivered by the row itself
        (`sender()`) and the row records the press/release point for this slot; callers/tests may also pass the row,
        its index, or a table-local point explicitly. No process-wide cursor position is read.
        """
        if row is None:
            sender = self.sender()
            if isinstance(sender, QueueRowButton):
                row = sender
        index: int | None = None
        row_widget: QueueRowButton | None = None
        if isinstance(row, int):
            index = int(row)
            row_widget = self.row_at(index)
        elif isinstance(row, QueueRowButton):
            row_widget = row
            index = row.row_index()
        if index is None or not 0 <= index < len(self._items):
            return
        if point is None:
            local = row_widget.last_right_click_position() if row_widget is not None else None
            if local is not None:
                point = row_widget.mapTo(self, local.toPoint())
            elif row_widget is not None:
                point = row_widget.mapTo(self, row_widget.rect().center())
            else:
                point = QPoint(0, 0)
        point = QPoint(point)
        self._select_row_for_menu(index)
        # A right-click menu's subject is the SELECTION (the existing contract). Clear any kebab-row subject left by
        # an earlier "..." open so this request cannot inherit it.
        try:
            self._last_queue_menu_row = None
            self._last_queue_menu_anchor = None
        except Exception:  # pragma: no cover - a list double without attribute writes
            pass
        self._emit_context_menu(point)

    def _emit_context_menu(self, point: QPoint) -> None:
        point = QPoint(point)
        # The signal `ProcessTab.installQueueMenu` connects to - the old list's spelling, emitted on purpose (this is
        # the compat surface, and the card's "..." region reaches the menu through `QueueRowSource.open_menu`).
        # `context_menu_requested` mirrors it (wired in `__init__`), so there is one emission, whichever path asked.
        self.customContextMenuRequested.emit(point)

    def _content_pos(self, event) -> QPoint:
        try:
            return self._body.widget().mapFromGlobal(event.globalPosition().toPoint())
        except Exception:  # pragma: no cover - a body whose content widget is gone
            return QPoint(0, 0)

    def _index_at(self, pos: QPoint) -> int | None:
        """The MODEL row under a content-space point, or None in the air (the inset and every gap).

        The body owns the arithmetic: rows sit on a PITCH (row + gap) inside the content inset, so a press between two
        cards is nobody's row - which is what lets a rubber band start there.
        """
        if not self._items:
            return None
        index = self._body.index_at(pos.y())
        if index is None or not 0 <= index < len(self._items):
            return None
        # The card is a BOX, not a row of pixels: a press in the cells' span or between two cards is air, so a drag can
        # start there (reported 2026-12-10) and a click there selects nothing.
        span = self._body.span()
        if not (span <= pos.x() < span + self._body._row_width_px()):
            return None
        return index

    def _rows_touched_by(self, rect: QRect) -> set[int]:
        """The rows the band's box actually COVERS (a zero-height band still takes the row under it).

        It used to fall back to the first and last row whenever an end of the band was outside a card, so a drag that
        began in the air above the list selected everything from the top down - "all the cells in one direction"
        (reported 2026-12-10). The band is a rectangle now: a row is touched when its own box overlaps the band's
        vertical span, and a band that reaches no row touches nothing.
        """
        if rect.isEmpty() or not rect.isValid():
            return set()
        total = len(self._items)
        if total <= 0:
            return set()
        top, bottom = sorted((int(rect.top()), int(rect.bottom())))
        inset, pitch, height = self._body.content_inset(), self._body.row_pitch(), self.row_height()
        if bottom < inset:
            return set()                     # the whole band lives in the air above the first card
        first = max(0, (top - inset) // max(1, pitch))
        last = min(total - 1, (bottom - inset) // max(1, pitch))
        touched = set()
        for index in range(first, last + 1):
            row_top = self._body.row_top(index)
            if row_top + height > top and row_top <= bottom:
                touched.add(index)
        return touched

    def _show_band(self, rect: QRect) -> None:
        """Paint the drag band, CLIPPED to the list's viewport - it never draws outside the visible area.

        (measured 2026-12-02)
        выделения умеет выходить за пределы видимой области"*. The band is a child of the body's viewport, but its rect
        came straight from the drag's own points, so a drag that left the viewport asked the widget to cover the page
        around the list. the sibling app's rule is the one copied here: the BAND's geometry is the drag rect intersected with
        the viewport rect. The SELECTION is untouched - `_on_band_update`/`_on_band_finish` hit-test the raw rect, so a
        drag past the edge still selects every row it passed.
        """
        if rect.isEmpty() or not rect.isValid():
            self._band.set_active(False)
            return
        vertical = int(self._body.verticalScrollBar().value())
        horizontal = int(self._body.horizontalScrollBar().value())
        self._band.set_active(True)
        viewport = QRect(self._body.viewport().rect())
        self._band.set_band(QRect(rect).translated(-horizontal, -vertical).intersected(viewport))

    def _on_band_update(self, rect: QRect) -> None:
        self._show_band(rect)
        # A press alone must not touch the selection: the click logic already decided it (a Ctrl+click toggles a row
        # OFF, and re-applying the one-pixel band would put it back). The threshold is the PLATFORM's drag distance, not
        # three pixels: a click that wobbled by four selected a whole range, which is how "several rows got selected
        # without shift" (user's report, 2026-12-09).
        from PySide6.QtWidgets import QApplication as _QA

        minimum = int(_QA.startDragDistance())
        if rect.width() < minimum and rect.height() < minimum:
            return
        touched = set(self._band_base) if self._band_additive else set()
        touched.update(self._rows_touched_by(rect))
        self._set_selected(touched)
        self._sync_band_to_model(touched)

    def _sync_band_to_model(self, touched: set[int]) -> None:
        """Land a band's selection in the MODEL's list when this table only mirrors it (the card).

        The tab IS the model's list, so its local `_selected` IS the model selection and its plates follow
        the band live. The card's plates read the model through its source, so a band that only writes the
        card's local set shows nothing during the drag and a stale plate after it (measured live
        2026-12-13) - hence the sync on every update, not just at finish. `setSelectedRows` does not move
        the model's cursor, so this does not seek the preview per move; that follows `currentRowChanged`.
        The restate is ours to make: the sync announces `selectionChanged`, not the `currentRowChanged`
        this card rides for foreign restates.
        """
        if self._source is not None and self._model_list is not None and self._model_list is not self:
            self._source.set_selected(touched)
            self._body.restate()

    def _on_band_finish(self, rect: QRect) -> None:
        """Commit the band; a tiny drag is a CLICK and leaves the press-time selection alone."""
        from PySide6.QtWidgets import QApplication as _QA

        minimum = int(_QA.startDragDistance())
        if rect.width() >= minimum or rect.height() >= minimum:
            touched = set(self._band_base) if self._band_additive else set()
            touched.update(self._rows_touched_by(rect))
            self._set_selected(touched)
            self._sync_band_to_model(touched)
            # The row that took the press still gets its release and would collapse the band to one row.
            self._suppress_click = True
        self._band.set_active(False)
        self._band_base = set()
        self._band_additive = False

    def move_current(self, index: int, *, extend: bool = False) -> None:
        """Move the cursor to `index` for a row's key, extending from the anchor when Shift is held.

        Only the focused row calls this (see the canonical row controls). A mirrored table (the video-info card) has no
        selection of its own - it asks the model's list through `select()`, exactly as a click does - so both hosts
        keep one selection path.
        """
        index = int(index)
        if not 0 <= index < len(self._items):
            return
        if self._model_list is not None and self._model_list is not self:
            modifiers = Qt.KeyboardModifier.ShiftModifier if extend else Qt.KeyboardModifier.NoModifier
            self.select(index, modifiers=modifiers)
            return
        if extend and self._anchor is not None:
            self._current = index
            low, high = sorted((self._anchor, index))
            self._set_selected(set(range(low, high + 1)))
            self.currentRowChanged.emit(index)
            return
        self.setCurrentRow(index)

    # -- canonical navigation declarations (no widget key map) -----------------------------------------

    def defer_navigation_to_host(self) -> None:
        """A page host composes this table's rows into its own base surface (no self-declared surface)."""
        self._owns_navigation_surface = False

    def _ensure_navigation_surface(self) -> None:
        if not getattr(self, "_owns_navigation_surface", True):
            return
        from sli_ui_toolkit.managers import NavigationManager

        NavigationManager.get_instance().declare_surface(
            self,
            self.navigation_regions(up_edge="yield", down_edge="yield",
                                    left_edge="yield", right_edge="yield"),
            kind="base",
        )

    def _queue_row_control(self, row) -> Any:
        from sli_ui_toolkit.managers import ControlCapability, NavigationControl

        return NavigationControl(
            row,
            capabilities={ControlCapability.ACTIVATION, ControlCapability.IDLE_ARROWS,
                          ControlCapability.CARET},
            idle_keys={int(Qt.Key.Key_Home), int(Qt.Key.Key_End),
                       int(Qt.Key.Key_PageUp), int(Qt.Key.Key_PageDown)},
            on_activate=lambda row=row: self._queue_activate_row(row),
            on_idle_key=lambda key, row=row: self._queue_idle_key(row, key),
            on_caret=lambda key, row=row: self._queue_row_caret(row, key),
            on_escape=self._queue_escape,
        )

    def _painted_navigation_control(self, view) -> Any:
        from sli_ui_toolkit.managers import ControlCapability, NavigationControl

        return NavigationControl(
            view,
            capabilities={ControlCapability.ACTIVATION, ControlCapability.CARET,
                          ControlCapability.IDLE_ARROWS},
            idle_keys={int(Qt.Key.Key_Home), int(Qt.Key.Key_End),
                       int(Qt.Key.Key_PageUp), int(Qt.Key.Key_PageDown)},
            on_activate=self._painted_activate,
            on_caret=self._painted_caret,
            on_idle_key=self._painted_idle_key,
            on_escape=self._queue_escape,
        )

    def navigation_row_controls(self) -> list[list[Any]]:
        """The table's rows as canonical NavigationControls (action row, then painted view or row controls)."""
        from sli_ui_toolkit.managers import NavigationControl

        rows: list[list[Any]] = []
        action = self._action
        if action is not None and action.isVisible() and action.isEnabled():
            rows.append([NavigationControl(action)])
        if self._body.is_painted():
            view = self._body
            if view.isVisible() and view.isEnabled():
                rows.append([self._painted_navigation_control(view)])
            return rows
        for row in self._body.rows():
            if row.isVisible() and row.isEnabled():
                rows.append([self._queue_row_control(row)])
        return rows

    def navigation_regions(self, *, region_id: str = "queue-main", up_edge: str = "yield",
                           down_edge: str = "yield", left_edge: str = "yield",
                           right_edge: str = "yield", layout: str = "rows") -> list[Any]:
        from sli_ui_toolkit.managers import NavigationRegion

        return [
            NavigationRegion(
                layout=layout,
                rows=self.navigation_row_controls,
                container=_NAV_NO_SCAN,
                id=region_id,
                edges={"up": up_edge, "down": down_edge,
                       "left": left_edge, "right": right_edge},
            ),
        ]

    def _queue_focus_row(self, index: int) -> None:
        row = self.row_at(index)
        if row is None:
            return
        if self._body.is_painted():
            self._body.set_active_row(index)
        else:
            row.setFocus(Qt.FocusReason.OtherFocusReason)

    def _queue_activate_row(self, row) -> None:
        index = int(row.row_index())
        if not 0 <= index < self.count():
            return
        self.select(index)
        self.row_activated.emit(index)

    def _queue_key_modifiers(self):
        from sli_ui_toolkit.managers import NavigationManager

        modifiers = getattr(NavigationManager.get_instance(), "current_key_modifiers", None)
        try:
            return modifiers() if callable(modifiers) else Qt.KeyboardModifier.NoModifier
        except Exception:
            return Qt.KeyboardModifier.NoModifier

    def _queue_idle_key(self, row, key: int) -> bool:
        count = self.count()
        if not count:
            return False
        if row is not None:
            index = int(row.row_index())
        else:
            current = self.currentRow()
            index = int(current) if current >= 0 else 0
        if key == Qt.Key.Key_Home:
            target = 0
        elif key == Qt.Key.Key_End:
            target = count - 1
        elif key in (Qt.Key.Key_PageUp, Qt.Key.Key_PageDown):
            page = max(1, int(self.visible_rows()))
            step = page if key == Qt.Key.Key_PageDown else -page
            target = index + step
        else:
            return False
        target = max(0, min(count - 1, target))
        extend = bool(self._queue_key_modifiers() & Qt.KeyboardModifier.ShiftModifier)
        self.move_current(target, extend=extend)
        self._queue_focus_row(target)
        return True

    def _queue_escape(self) -> bool:
        if self.selectedRows():
            self.clearSelection()
            return True
        return False

    def _painted_activate(self) -> None:
        row = self._body._keyboard_row()
        if row is not None:
            self._queue_activate_row(row)

    def _painted_idle_key(self, key: int) -> bool:
        return self._queue_idle_key(self._body._keyboard_row(), key)

    def _queue_row_caret(self, row, key: int) -> bool:
        if key not in (Qt.Key.Key_Up, Qt.Key.Key_Down) or not self.count():
            return False
        index = int(row.row_index())
        if key == Qt.Key.Key_Up:
            target = index - 1
            if target < 0:
                return False
        else:
            target = index + 1
            if target >= self.count():
                return False
        extend = bool(self._queue_key_modifiers() & Qt.KeyboardModifier.ShiftModifier)
        self.move_current(target, extend=extend)
        self._queue_focus_row(target)
        return True

    def _painted_caret(self, key: int) -> bool:
        row = self._body._keyboard_row()
        if row is None:
            return False
        return self._queue_row_caret(row, key)

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt API
        """Ctrl+A stays a table command; the row walk and Escape now belong to the FOCUSED row.

        Leaving Up/Down/Escape unaccepted here is deliberate: a row at its edge has already said `event.ignore()`,
        and the table must not turn that refusal back into a scroll or a selection clear.
        """
        key = event.key()
        if (event.modifiers() & Qt.KeyboardModifier.ControlModifier) and key == Qt.Key.Key_A:
            if self._selection_mode != "single":
                self.selectAll()
                event.accept()
                return
        super().keyPressEvent(event)


def render_queue(rows: int | None = None, *, parent: QWidget | None = None,
                 selection_mode: str = "extended", header: bool = True,
                 surface_token: str | None = "dialog.background",
                 fade_token: str | None = None,
                 painted: bool | None = None, settings: Any = None) -> RenderQueueTable:
    """Build THE render-queue widget: one class, one place its box is stated (defect 4, 2026-12-08).

    `rows` is how many rows are visible before the scrollbar, not a cap on the queue: `None` lets the table take the
    height its rows need (the Render Queue tab's page), a number fixes the box to that many rows and the rest scroll
    (the video-info card's four). Both hosts used to restate the constructor's arguments - metrics, selection mode,
    surface - and a change had to be made in each; a host now says only which box it wants.

    Keyword-only on purpose: `rows` is the one thing a caller usually decides, and a bare `True` in the first
    positional slot would be a header toggle nobody means.
    """
    return RenderQueueTable(parent, metrics=QueueRowMetrics.resolve(), header=header,
                            selection_mode=selection_mode, visible_rows=rows,
                            surface_token=surface_token, fade_token=fade_token,
                            painted=painted, settings=settings)
