"""Column caption band over the row columns, including splitter drag and the optional action pin."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import QCoreApplication, QEvent, QRect, QRectF, Qt, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QSizePolicy, QWidget

from .constants import QUEUE_CAPTION_EXPORTS, QUEUE_CAPTION_PROPERTIES, QUEUE_CAPTION_STATUS
from .metrics import QueueRowColumns, QueueRowMetrics, queue_row_columns

class QueueHeaderStrip(QWidget):
    """The card's column captions, on the SAME columns as the rows, with the card's one action at the band's right.

    The three names are what the user's mockup heads the table with (Exports / Properties / Status). They are placed
    by `queue_row_columns()` at the band's own width - the band spans the card and the rows span the card, so a caption
    cannot drift off its column. The action widget (the page's "all" button) is a CHILD of the band: it is positioned
    at the right edge, which is also why no caption is right-aligned past the badge column.

    The band is also WHERE A PERSON GRABS A BOUNDARY: it paints the captions over the two splits, so a press a few px
    either side of one starts a drag, motion moves that share live (the table restates the rows on every move), and the
    release emits `split_changed(a, b)` ONCE. The header owns the gesture; the table owns the shares and the rows.
    """

    #: Once per drag END, not per mouse move: a host writes settings here, not on every pixel of motion.
    split_changed = Signal(float, float)

    def __init__(self, parent: QWidget | None = None, *, metrics: QueueRowMetrics | None = None):
        super().__init__(parent)
        self._metrics = metrics or QueueRowMetrics.resolve()
        self._captions: dict[str, Any] = {}
        self._language: str | None = None
        self._action: QWidget | None = None
        self._captions_visible = False
        #: The `(a, b)` shares this band places its captions with; `(None, None)` is the shipped arithmetic.
        self._split: tuple[float | None, float | None] = (None, None)
        #: The table (or a probe) that applies a share pair to the rows on every move.
        self._controller: Any = None
        self._drag: str | None = None
        #: Whether the app-level drag filter is installed (see `eventFilter`).
        self._split_filter_on = False
        #: Whether this band currently holds an app-wide override cursor for a split drag (see `_set_split_override_cursor`).
        self._split_override_on = False
        #: The inputs the last `_place()` ran on; a repeat with the same key is a no-op (see `_place`).
        self._placed_key: tuple | None = None
        self.setMouseTracking(True)
        from ...text.typography import CAPTION_PT, apply
        from sli_ui_toolkit.widgets import Text

        for key in (QUEUE_CAPTION_EXPORTS, QUEUE_CAPTION_PROPERTIES, QUEUE_CAPTION_STATUS):
            # elide=True: the default `body` variant does not elide, so a caption in a dragged-narrow column was
            # hard-clipped at its label's edge ("Propert") instead of ending in an ellipsis like the cell lines
            # below it (measured 2026-12-13). The label's width is its column's width (see `_place_label`).
            label = Text(parent=self, color_token="label.text.muted", elide=True)
            # Captions are display-only: mouse-transparent so hover/drag hit-testing and the splitter cursor
            # belong to the band even where a caption covers a boundary zone (its edge sits on the splitter).
            label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
            apply(label, CAPTION_PT)
            label.setVisible(False)
            self._captions[key] = label
        #: The cells' span: the band keeps the plate's width but its captions step in with the rows (see `_place`).
        self._row_span = 0
        self.setSizePolicy(QSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed))
        self.set_captions_visible(False)
        self.setFixedHeight(self.heightHint())
        self._place()
        # A lambda receiver survives the sender's C++ teardown where a bound method on `self` is disconnected first.
        self.destroyed.connect(lambda *_args: self._on_destroyed())

    def set_reserve(self, width: int) -> None:
        """Keep `width` px of the band clear on the right - the fallback used while no row exists yet."""
        width = max(0, int(width))
        if width == getattr(self, "_reserve", None):
            return
        self._reserve = width
        self._place()

    def set_row_span(self, span: int) -> None:
        """State the cells' span, so a caption stands over the column it names (the rows step in by it)."""
        span = max(0, int(span))
        if span != self._row_span:
            self._row_span = span
            self._place()

    def set_row_width_source(self, source) -> None:
        """Ask the ROWS for their width instead of deriving it: the caption must land on the row's own column.

        The body keeps the scrollbar's strip clear on its right, and how much that is belongs to the body (its frame,
        its reserve, its gap). A number copied here drifted the moment either changed - the first version of this used
        `scrollbar_width() + scrollbar_gap()` and put every caption five pixels right of its column (measured 2026-12-09).
        """
        self._row_width_source = source
        self._place()

    def set_action(self, action: QWidget | None) -> None:
        """Hand the band its action (the page's "all" button): it is placed at the right edge, above the menu column."""
        self._action = action
        if action is not None:
            action.setParent(self)
            action.show()
        self.setFixedHeight(self.heightHint())
        self._place()

    def set_metrics(self, metrics: QueueRowMetrics) -> None:
        self._metrics = metrics
        self.updateGeometry()
        self.setFixedHeight(self.heightHint())
        self._place()

    def set_language(self, language: str | None) -> None:
        self._language = language
        for key, label in self._captions.items():
            label.setText(self._translate(key))

    def set_captions_visible(self, visible: bool) -> None:
        for label in self._captions.values():
            label.setVisible(bool(visible))
        self._captions_visible = bool(visible)
        self._place()

    def captions_visible(self) -> bool:
        """Whether the band states the three column names (it does not while the queue is empty)."""
        return bool(getattr(self, "_captions_visible", False))

    def caption_labels(self) -> dict[str, Any]:
        """The three caption widgets by catalogue key - what a test reads instead of poking at children."""
        return dict(self._captions)

    # -- the two draggable boundaries ------------------------------------------------------------------

    def set_split_controller(self, controller: Any) -> None:
        """Hand the band the object that applies a share pair to the rows (the table owns both)."""
        self._controller = controller

    def set_column_split(self, a: float | None, b: float | None) -> None:
        """Place the captions at these shares; never announces or writes anything (the table does that)."""
        split = (a, b)
        if split == self._split:
            return
        self._split = split
        self._place()

    def column_split(self) -> tuple[float | None, float | None]:
        """The shares this band is currently placing its captions with."""
        return self._split

    def relayout(self) -> None:
        """Re-place the captions at the CURRENT row width (memoised in `_place`).

        The table asks after every body resize/window rebuild: a layout pass
        resizes this band before the rows take their new width, so its own
        `resizeEvent` placed the captions at the pre-resize geometry and
        nothing corrected them after (measured 2026-12-13).
        """
        self._place()

    def _band_width(self) -> int:
        """The width the captions are computed at (the rows' width when there is a row to ask)."""
        width = None
        source = getattr(self, "_row_width_source", None)
        if callable(source):
            try:
                width = source()
            except Exception:
                width = None
        return int(width) if width and int(width) > 1 else max(1, self.width())

    def _columns(self) -> "QueueRowColumns":
        """The row geometry at the band's width and the CURRENT shares - one answer for captions and hit tests."""
        return queue_row_columns(self._band_width(), max(1, self.height()), self._metrics,
                                 self._split[0], self._split[1])

    def _boundaries(self) -> tuple[float, float]:
        """The two grab points in BAND coordinates: `a` at the title's end, `b` at the properties' end."""
        columns = self._columns()
        shift = float(getattr(self, "_row_span", 0))
        a = float(columns.title.right()) if not columns.title.isEmpty() else float(columns.title.x())
        # `b` is one boundary: the properties column's right edge and the status column's left edge minus its air.
        b = (float(columns.props.right()) if not columns.props.isEmpty()
             else float(columns.status.x()) - float(self._metrics.gap))
        return a + shift, b + shift

    def _hit_boundary(self, x: float) -> str | None:
        """Which boundary is within a few px of `x`, or None. `a` wins a tie (the leftmost one)."""
        a, b = self._boundaries()
        zone = max(4, int(self._metrics.inset))
        if abs(x - a) <= zone:
            return "a"
        if abs(x - b) <= zone:
            return "b"
        return None

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt API
        if event.button() != Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return
        hit = self._hit_boundary(float(event.position().x()))
        if hit is None:
            super().mousePressEvent(event)
            return
        # Make BOTH boundaries concrete at press: a `float, float` signal cannot carry None, and emitting the other
        # (undragged) boundary as 0.0 would collapse the properties column on release. The materialised values are
        # today's boundaries, so accepting a drag never changes the layout before the first move.
        width = float(max(1, self._band_width()))
        shift = float(getattr(self, "_row_span", 0))
        a_px, b_px = self._boundaries()
        pair = ((a_px - shift) / width, (b_px - shift) / width)
        controller = self._controller
        if controller is not None:
            controller.set_column_split(pair[0], pair[1])
        else:
            self.set_column_split(pair[0], pair[1])
        self._drag = hit
        # App-wide override cursor for the drag's duration: the band's own cursor only shows while the pointer
        # is over this thin strip, so mid-drag outside it flickered back to the arrow underneath (and a widget
        # cursor left set could stick after a lost release - measured 2026-12-13).
        self._set_split_override_cursor(True)
        # No grabMouse (the plugins support it only for popups and warn per
        # call): an app-level filter carries the drag instead, so moves keep
        # arriving after the pointer leaves this thin band - without it the
        # drag died the moment the cursor left the header strip.
        self._set_split_filter(True)
        event.accept()

    def _set_split_override_cursor(self, on: bool) -> None:
        """Hold (`True`) or release (`False`) the app-wide SplitH override cursor, restoring exactly once."""
        if on:
            if self._split_override_on:
                return
            QGuiApplication.setOverrideCursor(Qt.CursorShape.SplitHCursor)
            self._split_override_on = True
            return
        if not self._split_override_on:
            return
        QGuiApplication.restoreOverrideCursor()
        self._split_override_on = False

    def _set_split_filter(self, on: bool) -> None:
        if on is self._split_filter_on:
            return
        app = QCoreApplication.instance()
        if app is None:
            return
        if on:
            app.installEventFilter(self)
        else:
            app.removeEventFilter(self)
        self._split_filter_on = bool(on)

    def _release_split_gesture(self) -> None:
        """Disarm the live drag without touching widget cursor state (safe from `destroyed`)."""
        self._drag = None
        self._set_split_filter(False)
        self._set_split_override_cursor(False)

    def cancel_split_drag(self) -> None:
        """Abort a live boundary drag: remove the app filter and pop our override cursor exactly once.

        Idempotent and safe from hide/destroy paths: a band or table hidden, destroyed or rebuilt mid-drag must not
        leave the process-wide SplitH override on the cursor stack. No share pair was completed, so nothing is
        announced; widget cursor state is cleared so Qt/parent resolve the hover shape again.
        """
        self._release_split_gesture()
        self.unsetCursor()

    def _on_destroyed(self, *_args) -> None:
        # The widget C++ half may already be gone here; Qt drops the destroyed filter object itself, so only the
        # process-wide override cursor and the Python flags need stating.
        self._drag = None
        self._split_filter_on = False
        self._set_split_override_cursor(False)

    def hideEvent(self, event) -> None:  # noqa: N802 - Qt API
        self.cancel_split_drag()
        super().hideEvent(event)

    def eventFilter(self, obj, event) -> bool:  # noqa: N802 - Qt API
        if not self._split_filter_on or obj is self or self._drag is None:
            return False
        etype = event.type()
        if etype == QEvent.Type.MouseMove:
            local = self.mapFromGlobal(event.globalPosition().toPoint())
            if event.buttons() & Qt.MouseButton.LeftButton:
                self._split_drag_to(float(local.x()))
            else:
                # A move with no button held while a drag is live means the release was lost (released
                # outside the window, focus stolen): end the drag here instead of leaving the filter,
                # the override cursor and `_drag` stuck on forever.
                self._split_drag_end(float(local.x()))
            return False
        if etype == QEvent.Type.MouseButtonRelease and event.button() == Qt.MouseButton.LeftButton:
            local = self.mapFromGlobal(event.globalPosition().toPoint())
            self._split_drag_end(float(local.x()))
            return False
        return False

    def _split_drag_to(self, x: float) -> None:
        share = (x - float(getattr(self, "_row_span", 0))) / float(max(1, self._band_width()))
        a, b = self._split
        pair = (share, b) if self._drag == "a" else (a, share)
        controller = self._controller
        if controller is not None:
            controller.set_column_split(pair[0], pair[1])
        else:
            self.set_column_split(pair[0], pair[1])

    def _split_drag_end(self, x: float) -> None:
        if self._drag is None:
            return
        share = (x - float(getattr(self, "_row_span", 0))) / float(max(1, self._band_width()))
        a, b = self._split
        pair = (share, b) if self._drag == "a" else (a, share)
        self._drag = None
        self._set_split_filter(False)
        self._set_split_override_cursor(False)
        # Hover shape for the widget itself (the override above owned the screen during the drag): if the
        # pointer ends the drag on a boundary it stays SplitH, anywhere else let Qt/parent resolve the cursor.
        if self._hit_boundary(x) is not None:
            self.setCursor(Qt.CursorShape.SplitHCursor)
        else:
            self.unsetCursor()
        self.split_changed.emit(pair[0], pair[1])

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt API
        x = float(event.position().x())
        if self._drag is None:
            if self._hit_boundary(x) is not None:
                self.setCursor(Qt.CursorShape.SplitHCursor)
            else:
                self.unsetCursor()
            super().mouseMoveEvent(event)
            return
        if not (event.buttons() & Qt.MouseButton.LeftButton):
            # Lost release (see `eventFilter`): finish the drag instead of dragging on buttonless hover.
            self._split_drag_end(x)
            return
        self._split_drag_to(x)
        event.accept()

    def leaveEvent(self, event) -> None:  # noqa: N802 - Qt API
        # The hover SplitH is this widget's own cursor; clear it on the way out so it cannot stick after
        # a fast diagonal exit that never delivered a miss move inside the band. (During a drag the
        # app-wide override owns the cursor, so there is nothing to clear here.)
        if self._drag is None:
            self.unsetCursor()
        super().leaveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - Qt API
        if self._drag is None:
            super().mouseReleaseEvent(event)
            return
        self._split_drag_end(float(event.position().x()))
        event.accept()

    def heightHint(self) -> int:
        """The band's height: the captions' line, or the action's own height when that is taller."""
        line = 0
        label = self._captions[QUEUE_CAPTION_EXPORTS]
        try:
            line = label.fontMetrics().lineSpacing() + 2 * self._metrics.inset
        except Exception:  # pragma: no cover
            line = self._metrics.height
        action = 0
        if self._action is not None:
            # The action's own height, not its hint: the pin is built with the shared control height, and a hint is
            # allowed to be taller than the button the layout will actually get.
            action = max(self._action.height(), self._action.minimumHeight())
        return max(line, action, self._metrics.inset * 2)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._place()

    def _place(self) -> None:
        height = max(1, self.height())
        # The ROWS live in a body that keeps the scrollbar's strip clear on its right; the band spans the table, so it
        # must give up the same strip or every caption sits that many pixels right of its own column (user's report,
        # 2026-12-09).
        width = self._band_width()
        # Memo: the table re-asks for a place on every body resize/scroll (see
        # `relayout`), and a layout pass resizes the band BEFORE the rows take
        # their new width - so the key, not the call count, decides. Measured
        # 2026-12-13: at the band's resize event `_band_width()` still read the
        # pre-resize row width, and nothing placed the captions again after.
        key = (width, height, self._split, float(getattr(self, "_row_span", 0)),
               self._captions_visible, id(self._metrics))
        if key == self._placed_key:
            return
        self._placed_key = key
        columns = queue_row_columns(width, height, self._metrics, self._split[0], self._split[1])
        # The rows are placed `_row_span` px inside the body, so every caption moves with them - the band itself keeps
        # the plate's width (the bar's strip stays on the plate's edge).
        shift = float(getattr(self, "_row_span", 0))
        exported = self._captions[QUEUE_CAPTION_EXPORTS]
        self._place_label(exported, columns.title.translated(shift, 0))
        # The caption names the whole properties COLUMN: in the path-only band [path_min, props_min) the props
        # rect is empty while the path still shows, and the caption used to vanish with the line (measured
        # 2026-12-13) - place it over the path rect there instead.
        props_caption = columns.props if not columns.props.isEmpty() else columns.path
        self._place_label(self._captions[QUEUE_CAPTION_PROPERTIES], props_caption.translated(shift, 0))
        status = columns.status
        badge_right = columns.badge.right() if not columns.badge.isEmpty() else status.right()
        self._place_label(self._captions[QUEUE_CAPTION_STATUS],
                          QRectF(status.x() + shift, 0, max(0.0, badge_right - status.x()), height))
        if self._action is not None:
            width = self._action.width() or self._action.sizeHint().width()
            width = max(width, self._action.sizeHint().width())
            self._action.setFixedWidth(width)
            band = columns.menu
            x = (max(int(band.right()) - width, 0) + int(getattr(self, "_row_span", 0))
                 if not band.isEmpty() else max(self.width() - width, 0))
            self._action.move(x, max(0, (height - self._action.height()) // 2))

    def _place_label(self, label, rect: QRectF) -> None:
        if rect.isEmpty() or not self._captions_visible:
            label.setGeometry(0, 0, 0, 0)
            return
        label.setGeometry(QRect(int(rect.x()), 0, max(0, int(rect.width())), self.height()))

    def _translate(self, key: str) -> str:
        from ...text import i18n

        return i18n.translate(key, self._language)
