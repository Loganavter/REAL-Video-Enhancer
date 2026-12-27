"""Model adapter, legacy row painter and tooltip provider for the queue table."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Callable

from PySide6.QtCore import QPoint, QRectF, Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QWidget

from ....render_jobs import percentage, state_text

# =====================================================================================================================
# the painter pair: the tab's rows (unchanged) and the handle on the model both views share
# =====================================================================================================================


def _reveal_folder(directory: str) -> None:
    """Open `directory` in the platform's file manager - the app's one opener, behind a replaceable hook."""
    from ....Util import open_folder

    open_folder(directory)


def _show_tooltip(widget: QWidget, global_pos, text: str) -> None:
    """Show ONE region's tooltip at `global_pos` (module function, so a test can replace the popup).

    Goes through the toolkit's `PathTooltip` bubble like every other tooltip in the app (same offset, same themed
    plate, same hide-on-move rule); native `QToolTip.showText` had its own OS offset and square look.
    """
    from sli_ui_toolkit.ui.widgets.atomic.tooltips import PathTooltip

    PathTooltip.get_instance().show_tooltip(global_pos, text)


@dataclass(frozen=True)
class QueueRowSource:
    """The glue's one handle on the queue: the model the painter paints, handed to the card as well.

    The card used to be a second `TextListWidget` fed by the SAME painter factory. Rows are toolkit Buttons now, so
    the card needs the model itself rather than a paint function - and re-reading the tab's painted text would be a
    second source of truth. `QueueRowPainter.source` carries exactly the queue the painter draws from, so
    `installQueueRows` (which already builds one painter and gives it to both views) wires both without a second
    entry point.
    """

    queue: Any

    def jobs(self) -> list[Any]:
        queue = self.queue
        if queue is None:
            return []
        try:
            return list(queue.getQueue())
        except Exception:  # pragma: no cover - a model double without the accessor
            return []

    def current_task_state(self):
        """The state the run card describes - the task in flight, else the one that finished last.

        The page's card is a READER of the queue's one task state (defect 3/10): it asks the model here instead of
        having the tick hand it a second, differently rounded set of numbers. ``None`` when the model cannot answer
        (a double, an empty queue), and the card then paints what the tick handed it.
        """
        queue = self.queue
        getter = getattr(queue, "current_task_state", None)
        if not callable(getter):
            return None
        try:
            return getter()
        except Exception:  # pragma: no cover - a model double that raises
            return None

    def selected(self) -> set[int]:
        queue = self.queue
        if queue is None:
            return set()
        try:
            return {int(row) for row in queue.selectedRows()}
        except Exception:  # pragma: no cover
            return set()

    def row_path(self, row: int) -> str:
        """The file a row stands for, as the row itself names it (`inputFile`), or ``""``.

        One reader for the queued file, so the folder reveal and anything else that needs the path do not each grow
        their own idea of which attribute holds it.
        """
        jobs = self.jobs()
        try:
            index = int(row)
        except (TypeError, ValueError):
            return ""
        if not 0 <= index < len(jobs):
            return ""
        return str(getattr(jobs[index], "inputFile", "") or "")

    def open_folder(self, row: int) -> bool:
        """Reveal the row's own file in the file manager; answer whether a folder was opened.

        The folder glyph is the row's second sub-control. It opens the DIRECTORY of the queued file - the path the row
        prints under its properties - and it is a no-op when there is no path or the directory is gone (a queued file on
        a disconnected drive must not launch a file manager at a path that does not exist).

        The platform call is `_reveal_folder`, which defers to `Util.open_folder` - the app's one opener
        (`ProcessTab.openOutputFolderInExplorer` had its own copy of the same three-way branch). It is behind a module
        function because `Util` drags the runtime's optional imports (`requests`, `psutil`, `cpuinfo`, `distro`) and this
        module is imported by widget tests that stub only some of them: a test replaces `_reveal_folder`, the app calls
        the real one.
        """
        path = self.row_path(row)
        if not path:
            return False
        directory = os.path.dirname(path)
        if not directory or not os.path.isdir(directory):
            return False
        _reveal_folder(directory)
        return True

    def list_widget(self):
        queue = self.queue
        getter = getattr(queue, "list_widget", None)
        if callable(getter):
            try:
                widget = getter()
            except Exception:        # pragma: no cover - a queue double without a usable view
                widget = None
            if widget is not None:
                return widget
        return getattr(queue, "qlistwidget", None)

    def select(self, row: int, *, toggle: bool = False, modifiers=None) -> None:
        """Select `row` in the MODEL's own list, which is what every context-menu action reads.

        The list is a `RenderQueueTable`, whose `select()` takes the modifiers of the press that caused it (Ctrl
        toggles, Shift extends). A bare `QListWidget`-shaped double only has `setCurrentRow`, which is the same thing
        for a single click - so the fallback stays.

        `toggle` is a plain press on the row's OWN area in the compact card ((measured 2026-12-07)
        клик по выделенной карточке queue - убирал выделение"*): the row that is ALREADY the only selected one is
        cleared instead of re-selected. It is off by default on purpose - `open_menu` selects the row its menu acts on
        through this same call, and clearing there would remove the menu's own subject; the Render Queue tab never
        passes it either, because its extended selection keeps plain/Ctrl/Shift.

        `modifiers` are the press's own. They used to be DROPPED here, so a Shift press on the compact card reached the
        tab's list as a plain click and the range depended on whatever modifiers the tab's last press carried - "shift
        sometimes extends, sometimes collapses" (user's report, 2026-12-09).
        """
        try:
            index = int(row)
        except (TypeError, ValueError):
            return
        if toggle and self.selected() == {index}:
            self.clear_selection()
            return
        widget = self.list_widget()
        if widget is None:
            return
        selector = getattr(widget, "select", None)
        try:
            if callable(selector):
                try:
                    selector(index, modifiers=modifiers)
                except TypeError:      # a list double whose select() takes only the index
                    selector(index)
            else:
                widget.setCurrentRow(index)
        except Exception:  # pragma: no cover - a list double without selection
            pass

    def move_rows(self, rows, target: int) -> bool:
        """Move a dragged block to the slot the line showed; `False` when the model refuses (a locked queue).

        The model owns the order, so the gesture goes through it exactly like the menu's Move Up/Down does - the view
        never reorders its own names.
        """
        queue = self.queue
        mover = getattr(queue, "move_rows_to", None)
        if not callable(mover):
            return False
        try:
            return bool(mover(rows, int(target)))
        except Exception:  # pragma: no cover - a model double without the call
            return False

    def clear_selection(self) -> None:
        """Clear the MODEL's selection AND its cursor: nothing stays "current" for the pane to follow.

        `setCurrentRow(-1)` is the list's own "nothing is current": it empties the selection and announces
        `currentRowChanged(-1)`, which `QueuePane.on_row_changed` reads as "no row" (it keeps the picture instead of
        seeking a row that is no longer selected). `clearSelection()` alone would leave the model's `_current` on the
        row that was just cleared - the stale cursor this call exists to avoid. A list double without `setCurrentRow`
        falls back to `clearSelection()`, the most such a double can answer.
        """
        widget = self.list_widget()
        if widget is None:
            return
        mover = getattr(widget, "setCurrentRow", None)
        try:
            if callable(mover):
                mover(-1)
                return
            clearer = getattr(widget, "clearSelection", None)
            if callable(clearer):
                clearer()
        except Exception:  # pragma: no cover - a list double without selection
            pass

    def set_selected(self, rows) -> None:
        """Set the MODEL's selection to exactly `rows` - the marquee band's commit path for a bound card.

        A click goes through `select` above, but a band drag computes a SET, and on the card the selection
        lives in the model (the tab's list), not in the card's local `_selected`: without this the band
        selected rows nowhere the plates or the preview could see (2026-12-13). `setSelectedRows` is the
        list's own API; a double without it falls back to clearing + `select`ing the first row.
        """
        widget = self.list_widget()
        if widget is None:
            return
        wanted = sorted({int(row) for row in rows})
        setter = getattr(widget, "setSelectedRows", None)
        try:
            if callable(setter):
                setter(wanted)
            elif wanted:
                self.select(wanted[0])
        except Exception:  # pragma: no cover - a list double without selection
            pass

    def open_menu(self, row: int, anchor: QWidget, point=None) -> None:
        """Ask the tab's list for its context menu AT this row: one menu implementation, not a second one.

        The card does not know the queue menu (that is `ProcessTab.installQueueMenu`'s); it selects the row and emits
        the list's own `customContextMenuRequested` at the point the list would have reported, so the existing handler
        builds the existing menu at the same screen position - and every entry applies to the row the card picked.

        `point` is the press, in the ANCHOR's own coordinates. It matters: the menu opens from this point, so an anchor
        that says "the row's centre" opened the menu from the middle of the 500 px column - inside it, never over the
        preview (measured live 2026-12-02: a click on the row's "..." at global 572,136 emitted 356,135, and the menu
        landed at 358,137). The row passes the pressed REGION's centre; a caller with no point (a synthetic open) keeps
        the row's centre, which is the answer it always had.
        """
        # Opening the menu changes NOTHING about the model: no selection, no current row. The menu is addressed to
        # THIS row through the host-written `_last_queue_menu_row` below; the host's actions read that subject, while
        # the selection/current-row stay exactly where the person left them (the preview still follows the cursor).
        widget = self.list_widget()
        if widget is None:
            return
        try:
            # The HOST needs to know WHICH row's "..." asked: a second press on the same one must close the menu it
            # opened, not open a second one (measured 2026-12-04).
            widget._last_queue_menu_row = int(row)
            # AND WHICH WIDGET asked. The emit happens on the MODEL's list even when the press landed on the compact
            # card's row (`self.list_widget()` is the model's list for both hosts), so the row index alone names the
            # TAB's row - and the press guard then looked for the press inside a rect the user never touched: a second
            # click on the CARD's "..." could not close its menu (measured 2026-12-07). The anchor is the row that
            # asked; the sibling app keys its context menu by source widget for the same reason.
            widget._last_queue_menu_anchor = anchor
        except Exception:  # pragma: no cover - a list double without attribute writes
            pass
        try:
            if point is None:
                point = anchor.rect().center()
            global_point = anchor.mapToGlobal(QPoint(int(point.x()), int(point.y())))
            widget.customContextMenuRequested.emit(widget.mapFromGlobal(global_point))
        except Exception:  # pragma: no cover - a list double without the signal
            pass
        # The asking host's plates read the model, and this sync arrives without currentRowChanged (the
        # signal a mirrored card rides for foreign restates) - restate the asking table itself, as the
        # band commit does, or its row keeps painting the pre-menu selection.
        owner = getattr(anchor, "_key_owner", None)
        body = getattr(owner, "_body", None) if owner is not None and owner is not widget else None
        if body is not None:
            try:
                body.restate()
            except Exception:  # pragma: no cover - a host double without a body
                pass


class QueueRowPainter:
    """The tab's row painter (a `TextListWidget` callback) that also carries the model it paints.

    Called exactly like the plain function it replaced - `paint(painter, index, rect, metrics, text, selected,
    hovered)` - so the list's contract does not move; `source` is the extra the card binds to.
    """

    def __init__(self, queue: Any):
        self.source = QueueRowSource(queue)

    def __call__(self, painter, index: int, rect: QRectF, metrics, text: str, selected: bool,
                 hovered: bool) -> None:
        from sli_ui_toolkit.theme import ThemeManager

        manager = ThemeManager.get_instance()

        def token(name: str, fallback: str) -> QColor:
            try:
                colour = QColor(manager.get_color(name))
            except Exception:
                colour = QColor()
            return colour if colour.isValid() else QColor(fallback)

        jobs = self.source.jobs()
        state = getattr(jobs[index], "state", None) if 0 <= index < len(jobs) else None
        text_colour = token("dialog.text", "#ffffff")
        painter.setPen(text_colour)

        trailing = ""
        if state is not None and state.status in ("rendering", "done", "failed"):
            trailing = f"{percentage(state)}%"
        trailing_width = 0
        if trailing:
            trailing_width = metrics.horizontalAdvance(trailing) + 8
            painter.drawText(
                QRectF(rect.x() + rect.width() - trailing_width, rect.y(), trailing_width, rect.height()),
                int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter),
                trailing,
            )
        bar_room = max(0.0, rect.width() - trailing_width)
        painter.drawText(
            QRectF(rect.x(), rect.y(), bar_room, rect.height()),
            int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
            metrics.elidedText(text, Qt.TextElideMode.ElideMiddle, int(bar_room)),
        )

        if state is None or state.status == "pending":
            return
        fraction = 1.0 if state.status == "done" else max(0.0, min(1.0, float(state.progress or 0.0)))
        thickness = 2
        track = QRectF(rect.x(), rect.y() + rect.height() - thickness, rect.width(), thickness)
        painter.fillRect(track, token("input.border.thin", "#2d3138"))
        if fraction > 0.0:
            accent = token("accent", "#0078d4")
            if state.status == "failed":
                accent = token("BrightText", "#ff0000")
            painter.fillRect(QRectF(track.x(), track.y(), track.width() * fraction, thickness), accent)


def queue_row_painter(queue) -> QueueRowPainter:
    """The tab's row painter, and (through `source`) the model handle the compact card binds to.

    `TextListWidget` row painters stay QUIET widgets painting from the model on `update()`, which is why the tab keeps
    this one: it is called from the render thread too, and a painter that only reads the model is safe there.
    """
    return QueueRowPainter(queue)


def queue_tooltip(queue, *, tr: Callable[[str], str] | None = None,
                  trf: Callable[..., str] | None = None):
    """A `TextListWidget` tooltip provider: the job's state line for the row under the cursor.

    The provider resolves the catalogue on every call: with no explicit translator it uses the app's i18n seam in the
    language currently in force, so an en -> ru -> en switch changes and restores the row's hover line.
    """

    def tip(index: int) -> str:
        jobs = queue.getQueue()
        if not 0 <= int(index) < len(jobs):
            return ""
        translate = tr
        translate_template = trf
        if translate is None or translate_template is None:
            from ...text import i18n

            if translate is None:
                translate = i18n.translate
            if translate_template is None:
                translate_template = i18n.trf
        return state_text(getattr(jobs[int(index)], "state", None), tr=translate, trf=translate_template)

    return tip
