"""`ListView` - the Qt-free adapter from the queue store's rows to a `QListWidget`-shaped surface.

`RenderQueue` owns data only. It publishes changes through ONE hook, and this class is the
lowest-level implementation of that hook for a plain list surface (the offscreen test double,
or a legacy caller that still hands the store a list). It names no Qt type and imports nothing
from PySide6, so `RenderQueue` can keep working under an interpreter that has no widgets.

The GUI-side hook the app uses is `QueueView` (`queue_view.py`), which wraps this adapter and
adds the two things the app needs: execution on the GUI thread and the page's `refreshQueueRows`.

Protocol (`RenderQueue` only calls these):

``apply(names, selection=None, current=None)``  replace the rows, restore the selection;
``selected_rows()``                             the current selection, ascending;
``select(index)``                               make one row current (the follow-the-task move);
``list_widget()``                               the underlying list surface (the row source binds it).
"""

from __future__ import annotations


class ListView:
    """Apply the store's rows/selection to a `QListWidget`-shaped object, without knowing it is Qt."""

    def __init__(self, table) -> None:
        self._table = table
        self._names: list[str] | None = None

    # -- the store's protocol ------------------------------------------------------------------------

    def list_widget(self):
        """The object the row source binds as the model's own list."""
        return self._table

    def selected_rows(self) -> list[int]:
        """The list's own selection, ascending. A double without the call answers empty."""
        reader = getattr(self._table, "selectedRows", None)
        if not callable(reader):
            return []
        try:
            return sorted({int(row) for row in reader()})
        except Exception:            # pragma: no cover - a list double that cannot answer
            return []

    def apply(self, names, selection=None, current=None) -> None:
        """Write the store's names, then restore a selection the caller already decided.

        This mirrors the store's old ``_refresh``: replace the rows, and only when the selection is
        non-empty move the current row and re-select it (a cleared selection leaves the current row
        wherever the list put it, which is what the old call did). ``selection=None`` means "keep the
        list's own selection" - the set the caller had before the write.
        """
        names = [str(name) for name in (names or ())]
        changed = names != self._names
        if selection is None and not changed:
            # A status-only write (`update_progress`, `mark_*`, `take_next_pending`): the names did not move, so
            # rebuilding the rows here would reset the list's cursor on every 100 ms tick. The page's refresh restates
            # the rows from the model instead.
            return
        if selection is None:
            selection = self.selected_rows()
        if changed:
            self._set_names(names)
            self._names = list(names)
        valid = sorted({int(row) for row in selection if 0 <= int(row) < len(names)})
        if valid:
            target = valid[0] if current is None else int(current)
            if not 0 <= target < len(names):
                target = valid[0]
            self._set_current(target)
            self._set_selected(valid)

    def select(self, index: int) -> int | None:
        """Make `index` the current row; answer it when the move was real, None when it already was.

        A re-selection of the current row would re-emit `currentRowChanged`, and the queue pane
        answers that by seeking - so an unchanged row is a no-op here too.
        """
        index = int(index)
        if self._current() == index:
            return None
        if not self._set_current(index):
            return None
        return index

    # -- the list surface ----------------------------------------------------------------------------

    def _current(self) -> int:
        reader = getattr(self._table, "currentRow", None)
        if not callable(reader):
            return -1
        try:
            return int(reader())
        except Exception:            # pragma: no cover - a double without a usable cursor
            return -1

    def _set_names(self, names: list[str]) -> None:
        for name in ("setItems", "set_names"):
            setter = getattr(self._table, name, None)
            if callable(setter):
                setter(names)
                return
        clearer = getattr(self._table, "clear", None)
        if callable(clearer):
            clearer()
        adder = getattr(self._table, "addItems", None)
        if callable(adder):
            adder(names)
            return
        adder = getattr(self._table, "addItem", None)
        if callable(adder):
            for name in names:
                adder(name)

    def _set_current(self, index: int) -> bool:
        setter = getattr(self._table, "setCurrentRow", None)
        if not callable(setter):
            return False
        try:
            setter(int(index))
            return True
        except Exception:            # pragma: no cover - a double that refuses the move
            return False

    def _set_selected(self, rows) -> None:
        setter = getattr(self._table, "setSelectedRows", None)
        if not callable(setter):
            return
        try:
            setter(list(rows))
        except Exception:            # pragma: no cover - a double without selection
            pass
