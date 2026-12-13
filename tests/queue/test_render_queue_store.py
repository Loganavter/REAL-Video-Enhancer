"""Q1: `RenderQueue` is a store without a widget, and `QueueView` is the one GUI hook.

Measured 2026-12-12: the model owned the tab's `TextListWidget` and wrote it INSIDE its thread lock
(`RenderQueue.add`/`add_many`/`clear`), and its own docstring said the lock had to be re-entrant
because a Qt signal fired by that widget call ran on the same thread and asked the queue for its
rows again. Page code therefore ran under the model's lock, and a consumer without a window could
not use the queue's API at all.

worked_sibling: `RenderJobController` (`src/jobs/render_job.py`) - a model with no widget, an
injected host and callbacks out. This file holds `RenderQueue` to the same shape.

discriminator: build `RenderQueue()` with no widget and call `add` (and every other mutation).
Before Q1 the constructor required the list and the write raised without it; after Q1 the store
answers, and the rows reach a table only through `QueueView`/`ListView`.

What this file pins:

* the store builds and runs every mutation with no widget at all;
* a table's names follow `add`, `remove`, `move`, `clear`, `take_next_pending` and `mark_*` through
  the ONE hook (a `QueueView` with a refresh spy), and a render-thread write is queued to the GUI
  thread rather than touching the table from the worker;
* `RenderQueue` imports no Qt widget;
* its thread lock is a plain `threading.Lock`, not the re-entrant one the widget signal forced.
"""

from __future__ import annotations

import ast
import inspect
import threading
from pathlib import Path

import pytest

from src.ui.render.RenderQueue import RenderQueue


class _Job:
    """One queued row at exactly the attribute surface the store reads."""

    def __init__(self, name: str) -> None:
        self.inputFile = name
        self.outputPath = f"/out/{name}"
        self.videoFrameCount = 120
        self.videoFps = 24
        self.state = None


class _View:
    """The store's view protocol without Qt: names, selection and the follow-the-task cursor."""

    def __init__(self) -> None:
        self.names: list[str] = []
        self.selected: list[int] = []
        self.current = -1
        self.applied = 0

    def apply(self, names, selection=None, current=None) -> None:
        self.names = list(names)
        self.applied += 1
        if selection is not None:
            self.selected = [int(row) for row in selection]
        if current is not None:
            self.current = int(current)

    def selected_rows(self) -> list[int]:
        return list(self.selected)

    def select(self, index: int) -> int | None:
        index = int(index)
        if self.current == index:
            return None
        self.current = index
        return index


class _Table:
    """A `QListWidget`-shaped surface with no Qt: the names, the selection and a repaint counter."""

    def __init__(self) -> None:
        self.items: list[str] = []
        self.selected: set[int] = set()
        self.current = -1
        self.batches = 0

    def setItems(self, items) -> None:  # noqa: N802 - the QListWidget spelling
        self.items = [str(item) for item in items]
        self.selected.clear()
        self.current = -1
        self.batches += 1

    def selectedRows(self) -> list[int]:  # noqa: N802
        return sorted(self.selected)

    def setSelectedRows(self, rows) -> None:  # noqa: N802
        self.selected = {int(row) for row in rows}

    def setCurrentRow(self, index: int) -> None:  # noqa: N802
        self.current = int(index)
        if self.current >= 0:
            self.selected = {self.current}

    def currentRow(self) -> int:  # noqa: N802
        return self.current


# --- 1. the store builds and runs with no widget ----------------------------------------------------


def test_the_store_builds_without_a_widget_and_answers_every_mutation():
    """The discriminator: no list, no window - and the whole API still answers."""
    queue = RenderQueue()
    first, second = _Job("first.mkv"), _Job("second.mkv")

    queue.add(first)
    queue.add_many([second])
    queue.addToStart(_Job("top.mkv"))
    assert [job.inputFile for job in queue.getQueue()] == ["top.mkv", "first.mkv", "second.mkv"]
    assert queue.inputNameList == ["top.mkv", "first.mkv", "second.mkv"]
    assert queue.selectedRows() == [], "a store with no view has no selection to report"

    taken = queue.take_next_pending()
    assert taken is not None and taken.state.status == "rendering"
    queue.update_progress(taken, 0.5, fps=30.0, eta_seconds=12.0)
    assert taken.state.fps == 30.0 and taken.state.eta_seconds == 12.0
    queue.mark_finished(taken, ok=True)
    assert taken.state.status == "done"

    queue.set_locked(True)
    assert queue.is_locked() is True and queue.moveSelected("down") is False
    queue.set_locked(False)

    queue.clear()
    assert queue.getQueue() == [] and queue.inputNameList == []


def test_every_selection_mutation_runs_through_the_view_without_a_widget():
    """The menu's mutations read the selection from the view and publish the new rows back to it."""
    view = _View()
    queue = RenderQueue(view)
    for name in ("a.mkv", "b.mkv", "c.mkv"):
        queue.add(_Job(name))
    assert view.names == ["a.mkv", "b.mkv", "c.mkv"]

    view.selected = [1, 2]
    assert queue.moveSelected("up") is True
    assert view.names == ["b.mkv", "c.mkv", "a.mkv"], "the moved block did not reach the view"
    assert view.selected == [0, 1]

    view.selected = [1]
    assert queue.removeSelected() == 1
    assert view.names == ["b.mkv", "a.mkv"]

    view.selected = [0]
    queue.mark_rendering(queue.getQueue()[0])
    assert queue.cancel_selected() == 1
    view.selected = [0]
    assert queue.requeue_selected() == 1

    queue.clear()
    assert view.names == [] and view.selected == []


def test_a_followed_task_moves_the_view_without_the_store_touching_a_widget():
    view = _View()
    queue = RenderQueue(view)
    queue.add(_Job("a.mkv"))
    queue.take_next_pending()

    assert queue.follow_current_task() == 0
    assert view.current == 0
    assert queue.follow_current_task() is None, "the same task must not be re-selected (the pane would seek)"


# --- 2. the ONE hook: names and selection reach the table -------------------------------------------


def _wired(qapp):
    """A store + a `QueueView` + a table-shaped surface and a repaint spy."""
    from src.ui.queue.queue_view import QueueView

    table = _Table()
    refreshes: list[int] = []
    queue = RenderQueue()
    view = QueueView(table, refresh=lambda: refreshes.append(1), names=queue.get_names)
    queue.set_view(view)
    return queue, table, view, refreshes


def test_add_remove_move_and_clear_reach_the_table_through_one_hook(qapp):
    queue, table, _view, refreshes = _wired(qapp)

    queue.add(_Job("a.mkv"))
    queue.add_many([_Job("b.mkv"), _Job("c.mkv")])
    assert table.items == ["a.mkv", "b.mkv", "c.mkv"]
    assert refreshes, "the view never asked the page to repaint"
    adds = len(refreshes)

    table.selected = {1, 2}
    assert queue.moveSelected("up") is True
    assert table.items == ["b.mkv", "c.mkv", "a.mkv"]
    assert len(refreshes) > adds, "a move did not reach the one hook"

    table.selected = {1}
    assert queue.removeSelected() == 1
    assert table.items == ["b.mkv", "a.mkv"]

    queue.clear()
    assert table.items == []


def test_a_render_thread_write_is_queued_to_the_gui_thread_not_written_from_the_worker(qapp):
    """The hook is thread-aware: `take_next_pending` on the worker publishes, the GUI applies."""
    queue, table, _view, refreshes = _wired(qapp)
    queue.add(_Job("a.mkv"))
    before = len(refreshes)

    errors: list[BaseException] = []

    def take():
        try:
            queue.take_next_pending()
        except BaseException as exc:   # pragma: no cover - a raise is the failure this test asserts against
            errors.append(exc)

    worker = threading.Thread(target=take)
    worker.start()
    worker.join(5)
    assert not errors, errors
    assert len(refreshes) == before, "the worker wrote the table instead of queueing the payload"

    qapp.processEvents()
    assert len(refreshes) > before, "the queued payload never reached the GUI hook"


def test_mark_and_progress_writes_repaint_through_the_same_hook(qapp):
    queue, table, _view, refreshes = _wired(qapp)
    queue.add(_Job("a.mkv"))
    job = queue.getQueue()[0]

    before = len(refreshes)
    queue.mark_rendering(job)
    assert len(refreshes) > before, "mark_rendering did not repaint"

    before = len(refreshes)
    queue.update_progress(job, 0.4, fps=24.0)
    assert len(refreshes) > before, "update_progress did not repaint"
    assert job.state.progress == pytest.approx(0.4)
    assert table.current == 0 and table.batches == 1, (
        "a status-only write rebuilt the rows (it must only ask for a refresh)")

    before = len(refreshes)
    queue.mark_finished(job, ok=True)
    assert len(refreshes) > before, "mark_finished did not repaint"
    assert table.items == ["a.mkv"], "a status write must not rebuild the names"


def test_a_queued_worker_payload_does_not_drop_a_row_added_before_it_runs(qapp):
    """The queued slot applies the store's LATEST names, not the snapshot the worker took.

    Sequence measured after the split: the render thread snapshots `[a]` and emits; the GUI adds `b` (its
    synchronous apply shows `[a, b]`); the queued slot then runs. Applying the snapshot would rebuild the table
    as `[a]` and drop `b` until the next full write. The view reads `RenderQueue.get_names()` in the slot.
    """
    queue, table, _view, _refreshes = _wired(qapp)
    queue.add(_Job("a.mkv"))
    job = queue.getQueue()[0]

    worker = threading.Thread(target=lambda: queue.mark_finished(job, ok=True))
    worker.start()
    worker.join(5)

    queue.add(_Job("b.mkv"))
    assert table.items == ["a.mkv", "b.mkv"]

    qapp.processEvents()
    assert table.items == ["a.mkv", "b.mkv"], "a stale worker payload rebuilt the table without the new row"


# --- 3. the model is Qt-free and its lock is plain --------------------------------------------------


def test_render_queue_imports_no_qt_widget():
    """The store must stay importable (and usable) where no widget toolkit exists."""
    source = Path(inspect.getfile(RenderQueue)).read_text(encoding="utf-8")
    tree = ast.parse(source)
    offenders = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if module.startswith("PySide6") or module.startswith("sli_ui_toolkit"):
                offenders.append(module)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith(("PySide6", "sli_ui_toolkit")):
                    offenders.append(alias.name)
    assert offenders == [], f"RenderQueue imports a widget toolkit: {offenders}"


def test_the_thread_lock_is_not_reentrant():
    """Re-entrancy existed only for the widget signal; with the widget gone a plain Lock is the contract."""
    queue = RenderQueue()
    assert type(queue._lock).__name__ == "lock"
    assert not isinstance(queue._lock, type(threading.RLock()))
    assert not hasattr(queue._lock, "_is_owned"), "an RLock exposes _is_owned; a plain Lock does not"


# --- 4. row_for_input: the resolved-path identity index ----------------------------------------------
#
# The page's 100 ms tick asked "which row is this file" several times per tick, and each answer used to walk
# the whole queue resolving every row's path (measured 2026-12-13: the frozen window's stack samples all sat
# in that walk, over NTFS-FUSE inputs). The index resolves each row once, at build time; these pin its answers
# and its invalidation, because a stale index would hand one row's status to another file - the exact
# content-identity failure the scan existed to prevent.


def _indexed_queue(tmp_path, names=("a.mov", "b.mov", "c.mov")):
    queue = RenderQueue()
    rows = []
    for name in names:
        target = tmp_path / name
        target.touch()
        job = _Job(str(target))
        queue.add(job)
        rows.append(job)
    return queue, rows


def test_row_for_input_finds_by_resolved_path(tmp_path):
    """The same file under a symlink alias is the same row - resolution, not string equality."""
    queue, rows = _indexed_queue(tmp_path)
    alias = tmp_path / "alias.mov"
    alias.symlink_to(tmp_path / "b.mov")
    assert queue.row_for_input(str(alias)) is rows[1]
    assert queue.row_for_input(str(tmp_path / "b.mov")) is rows[1]
    assert queue.row_for_input(str(tmp_path / "missing.mov")) is None
    assert queue.row_for_input("") is None


def test_row_for_input_first_duplicate_wins(tmp_path):
    """Two rows for one file: the first queued answers, as the linear scan always answered."""
    queue = RenderQueue()
    first, second = _Job(str(tmp_path / "a.mov")), _Job(str(tmp_path / "a.mov"))
    queue.add(first)
    queue.add(second)
    assert queue.row_for_input(str(tmp_path / "a.mov")) is first


def test_row_for_input_forgets_removed_and_cleared_rows(tmp_path):
    """Membership changes invalidate: a removed row must not answer for its file from beyond the queue."""
    view = _View()
    queue = RenderQueue(view)
    jobs = [_Job(str(tmp_path / name)) for name in ("a.mov", "b.mov")]
    queue.add_many(jobs)
    assert queue.row_for_input(str(tmp_path / "a.mov")) is jobs[0]
    view.selected = [0]
    assert queue.removeSelected() == 1
    assert queue.row_for_input(str(tmp_path / "a.mov")) is None
    queue.clear()
    assert queue.row_for_input(str(tmp_path / "b.mov")) is None


def test_row_for_input_reorder_changes_the_winning_duplicate(tmp_path):
    """Order is part of identity when two rows share a file: moving the block moves the answer with it."""
    view = _View()
    queue = RenderQueue(view)
    first, second = _Job(str(tmp_path / "a.mov")), _Job(str(tmp_path / "a.mov"))
    queue.add_many([first, second])
    assert queue.row_for_input(str(tmp_path / "a.mov")) is first
    view.selected = [0]
    assert queue.moveSelected("down") is True
    assert queue.row_for_input(str(tmp_path / "a.mov")) is second
