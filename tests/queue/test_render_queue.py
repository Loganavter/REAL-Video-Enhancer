"""`RenderQueue` behaviour: selection, block moves, and the render lock.

The queue page lost its three buttons (2026-11-22): actions come from the right-click menu and apply to the whole
selection, so the model has to remove and reorder several rows at once and keep the three parallel lists (options,
names, visible rows) in step. It also must refuse those mutations while a render walks the queue - but stay usable for
scrolling, which is why the lock is here and not `setEnabled(False)` on the page.

The widget is stubbed at exactly the compat surface the manager calls, so this runs on the portable interpreter without
PySide6; the real selection gestures are covered by the toolkit's own list tests.

The render lock (2026-11-26): a running pass takes its rows by status from the live list, so `add` is allowed to append
while it runs - that is how the queue is topped up during a job. Remove/reorder still refuse, because they move rows the
pass may already be holding.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.ui.render.RenderQueue import RenderQueue, batch_add_message


class _Rows:
    """The `QListWidget`-shaped surface `RenderQueue` uses, without any Qt."""

    def __init__(self) -> None:
        self.items: list[str] = []
        self.selected: set[int] = set()
        self.current = -1

    def addItem(self, text: str) -> None:
        self.items.append(text)

    def insertItem(self, index: int, text: str) -> None:
        self.items.insert(index, text)

    def clear(self) -> None:
        self.items.clear()
        self.selected.clear()
        self.current = -1

    def setItems(self, items) -> None:
        self.items = list(items)
        self.selected.clear()
        self.current = -1

    def selectedRows(self) -> list[int]:
        return sorted(self.selected)

    def setSelectedRows(self, rows) -> None:
        self.selected = {int(row) for row in rows}

    def setCurrentRow(self, index: int) -> None:
        self.current = int(index)

    def currentRow(self) -> int:
        return self.current


def _option(name: str):
    return SimpleNamespace(inputFile=name)


def _queue(*names: str) -> tuple[RenderQueue, _Rows]:
    rows = _Rows()
    queue = RenderQueue(rows)
    for name in names:
        queue.add(_option(name))
    return queue, rows


def test_removing_a_selection_removes_every_row_in_all_three_lists():
    queue, rows = _queue("a", "b", "c", "d")
    rows.setSelectedRows([1, 3])

    assert queue.removeSelected() == 2

    assert [option.inputFile for option in queue.getQueue()] == ["a", "c"]
    assert queue.inputNameList == ["a", "c"]
    assert rows.items == ["a", "c"]


def test_removing_nothing_is_a_no_op():
    queue, rows = _queue("a")
    assert queue.removeSelected() == 0
    assert rows.items == ["a"]


def test_a_selected_block_moves_together():
    queue, rows = _queue("a", "b", "c", "d")
    rows.setSelectedRows([1, 2])

    assert queue.moveSelected("up") is True

    assert [option.inputFile for option in queue.getQueue()] == ["b", "c", "a", "d"]
    assert rows.items == ["b", "c", "a", "d"]
    assert rows.selected == {0, 1}, "the block stays selected after the move"


def test_a_block_at_the_edge_moves_as_far_as_it_can_and_stops():
    queue, rows = _queue("a", "b", "c")
    rows.setSelectedRows([0, 1])
    assert queue.moveSelected("up") is False
    assert rows.items == ["a", "b", "c"]

    rows.setSelectedRows([1, 2])
    assert queue.moveSelected("down") is False


def test_moving_down_keeps_the_selection_on_the_same_items():
    queue, rows = _queue("a", "b", "c", "d")
    rows.setSelectedRows([0])

    assert queue.moveSelected("down") is True

    assert rows.items == ["b", "a", "c", "d"]
    assert [rows.items[row] for row in rows.selected] == ["a"]


def test_mutations_during_a_run_are_seen_by_the_next_take():
    """No render lock: the consumer holds the current row and re-scans by status at each take.

    Removing a pending row mid-run takes it out of the next take; reordering decides what
    comes next; an append lands at the end. None of it moves the row being rendered.
    """
    queue, rows = _queue("a", "b", "c")
    assert queue.take_next_pending().inputFile == "a"  # a pass is running "a" now

    rows.setSelectedRows([2])
    assert queue.moveSelected("up") is True  # c ahead of b
    queue.add(_option("d"))
    assert [job.inputFile for job in queue.pending_jobs()] == ["c", "b", "d"]

    rows.setSelectedRows([2])  # b, still pending (a rendering, c moved ahead of it)
    assert queue.removeSelected() == 1
    assert queue.take_next_pending().inputFile == "c"
    assert queue.take_next_pending().inputFile == "d"


def test_the_rendering_row_cannot_be_moved_but_pending_rows_can():
    """The current task is anchored while its pass runs; the next take is a top-down
    status scan, so moving pending rows decides what comes next and moving the
    rendering row would decide nothing (it is skipped by status at every take)."""
    queue, rows = _queue("a", "b", "c")
    assert queue.take_next_pending().inputFile == "a"

    rows.setSelectedRows([0])
    assert queue.moveSelected("down") is False
    assert queue.move_rows_to([0], 3) is False
    assert [job.inputFile for job in queue.getQueue()] == ["a", "b", "c"]

    rows.setSelectedRows([2])
    assert queue.moveSelected("up") is True
    assert queue.take_next_pending().inputFile == "c"


def test_clear_resets_all_three_lists():
    queue, rows = _queue("a", "b")
    rows.setSelectedRows([0])
    queue.clear()
    assert queue.getQueue() == []
    assert queue.inputNameList == []
    assert rows.items == []


def test_cancel_keeps_the_row_and_requeue_puts_it_back():
    """Cancel STOPS a job; the row stays and can be put back to work (2026-12-03).

    It used to delete a pending row and let a running one end as `done`, so neither could be rendered again - the
    owner's rule is "отмену можно потом вернуть в работу заново".
    """
    queue, rows = _queue("a", "b")
    rows.setSelectedRows([0])
    queue.mark_rendering(queue.getQueue()[0])

    assert queue.cancel_selected() == 1

    state = queue.getQueue()[0].state
    assert state.status == "cancelled", "the cancelled row must not be deleted or marked done"
    assert rows.items == ["a", "b"], "the cancelled row keeps its place in the list"
    assert [job.inputFile for job in queue.pending_jobs()] == ["b"], "a cancelled row is not picked by the pass"

    # The process's own end (a SIGTERM reads as a clean exit) must not overwrite the user's cancel.
    queue.mark_finished(queue.getQueue()[0], ok=True)
    assert queue.getQueue()[0].state.status == "cancelled"

    rows.setSelectedRows([0])
    assert queue.requeue_selected() == 1
    state = queue.getQueue()[0].state
    assert state.status == "pending" and state.progress is None and state.finished_mono is None
    assert [job.inputFile for job in queue.pending_jobs()] == ["a", "b"], "the row is work again"


def test_cancel_refuses_a_finished_row_and_does_not_mark_it_cancelled():
    queue, rows = _queue("a")
    queue.mark_finished(queue.getQueue()[0], ok=True)
    rows.setSelectedRows([0])
    assert queue.cancel_selected() == 0
    assert queue.getQueue()[0].state.status == "done"


def test_requeue_only_takes_cancelled_or_failed_rows():
    queue, rows = _queue("a", "b")
    queue.mark_finished(queue.getQueue()[1], ok=False, error="boom")
    rows.setSelectedRows([0, 1])
    assert queue.requeue_selected() == 1, "a pending row is not 'put back' - it never left"
    assert [getattr(job.state, "status", "pending") for job in queue.getQueue()] == ["pending", "pending"]


# -- the next task never inherits the finished task's 100 % (defect 2, 2026-12-08) -------------------------------

def test_the_next_task_does_not_inherit_the_finished_tasks_hundred_percent():
    """The first paint of a rendering row is ITS OWN progress, not the previous job's finished number.

    The measured sequence: the tick that feeds `update_progress` reads a render-status block that has not moved
    yet, so the first write after a pass takes the next row carries the PREVIOUS job's frame count over this job's
    denominator - `1.0`. The row then painted `100%` until the new backend's first frame arrived.

    Breaks it: the pre-fix model accepted that `1.0` (the state's only guard was `status == "rendering"`), so the
    second task's `percent()` read 1.0 before it had rendered a frame.
    """
    queue, _rows = _queue("first", "second")
    first, second = queue.getQueue()

    queue.mark_rendering(first)
    queue.update_progress(first, 0.5)
    queue.mark_finished(first, ok=True)
    assert first.state.progress == 1.0

    taken = queue.take_next_pending()
    assert taken is second, "the pass must take the second row after the first one finished"
    assert second.state.status == "rendering"
    assert second.state.progress == 0.0, "a taken row starts at zero, on its own clock and its own share"

    # The stale write the GUI tick produces before the new backend publishes a status record.
    queue.update_progress(second, 1.0)

    assert second.state.progress == 0.0, (
        f"the new task inherited the previous job's 100 %: progress={second.state.progress!r}")
    assert second.state.percent() == 0.0, "the queue cell would paint the previous job's percentage"
    assert second.state.status == "rendering", "the stale write must not turn the task terminal either"

    # Its own frames, then a real 100 % while the backend finalises: both land normally.
    queue.update_progress(second, 0.05)
    assert second.state.percent() == 0.05
    queue.update_progress(second, 1.0)
    assert second.state.progress == 1.0, "a task that has published its own progress may state 100 % while finalising"


def test_a_requeued_row_starts_its_progress_afresh():
    """A cancelled/failed row put back to work must not carry the old attempt's numbers into its next first paint."""
    queue, rows = _queue("a")
    job = queue.getQueue()[0]
    queue.mark_rendering(job)
    queue.update_progress(job, 0.4)
    rows.setSelectedRows([0])
    queue.cancel_selected()
    assert queue.requeue_selected() == 1

    queue.take_next_pending()
    queue.update_progress(job, 1.0)
    assert job.state.progress == 0.0, "the requeued row inherited the previous attempt's completion"


# -- a folder add reports every skipped file by name (defect 11, 2026-12-08) -------------------------------------

def test_the_batch_report_is_the_count_and_nothing_else():
    """One press answers "Added X of Y" - no reasons, no file names.

    The report used to append the skipped and unread files, which turned one press into a wall of counts that read as a
    malfunction: "1 already in the queue" beside an empty queue, and names the person had already been told about when
    the folder was LOADED (reported 2026-12-10). Which files the read refused is the READ's notice; a row that was
    already queued simply is not a second row.
    """
    assert batch_add_message(2, total=12) == "Added 2 of 12 to the queue"
    assert batch_add_message(2) == "Added 2 to the queue"
    assert batch_add_message(0) == "Nothing added"
    assert batch_add_message(0, total=12) == "Nothing added"


def test_the_read_notice_is_what_names_the_refused_files():
    """The refused names live in the LOAD message, at the moment they are refused - not in the add's report."""
    from src.ui.text import i18n

    message = i18n.trf("Loaded {loaded} of {total} videos - {count} could not be read: {names}",
                       loaded=120, total=124, count=4, names="a.mkv, b.mkv, c.mkv, d.mkv")
    assert message.startswith("Loaded 120 of 124"), message
    assert "4 could not be read" in message and "a.mkv" in message, message
