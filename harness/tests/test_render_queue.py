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

from src.ui.RenderQueue import RenderQueue, batch_add_message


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


def test_a_locked_queue_refuses_mutations_but_still_accepts_an_append():
    """The render lock stops rows MOVING under a running pass, not rows ARRIVING.

    A pass takes its rows by status from the live list (`take_next_pending`), so an append changes nothing it already
    holds - and adding work to a queue while a job runs is the owner's request (2026-11-26). Removing and reordering
    still refuse: those move the ground under the consumer.
    """
    queue, rows = _queue("a", "b")
    rows.setSelectedRows([0])
    queue.set_locked(True)
    assert queue.is_locked() is True

    assert queue.removeSelected() == 0
    assert queue.moveSelected("down") is False
    queue.add(_option("c"))
    assert rows.items == ["a", "b", "c"], "a row added mid-run lands at the end, and nothing it held moved"
    assert [job.inputFile for job in queue.pending_jobs()] == ["a", "b", "c"]

    queue.set_locked(False)
    assert queue.moveSelected("down") is True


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

def test_a_batch_report_names_every_skipped_file():
    """A shortfall is never silent: the report carries the file names, not only a count.

    The folder loop (outside this module) collects a name wherever it skips a file - already queued, refused
    overwrite, an unreadable probe. The queue states that list here, so "Added 7" can never stand in for a folder
    of 12 without the five names beside it. Breaks it: the pre-fix message had no way to say WHICH files were left.
    """
    message = batch_add_message(2, ["b.mkv", "d.mkv"])

    assert message.startswith("Added 2 to the queue"), message
    assert "b.mkv" in message and "d.mkv" in message, f"the skipped files are not named: {message}"


def test_a_batch_report_with_nothing_added_still_names_the_skips():
    message = batch_add_message(0, ["only.mkv"])
    assert message == "Nothing added; skipped: only.mkv", message
    assert batch_add_message(0, []) == "Nothing added"


def test_the_report_splits_the_three_populations_and_they_close():
    """The owner's scenario: 124 files, 120 loaded, 119 queued, 1 duplicate, 4 refused.

    `124 = 120 + 4` and `120 = 119 + 1`; the refused files are named in their own clause, never added to the batch's
    count - that mixing is why "Loaded 120" stood beside "Added 119, skipped: <5 names>" and read as 124 out of 120
    (reported 2026-12-10).
    """
    message = batch_add_message(119, ["clip_07.mkv"], total=120, unread=["broken_a.mkv", "broken_b.mkv",
                                                                      "broken_c.mkv", "broken_d.mkv"], already=1)

    assert message.startswith("Added 119 of 120 to the queue"), message
    assert "1 already in the queue" in message, f"the reason for the one skip is not stated: {message}"
    assert "clip_07.mkv" in message, f"the skipped file lost its name: {message}"
    assert "4 could not be read" in message, f"the refused files are not stated apart: {message}"
    assert "skipped: broken_a.mkv" not in message, "a refused file was counted as a skip of the batch"


def test_the_reason_counts_are_stateable_apart_from_their_names():
    """`already` / `declined` are the REASON split; the names stay, so a count is never only a number."""
    both = batch_add_message(9, ["a.mkv", "b.mkv"], total=12, already=2, declined=1)
    assert "9 of 12" in both and "2 already in the queue" in both and "1 skipped at the overwrite question" in both, both
    assert "a.mkv" in both and "b.mkv" in both, both
