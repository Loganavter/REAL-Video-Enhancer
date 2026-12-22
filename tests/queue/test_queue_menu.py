"""The queue's right-click menu: Pause and Cancel for every row that is not done (2026-12-02).

"добавить паузу и отмену для любого элемента из очереди кроме уже выполненого" - so the two rows follow the SELECTED
row's status, not the render lock alone: a finished row is history (inspect/remove only), a pending row can be
cancelled but has nothing to pause, and only the rendering row can be paused or cancelled where it runs.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.modules.setdefault("resources_rc", types.ModuleType("resources_rc"))
# `ProcessTab` imports the app's presence and CPU helpers at module level; the system interpreter has neither, and the
# menu is pure data. Stubbed the way the rest of the suite stubs them.
try:  # pragma: no cover
    import cpuinfo  # noqa: F401
except ModuleNotFoundError:
    _cpuinfo = types.ModuleType("cpuinfo")
    _cpuinfo.get_cpu_info = lambda *args, **kwargs: {}
    sys.modules["cpuinfo"] = _cpuinfo
try:  # pragma: no cover
    import pypresence  # noqa: F401
except ModuleNotFoundError:
    _presence = types.ModuleType("pypresence")
    _presence.Presence = object
    sys.modules["pypresence"] = _presence


class _State:
    def __init__(self, status: str) -> None:
        self.status = status


class _Row:
    def __init__(self, status: str) -> None:
        self.state = _State(status)


class _Queue:
    """The three reads the menu makes of the model: selection, rows, lock."""

    def __init__(self, statuses: list[str], selected: list[int] | None = None, locked: bool = False) -> None:
        self._rows = [_Row(status) for status in statuses]
        self._selected = list(selected) if selected is not None else list(range(len(statuses)))
        self._locked = locked

    def getQueue(self):
        return list(self._rows)

    def selectedRows(self):
        return list(self._selected)

    def is_locked(self):
        return self._locked


def _entries(queue, render_state: str = "idle"):
    from src.ui.tabs.ProcessTab import queue_menu_entries

    return {entry.action_id: entry for entry in queue_menu_entries(queue, render_state)
            if getattr(entry, "action_id", None)}


@pytest.mark.parametrize("status,pause,cancel", [
    ("pending", False, True),
    ("rendering", True, True),
    ("cancelled", False, False),
    ("done", False, False),
    ("failed", False, False),
])
def test_the_two_transport_rows_follow_the_selected_rows_status(status, pause, cancel):
    entries = _entries(_Queue([status]))
    assert entries["queue.pause"].enabled is pause, f"pause for a {status} row"
    assert entries["queue.cancel"].enabled is cancel, f"cancel for a {status} row"


def test_pause_reads_as_resume_while_the_render_is_paused():
    running = _entries(_Queue(["rendering"]), render_state="running")
    paused = _entries(_Queue(["rendering"]), render_state="paused")
    assert running["queue.pause"].text == "Pause"
    assert paused["queue.pause"].text == "Resume"


def test_nothing_selected_disables_both():
    entries = _entries(_Queue(["pending"], selected=[]))
    assert entries["queue.pause"].enabled is False
    assert entries["queue.cancel"].enabled is False
    # Properties is read-only and stays available - looking a file up is not a mutation.
    assert entries["queue.properties"].enabled is False, "no selection means no subject for Properties either"


def test_a_rendering_queue_shows_and_enables_the_rows():
    # No render lock: the consumer holds the current row and re-scans by status at each
    # take, so pause/cancel/remove stay available while a pass runs.
    entries = _entries(_Queue(["rendering"], locked=True))
    assert entries["queue.pause"].enabled is True
    assert entries["queue.cancel"].enabled is True
    assert entries["queue.remove"].enabled is False, "the rendering row is anchored: cancel it, do not remove it"


@pytest.mark.parametrize("status,requeue", [
    ("cancelled", True),
    ("failed", True),
    ("pending", False),
    ("rendering", False),
    ("done", False),
])
def test_put_back_to_work_is_offered_for_a_stopped_row_only(status, requeue):
    """A cancelled or failed row can be put back; a pending one never left and a done one is history."""
    entries = _entries(_Queue([status]))
    assert "queue.requeue" in entries, "the row is missing from the menu"
    assert entries["queue.requeue"].enabled is requeue, f"put-back-to-work for a {status} row"


def test_put_back_to_work_stays_offered_while_a_pass_runs():
    entries = _entries(_Queue(["cancelled"], locked=True))
    assert entries["queue.requeue"].enabled is True


def test_no_entry_is_painted_red():
    """The queue's rows carry no `danger` ((2026-12-03) ).

    The toolkit paints a danger row's text in its own hardcoded red, so three red rows made the whole menu read as a
    red list. The words and the enabled states still say what each row does; the colour cue is gone from this menu.
    """
    entries = _entries(_Queue(["rendering"]))
    red = [action_id for action_id, entry in entries.items() if getattr(entry, "danger", False)]
    assert red == [], f"rows painted red: {red}"
    assert entries["queue.cancel"].enabled is True
    assert entries["queue.remove"].enabled is False, "the rendering row is anchored: cancel it, do not remove it"


def test_a_kebab_menu_entries_describe_the_explicit_row_not_the_selection():
    """A "..." menu addresses the row it was opened for, even when another row is selected."""
    from src.ui.tabs.ProcessTab import queue_menu_entries, queue_properties_target

    queue = _Queue(["pending", "rendering"], selected=[0])
    entries = queue_menu_entries(queue, row=1)
    by_id = {entry.action_id: entry for entry in entries if getattr(entry, "action_id", None)}
    assert by_id["queue.pause"].enabled is True, "the explicit rendering row is pausable"
    assert by_id["queue.cancel"].enabled is True
    assert by_id["queue.remove"].enabled is False, "the explicit rendering row is anchored"
    assert queue_properties_target(queue, row=1)[1] == 1
