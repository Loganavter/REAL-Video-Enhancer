"""Q3: `queue:rows` is the store's snapshot, and the queue verbs command the store through `QueueService`.

Measured 2026-12-12 (the Q0/Q2 slices shipped): a consumer with no window could not read the queue at all -
the only row reader was `rows:`, which reads the WINDOW (`window.renderQueue.getQueue()`, the batch probe and
`batchSkipped`), and the mutating verbs (`move:`, `canceljob:`, `requeue:`, `job:`'s state writers) called
`window.renderQueue`'s methods directly, so they bypassed the one boundary (`QueueService`) that owns the
queue's policy - a second consumer would have had a second policy over one store.

worked_sibling: the Q2 refusal path already reads the service's typed result (`add_to_queue` maps
`Added`/`OverwriteRequired` into the wire fields) and never touches the store itself. Q3 lifts that shape to the
read and the commands: one accessor (`queue_service(window)`), one snapshot (`QueueService.rows()`), and the verbs
call it instead of the store.

discriminator: for one queued row, compare `queue:rows`'s fields with `queue_row_text(job)` - the row's own text
source. Before Q3 the verb did not exist; the snapshot and the row agreed on status/progress/error/fps/eta only by
accident (the row paints `queue_row_status`, the store held the numbers). After Q3 the snapshot IS the service's
`RowSnapshot`, and this file asserts the two field by field.

What this file pins:

* parity - a queue of two rows in different states answers the same status word, progress, error, fps and eta the
  row's own text source states;
* one accessor - `queue_service(window)` is the page's instance, remembered, never a second one per verb;
* no bypass - an AST gate over `capture_server` refuses a queue-mutating verb that calls the store's command
  methods directly where `QueueService` owns that command (the allowed exceptions are listed with reasons);
* the snapshot reads nothing but the service - no widget, no page, no `renderQueue` read;
* the routed verbs (`move:`, `canceljob:`, `requeue:`) keep their wire shapes while reaching the service.

The window double is the Q0 one (`test_control_queue_add_refusal`), so the channel plumbing proven there is not
re-implemented here; this file only swaps in a real `RenderQueue` for the store's own numbers.
"""

from __future__ import annotations

import ast
import time
import types
from pathlib import Path

import pytest

from test_control_queue_add_refusal import _Window, _ask, _channel

from src.render_jobs import failure_reason, fps_text, percentage, short_duration
from src.ui.capture import capture_server
from src.ui.widgets.queue_table import queue_row_text
from src.ui.widgets.queue_table.text import _estimate
from src.ui.queue.service import QueueService
from src.render.RenderQueue import RenderQueue

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "src" / "ui" / "capture" / "capture_server.py"


class _Job:
    """One queued row at the attribute surface the store, the service and the row painter read."""

    def __init__(self, name: str, output: str) -> None:
        self.inputFile = name
        self.outputPath = output
        self.videoFrameCount = 120
        self.videoFps = 24
        self.videoWidth = 1920
        self.videoHeight = 1080
        self.state = None


class _View:
    """The store's selection protocol without Qt (`RenderQueue` asks it for the selection only)."""

    def __init__(self) -> None:
        self.selected: list[int] = []

    def selected_rows(self) -> list[int]:
        return list(self.selected)

    def apply(self, names, selection=None, current=None) -> None:
        if selection is not None:
            self.selected = list(selection)


def _store_with_two_rows() -> tuple[RenderQueue, _View]:
    """Two rows taken off the disk question: the service's predicate is injected, so no file is touched."""
    view = _View()
    store = RenderQueue(view)
    service = QueueService(store, exists=lambda path: False, message="the dialog's sentence")
    service.add("/in/first.mp4", "/out/first.mkv")
    service.add("/in/second.mp4", "/out/second.mkv")
    return store, view


def _window_with_store(store: RenderQueue, view: _View) -> _Window:
    window = _Window("/out/first.mkv")
    window.renderQueue = store
    window.page_handles.queue.renderQueueListWidget = types.SimpleNamespace(
        count=lambda: len(store.getQueue()), selectedRows=lambda: list(view.selected),
        update=lambda: None)
    return window


def _queue_rows(window, tmp_path, monkeypatch, request_id: str = "qr1") -> dict:
    root = _channel(window, tmp_path, monkeypatch)
    try:
        return _ask(root, request_id, "queue:rows")
    finally:
        (root / "quit").write_text("", encoding="utf-8")


# --- 1. parity: the snapshot equals the row's own text source ---------------------------------------


def test_queue_rows_equals_what_the_row_text_states(qapp, tmp_path, monkeypatch):
    store, _view = _store_with_two_rows()
    first, second = store.getQueue()

    taken = store.take_next_pending()                      # row 0: rendering, 50 %, 30 fps, 60 s left
    store.update_progress(taken, 0.5, fps=30.0, eta_seconds=60.0)
    taken.state.started_mono = time.monotonic() - 60.0     # the clock the row's ETA is computed over
    store.mark_rendering(second)                           # row 1: failed at 40 %
    store.update_progress(second, 0.4, fps=12.0, eta_seconds=90.0)
    store.mark_finished(second, ok=False, error="backend exited with code 1")
    second.state.started_mono = time.monotonic() - 100.0
    second.state.finished_mono = time.monotonic() - 60.0

    window = _window_with_store(store, _view)
    payload = _queue_rows(window, tmp_path, monkeypatch)

    assert payload["kind"] == "queue_rows"
    assert payload["request_id"] == "qr1"
    rows = payload["rows"]
    assert len(rows) == 2
    assert [set(row) for row in rows] == [
        {"index", "input", "output", "status", "progress", "error", "fps", "eta"}] * 2

    rendering, failed = rows
    rendering_text = queue_row_text(first)
    failed_text = queue_row_text(second)

    # identity reads the same job
    assert (rendering["index"], rendering["input"], rendering["output"]) == (
        0, "/in/first.mp4", "/out/first.mkv")
    assert (failed["index"], failed["input"], failed["output"]) == (1, "/in/second.mp4", "/out/second.mkv")

    # status word - the column's bottom line
    assert first.state.status == rendering["status"] == "rendering"
    assert rendering_text.status_bottom == fps_text(rendering["fps"]) == "30.0fps"
    assert second.state.status == failed["status"] == "failed"
    assert failed_text.status_bottom == "Failed"

    # progress - the column's percentage chip
    assert rendering["progress"] == first.state.progress == 0.5
    assert rendering_text.percent == f"{percentage(first.state)}%" == "50%"
    assert failed["progress"] == second.state.progress == 0.4
    assert failed_text.percent == f"{percentage(second.state)}%" == "40%"

    # error - the value the hover states
    assert rendering["error"] == ""
    assert failed["error"] == second.state.error == "backend exited with code 1"
    assert failed_text.tooltip.startswith(f"{percentage(second.state)}% failed")
    assert failure_reason(failed["error"]) in failed_text.tooltip

    # fps/eta - the rate is the column's word, the eta is the core's number the row states
    assert rendering["fps"] == first.state.fps == 30.0
    assert rendering["eta"] == first.state.eta_seconds == 60.0
    assert rendering_text.status_top == _estimate(rendering["eta"]) == "1m"
    assert failed["fps"] == second.state.fps == 12.0
    assert failed["eta"] == second.state.eta_seconds == 90.0
    assert failed_text.status_top == short_duration(second.state.elapsed()) == "40s"


# --- 2. one accessor: the page owns the instance -----------------------------------------------------


def test_the_channel_asks_the_page_for_one_service_and_remembers_it(qapp):
    store, view = _store_with_two_rows()
    window = _window_with_store(store, view)

    first = capture_server.queue_service(window)
    second = capture_server.queue_service(window)

    assert first is second, "each verb built a new service over the same store"
    assert window.processTab.queue_service is first, "the page must own the instance the channel commands"
    assert first._store is store, "the service wraps the page's store, not a copy"


def test_the_snapshot_reads_nothing_but_the_service():
    """No widget, no page, no `renderQueue` read: a consumer without a window gets the store's own numbers."""
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    builder = _function(tree, "queue_rows_payload")
    assert builder is not None, "the snapshot builder is gone"
    body = ast.unparse(builder)

    assert "queue_service(" in body and ".rows()" in body
    for forbidden in ("renderQueue", "getQueue", "findChild", "findChildren", "page_handles",
                      "queue_row_text", "count("):
        assert forbidden not in body, f"the snapshot verb reads {forbidden!r} instead of the service"


# --- 3. no bypass: the AST gate over the queue-mutating verbs ---------------------------------------


#: The store's command methods. `QueueService` owns every one of them; the channel must not call them on a store.
STORE_COMMANDS = {
    "moveSelected",
    "removeSelected",
    "cancel_selected",
    "requeue_selected",
    "mark_rendering",
    "mark_finished",
    "update_progress",
    "take_next_pending",
}

#: Allowed exceptions, with reasons - a verb whose store call is NOT a command the service owns.
ALLOWED_EXCEPTIONS = {
    # The verb's job is to press the page's transport; starting the pass is not a QueueService command (the pass is a
    # separate consumer that TAKES rows through the service). `start_render_job` only READS the queue for the gate's
    # count and the modal predicate.
    ("start_job", "startRenderButton"): "the transport is the page's, not a store command",
    # Selection is the view's protocol (`selected_rows`/`select`); the service deliberately exposes no select command
    # because selection is not a queue mutation.
    ("select", "setSelectedRows"): "selection is the view's, the service has no select command",
    # The add path derives the output name (the stale `_(n)` bump) in the window and routes the write through
    # `QueueService.add`; a second derivation in the channel would refuse about a different file.
    ("queue", "addToRenderQueue"): "the page owns the output-path derivation, its add calls QueueService.add",
    ("render", "addToRenderQueue"): "same add path as `queue:`",
}


def _function(tree: ast.Module, name: str):
    """The (possibly nested) `def name` in the module, or None - the verbs live inside `install()`."""
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return node
    return None


def _dotted(node) -> str:
    """`window.renderQueue` from an Attribute chain; `queue_model` from a Name."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{_dotted(node.value)}.{node.attr}"
    return ""


def _bypasses(tree: ast.Module) -> list[str]:
    """Direct store-command calls on a queue object, wherever they sit in `capture_server`."""
    problems = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
            continue
        if node.func.attr not in STORE_COMMANDS:
            continue
        receiver = _dotted(node.func.value)
        if receiver == "queue_model" or receiver.endswith("renderQueue") or receiver == "queue":
            problems.append(f"{SOURCE.name}:{node.lineno} calls {receiver}.{node.func.attr}()")
    return problems


def test_no_queue_verb_calls_a_store_command_directly():
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    problems = _bypasses(tree)
    assert not problems, (
        "a queue verb bypassed QueueService (route it through `queue_service(window)`):\n" + "\n".join(problems))


def test_the_routed_verbs_ask_the_accessor():
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    for name in ("move", "cancel_job", "requeue_job"):
        node = _function(tree, name)
        assert node is not None, f"the {name} verb is gone"
        assert "queue_service(" in ast.unparse(node), f"{name} does not command the queue through the accessor"


# --- 4. the routed verbs keep their wire shapes while reaching the service ----------------------------


def test_move_cancel_and_requeue_command_the_service_and_keep_the_wire(qapp, tmp_path, monkeypatch):
    store, view = _store_with_two_rows()
    window = _window_with_store(store, view)
    service = capture_server.queue_service(window)

    calls: list[tuple[str, tuple]] = []
    for name in ("move", "cancel", "requeue"):
        original = getattr(service, name)

        def spy(*args, _name=name, _original=original, **kwargs):
            calls.append((_name, args))
            return _original(*args, **kwargs)

        setattr(service, name, spy)

    root = _channel(window, tmp_path, monkeypatch)
    try:
        view.selected = [1]
        moved = _ask(root, "m1", "move:up")
        assert calls[-1] == ("move", ("up",))
        assert moved["kind"] == "move" and moved["moved"] is True and moved["changed"] is True
        assert moved["rows"] == 2 and moved["selectedRows"] == [0]
        assert moved["order"] == ["/in/second.mp4", "/in/first.mp4"]

        view.selected = [1]
        cancelled = _ask(root, "c1", "canceljob:")
        assert calls[-1] == ("cancel", ())
        assert cancelled["kind"] == "canceljob" and cancelled["cancelled"] == 1
        assert cancelled["was_rendering"] is False
        assert cancelled["statuses"] == ["pending", "cancelled"]

        view.selected = [1]
        requeued = _ask(root, "q1", "requeue:")
        assert calls[-1] == ("requeue", ())
        assert requeued["kind"] == "requeue" and requeued["requeued"] == 1
        assert requeued["statuses"] == ["pending", "pending"]
    finally:
        (root / "quit").write_text("", encoding="utf-8")


def test_the_job_verb_writes_states_through_the_service(qapp, tmp_path, monkeypatch):
    """`job:` is the row painter's state fixture; it writes through the same accessor, not the store."""
    store, view = _store_with_two_rows()
    window = _window_with_store(store, view)
    service = capture_server.queue_service(window)
    written: list[str] = []
    original = service.mark_rendering

    def spy(job):
        written.append("mark_rendering")
        return original(job)

    service.mark_rendering = spy

    root = _channel(window, tmp_path, monkeypatch)
    try:
        payload = _ask(root, "j1", "job:0@rendering:0.75")
        assert payload["kind"] == "job"
        assert written == ["mark_rendering"], "the verb wrote the store's state directly"
        assert store.getQueue()[0].state.status == "rendering"
        assert store.getQueue()[0].state.progress == 0.75
    finally:
        (root / "quit").write_text("", encoding="utf-8")
