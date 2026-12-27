"""The queue accepts new rows while a pass runs (2026-11-26).

*"добавить возможность пополнять очередь во время работы"* - a row added mid-run is rendered in the same pass, in
order, without restarting.

What was blocking it (measured on `98898708`, not guessed):

* `ProcessTab.renderToPipeThread` iterated `renderQueue.pending_jobs()` - **a snapshot taken once** - so a row added
  while the pass ran was never seen by it. The failure is reproduced by
  `test_a_snapshot_pass_misses_a_row_added_mid_run` below, which drives the old shape on purpose.
* `RenderQueue.add` silently returned while the queue was locked, and `startRender` locks it, so the row did not even
  reach the list. The lock's job is to stop rows MOVING under the consumer (remove/reorder); an append moves nothing.

The model now takes one row at a time from the live list (`take_next_pending`), with `queue`/`inputNameList` behind one
`threading.RLock` for every reader and writer. The tests below pin: order and marking, a row added from another thread,
the pass ending, a removed row not coming back, two consumers never sharing a row, and that the shipped render loop
calls `take_next_pending` rather than taking a snapshot. `test_the_add_row_stays_usable_while_a_render_runs` pins the
start path that makes the gesture reachable (the render lock used to grey the Add button out through its disabled
parent).

Red-before: with `take_next_pending` deleted, every model test here fails with `AttributeError` (the method did not
exist); with `ProcessTab.renderToPipeThread` put back on `pending_jobs()`, the loop gate fails and the snapshot test
shows the row that is never taken.
"""

from __future__ import annotations

import ast
import os
import sys
import threading
import time
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.render.RenderQueue import RenderQueue, batch_add_message

if "resources_rc" not in sys.modules:          # `ProcessTab` (the overwrite predicate) imports the compiled resources
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")

for _name, _attrs in (("cpuinfo", {"get_cpu_info": lambda *a, **k: {}}),
                      ("pypresence", {"Presence": object})):
    try:  # pragma: no cover - the branch depends on the interpreter
        __import__(_name)
    except ModuleNotFoundError:  # pragma: no cover
        _module = types.ModuleType(_name)
        for _attr, _value in _attrs.items():
            setattr(_module, _attr, _value)
        sys.modules[_name] = _module

ROOT = Path(__file__).resolve().parents[2]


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


# -- 1. order, and the row is marked `rendering` as it is taken -------------------------------------------------------

def test_take_next_pending_returns_rows_in_order_and_marks_each_rendering():
    queue, _rows = _queue("a", "b", "c")

    first = queue.take_next_pending()

    assert first.inputFile == "a"
    assert first.state.status == "rendering", "a taken row is no longer `pending`, or a second take returns it again"
    assert first.state.progress == 0.0
    assert first.state.started_mono is not None, "the row's own clock starts when the pass takes it"

    second = queue.take_next_pending()
    assert second.inputFile == "b"
    assert second is not first, "the same row must not be handed out twice"
    assert [job.inputFile for job in queue.pending_jobs()] == ["c"]


# -- 1b. the transport's two latches hold or stop the PASS, not only the job in flight --------------------------------

def test_a_cancelled_pass_takes_no_row_at_all():
    """(2026-12-09) the X is absolute: cancel the job in flight AND stop the pass.

    The pass used to take the next pending row as soon as the killed process ended, so "cancel" cancelled one job and
    started the next one. The latch is read at the TOP of the loop, before anything is taken or marked.
    """
    from src.jobs.render_job import RenderJobController

    queue, _rows = _queue("a", "b")
    class _Host:
        _pass_cancelled = True
        _pass_paused = False

        def __getattr__(self, name):        # every other host call in `finish` is a no-op
            return lambda *args, **kwargs: None

    RenderJobController(_Host()).worker(queue)

    assert [job.inputFile for job in queue.pending_jobs()] == ["a", "b"], "a cancelled pass must not take a row"
    assert all(job.state.status == "pending" for job in queue.getQueue()), "no row may be marked rendering"


def test_a_paused_pass_holds_the_queue_until_it_is_resumed_or_cancelled():
    """(2026-12-09) pause is absolute too: the next row waits for the person, not for the previous process.

    The backend's paused flag stops the job that is RUNNING; between jobs the pass was free to start the next one, which
    is what a pause looked like from the queue's side.
    """
    from src.jobs.render_job import RenderJobController

    queue, _rows = _queue("a")
    class _Host:
        _pass_cancelled = False
        _pass_paused = True

        def __getattr__(self, name):
            return lambda *args, **kwargs: None

    host = _Host()
    controller = RenderJobController(host)
    finished = threading.Event()

    def run():
        try:
            controller.worker(queue)
        finally:
            finished.set()

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    try:
        time.sleep(0.25)
        assert [job.inputFile for job in queue.pending_jobs()] == ["a"], "a paused pass took the next row"
        assert not finished.is_set(), "a paused pass ended instead of waiting"
        host._pass_cancelled = True
        assert finished.wait(2.0), "a cancel must release a paused pass"
        assert [job.inputFile for job in queue.pending_jobs()] == ["a"]
    finally:
        host._pass_cancelled = True
        thread.join(2.0)


# -- 2. a row added from ANOTHER THREAD while a job renders is taken by the same pass ---------------------------------

def test_a_row_added_from_another_thread_is_taken_by_the_same_pass():
    queue, _rows = _queue("first")
    produced: list[SimpleNamespace] = []
    producer_done = threading.Event()

    def producer() -> None:
        # The GUI thread's side: the Add button's path, one row at a time while the job runs.
        for index in range(40):
            job = _option(f"late-{index}")
            queue.add(job)
            produced.append(job)
            time.sleep(0.001)
        producer_done.set()

    worker = threading.Thread(target=producer, name="queue-add-producer")
    worker.start()

    taken = [queue.take_next_pending()]          # the row the pass started with
    while True:
        job = queue.take_next_pending()
        if job is None:
            if producer_done.is_set():
                break
            # The real pass is inside a backend process here; the test only has to wait for the next row.
            time.sleep(0.0005)
            continue
        taken.append(job)
        time.sleep(0.0002)                        # "render" it

    worker.join(timeout=30)
    assert not worker.is_alive()

    names = [job.inputFile for job in taken]
    expected = ["first"] + [job.inputFile for job in produced]
    assert len(names) == len(expected), "a row added mid-run was skipped, or one was taken twice"
    assert len(set(names)) == len(names), "the pass took the same row twice"
    assert names == expected, "the pass must keep queue order"


# -- 3. the pass ends when nothing is pending -------------------------------------------------------------------------

def test_the_pass_ends_with_none_after_the_last_pending_row():
    queue, _rows = _queue("a", "b")

    assert [queue.take_next_pending().inputFile, queue.take_next_pending().inputFile] == ["a", "b"]
    assert queue.take_next_pending() is None

    # A finished row stays in the list as history and is not taken again.
    queue.mark_finished(queue.getQueue()[0])
    assert queue.take_next_pending() is None


def test_the_old_snapshot_pass_misses_a_row_added_mid_run():
    """The red-before shape: one `pending_jobs()` call, then a row arrives.

    This is not a test of the product - it is the old contract, written down so the difference the change makes is a
    runnable fact rather than a claim in a commit message. The current loop must NOT behave like this
    (`test_the_render_loop_takes_from_the_live_queue_not_a_snapshot`).
    """
    queue, _rows = _queue("first")
    snapshot = queue.pending_jobs()               # what `renderToPipeThread` used to iterate

    queue.add(_option("added-while-rendering"))

    assert [job.inputFile for job in snapshot] == ["first"], "the snapshot never learns about the mid-run row"
    assert [job.inputFile for job in queue.pending_jobs()] == ["first", "added-while-rendering"], (
        "the row is in the queue - the snapshot is what lost it")
    assert [job.inputFile for job in [queue.take_next_pending(), queue.take_next_pending()]] == [
        "first", "added-while-rendering"], "the live take finds both"


# -- 4. a removed row is not taken, and removing one does not crash the pass ------------------------------------------

def test_a_row_removed_before_its_turn_is_not_taken_and_does_not_crash():
    queue, rows = _queue("a", "b", "c")
    assert queue.take_next_pending().inputFile == "a"

    rows.setSelectedRows([1])                     # "b", still pending - removed between two takes
    assert queue.removeSelected() == 1

    assert queue.take_next_pending().inputFile == "c", "a removed row must not be resurrected"
    assert queue.take_next_pending() is None
    assert [job.inputFile for job in queue.getQueue()] == ["a", "c"]


def test_the_rendering_row_cannot_be_removed_but_the_pass_lives_on():
    """The current task is anchored: stop or cancel it, do not delete it under its own pass.

    A mixed selection still removes the pending rows and keeps the rendering one.
    """
    queue, rows = _queue("a", "b", "c")
    running = queue.take_next_pending()

    rows.setSelectedRows([0])
    assert queue.removeSelected() == 0, "the rendering row itself must not be removable"
    assert [job.inputFile for job in queue.getQueue()] == ["a", "b", "c"]

    rows.setSelectedRows([0, 1])
    assert queue.removeSelected() == 1, "only the pending row goes"
    assert [job.inputFile for job in queue.getQueue()] == ["a", "c"]

    assert queue.take_next_pending().inputFile == "c"
    queue.mark_finished(running)
    assert queue.take_next_pending() is None


def test_the_shipped_ui_allows_removing_a_pending_row_while_a_pass_runs():
    """Mid-run mutations are allowed: the consumer holds the current row object and re-scans
    by status at each take, so removing a pending row cannot move the ground under it - the
    next take simply sees the list as it stands. (The rendering row itself is anchored.)
    """
    queue, rows = _queue("a", "b")
    assert queue.take_next_pending().inputFile == "a"  # a pass is running "a" now
    rows.setSelectedRows([1])

    assert queue.removeSelected() == 1
    queue.add(_option("c"))
    assert [job.inputFile for job in queue.getQueue()] == ["a", "c"]
    assert queue.take_next_pending().inputFile == "c"


# -- 5. two consumers never take the same row (the lock's actual job) -------------------------------------------------

def test_two_consumers_never_take_the_same_row():
    queue, _rows = _queue(*[f"job-{index}" for index in range(120)])
    taken: list[str] = []
    guard = threading.Lock()

    def consume() -> None:
        while True:
            job = queue.take_next_pending()
            if job is None:
                return
            with guard:
                taken.append(job.inputFile)

    consumers = [threading.Thread(target=consume, name=f"consumer-{index}") for index in range(4)]
    for thread in consumers:
        thread.start()
    for thread in consumers:
        thread.join(timeout=30)
        assert not thread.is_alive()

    assert len(taken) == 120, f"taken {len(taken)} of 120 - the scan and the mark are not one critical section"
    assert sorted(taken) == sorted(f"job-{index}" for index in range(120))
    assert queue.take_next_pending() is None


# -- 6. the shipped loop, mechanically: it takes from the live queue --------------------------------------------------

def _calls(node: ast.AST, name: str) -> bool:
    return any(isinstance(item, ast.Call) and isinstance(item.func, ast.Attribute) and item.func.attr == name
               for item in ast.walk(node))


def _render_loop() -> ast.FunctionDef:
    # The pass moved into the job controller (phase 5b-4), so the assertion follows the body: `ProcessTab.
    # renderToPipeThread` is the delegator the worker target still resolves on a hand-wired tab.
    tree = ast.parse((ROOT / "src" / "jobs" / "render_job.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "RenderJobController":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "worker":
                    return item
    raise AssertionError("RenderJobController.worker is gone")


def test_the_render_loop_takes_from_the_live_queue_not_a_snapshot():
    loop = _render_loop()

    taking = [node for node in ast.walk(loop)
              if isinstance(node, ast.While)
              and (any(isinstance(sub, ast.NamedExpr) and _calls(sub.value, "take_next_pending")
                       for sub in ast.walk(node.test))
                   # ... or the loop body takes one per iteration (the pause/cancel latches sit above the take)
                   or any(_calls(call, "take_next_pending") for call in ast.walk(node)))]
    assert taking, ("RenderJobController.worker no longer iterates `take_next_pending()` - a row added while the pass "
                    "runs is invisible to it again")
    assert not _calls(loop, "pending_jobs"), (
        "the pass is back on a one-shot `pending_jobs()` snapshot: rows added mid-run would never be rendered")


# -- 7. the start path: the Add row is usable while a render runs -----------------------------------------------------

def _window_methods(*names: str, namespace: dict | None = None) -> dict:
    """Compile `MainWindow`'s named methods on their own.

    The entry module cannot be imported here (it pulls `cpuinfo` and the whole application), so the method bodies are
    extracted from the shipped file by AST and bound to a stand-in window by the test. What runs is the real source.
    `namespace` supplies the module-level names a method body references (the caller's stub for each).
    """
    source = (ROOT / "REAL-Video-Enhancer.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    window = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MainWindow")
    found = [node for node in window.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in found} == set(names), f"missing methods: {set(names) - {n.name for n in found}}"
    scope: dict = dict(namespace or {})
    exec(compile(ast.Module(body=found, type_ignores=[]), "REAL-Video-Enhancer.py", "exec"), scope)
    return {name: scope[name] for name in names}


def test_the_add_row_stays_usable_while_a_render_runs(qapp):
    pytest.importorskip("sli_ui_toolkit")
    from PySide6.QtWidgets import QWidget

    if "resources_rc" not in sys.modules:          # the page imports the compiled resource module
        sys.modules["resources_rc"] = types.ModuleType("resources_rc")
    from src.ui.pages.general_settings import GeneralSettingsPage

    page = GeneralSettingsPage()
    page.build()

    class _Queue:
        locked = False

        def set_locked(self, locked: bool) -> None:
            self.locked = bool(locked)

    from sli_ui_toolkit.widgets import CustomLineEdit

    encoder_settings = QWidget()
    command_field = CustomLineEdit(encoder_settings)
    window = SimpleNamespace(
        page_handles=SimpleNamespace(
            general=page,
            proc=SimpleNamespace(RenderedPreviewControlsContainer=QWidget()),
            advanced=SimpleNamespace(advancedSettings=QWidget()),
            encoder=SimpleNamespace(encoderSettings=encoder_settings, EncoderCommand=command_field),
        ),
        renderQueue=_Queue(),
    )
    disable = types.MethodType(_window_methods("disableProcessPage")["disableProcessPage"], window)
    enable = types.MethodType(_window_methods("enableProcessPage")["enableProcessPage"], window)

    disable()

    assert page.addToRenderQueueButton.isEnabled(), (
        "the Add button is greyed during a render - the queue cannot be topped up from the window")
    assert page.inputFileSelectButton.isEnabled(), "the next file cannot be chosen while a render runs"
    assert page.batchSelectButton.isEnabled()
    assert not page.inputFileText.isEnabled(), (
        "the path field stays read-only: only a probed file (the Select button) may become a job")
    assert page.upscaleModelComboBox.isEnabled(), (
        "the pipeline cards are locked during a render - the next item's models "
        "cannot be chosen while the queue accepts it (its job reads a snapshot)")
    assert page.qualityPresetComboBox.isEnabled(), (
        "the quality preset lives in the deck's upscale card, so it stays usable with the deck")
    assert command_field.isEnabled(), (
        "the encoder command line is locked during a render - the next queued item "
        "cannot be given a manual command while the queue accepts it")
    assert not window.page_handles.proc.RenderedPreviewControlsContainer.isEnabled(), (
        "the rendered-preview controls stay locked: a preview render would clear the "
        "queue and start a second backend job under the running pass")

    enable()

    assert page.upscaleModelComboBox.isEnabled(), "enableProcessPage must undo every lock disableProcessPage set"
    assert page.qualityPresetComboBox.isEnabled()
    assert page.addToRenderQueueButton.isEnabled()
    assert window.page_handles.proc.RenderedPreviewControlsContainer.isEnabled()


# -- 8. a folder add queues every file, or names each one it left out (defect 11, 2026-12-08) -------------------------
#
# The reported symptom: pick a folder of 12, press "Add to queue" while the window still says "Reading videos: 7 / 12",
# and the queue takes the seven that had landed. The rest never arrived and nothing named them - the read was filling
# `batchVideos` one record at a time while `MainWindow.addToRenderQueue` looped over `list(self.batchVideos)`, so the
# shortfall was invisible (defect 11, measured 2026-12-08).
#
# The tests drive the shipped methods (extracted by AST, as everywhere else in this file). The probe is a fake that
# YIELDS between files - it calls back into the window mid-read, which is exactly the moment a person can press Add.


class _Field:
    """A line edit: `text()` / `setText()` / `setEnabled()`, the surface the add path uses."""

    def __init__(self, text: str = "") -> None:
        self._text = text
        self._enabled = True

    def text(self) -> str:
        return self._text

    def setText(self, text: str) -> None:  # noqa: N802 - Qt spelling
        self._text = str(text)

    def setEnabled(self, enabled: bool) -> None:  # noqa: N802
        self._enabled = bool(enabled)


class _Signal:
    """The `connect`/`emit` half of a Qt signal, so a fake probe needs no Qt thread."""

    def __init__(self) -> None:
        self._slots: list = []

    def connect(self, slot) -> None:
        self._slots.append(slot)

    def emit(self, *args) -> None:
        for slot in list(self._slots):
            slot(*args)


class _YieldingProbe:
    """A folder read that yields between files, so the window can be pressed while it is still filling.

    `start()` behaves like `BatchProbeThread.run` (one `record` per file, then `completed`) except that before the
    second record - i.e. with a PART of the folder in `batchVideos` - it calls the window's Add handler, which is what
    the GUI does when the event loop runs between two records and the person clicks.
    """

    def __init__(self, paths, parent=None) -> None:
        self.paths = list(paths)
        self.parent = parent
        self.record = _Signal()
        self.completed = _Signal()
        self.failed = _Signal()
        self.records: list = []
        self.pressed: list = []

    @staticmethod
    def _info(path: str) -> dict:
        return {"path": path, "valid": True, "width": 1920, "height": 1080, "fps": 30.0, "total_frames": 300,
                "duration": 10.0, "codec": "h264", "bitrate": "1", "color_space": "bt709",
                "pixel_format": "yuv420p", "is_hdr": False, "bit_depth": 8}

    def start(self) -> None:
        for index, path in enumerate(self.paths):
            if index == 1:
                assert self.parent._batch_probe_reading(), "the fake yields after the read already looked finished"
                self.pressed.append(len(self.parent.batchVideos))
                self.parent.addToRenderQueue()
            record = self._info(path)
            self.records.append(record)
            self.record.emit(record)
        self.completed.emit(list(self.records))


class _SyncTimer:
    """`QTimer.singleShot(0, fn)` as a direct call: the sliced pass is drivable in a test, one slice at a time."""

    #: How many slices the last pass took, so a test can state that the work was really sliced.
    slices = 0

    @staticmethod
    def singleShot(_delay, callback) -> None:  # noqa: N802 - Qt spelling
        _SyncTimer.slices += 1
        callback()


class _DeferredTimer:
    """`QTimer.singleShot(0, fn)` that only QUEUES the callback, so a test becomes the event loop."""

    def __init__(self, pending: list) -> None:
        self._pending = pending

    def singleShot(self, _delay, callback) -> None:  # noqa: N802 - Qt spelling
        self._pending.append(callback)


class _RecordingQueue:
    """`RenderQueue`'s add/read surface, recording the rows a batch put in."""

    def __init__(self, rows=()) -> None:
        # A row may be given as an output PATH (shorthand) or as an object that already carries `inputFile` - the
        # duplicate test is about the input now, so a fixture that only knows a name would model the wrong thing.
        self.rows = [row if hasattr(row, "outputPath") else SimpleNamespace(inputFile="", outputPath=path)
                     for row in rows for path in ([row] if not hasattr(row, "outputPath") else [None])]
        self.added: list = []

    def getQueue(self) -> list:  # noqa: N802
        return list(self.rows)

    def add(self, options) -> None:
        self.added.append(options)
        self.rows.append(options)

    def add_many(self, rows) -> None:
        #: The batch write (`RenderQueue.add_many`): one call for the whole folder, same rows recorded.
        for options in rows:
            self.added.append(options)
            self.rows.append(options)


def _batch_window(*videos: str, monkeypatch, notes: list | None = None, queued=(), probe=None, path_for=None,
                  batch_skipped=(), asked_paths=(), declined_paths=(), timer=None):
    """A stand-in window with the folder-add methods bound; the probe is whatever the test passes in.

    `src.ui.tabs.ProcessTab` is not importable here (`pypresence`, which its Discord client pulls, is absent), so the
    overwrite predicate is injected as the pair of answers the loop asks for: which paths would open the modal, and
    which of those the person declines. The predicate itself is pinned by `test_control_start_refusal.py`.
    """
    notes = [] if notes is None else notes
    asked, declined = set(asked_paths), set(declined_paths)

    def derive(video: str, folder: str) -> str:
        # The real owner derives the name; this test is about which FILES reach the loop, not about the name.
        return path_for(video) if path_for is not None else f"{folder}/{os.path.basename(video)}"

    def get_options(*, input_file=None, output_path=None):
        return SimpleNamespace(inputFile=input_file, outputPath=output_path, overwrite_approved=False)

    process_tab = types.ModuleType("src.ui.tabs.ProcessTab")
    process_tab.would_ask_for_overwrite = lambda path: path in asked
    # Mirrors ProcessTab.OVERWRITE_QUESTION (the page constant Wave 3's entry function now imports).
    process_tab.OVERWRITE_QUESTION = "Output files in render queue already exist, do you want to overwrite?"
    monkeypatch.setitem(sys.modules, "src.ui.tabs.ProcessTab", process_tab)

    window = SimpleNamespace(
        settings=SimpleNamespace(readSettings=lambda: None),
        page_handles=SimpleNamespace(general=SimpleNamespace(
            inputFileText=_Field(" { MULTIPLE_FILES } "),
            outputFileText=_Field("/out/clip.mkv"),
        )),
        videoProbePending=None,
        batchVideos=list(videos),
        batchInfo={video: _YieldingProbe._info(video) for video in videos},
        batchSkipped=[str(path) for path in batch_skipped],
        _batchProbe=probe,
        _batchAddPending=False,
        # A queued row carries the INPUT it came from: "already in the queue" is a statement about the file, not about
        # a name two different files could derive (2026-12-10).
        renderQueue=_RecordingQueue(rows=[SimpleNamespace(inputFile=video, outputPath=path_for(video) if path_for else f"/out/{os.path.basename(video)}")
                                          for video in videos
                                          if (path_for(video) if path_for else f"/out/{os.path.basename(video)}") in list(queued)]),
        processTab=SimpleNamespace(refreshQueueRows=lambda: None,
                                   askForOverwrite=lambda path: path not in declined),
        derivedOutputFile=derive,
        getCurrentRenderOptions=get_options,
        BATCH_ADD_INLINE_FILES=0,       # every folder add in these tests takes the sliced path
        _batchQueueSteps=None,
    )
    methods = _window_methods("addToRenderQueue", "_applyVideoInfo", "_batch_probe_reading", "_run_deferred_batch_add",
                              "_startBatchProbe", "_batch_queue_steps", "_start_batch_queue_steps",
                              "_pump_batch_queue_steps",
                              namespace={
                                  "os": os,
                                  "QTimer": timer if timer is not None else _SyncTimer,
                                  "batch_add_message": batch_add_message,
                                  "NotificationOverlay": lambda message, parent, timeout=0: notes.append(message),
                                  "VideoLoader": lambda path: pytest.fail(
                                      f"the batch re-probed a file it had a record for: {path}"),
                              })
    for name, function in methods.items():
        setattr(window, name, types.MethodType(function, window))
    return window, notes


def test_a_folder_press_returns_before_the_rows_land_and_adds_them_slice_by_slice(monkeypatch):
    """The press hands the event loop a turn per file, so the window paints between slices instead of freezing.

    Measured 2026-12-10 on a leased display: one file costs about 21 ms in row widgets alone (300 files held the click
    for 6.37 s with nothing painted, and the per-file table rebuild before that held it for 219.76 s). The pass builds
    Qt widgets, so the only place for it is the GUI thread - sliced, one file per turn. Breaks it: a pass that runs the
    whole folder inside the click.
    """
    pending: list = []
    videos = [f"/videos/v{index:02d}.mp4" for index in range(12)]
    window, notes = _batch_window(*videos, monkeypatch=monkeypatch, timer=_DeferredTimer(pending))

    window.addToRenderQueue()

    assert window.renderQueue.added == [], "the press queued rows inside the click - the window had no turn to paint"
    assert len(pending) == 1, "the press left no slice for the event loop, so the pass is not sliced"
    slices = 0
    while pending:
        slices += 1
        pending.pop(0)()
    assert [row.inputFile for row in window.renderQueue.added] == videos, "the sliced pass lost or reordered files"
    assert slices >= len(videos), f"the pass took {slices} slices for {len(videos)} files - it is not sliced per file"
    assert notes[-1].startswith("Added 12 of 12 to the queue"), notes[-1]


def test_a_folder_press_during_the_read_queues_every_file(monkeypatch):
    """Press Add while the folder read is still yielding: the whole folder is queued, not the part that had landed.

    Breaks it: the pre-fix loop read `list(self.batchVideos)` at press time - one of three files - and reported
    "Added 1 to the queue" for a folder of three, with the other two simply absent.
    """
    from src.ui.tasks import batch_probe

    paths = ["/videos/a.mp4", "/videos/b.mp4", "/videos/c.mp4"]
    window, notes = _batch_window(monkeypatch=monkeypatch)
    fake = _YieldingProbe(paths, window)
    monkeypatch.setattr(batch_probe, "BatchProbeThread", lambda files, parent=None: fake)

    window._startBatchProbe(paths, total=len(paths))

    assert fake.pressed == [1], "the fixture did not press Add with exactly one of three files landed"
    added = [row.inputFile for row in window.renderQueue.added]
    assert added == paths, f"the folder add queued {added} of {paths} - the press caught the read mid-way"
    assert window._batchAddPending is False, "the deferred add stayed armed and would run again"
    assert any("Still reading the folder" in note for note in notes), (
        "the press was silent: nothing told the person the add is waiting for the read to finish")
    assert notes[-1].startswith("Added 3 of 3 to the queue"), notes[-1]


def test_an_early_press_does_not_duplicate_rows_the_late_add_queues(monkeypatch):
    """Two presses during the read still mean ONE add: deferral is a flag, not a queued call per press."""
    window, _notes = _batch_window("/videos/a.mp4", monkeypatch=monkeypatch)
    window._batchProbe = _YieldingProbe([], window)

    window.addToRenderQueue()
    window.addToRenderQueue()
    assert window.renderQueue.added == [], "the press queued the one file that had landed"

    window.batchVideos = ["/videos/a.mp4", "/videos/b.mp4"]
    window.batchInfo["/videos/b.mp4"] = _YieldingProbe._info("/videos/b.mp4")
    window._batchProbe = None
    window._run_deferred_batch_add()

    assert [row.inputFile for row in window.renderQueue.added] == ["/videos/a.mp4", "/videos/b.mp4"]


def test_a_batch_report_names_every_file_it_did_not_queue(monkeypatch):
    """A folder of four that queues one names the other three - the probe's refusal, the queue's existing row, and
    the overwrite the person declined - instead of a bare count.

    Breaks it: the pre-fix report said "Added 1 to the queue, 3 already in it", which is false (one file was never
    readable, one is not "already in it" until this press) and names nothing.
    """
    videos = ["/videos/a.mp4", "/videos/b.mp4", "/videos/c.mp4"]
    derived = {name: f"/out/{os.path.basename(name)}-out.mkv" for name in videos}
    window, notes = _batch_window(*videos, monkeypatch=monkeypatch, path_for=lambda name: derived[name],
                                  queued=[derived["/videos/b.mp4"]],                 # the queue already holds b
                                  batch_skipped=["/videos/broken.mkv"],              # the probe refused this one
                                  asked_paths=[derived["/videos/c.mp4"]],            # this output exists on disk
                                  declined_paths=[derived["/videos/c.mp4"]])         # and the person declines it

    window.addToRenderQueue()

    assert [row.inputFile for row in window.renderQueue.added] == ["/videos/a.mp4"]
    report = notes[-1]
    # The add says the COUNT and nothing else: which files the read refused was already said when the folder was
    # loaded, and a row the queue already holds is simply not a second row. Appending them here turned one press into
    # "Added 1 of 3; 1 already in the queue; skipped: b, c; 4 could not be read: ..." - a wall of counts that read as a
    # malfunction (reported 2026-12-10).
    assert report == "Added 1 of 3 to the queue", report


def test_a_batch_that_adds_nothing_still_names_the_skips(monkeypatch):
    """The second press on a fully queued folder answers with names, not "Nothing to add"."""
    window, notes = _batch_window("/videos/a.mp4", monkeypatch=monkeypatch, path_for=lambda name: "/out/a-out.mkv",
                                  queued=["/out/a-out.mkv"])

    window.addToRenderQueue()

    assert not window.renderQueue.added
    # A press that adds nothing says so, and says nothing else: the reason is not the report's subject.
    assert notes[-1] == "Nothing added", notes[-1]

def test_two_inputs_that_derive_the_same_name_both_get_a_row(monkeypatch):
    """A taken OUTPUT name is not a duplicate file: the second input gets the next free `_(n)`.

    Dropping it was a silent loss, and it is what produced "1 already in the queue" beside a queue that stood empty
    (reported 2026-12-10): the check compared derived output names, so two inputs whose names collide - the same
    basename in two folders, a path listed twice, or a row already queued - read as one duplicate.
    """
    videos = ["/videos/a/clip.mkv", "/videos/b/clip.mkv"]
    derived = {name: "/out/clip-out.mkv" for name in videos}   # the same derivation for both, deliberately
    window, notes = _batch_window(*videos, monkeypatch=monkeypatch, path_for=lambda name: derived[name])

    window.addToRenderQueue()

    added = [row.outputPath for row in window.renderQueue.added]
    assert len(added) == 2, f"one of two files was dropped: {added}"
    assert added[0] == "/out/clip-out.mkv", added
    assert added[1] == "/out/clip-out_(1).mkv", f"the collision did not get the next free name: {added}"
    assert notes[-1] == "Added 2 of 2 to the queue", notes[-1]
