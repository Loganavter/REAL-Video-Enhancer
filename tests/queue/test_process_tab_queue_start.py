"""Starting the RENDER QUEUE opens the Render Queue inner tab - and nothing else opens it.

User (2026-12-02): *"при запуске очереди открывать вкладку очереди рендера автоматически"*.

The three cases the user separated are the three that could silently merge into one "switch on anything queue-ish":

* **a start switches** - `ProcessTab.run`, the ONE place a render starts, asks for the tab before it mutates anything;
* **a row added does not** - `addToRenderQueue`/`RenderQueue.add` never asks for it;
* **a preview does not** - `renderPreview` clears the list, adds one `isPreview` job and calls the SAME `run`; a
  one-job preview must not hide the picture it exists to show, so a queue carrying a preview job is not a queue start.

Two more properties, both about not fighting the person:

* **already current is a no-op** - no `setCurrentIndex` call, so no `currentChanged` re-emission;
* **a manual choice during the render is kept** - the start is the only write; the render's own periodic refresh path
  (`refreshQueueRows`) is asserted not to move the tab back.

The tab host places the Render Queue page at a NON-default index and the glue has no `_queue_tab_index` yet, so a
literal index cannot pass and the identity resolve (`indexOf`) is what runs.

Runs offscreen only: the visible tab strip moving is `LIVE-PROOF WANTED:` in `DONE.md`.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

from PySide6.QtWidgets import QWidget  # noqa: E402

if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")

# The app's optional runtime imports, stubbed only where this interpreter lacks them (same seam as
# `test_queue_preview_card.py`, which also imports `ProcessTab`).
for _name, _attrs in (("cpuinfo", {"get_cpu_info": lambda *a, **k: {}}),
                      ("pypresence", {"Presence": object})):
    try:  # pragma: no cover - the branch depends on the interpreter
        __import__(_name)
    except ModuleNotFoundError:  # pragma: no cover
        _module = types.ModuleType(_name)
        for _attr, _value in _attrs.items():
            setattr(_module, _attr, _value)
        sys.modules[_name] = _module

#: The app checkout root: `ProcessTab` pulls the APP's `src.constants` while the suite's conftest puts the backend's
#: `src` first (the seam `test_queue_preview_card.py` resolves).
_ROOT = str(Path(__file__).resolve().parents[2])

from src.ui.render.RenderQueue import RenderQueue  # noqa: E402


def _process_tab_module():
    """`src.ui.tabs.ProcessTab` (the module, so `Thread` can be stubbed), imported with the APP's `src` ahead."""
    path_before = list(sys.path)
    if _ROOT in sys.path:
        sys.path.remove(_ROOT)
    sys.path.insert(0, _ROOT)
    sys.modules.pop("src.constants", None)
    try:
        from src.ui.tabs import ProcessTab as module
    finally:
        sys.path[:] = path_before
    return module


class _Rows:
    """The list surface `RenderQueue` writes to, without any Qt (the model is plain Python)."""

    def __init__(self) -> None:
        self.items: list[str] = []

    def addItem(self, text: str) -> None:  # noqa: N802 - Qt's name
        self.items.append(text)

    def insertItem(self, row: int, text: str) -> None:  # noqa: N802
        self.items.insert(row, text)

    def clear(self) -> None:
        self.items.clear()

    def count(self) -> int:
        return len(self.items)


class _NoThread:
    """Stands in for `threading.Thread`: `run()` must not hand a fake queue to a real render pass."""

    started = 0

    def __init__(self, target=None, args=(), kwargs=None, **_ignored) -> None:
        self._target = target
        _NoThread.started += 1

    def start(self) -> None:
        return None


def _job(name: str, *, preview: bool = False):
    """One queue row's shape: the start path reads `isPreview`; the model reads the file/duration fields."""
    return SimpleNamespace(inputFile=name, outputPath=f"/out/{name}.mkv", videoFrameCount=120,
                           videoFps=24, isPreview=preview, state=None)


def _host(qapp, *, tabs: int = 4, queue_index: int = 2):
    """A real inner tab host with the Render Queue page at `queue_index` - never the index a literal would guess."""
    from sli_ui_toolkit.widgets import TopTabHost

    host = TopTabHost()
    pages = [QWidget() for _ in range(tabs)]
    queue_page = pages[queue_index]
    for index, page in enumerate(pages):
        host.addTab(page, f"Tab {index}")
    host.resize(520, 280)
    host.show()
    for _ in range(4):
        qapp.processEvents()
    return host, queue_page


def _glue(qapp, jobs, *, start_index: int = 0, queue_index: int = 2):
    """A `ProcessTab` instance with only the seams `run()` touches before the render pass; the real switch method."""
    module = _process_tab_module()
    host, queue_page = _host(qapp, queue_index=queue_index)
    host.setCurrentIndex(start_index)
    queue = RenderQueue(_Rows())
    for job in jobs:
        queue.add(job)

    tab = object.__new__(module.ProcessTab)
    tab.parent = SimpleNamespace(renderQueue=queue)
    tab.page_handles = SimpleNamespace(
        queue=SimpleNamespace(renderQueueListWidget=QWidget()),
        proc=SimpleNamespace(processSettingsContainer=host, renderQueueTab=queue_page),
    )
    tab._queue_tab_index = None          # `run()` must resolve the index by identity, like `QConnect` does
    tab.return_codes = []
    tab.userKilled = False
    tab.settings = SimpleNamespace(readSettings=lambda: None)
    for name in ("_stop_preview_playback", "_stop_live_tail", "_sync_preview_transport", "setStatus",
                 "_set_render_controls", "startDiscordRPC", "_prepare_display_state", "startGUIUpdate",
                 "renderToPipeThread"):
        setattr(tab, name, lambda *a, **k: None)
    return SimpleNamespace(module=module, tab=tab, host=host, queue_page=queue_page, queue=queue)


def _start(wired, monkeypatch, *, confirm_overwrite: bool = False) -> None:
    """Drive the production start path (`ProcessTab.run`) with the render pass stubbed out."""
    _NoThread.started = 0
    monkeypatch.setattr(wired.module, "Thread", _NoThread)
    if confirm_overwrite:
        wired.tab.checkForOverwrite = lambda *a, **k: True
    wired.tab.run(wired.queue, confirm_overwrite=confirm_overwrite)
    assert _NoThread.started == 1, "run() must reach the render pass exactly once"


# --- 1. a queue start switches --------------------------------------------------------------------


def test_a_queue_start_opens_the_render_queue_tab(qapp, monkeypatch):
    """A normal queue render selects the Render Queue page, resolved by identity (not index 2 by accident)."""
    wired = _glue(qapp, [_job("a.mkv"), _job("b.mkv")])
    try:
        assert wired.host.currentIndex() == 0
        _start(wired, monkeypatch)
        assert wired.host.currentIndex() != 0, "a queue start left the person on the tab they were on"
        assert wired.host.widget(wired.host.currentIndex()) is wired.queue_page, (
            "the switch did not land on the Render Queue page"
        )
        assert wired.host.indexOf(wired.queue_page) == 2, "the fixture moved the queue page; the identity claim is moot"
    finally:
        wired.host.close()
        wired.host.deleteLater()
        for _ in range(4):
            qapp.processEvents()


# --- 2. no switch when it is already current ------------------------------------------------------


def test_the_switch_is_a_noop_when_the_queue_tab_is_already_current(qapp, monkeypatch):
    """Already there: no `setCurrentIndex`, so no `currentChanged` re-emission - provable, not incidental."""
    wired = _glue(qapp, [_job("a.mkv")], start_index=2)
    try:
        seen: list[int] = []
        wired.host.currentChanged.connect(seen.append)
        assert wired.host.currentIndex() == 2
        _start(wired, monkeypatch)
        assert wired.host.currentIndex() == 2
        assert seen == [], "an already-current tab was re-selected, so the switch is not a no-op"
    finally:
        wired.host.close()
        wired.host.deleteLater()
        for _ in range(4):
            qapp.processEvents()


def test_build_command_overlays_the_pending_settings_snapshot_without_writing_the_store(monkeypatch):
    """The Process page's pending Fast must reach `--quality_preset`; the Settings store stays untouched."""
    module = _process_tab_module()
    captured = {}

    def fake_build(options, settings, **kwargs):
        captured["settings"] = settings
        return ["backend"]

    monkeypatch.setattr(module, "build_render_command", fake_build)
    tab = object.__new__(module.ProcessTab)
    tab.settings = SimpleNamespace(settings={"quality_preset": "best"},
                                   allowedSettings={"quality_preset": ("best", "fast")})
    tab._render_pending_settings = {"quality_preset": "fast"}
    tab.isOverwrite = False
    tab._render_paths = lambda: None

    assert tab.build_command(_job("a.mkv")) == ["backend"]
    assert captured["settings"].settings["quality_preset"] == "fast"
    assert tab.settings.settings["quality_preset"] == "best", "the command path must not persist pending edits"

    captured.clear()
    tab._render_pending_settings = {}
    tab.build_command(_job("a.mkv"))
    assert captured["settings"] is tab.settings, "with no pending edits the store itself is passed, as before"


# --- 3. a preview render does not take the tab ----------------------------------------------------


def test_a_preview_start_does_not_take_the_tab(qapp, monkeypatch):
    """`renderPreview` runs one `isPreview` job through the same `run`; the picture must keep the pane."""
    wired = _glue(qapp, [_job("preview.mkv", preview=True)])
    try:
        _start(wired, monkeypatch)
        assert wired.host.currentIndex() == 0, "a one-job preview switched the inner tab away from the picture"
    finally:
        wired.host.close()
        wired.host.deleteLater()
        for _ in range(4):
            qapp.processEvents()


# --- 4. a row added is not a start ----------------------------------------------------------------


def test_adding_a_row_does_not_switch_the_tab(qapp):
    """The model's own path (`add`, what `addToRenderQueue` calls) leaves the tab exactly where the person put it."""
    wired = _glue(qapp, [_job("a.mkv")])
    try:
        assert wired.host.currentIndex() == 0
        wired.queue.add(_job("b.mkv"))
        assert len(wired.queue.getQueue()) == 2
        assert wired.host.currentIndex() == 0, "a row added to the queue moved the inner tab"
    finally:
        wired.host.close()
        wired.host.deleteLater()
        for _ in range(4):
            qapp.processEvents()


# --- 5. the person's own choice survives the render -----------------------------------------------


def test_a_manual_choice_during_the_render_is_not_fought(qapp, monkeypatch):
    """After the start, picking another inner tab is final: the render's refresh path does not move it back."""
    wired = _glue(qapp, [_job("a.mkv")])
    try:
        _start(wired, monkeypatch)
        assert wired.host.widget(wired.host.currentIndex()) is wired.queue_page
        wired.host.setCurrentIndex(0)          # the person clicks another inner tab mid-render
        wired.tab.refreshQueueRows()           # the render's periodic repaint - the only other writer of the page
        assert wired.host.currentIndex() == 0, "the render's refresh pulled the tab back to the queue"
    finally:
        wired.host.close()
        wired.host.deleteLater()
        for _ in range(4):
            qapp.processEvents()


# --- 6. the switch is after the question ----------------------------------------------------------


def test_a_refused_overwrite_question_leaves_the_tab_alone(qapp, monkeypatch):
    """`run(confirm_overwrite=True)` asks first: a "No" must leave the window exactly as it was, tab included."""
    wired = _glue(qapp, [_job("a.mkv")])
    try:
        wired.tab.checkForOverwrite = lambda *a, **k: False
        monkeypatch.setattr(wired.module, "Thread", _NoThread)
        _NoThread.started = 0
        wired.tab.run(wired.queue)             # the confirm_overwrite default: ask
        assert _NoThread.started == 0, "the refused start still reached the render pass"
        assert wired.host.currentIndex() == 0, "the queue tab was opened for a start the person refused"
    finally:
        wired.host.close()
        wired.host.deleteLater()
        for _ in range(4):
            qapp.processEvents()


def test_run_uses_the_non_blocking_preview_stops(qapp):
    """The render start must not park the GUI behind a tail/decoder `QThread.wait()`."""
    module = _process_tab_module()
    tab = object.__new__(module.ProcessTab)
    calls: list[str] = []

    class _Bridge:
        def stop(self) -> None:
            calls.append("sync")

        def request_stop(self) -> None:
            calls.append("async")

    tab._tail_bridge = _Bridge()
    tab._file_bridge = _Bridge()

    class _Job:
        def start(self, queue, *, confirm_overwrite: bool = True) -> None:
            tab._stop_live_tail()
            tab._stop_preview_playback()

    tab._ensure_job = lambda: _Job()
    tab.run(object(), confirm_overwrite=False)

    assert calls == ["async", "async"], f"the start blocked on the joining stops: {calls}"
    assert getattr(tab, "_preview_stops_async", False) is False


def test_starting_discord_presence_runs_off_the_gui_thread(qapp, monkeypatch):
    """The presence/network probe can block for seconds; the render start hands it to a daemon thread."""
    import threading

    module = _process_tab_module()
    started = threading.Event()
    threads: list[threading.Thread] = []
    errors: list[str] = []

    class _FakeRPC:
        def start_discordRPC(self):
            threads.append(threading.current_thread())
            if threading.current_thread() is threading.main_thread():
                errors.append("started on GUI thread")
            started.set()

    monkeypatch.setattr(module, "DiscordRPC", _FakeRPC)
    tab = object.__new__(module.ProcessTab)
    tab.settings = SimpleNamespace(settings={"discord_rich_presence": "True"})
    tab.startDiscordRPC()

    assert started.wait(2), "the presence thread never ran"
    assert not errors, errors
    assert threads and threads[0] is not threading.main_thread()
