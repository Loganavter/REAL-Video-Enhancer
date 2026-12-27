"""The window's one exit path joins the QThreads it owns.

(2026-11-28) `QThread: Destroyed while thread is still running`. The notes fetch is a 10 s network request in a
`QThread` that nothing waited for, so closing the window while the request was in flight let the Python object die under
its own thread. `ProcessTab`'s 100 ms clock, live tail and compare decoder had the same shape on their own paths.

Pinned here: the exit path calls both stoppers, the notes stopper actually waits, and the process tab's stopper joins a
running clock thread instead of dropping it.
"""

from __future__ import annotations

import ast
import os
import pathlib
import subprocess
import sys

from PySide6.QtWidgets import QApplication
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]


def _function(path: pathlib.Path, name: str) -> ast.FunctionDef:
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"{name} not found in {path}")


def _called_names(node: ast.AST) -> set[str]:
    return {
        getattr(call.func, "attr", "") or getattr(call.func, "id", "")
        for call in ast.walk(node)
        if isinstance(call, ast.Call)
    }


def test_the_exit_path_joins_both_owners():
    body = _function(pathlib.Path("REAL-Video-Enhancer.py"), "shutdown")
    names = _called_names(body)
    assert "stop_notes_fetch" in names, "the window must join the notes fetch on the way out"
    assert "stop_all_threads" in names, "the process tab's threads must be joined on the way out"


def test_the_notes_stopper_waits():
    body = _function(pathlib.Path("src/ui/tabs/HomeTab.py"), "stop_notes_fetch")
    names = _called_names(body)
    assert "wait" in names, "a stoppable QThread is joined with `wait`, not dropped"


def test_the_process_stopper_joins_the_clock_tail_and_decoder():
    body = _function(pathlib.Path("src/ui/tabs/ProcessTab.py"), "stop_all_threads")
    names = _called_names(body)
    for expected in ("stop", "quit", "wait", "_stop_live_tail", "_stop_source_decoder",
                     "_stop_preview_playback", "_stop_queue_decoder"):
        assert expected in names, f"stop_all_threads must {expected} its threads"


class _FakeFetcher:
    def __init__(self, running: bool = True) -> None:
        self.running = running
        self.interrupted = False
        self.waited: int | None = None

    def isRunning(self) -> bool:  # noqa: N802 - Qt spelling
        return self.running

    def requestInterruption(self) -> None:  # noqa: N802 - Qt spelling
        self.interrupted = True

    def wait(self, ms: int) -> bool:  # noqa: N802 - Qt spelling
        self.waited = ms
        self.running = False
        return True


@pytest.fixture()
def qapp():
    return QApplication.instance() or QApplication([])


def test_stop_notes_fetch_interrupts_and_waits_then_forgets_the_thread(qapp):
    from src.ui.tabs.HomeTab import HomeTab

    page = object.__new__(HomeTab)          # only the fetcher slot matters here; no window, no network
    fetcher = _FakeFetcher(running=True)
    page._fetcher = fetcher
    page.stop_notes_fetch(1234)
    assert fetcher.interrupted is True
    assert fetcher.waited == 1234, "the join must be bounded, not infinite"
    assert page._fetcher is None, "the thread object is not reused after the join"


def test_stop_notes_fetch_is_silent_when_the_fetch_already_finished(qapp):
    from src.ui.tabs.HomeTab import HomeTab

    page = object.__new__(HomeTab)
    fetcher = _FakeFetcher(running=False)
    page._fetcher = fetcher
    page.stop_notes_fetch()
    assert fetcher.interrupted is False, "nothing to interrupt when the thread is done"
    assert fetcher.waited is None
    assert page._fetcher is None


def test_the_entrypoint_installs_sigint_quit_before_the_event_loop():
    source = (ROOT / "REAL-Video-Enhancer.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    main = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "main")
    calls = [node for node in ast.walk(main) if isinstance(node, ast.Call)]
    install_lines = [node.lineno for node in calls if "install_sigint_quit" in ast.unparse(node)]
    exec_lines = [node.lineno for node in calls if ast.unparse(node).endswith("app.exec()")]
    assert install_lines and exec_lines, "main() lost its SIGINT install or its app.exec() call"
    assert min(install_lines) < min(exec_lines), "SIGINT handler must be installed before app.exec()"

    # After the loop ends the entry point drains deferred deletes and, on Windows, leaves through the hard exit
    # (TerminateProcess) instead of letting interpreter/Qt teardown destroy a live native helper thread.
    drain_lines = [node.lineno for node in calls if "drain_deferred_deletes" in ast.unparse(node)]
    hard_lines = [node.lineno for node in calls if "hard_exit" in ast.unparse(node)]
    assert drain_lines, "main() no longer drains DeferredDelete before exit"
    exec_call = next(node for node in calls if ast.unparse(node).endswith("app.exec()"))
    assert min(drain_lines) > exec_call.lineno, "deferred deletes must be drained after app.exec() returns"
    assert hard_lines and min(hard_lines) > min(drain_lines), "hard exit must run after the drain"
    assert "exit_flow.hard_exit" in ast.unparse(main), "main() lost the Windows hard-exit call"


def test_the_exit_paths_drain_deferred_deletes_and_end_without_qt_teardown(qapp):
    """The Windows hard exit kills a process that still holds a running QThread without Qt's abort.

    The plain interpreter teardown of a running QThread aborts with 0xc0000409 in Qt6Core (measured with the same
    Python/PySide6: deleting a started QThread exits -1073740791). `exit_flow.hard_exit` must return the requested
    code cleanly instead.
    """
    from PySide6.QtCore import QObject

    from src.ui.use_cases.exit_flow import drain_deferred_deletes

    obj = QObject()
    destroyed: list[bool] = []
    obj.destroyed.connect(lambda *_args: destroyed.append(True))
    obj.deleteLater()
    drain_deferred_deletes(qapp)
    assert destroyed, "drain_deferred_deletes did not deliver the queued deleteLater()"

    probe = (
        "from PySide6.QtCore import QThread\n"
        "from src.ui.use_cases.exit_flow import hard_exit\n"
        "t = QThread()\n"
        "t.start()\n"
        "hard_exit(0)\n"
    )
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen", "PYTHONDONTWRITEBYTECODE": "1"}
    result = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, (
        f"hard_exit left the running-QThread process to abort: returncode={result.returncode}\n"
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )


def test_stop_all_threads_releases_the_preview_and_queue_decoders(qapp):
    """The shipped `ProcessTab.stop_all_threads` reaches both decoders that own a worker/thread now."""
    from src.ui.tabs.ProcessTab import ProcessTab

    calls: list[str] = []

    class _TabDouble:
        workerThread = None

        def _stop_preview_playback(self):
            calls.append("preview")

        def _stop_queue_decoder(self):
            calls.append("queue")

        def _stop_live_tail(self):
            calls.append("tail")

        def _stop_source_decoder(self):
            calls.append("source")

    ProcessTab.stop_all_threads(_TabDouble())
    assert calls == ["preview", "queue", "tail", "source"]


def test_stopping_the_queue_decoder_joins_its_worker_thread(qapp):
    """`QueuePaneController._stop_queue_decoder` quits+waits the QThread and closes the decoder (no abort at exit)."""
    from types import SimpleNamespace

    from PySide6.QtCore import QThread

    from src.preview.queue_pane import QueuePaneController

    class _Decoder:
        def __init__(self) -> None:
            self.thread = QThread()
            self.thread.start()
            self.closed = False

        def close(self) -> None:
            self.closed = True

    controller = QueuePaneController(host=SimpleNamespace())
    decoder = _Decoder()
    decoder._rve_queue_thread = decoder.thread
    decoder._rve_queue_relay = None
    controller._queue_pane_decoder = decoder
    controller._stop_queue_decoder()
    assert not decoder.thread.isRunning(), "the queue decoder's QThread was left running across shutdown"
    assert decoder.closed is True
    assert controller._queue_pane_decoder is None


def test_ctrl_c_quits_the_qt_event_loop_without_keyboard_interrupt():
    """A real SIGINT delivered while Qt owns the loop must exit cleanly through app.quit()."""
    probe = (
        "import os, signal, sys\n"
        "from PySide6.QtCore import QTimer\n"
        "from PySide6.QtWidgets import QApplication, QWidget\n"
        "from src.ui.use_cases.startup import install_sigint_quit\n"
        "app = QApplication([])\n"
        "seen = []\n"
        "class Window(QWidget):\n"
        "    def closeEvent(self, event):\n"
        "        if not getattr(self, '_skip_close_confirmation', False):\n"
        "            print('CONFIRMATION', flush=True)\n"
        "        seen.append('close')\n"
        "        super().closeEvent(event)\n"
        "window = Window()\n"
        "window.show()\n"
        "app.aboutToQuit.connect(lambda: seen.append('quit'))\n"
        "install_sigint_quit(app, window=window)\n"
        "def send_sigint():\n"
        "    if os.name == 'nt':\n"
        "        # os.kill(pid, SIGINT) on Windows calls TerminateProcess instead of delivering SIGINT.\n"
        "        signal.raise_signal(signal.SIGINT)\n"
        "    else:\n"
        "        os.kill(os.getpid(), signal.SIGINT)\n"
        "QTimer.singleShot(100, send_sigint)\n"
        "QTimer.singleShot(3000, lambda: (print('TIMEOUT', flush=True), app.exit(99)))\n"
        "code = app.exec()\n"
        "print('code=%d quit=%s close=%s' % (code, 'quit' in seen, 'close' in seen), flush=True)\n"
        "sys.exit(0 if code == 0 and seen else 1)\n"
    )
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen", "PYTHONDONTWRITEBYTECODE": "1"}
    result = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    assert "code=0 quit=True close=True" in result.stdout, result.stdout
    assert "CONFIRMATION" not in result.stdout, "Ctrl+C must not stop at the exit confirmation"
    assert "KeyboardInterrupt" not in result.stdout + result.stderr
    assert "TIMEOUT" not in result.stdout
