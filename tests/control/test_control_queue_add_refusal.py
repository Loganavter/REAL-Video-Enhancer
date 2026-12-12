"""`queue:` and `render:` must refuse on an existing output instead of parking the channel in a modal.

Measured 2026-12-12 on a live instance: a `queue:` request answered only after a person closed the overwrite
question. A thread dump caught the park:

    capture_server.handle -> _add -> addToRenderQueue -> askForOverwrite -> questionToOverride -> confirm

The channel runs on the GUI thread, so that dialog wedges EVERY later request (85 s+ timeouts), not just this one.
The same hole is in `render:`'s `press_add`, which clicks the Add button whose slot is `addToRenderQueue`.
`start:render` already avoids it: it asks the modal's own predicate first and refuses with the dialog's sentence.

The rule pinned here: a control verb asks `addToRenderQueue(ask_overwrite=False)` and lets the WINDOW decide. The
window owns the output-path derivation (including the stale `_(n)` bump), so the channel cannot copy it. When the
derived path already exists the window hands the path back and changes nothing - no row, no file, no dialog - and
the verb answers a refusal with the dialog's own sentence. A person's button still calls with the default True and
still sees the question (the last test below pins that).

Red-before: with `add_to_queue` removed from `queue`/`render` and the plain `window.addToRenderQueue()` /
`addToRenderQueueButton.click()` restored, `test_queue_existing_output_refuses_without_a_dialog` and
`test_render_existing_output_refuses_without_a_dialog` fail because the fake dialog is entered.
"""

from __future__ import annotations

import ast
import json
import os
import sys
import types
from pathlib import Path

import pytest

_ROOT = str(Path(__file__).resolve().parents[2])
_ORIGINAL_SYS_PATH = list(sys.path)
if _ROOT in sys.path:
    sys.path.remove(_ROOT)
sys.path.insert(0, _ROOT)
sys.modules.pop("src.constants", None)

try:  # pragma: no cover - the branch taken depends on the interpreter
    import cpuinfo  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    _cpuinfo = types.ModuleType("cpuinfo")
    _cpuinfo.get_cpu_info = lambda *args, **kwargs: {}
    sys.modules["cpuinfo"] = _cpuinfo
try:  # pragma: no cover
    import pypresence  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    _presence = types.ModuleType("pypresence")
    _presence.Presence = object
    sys.modules["pypresence"] = _presence

pytest.importorskip("PySide6")

from PySide6.QtCore import QTimer  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QProgressBar, QPushButton, QStackedWidget, QWidget  # noqa: E402

from src.ui.tabs.ProcessTab import OVERWRITE_QUESTION  # noqa: E402
from src.ui.capture import capture_server  # noqa: E402

sys.path[:] = _ORIGINAL_SYS_PATH


# --- the window's real add, on a stand-in (the shipped source, not a copy) -------------------------------


def _window_methods(*names: str, namespace: dict | None = None) -> dict:
    """Compile the named `MainWindow` methods from the shipped file (the pattern of `test_output_path_concat`)."""
    source = (Path(_ROOT) / "REAL-Video-Enhancer.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    main = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MainWindow")
    found = [node for node in main.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in found} == set(names), f"missing methods: {set(names) - {n.name for n in found}}"
    scope: dict = dict(namespace or {})
    exec(compile(ast.Module(body=found, type_ignores=[]), "REAL-Video-Enhancer.py", "exec"), scope)
    return {name: scope[name] for name in names}


class _Field:
    def __init__(self, text: str = "") -> None:
        self._text = str(text)

    def setText(self, text) -> None:
        self._text = str(text)

    def text(self) -> str:
        return self._text


class _FixedOutput(_Field):
    """The output field pins the scenario: the verb's `show_path` cannot erase the path under test."""

    def setText(self, text) -> None:
        pass


class _Row:
    def __init__(self, output: str, input_file: str = "") -> None:
        self.outputPath = output
        self.output = output
        self.inputFile = input_file


class _Queue:
    def __init__(self) -> None:
        self.queue: list[_Row] = []

    def getQueue(self):
        return list(self.queue)

    def add(self, row) -> None:
        self.queue.append(row)


class _Dialog:
    """The modal, as a tripwire: entering it is the failure, never an answer."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def __call__(self, path):
        self.calls.append(str(path))
        raise AssertionError("the overwrite dialog was entered by a control verb")


class _Check:
    def __init__(self, checked: bool = False) -> None:
        self.checked = bool(checked)

    def isChecked(self) -> bool:
        return self.checked

    def setChecked(self, value) -> None:
        self.checked = bool(value)


class _Combo:
    def __init__(self) -> None:
        self.index = 0

    def count(self) -> int:
        return 1

    def itemText(self, index: int) -> str:
        return "2x test model"

    def currentIndex(self) -> int:
        return self.index

    def setCurrentIndex(self, index: int) -> None:
        self.index = index


class _Settings:
    def __init__(self) -> None:
        self.settings: dict = {}

    def readSettings(self) -> None:
        pass

    def writeSetting(self, key, value) -> None:
        self.settings[key] = value


class _Button:
    def click(self) -> None:
        raise AssertionError("the transport was pressed by a control verb")


# --- the real `addToRenderQueue`, offscreen -------------------------------------------------------------


def _add_window(output: str, dialog: _Dialog):
    window = types.SimpleNamespace(
        settings=_Settings(),
        page_handles=types.SimpleNamespace(general=types.SimpleNamespace(
            inputFileText=_Field("clip.mp4"), outputFileText=_Field(output))),
        renderQueue=_Queue(),
        videoProbePending=None,
        processTab=types.SimpleNamespace(askForOverwrite=dialog, refreshQueueRows=lambda: None),
    )
    row_factory = lambda: _Row(output, "clip.mp4")
    window.getCurrentRenderOptions = row_factory
    # Ownership of the derivation is the subject, not the derivation itself: a path that is one path and a chosen
    # path skips both re-derivation branches, leaving the overwrite decision as the only variable.
    paths = types.SimpleNamespace(
        is_single_path=lambda path: True,
        is_choice_for=lambda settings, input_file: True,
    )
    methods = _window_methods("addToRenderQueue", namespace={
        "os": os, "output_path_io": paths, "NotificationOverlay": lambda *a, **k: None,
    })
    window.addToRenderQueue = types.MethodType(methods["addToRenderQueue"], window)
    return window


def test_the_real_add_hands_back_the_path_and_never_opens_the_dialog(tmp_path):
    """The shipped method with `ask_overwrite=False`: returns the path, no row, no dialog."""
    existing = tmp_path / "out.mkv"
    existing.write_bytes(b"old render")
    dialog = _Dialog()
    window = _add_window(str(existing), dialog)

    returned = window.addToRenderQueue(ask_overwrite=False)

    assert returned == str(existing)
    assert dialog.calls == []
    assert window.renderQueue.getQueue() == [], "a refused add must change nothing"


def test_the_real_add_without_a_collision_behaves_as_before(tmp_path):
    fresh = tmp_path / "new.mkv"
    dialog = _Dialog()
    window = _add_window(str(fresh), dialog)

    assert window.addToRenderQueue(ask_overwrite=False) is None
    assert dialog.calls == []
    assert [row.outputPath for row in window.renderQueue.getQueue()] == [str(fresh)]


def test_the_persons_button_still_asks_the_question(tmp_path):
    """Only the control verb opts out: the button keeps the default True and still opens the dialog."""
    existing = tmp_path / "out.mkv"
    existing.write_bytes(b"old render")
    dialog = _Dialog()
    window = _add_window(str(existing), dialog)

    with pytest.raises(AssertionError, match="overwrite dialog was entered"):
        window.addToRenderQueue()
    assert dialog.calls == [str(existing)]


# --- the channel, driven through the files a client writes ---------------------------------------------


class _Window(QWidget):
    """The smallest window `install()` can walk, with an add whose dialog is a tripwire."""

    def __init__(self, output: str) -> None:
        super().__init__()
        self.setObjectName("queueRefusalWindow")
        self.resize(420, 320)
        self.stack = QStackedWidget(self)
        self.stack.setObjectName("stackedWidget")
        self.stack.setGeometry(0, 0, 420, 320)
        for index in range(2):
            page = QWidget(self.stack)
            page.setObjectName(f"page{index}")
            self.stack.addWidget(page)
        self.dialog = _Dialog()
        self.output_field = _FixedOutput(output)
        self.input_field = _Field("clip.mp4")
        self.renderQueue = _Queue()
        self.settings = _Settings()
        self.videoLength = 5
        self.videoProbePending = None
        self._batchProbe = None
        self.processTab = types.SimpleNamespace(
            askForOverwrite=self.dialog, refreshQueueRows=lambda: None,
            renderProcess=None, _render_state="idle", status="")
        self.page_handles = types.SimpleNamespace(
            menu=types.SimpleNamespace(stackedWidget=self.stack),
            proc=types.SimpleNamespace(startRenderButton=_Button(), progressBar=QProgressBar(self)),
            general=types.SimpleNamespace(
                inputFileText=self.input_field, outputFileText=self.output_field,
                backendComboBox=None, addToRenderQueueButton=types.SimpleNamespace(click=self.dialog),
                upscaleCheckBox=_Check(True), interpolateCheckBox=_Check(False),
                deblurCheckBox=_Check(False), denoiseCheckBox=_Check(False),
                decompressCheckBox=_Check(False), upscaleModelComboBox=_Combo()),
            queue=types.SimpleNamespace(renderQueueListWidget=types.SimpleNamespace(
                count=lambda: len(self.renderQueue.queue))),
            encoder=types.SimpleNamespace(encoder=None),
        )

    def loadVideo(self, path, multi_file: bool = False) -> None:
        pass

    def addToRenderQueue(self, ask_overwrite: bool = True):
        path = self.output_field.text()
        if os.path.isfile(path):
            if ask_overwrite:
                return self.dialog(path)
            return path
        self.renderQueue.add(_Row(path, self.input_field.text()))
        return None


def _channel(window: _Window, tmp_path: Path, monkeypatch) -> Path:
    monkeypatch.setenv("RVE_UI_CAPTURE_SERVER", str(tmp_path))
    monkeypatch.setenv("RVE_UI_CAPTURE_DELAY_MS", "0")
    monkeypatch.setenv("RVE_UI_CAPTURE_STEP_MS", "0")
    window.show()
    QTest.qWait(20)
    capture_server.install(window)
    assert _wait_for(tmp_path / "ready"), "the channel never armed"
    return tmp_path


def _wait_for(path: Path, timeout: float = 10.0) -> bool:
    deadline = __import__("time").monotonic() + timeout
    while __import__("time").monotonic() < deadline:
        if path.exists():
            return True
        QTest.qWait(20)
    return path.exists()


def _ask(root: Path, request_id: str, verb: str, timeout: float = 20.0) -> dict:
    requests = root / "requests"
    requests.mkdir(exist_ok=True)
    stage = requests / f".{request_id}.tmp"
    stage.write_text(verb, encoding="utf-8")
    os.replace(stage, requests / request_id)
    answer = root / "answers" / f"{request_id}.json"
    if not _wait_for(answer, timeout):
        pytest.fail(f"no answer for {request_id} ({verb!r}) within {timeout} s - the verb said nothing")
    return json.loads(answer.read_text(encoding="utf-8"))


@pytest.fixture
def window_factory():
    made: list[QWidget] = []

    def make(output: str) -> _Window:
        window = _Window(output)
        made.append(window)
        return window

    yield make
    for window in made:
        window.close()


def test_queue_existing_output_refuses_without_a_dialog(qapp, window_factory, tmp_path, monkeypatch):
    """The measured park: `queue:<file>` whose output exists answers a refusal; the modal is never entered."""
    existing = tmp_path / "out.mkv"
    existing.write_bytes(b"old render")
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"clip")
    window = window_factory(str(existing))
    root = _channel(window, tmp_path, monkeypatch)

    payload = _ask(root, "q1", f"queue:{clip}")

    assert payload["error"] == OVERWRITE_QUESTION, "the refusal carries the dialog's OWN sentence"
    assert payload["refused"] == "overwrite"
    assert payload["output"] == str(existing)
    assert payload["rows"] == 0, "nothing was queued"
    assert window.dialog.calls == [], "the overwrite dialog was entered - the channel would park"
    (root / "quit").write_text("", encoding="utf-8")


def test_render_existing_output_refuses_without_a_dialog(qapp, window_factory, tmp_path, monkeypatch):
    """`render:`'s Add press reaches the same add path; it must refuse too, not click into the modal."""
    existing = tmp_path / "out.mkv"
    existing.write_bytes(b"old render")
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"clip")
    window = window_factory(str(existing))
    root = _channel(window, tmp_path, monkeypatch)

    payload = _ask(root, "r1", f"render:{clip}")

    assert payload["finished"] is False
    assert payload["started"] is False
    assert payload["error"] == OVERWRITE_QUESTION
    assert payload["refused"] == "overwrite"
    assert payload["output"] == str(existing)
    assert window.dialog.calls == [], "the overwrite dialog was entered - the channel would park"
    (root / "quit").write_text("", encoding="utf-8")


def test_a_fresh_output_still_queues_and_answers_as_before(qapp, window_factory, tmp_path, monkeypatch):
    """Nothing to ask: the verb adds the row and keeps today's answer."""
    fresh = tmp_path / "new.mkv"
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"clip")
    window = window_factory(str(fresh))
    root = _channel(window, tmp_path, monkeypatch)

    payload = _ask(root, "q2", f"queue:{clip}")

    assert payload["error"] is None
    assert payload["rows"] == 1
    assert window.dialog.calls == []
    (root / "quit").write_text("", encoding="utf-8")


def test_the_channel_does_not_restate_the_path_derivation():
    """No second copy of `isfile`/the output name in the channel: the window owns that decision."""
    source = (Path(_ROOT) / "src/ui/capture/capture_server.py").read_text(encoding="utf-8")
    assert "add_to_queue(window)" in source, "the verbs must delegate the add to the window"
    assert "ask_overwrite=False" in source, "the channel must opt out of the modal"
    assert "def overwrite_prompt_path" not in source
    assert "def would_ask_for_overwrite" not in source
