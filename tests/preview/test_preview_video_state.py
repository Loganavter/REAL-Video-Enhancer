"""The video's own state in the preview log: the pane's phase on every event, the job's word on every change.

Two questions live beside each other and used to be answered by one word. "What is the PANE doing" is the engine's
(`idle`/`ready`/`playing`/`buffering`, rule 9). "What is the VIDEO doing" is the page's - the transport's run word
(`idle`/`running`/`paused`), the backend's phase as the run card shows it (`Rendering`, `Building engine…`, `Failed`)
and the queue row's status (`pending`/`running`/`finished`/`cancelled`/`failed`). Without the second, a file could say
"the pane is ready" about a cancelled job, or "idle" about an engine that has not loaded yet.

Measured 2026-12-12 on a live export: the event line had no phase and the snapshot line no job/row, so "cancelled" and
"finished" were the same reading. These tests pin both halves: the event line always names the phase at level 2, and
the video line is ONE line per change at level 2 and nothing at level 1.
"""

from __future__ import annotations

import pathlib
import sys
import types
from types import SimpleNamespace

import pytest

_ROOTS = pathlib.Path(__file__).resolve().parents[2]
# BOTH the app and the backend own a `src` directory (namespace packages); `ProcessTab` needs the APP's
# `src.constants`, so the app root goes first (the house order of `test_preview_ask.py`).
_ORIGINAL_SYS_PATH = list(sys.path)
if str(_ROOTS) in sys.path:
    sys.path.remove(str(_ROOTS))
sys.path.insert(0, str(_ROOTS))
sys.modules.pop("src.constants", None)
for _name, _attrs in (("cpuinfo", {"get_cpu_info": lambda *args, **kwargs: {}}),
                      ("pypresence", {"Presence": object})):
    try:  # pragma: no cover - the branch depends on the interpreter
        __import__(_name)
    except ModuleNotFoundError:  # pragma: no cover
        _module = types.ModuleType(_name)
        for _key, _value in _attrs.items():
            setattr(_module, _key, _value)
        sys.modules[_name] = _module

pytest.importorskip("PySide6")

from src.preview.engine import Cleared, JobStarted, Wanted  # noqa: E402
from src.preview.shadow import MismatchView, ShadowEngine  # noqa: E402
from src.preview.transport import telemetry  # noqa: E402
from src.ui.tabs.ProcessTab import ProcessTab  # noqa: E402

sys.path[:] = _ORIGINAL_SYS_PATH


@pytest.fixture()
def lines(monkeypatch):
    """A fake writer and a clean module; the level is the test's own."""
    sink: list[str] = []
    telemetry.set_writer(lambda line, _which: sink.append(line))
    telemetry.set_clock(lambda: 0.0)
    telemetry._reset(session=True)
    yield sink
    telemetry.set_writer(None)
    telemetry.set_clock(None)


def _level(monkeypatch, value: str) -> None:
    monkeypatch.setenv(telemetry.ENV_NAME, value)


def test_the_event_line_names_the_panes_phase(monkeypatch, lines):
    """Every engine event carries rule 9's answer, so the file says which pane state an event produced."""
    _level(monkeypatch, "2")
    engine = ShadowEngine()
    engine.observe(Cleared(), page=MismatchView())
    engine.observe(JobStarted(display_attached=True), page=MismatchView())
    cleared = [line for line in lines if "what=Cleared" in line]
    started = [line for line in lines if "what=JobStarted" in line]
    assert cleared and "phase=idle" in cleared[-1], cleared
    assert started and "phase=ready" in started[-1], started   # a feed named, held: a picture, not playing


def test_repeated_no_op_observations_are_not_traced_at_level_two(monkeypatch, lines):
    """Level 2 traces state CHANGES, not every push: repeating the same fact must not flood the file.

    The page reports `DisplayAttached`/`SourcePreview`/`Progressed` on every 100 ms push and `Wanted` on every feed
    tick; the 2026-12-19 session wrote 13 475 `engine event` lines in ~3 minutes, almost all repeats of the same
    state, burying the transitions level 2 exists to show.
    """
    _level(monkeypatch, "2")
    engine = ShadowEngine()
    engine.observe(JobStarted(display_attached=True), page=MismatchView())
    engine.observe(Wanted(True), page=MismatchView())
    before = len(lines)
    engine.observe(Wanted(True), page=MismatchView())
    assert len(lines) == before, "a repeated Wanted (same state object) wrote a trace line"
    engine.observe(Wanted(False), page=MismatchView())
    assert len(lines) == before + 1 and "what=Wanted" in lines[-1], "a real change must still be traced"


def test_the_video_line_is_one_per_change_and_only_at_level_two(monkeypatch, lines):
    """`run`/`job`/`row` change-only: a cancelled job and a finished one are different lines, not one `idle`."""
    row = SimpleNamespace(inputFile="/tmp/clip.mov", state=SimpleNamespace(status="rendering"))
    queue = SimpleNamespace(getQueue=lambda: [row])
    tab = SimpleNamespace(_render_state="running", status="Rendering",
                          currentRenderOptions=SimpleNamespace(inputFile="/tmp/clip.mov"),
                          _queue_pane_input="/tmp/clip.mov",
                          parent=SimpleNamespace(renderQueue=queue))

    _level(monkeypatch, "1")
    ProcessTab._note_video_state(tab)
    assert [line for line in lines if line.startswith("preview: video")] == [], "level 1 must not gain the line"

    _level(monkeypatch, "2")
    ProcessTab._note_video_state(tab)
    ProcessTab._note_video_state(tab)                     # the same triple: no second line
    tab._render_state, tab.status = "idle", ""
    row.state.status = "cancelled"
    ProcessTab._note_video_state(tab)
    lines_video = [line for line in lines if line.startswith("preview: video")]
    assert lines_video == [
        "preview: video run=running job=Rendering row=rendering",
        "preview: video run=idle job=- row=cancelled",
    ], lines_video
