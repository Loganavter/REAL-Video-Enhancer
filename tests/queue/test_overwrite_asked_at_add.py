"""The overwrite question belongs to the moment the row is queued, not to the moment the render starts.

Reported 2026-12-08: the notice appeared on the first press of Start, long after the file had been added, when the
answer could no longer change the thing it was about (the output path was chosen at add time). The old shape asked in
`startRender` for every queued row.

The contract now: `addToRenderQueue` asks, before the row enters the queue; a "No" adds nothing and touches no file; a
"Yes" is recorded on the row (`RenderOptions.overwrite_approved`), and the start pass skips rows that carry it. That
pass still exists for rows nobody asked about - restored or programmatically queued, and a file created after the add.

The order inside `addToRenderQueue` is pinned structurally, the way `test_overwrite_asked_first.py` pins it for
`startRender`: the fault is structural (a question in the wrong place), so the test reads the source's call order and
then exercises the two behaviours it protects.
"""

from __future__ import annotations

import ast
import types
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "REAL-Video-Enhancer.py"


def _process_tab():
    """`ProcessTab` imports `DiscordRPC` -> `pypresence`, optional on this interpreter (the house pattern)."""
    import sys
    import types as _types

    try:  # pragma: no cover - the branch depends on the interpreter
        import pypresence  # noqa: F401
    except ModuleNotFoundError:  # pragma: no cover
        _presence = _types.ModuleType("pypresence")
        _presence.Presence = object
        sys.modules["pypresence"] = _presence
    from src.ui.tabs.ProcessTab import ProcessTab

    return ProcessTab


def _body(name: str) -> ast.FunctionDef:
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"MainWindow.{name} not found - did it get renamed?")


def _call_lines(body, attr: str) -> list[int]:
    return [
        node.lineno
        for node in ast.walk(body)
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == attr
    ]


def _write_calls(body) -> list[ast.Call]:
    """The `add` calls that actually append a row.

    `QueueService.add(..., overwrite=False)` is the DECISION (it answers `OverwriteRequired` and mutates
    nothing); the append is the retry with `overwrite=True` after the person answers. Only the latter is
    "the row enters the queue", so the order test compares the question against it.
    """
    calls = []
    for node in ast.walk(body):
        if not isinstance(node, ast.Call) or getattr(node.func, "attr", "") != "add":
            continue
        overwrite = next((kw.value for kw in node.keywords if kw.arg == "overwrite"), None)
        if isinstance(overwrite, ast.Constant) and overwrite.value is False:
            continue
        calls.append(node)
    return calls


def test_the_question_is_asked_before_the_row_enters_the_queue():
    body = _body("addToRenderQueue")
    asked = _call_lines(body, "askForOverwrite")
    added = [call.lineno for call in _write_calls(body)]
    assert asked, "addToRenderQueue must ask the overwrite question itself"
    assert added, "the add calls are gone - this test is about their order, not their removal"
    assert min(asked) < min(added), (
        f"the overwrite question (line {min(asked)}) must come before the queue add (line {min(added)}): "
        "asking at start is what the report was about")


def test_an_approved_row_is_not_asked_again_at_start():
    ProcessTab = _process_tab()
    asked: list[str] = []
    tab = ProcessTab.__new__(ProcessTab)

    def asking(path):
        asked.append(path)
        return True

    tab.askForOverwrite = asking
    approved = types.SimpleNamespace(outputPath="/out/approved.mkv", overwrite_approved=True)
    open_row = types.SimpleNamespace(outputPath="/out/open.mkv", overwrite_approved=False)
    queue = types.SimpleNamespace(getQueue=lambda: [approved, open_row])

    assert tab.checkForOverwrite(queue) is True
    assert asked == ["/out/open.mkv"], "a row the person already answered for was asked again at start"


def test_a_no_at_start_stops_it_and_leaves_that_row_unapproved():
    ProcessTab = _process_tab()
    tab = ProcessTab.__new__(ProcessTab)
    tab.askForOverwrite = lambda path: False
    row = types.SimpleNamespace(outputPath="/out/x.mkv", overwrite_approved=False)
    queue = types.SimpleNamespace(getQueue=lambda: [row])

    assert tab.checkForOverwrite(queue) is False
    assert row.overwrite_approved is False, "a refusal must not be recorded as an approval"


def test_a_yes_at_start_records_it_so_a_second_start_does_not_ask(tmp_path):
    """One real question, recorded on the row: the next start does not ask again.

    The file EXISTS here on purpose: that is the only state in which the page asks at all (`would_ask_for_overwrite`),
    and the recording is the answer to a question somebody really answered. `checkForOverwrite` used to mark every row
    it walked past, which is how a retry after a failed attempt carried "approved" for a file nobody had been asked
    about (measured 2026-12-11).
    """
    ProcessTab = _process_tab()
    output = tmp_path / "y.mkv"
    output.write_bytes(b"x")
    asked: list[str] = []
    tab = ProcessTab.__new__(ProcessTab)

    def asking(path):
        asked.append(path)
        return True

    tab.askForOverwrite = asking
    row = types.SimpleNamespace(outputPath=str(output), overwrite_approved=False)
    queue = types.SimpleNamespace(getQueue=lambda: [row])

    assert tab.checkForOverwrite(queue) is True
    assert row.overwrite_approved is True
    assert tab.isOverwrite is True, "the answer this pass was given is what the command must carry"
    assert tab.checkForOverwrite(queue) is True
    assert asked == [str(output)], "the second start asked again for a row already approved"


def test_the_control_channel_ignores_an_approved_row():
    """A verb may never open a modal, so it refuses on the same predicate - which now skips answered rows."""
    from src.ui.tabs.ProcessTab import overwrite_prompt_path

    import tempfile, os

    with tempfile.TemporaryDirectory() as folder:
        existing = os.path.join(folder, "out.mkv")
        open(existing, "w").close()
        approved = types.SimpleNamespace(outputPath=existing, overwrite_approved=True)
        unapproved = types.SimpleNamespace(outputPath=existing, overwrite_approved=False)
        assert overwrite_prompt_path(types.SimpleNamespace(getQueue=lambda: [approved])) is None, (
            "the channel would refuse a start whose question the person already answered")
        assert overwrite_prompt_path(types.SimpleNamespace(getQueue=lambda: [unapproved])) == existing


def test_the_row_carries_the_flag():
    from src.ui.render.RenderQueue import RenderOptions

    assert RenderOptions.__init__.__defaults__ is not None
    options = RenderOptions(
        inputFile="in.mkv", outputPath="out.mkv", videoWidth=1, videoHeight=1, videoFps=1,
        tilingEnabled=False, tilesize="0", videoFrameCount=1, backend="pytorch", modelScale=2,
        interpolateTimes=0, benchmarkMode=False, sloMoMode=False, dyanmicScaleOpticalFlow=False,
        ensemble=False, overwrite_approved=True,
    )
    assert options.overwrite_approved is True
    default = RenderOptions(
        inputFile="in.mkv", outputPath="out.mkv", videoWidth=1, videoHeight=1, videoFps=1,
        tilingEnabled=False, tilesize="0", videoFrameCount=1, backend="pytorch", modelScale=2,
        interpolateTimes=0, benchmarkMode=False, sloMoMode=False, dyanmicScaleOpticalFlow=False,
        ensemble=False,
    )
    assert default.overwrite_approved is False, "an unapproved row must default to 'not asked'"
