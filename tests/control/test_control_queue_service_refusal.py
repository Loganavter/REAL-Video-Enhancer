"""Q2: the control channel maps the service's typed refusal, and never opens a dialog.

The Q0 contract (`test_control_queue_add_refusal.py`) pins the shipped window's path-returning
`addToRenderQueue(ask_overwrite=False)`. Q2 moves the overwrite DECISION into `QueueService`, whose
`add(overwrite=False)` answers `OverwriteRequired(paths, message)`. This file pins the channel half:

* a window that speaks the typed API (`addToRenderQueueResult`) has its `OverwriteRequired` passed back
  unchanged by `add_to_queue`;
* the shipped path is wrapped into the same typed shape, carrying the dialog's own sentence - the channel
  never re-derives the path and never imports/calls a modal;
* `queue:` and `render:` map the typed value straight into their wire fields (`refused: "overwrite"`,
  `error` = the message, `output` = the first path), with no dialog entered.

The window fixture is the Q0 one (a bare `QWidget` the channel can walk); this file only adds the typed
method, so the proven channel plumbing is not re-implemented.
"""

from __future__ import annotations

import pytest

from test_control_queue_add_refusal import (_Row, _Window, _ask, _channel,
                                            OVERWRITE_QUESTION)

from src.ui.capture import capture_server
from src.ui.queue.service import Added, OverwriteRequired


class _TypedWindow(_Window):
    """The Q0 window, plus the service's typed add: the dialog tripwire stays armed."""

    def __init__(self, result, *, add_row: bool = False) -> None:
        output = result.paths[0] if isinstance(result, OverwriteRequired) and result.paths else "out.mkv"
        super().__init__(output)
        self._result = result
        self._add_row = add_row

    def addToRenderQueueResult(self, *, overwrite: bool = False):
        if self._add_row:
            self.renderQueue.add(_Row(self.output_field.text(), self.input_field.text()))
        return self._result


@pytest.fixture
def window_factory():
    made: list[_TypedWindow] = []

    def make(result, *, add_row: bool = False) -> _TypedWindow:
        window = _TypedWindow(result, add_row=add_row)
        made.append(window)
        return window

    yield make
    for window in made:
        window.close()


def test_add_to_queue_returns_the_typed_refusal_unchanged(qapp, tmp_path):
    existing = tmp_path / "out.mkv"
    existing.write_bytes(b"old")
    required = OverwriteRequired(paths=(str(existing),), message="ask the person")
    window = _Window(str(existing))
    window.addToRenderQueueResult = lambda *, overwrite=False: required

    assert capture_server.add_to_queue(window) is required


def test_add_to_queue_wraps_the_shipped_paths_with_the_dialog_sentence(qapp, tmp_path):
    """Q0's window hands back a path; the channel names it in the same typed shape."""
    existing = tmp_path / "out.mkv"
    existing.write_bytes(b"old")
    window = _Window(str(existing))

    result = capture_server.add_to_queue(window)

    assert isinstance(result, OverwriteRequired)
    assert result.paths == (str(existing),)
    assert result.message == OVERWRITE_QUESTION


def test_add_to_queue_answers_none_when_the_add_ran(qapp, tmp_path):
    window = _Window(str(tmp_path / "fresh.mkv"))
    window.addToRenderQueueResult = lambda *, overwrite=False: Added(indices=(0,))
    window.renderQueue.add(_Row(str(tmp_path / "fresh.mkv"), "clip.mp4"))

    assert capture_server.add_to_queue(window) is None


def test_queue_verb_maps_the_typed_refusal(qapp, window_factory, tmp_path, monkeypatch):
    existing = tmp_path / "out.mkv"
    existing.write_bytes(b"old render")
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"clip")
    required = OverwriteRequired(paths=(str(existing),), message="the dialog's own sentence")
    window = window_factory(required)
    root = _channel(window, tmp_path, monkeypatch)

    payload = _ask(root, "q1", f"queue:{clip}")

    assert payload["error"] == required.message
    assert payload["refused"] == "overwrite"
    assert payload["output"] == str(existing)
    assert payload["rows"] == 0, "the typed refusal added nothing"
    assert window.dialog.calls == [], "a typed refusal must not enter the dialog"
    (root / "quit").write_text("", encoding="utf-8")


def test_render_verb_maps_the_typed_refusal(qapp, window_factory, tmp_path, monkeypatch):
    existing = tmp_path / "out.mkv"
    existing.write_bytes(b"old render")
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"clip")
    required = OverwriteRequired(paths=(str(existing),), message="the dialog's own sentence")
    window = window_factory(required)
    root = _channel(window, tmp_path, monkeypatch)

    payload = _ask(root, "r1", f"render:{clip}")

    assert payload["started"] is False
    assert payload["refused"] == "overwrite"
    assert payload["output"] == str(existing)
    assert payload["error"] == required.message
    assert window.dialog.calls == [], "a typed refusal must not enter the dialog"
    (root / "quit").write_text("", encoding="utf-8")


def test_a_typed_refusal_with_no_path_does_not_invent_one():
    """`start_render_job`'s unreadable-queue shape has no path; the fields stay honest (None), not "None"."""
    payload = capture_server._start_refusal_payload(None, render_state="idle", queue_rows=0, kind="job")
    assert payload["output"] is None
    assert payload["refused"] == "overwrite"
