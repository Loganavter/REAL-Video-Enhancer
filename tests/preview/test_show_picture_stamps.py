"""The host's `show_picture` is a CARRIER: it forwards the picture's declared origin and instance to the sink.

Measured 2026-12-13 on the owner's own log: a queue frame reached the sink as
`arbitrate queue instance=None t=131.359 origin=RESULT`, i.e. the sink had to DEFAULT the origin from the source name
and had no instance identity at all, although the queue pane declared both and the frame verdict's inputs are exactly
those two facts. The stamps were written on the picture and nothing read them: `show_picture` called `_pane_result`
without either. A test that drives `_pane_result` directly passes over that seam - this file drives the host method.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

_ROOT = str(Path(__file__).resolve().parents[2])
# The app and the backend both own a `src` package. The suite's conftest puts the backend first, so `src.constants`
# would be the backend's module; the app's `ProcessTab` needs its own. The app root goes first for this module and
# the already-imported `src.constants` is dropped, the same dance `tests/seek/test_seek_ceiling.py` documents.
if _ROOT in sys.path:
    sys.path.remove(_ROOT)
sys.path.insert(0, _ROOT)
sys.modules.pop("src.constants", None)

from src.ui.tabs import ProcessTab as module  # noqa: E402


class _Pane:
    """A pane that takes a committed picture (the branch `show_picture` uses for a real preview label)."""

    def set_frame(self, *_args, **_kwargs) -> None:  # pragma: no cover - never called by the spy
        pass


class _Page:
    def __init__(self) -> None:
        self.page_handles = types.SimpleNamespace(proc=types.SimpleNamespace(previewLabel=_Pane()))


def _image(**stamps):
    image = types.SimpleNamespace()
    for key, value in stamps.items():
        setattr(image, key, value)
    return image


def test_show_picture_forwardes_the_declared_origin_and_instance(monkeypatch):
    seen = {}

    def spy(page, pane, moment, image, **kwargs):
        seen.update(kwargs)

    monkeypatch.setattr(module, "_pane_result", spy)
    module.ProcessTab.show_picture(_Page(), "queue", 12.5, _image(origin="INPUT", instance_id=7))
    assert seen.get("origin") == "INPUT", seen
    assert seen.get("instance_id") == 7, seen


def test_an_undeclared_picture_stays_undeclared(monkeypatch):
    """No stamp on the picture means None, never a guess from the source name."""
    seen = {}

    def spy(page, pane, moment, image, **kwargs):
        seen.update(kwargs)

    monkeypatch.setattr(module, "_pane_result", spy)
    module.ProcessTab.show_picture(_Page(), "queue", 1.0, _image())
    assert seen.get("origin") is None
    assert seen.get("instance_id") is None
