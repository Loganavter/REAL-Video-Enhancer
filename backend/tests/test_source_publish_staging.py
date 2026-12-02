"""The compare's source half is staged, not copied synchronously in the render loop [p3c-source].

The source half used to resize a tensor on the device and then call `rgb.cpu().numpy().tobytes()` on every
rendered frame while the pane wanted a picture - the exact device stall `DisplayStager` exists to remove from
the display half. The loop now submits and publishes the PREVIOUS staged payload; the media time travels with
that payload so a one-frame-late picture keeps its own identity instead of being renamed to the newest frame.

This interpreter has no torch/cv2: the module is imported with bare stubs (the trick
`backend/tests/test_fps_series.py` uses), and the stubs are removed again at import time so later tests still
skip rather than importing a fake. The RVE logging handlers the app module installs are restored immediately
for the same reason - a module imported at collection time must not change the process's logging for its peers.
"""

from __future__ import annotations

import logging as _logging
import sys
import types

import pytest

_STUBBED = []
for _name in ("torch", "cv2"):
    try:
        __import__(_name)
    except ImportError:
        sys.modules[_name] = types.ModuleType(_name)
        _STUBBED.append(_name)

_RVE_LOGGER = _logging.getLogger("RVE")
_SAVED_HANDLERS = list(_RVE_LOGGER.handlers)
_SAVED_PROPAGATE = _RVE_LOGGER.propagate

_RENDER_VIDEO = pytest.importorskip("backend.src.RenderVideo")

if _STUBBED:
    for _name in _STUBBED:
        sys.modules.pop(_name, None)
    sys.modules.pop("backend.src.RenderVideo", None)

_RVE_LOGGER.handlers[:] = _SAVED_HANDLERS
_RVE_LOGGER.propagate = _SAVED_PROPAGATE

Render = _RENDER_VIDEO.Render

PAYLOAD = b"\x01\x02\x03" * 45   # 9x5 RGB888, the payload the fake stager hands back
FRAME = object()                 # the stager, not this function, knows how to read a frame's tensor


class FakeSourceChannel:
    """Records publishes; `wanted()` is controllable; no shared memory and no torch."""

    def __init__(self, wanted: bool = True):
        self.attached = True
        self._wanted = wanted
        self.publishes = []
        self.raise_on_publish = None

    def wanted(self) -> bool:
        return self._wanted

    def publish(self, payload, width, height, fmt=1, time_s=None, **kwargs):
        if self.raise_on_publish is not None:
            raise self.raise_on_publish
        self.publishes.append((payload, width, height, fmt, time_s))
        return True


class FakeStager:
    """Records takes/submits; `busy()` is controllable; no page-locked buffer and no device."""

    def __init__(self, take_result=None, busy: bool = False):
        self._take_result = take_result
        self._busy = busy
        self.takes = 0
        self.submits = []
        self.boxes = []
        self.raise_on_submit = None

    def take(self):
        self.takes += 1
        previous, self._take_result = self._take_result, None
        return previous

    def busy(self) -> bool:
        return self._busy

    def submit(self, frame, time_s=None):
        if self.raise_on_submit is not None:
            raise self.raise_on_submit
        self.submits.append((frame, time_s))
        return True

    def set_box(self, width, height):
        self.boxes.append((width, height))


def _render(channel, stager):
    render = object.__new__(Render)
    render.sourceChannel = channel
    render.sourceStager = stager
    render._sourcePublishWarned = False
    return render


def test_first_frame_is_submitted_but_not_published():
    channel, stager = FakeSourceChannel(), FakeStager()
    render = _render(channel, stager)
    render._publish_source(FRAME, 1.0)
    assert channel.publishes == []
    assert stager.submits == [(FRAME, 1.0)], "the loop submits; the stager does the resize and the copy"


def test_second_frame_publishes_the_previous_payload_and_submits_again():
    previous = (PAYLOAD, 1, 9, 5, 1.25)
    channel, stager = FakeSourceChannel(), FakeStager(take_result=previous)
    render = _render(channel, stager)
    render._publish_source(FRAME, 2.0)
    assert channel.publishes == [(PAYLOAD, 9, 5, 1, 1.25)], "the payload and its own media time travel together"
    assert stager.submits == [(FRAME, 2.0)]


def test_an_unwanted_pane_costs_nothing():
    channel, stager = FakeSourceChannel(wanted=False), FakeStager(take_result=(PAYLOAD, 1, 9, 5, 1.25))
    render = _render(channel, stager)
    render._publish_source(FRAME, 1.0)
    assert stager.takes == 0
    assert stager.submits == []
    assert channel.publishes == []


def test_a_busy_stager_may_publish_but_does_not_submit():
    previous = (PAYLOAD, 1, 9, 5, 1.25)
    channel, stager = FakeSourceChannel(), FakeStager(take_result=previous, busy=True)
    render = _render(channel, stager)
    render._publish_source(FRAME, 2.0)
    assert channel.publishes == [(PAYLOAD, 9, 5, 1, 1.25)]
    assert stager.submits == [], "nothing is lost: the previous frame is still in flight"


class FakeDisplayBox:
    def __init__(self, announced):
        self.announced = announced
        self.answers = []

    def pending(self):
        result, self.announced = self.announced, None
        return result

    def answer(self, *args):
        self.answers.append(args)


class FakeDisplayChannel:
    slot_size = 640 * 360 * 3

    def fit_announced_box(self, width, height):
        return width - (width & 1), height - (height & 1)


def test_one_pane_resize_fits_both_halves():
    display_stager, source_stager = FakeStager(), FakeStager()
    box = FakeDisplayBox((7, 641, 361))
    render = object.__new__(Render)
    render.displayBox = box
    render.displayStager = display_stager
    render.displayChannel = FakeDisplayChannel()
    render.sourceStager = source_stager
    render._apply_announced_box()
    assert display_stager.boxes == [(640, 360)]
    assert source_stager.boxes == [(640, 360)], "the compare half follows the same announced box"
    assert box.answers == [(7, 641, 361, 640, 360)]


@pytest.mark.parametrize("where", ["publish", "submit"])
def test_a_pane_failure_disables_the_source_channel_once(where, monkeypatch):
    previous = (PAYLOAD, 1, 9, 5, 1.25)
    channel, stager = FakeSourceChannel(), FakeStager(take_result=previous)
    if where == "publish":
        channel.raise_on_publish = RuntimeError("pane vanished")
    else:
        stager.raise_on_submit = RuntimeError("stager vanished")

    warnings = []
    monkeypatch.setattr(_RENDER_VIDEO, "log", warnings.append)

    render = _render(channel, stager)
    render._publish_source(FRAME, 1.0)
    assert render.sourceChannel is None
    assert len(warnings) == 1
    assert "pane decodes its own half" in warnings[0]

    stager.takes = 0
    stager.submits.clear()
    render._publish_source(FRAME, 2.0)
    assert stager.takes == 0
    assert stager.submits == []
    assert len(warnings) == 1, "warned once, not once per frame"
