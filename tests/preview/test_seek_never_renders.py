"""A preview seek never runs the model: the picture comes from the frame the renderer WROTE.

Measured 2026-12-13: one seek after a finished export took 10+ s and a scrub stalled the render by a model pass per
step. The backend's on-demand render (`RenderVideo._seek_preview`) is gone, so a press must not write a display ask,
open a one-frame loan, mint a seek generation, or run restoration/upscale on a freshly decoded source frame. A live
render's tail is repositioned on the growing output and publishes the frame it reads from there; past the produced
edge the pane shows the unprocessed plate; an MP4 export whose `+faststart` index is written at close keeps the last
rendered frame and names the reason.

All four cases are driven through the real `on_preview_seek` with a namespace owner - no window, no GPU, no ffmpeg.
The "model-call seam" is pinned two ways: a spy on the page's legacy ask seam that records any use, and a source
check that the backend no longer carries the on-demand decoder or its request take.
"""
from __future__ import annotations

import pathlib
import sys
import types
from types import SimpleNamespace

import pytest

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_ORIGINAL_SYS_PATH = list(sys.path)
if str(_ROOT) in sys.path:
    sys.path.remove(str(_ROOT))
sys.path.insert(0, str(_ROOT))
sys.modules.pop("src.constants", None)

try:  # pragma: no cover - depends on the interpreter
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

from src.preview.use_cases import seek  # noqa: E402

sys.path[:] = _ORIGINAL_SYS_PATH


class _Ticket:
    def __init__(self) -> None:
        self.route = None
        self.reasons: list[str] = []
        self.open = True

    def decide(self, **fields) -> None:
        self.route = fields.get("route")

    def refused(self, reason: str) -> None:
        self.reasons.append(reason)
        self.open = False

    def watch(self, seconds) -> None:
        pass


class _Session:
    def __init__(self) -> None:
        self.tickets: list[_Ticket] = []
        self.watches: list[float] = []

    def press(self, **_fields) -> _Ticket:
        ticket = _Ticket()
        self.tickets.append(ticket)
        return ticket

    def watch(self, seconds) -> None:
        self.watches.append(float(seconds))


class _Tail:
    """The growing output's reader: `seek` only stores a target, its own poll publishes the frame."""

    def __init__(self, edge: float = 5.0) -> None:
        self.produced_seconds = edge
        self.seeks: list[float] = []
        self.publishes = 0

    def seek(self, seconds, *, attempt_past_edge: bool = False) -> None:
        self.seeks.append(float(seconds))

    def publish(self) -> None:
        self.publishes += 1


class _Chain:
    """The retired seek slot: any write here is a model pass that must not happen."""

    def __init__(self) -> None:
        self.seeks: list[float] = []
        self.wants: list[bool] = []

    def request_seek(self, seconds: float) -> int:
        self.seeks.append(float(seconds))
        return 7

    def set_wanted(self, wanted: bool) -> None:
        self.wants.append(bool(wanted))


def _tab(*, tail=None, shown_at=None, live=True):
    session = _Session()
    chain = _Chain()
    plates: list[float] = []
    asks: list[tuple] = []
    tab = SimpleNamespace(
        page_handles=SimpleNamespace(proc=SimpleNamespace(previewLabel=None)),
        isPreview=live,
        _preview_paused=True,
        _preview_decoder=None,
        _queue_pane_decoder=None,
        _live_tail=tail,
        _display=SimpleNamespace(attached=True, request_seek=chain.request_seek,
                                 set_wanted=chain.set_wanted),
        _feed=None,
        renderProcess=SimpleNamespace(poll=lambda: None),
        _result_generation=0,
        _press=None,
        _press_session=lambda: session,
        _clip_duration=lambda owner=None: 10.0,
        _live_timeline=lambda edge: 10.0,
        _live_produced_fraction=lambda: 0.5,
        _next_result_generation=lambda: 1,
        _pane_shown_time=lambda: shown_at,
        _show_unprocessed=plates.append,
        _pane_panning=False,
        # A spy that records any reach into the legacy ask seam: that seam used to run the model.
        _request_display_seek=lambda fraction, *, hold: asks.append((float(fraction), bool(hold))) or False,
    )
    return tab, session, chain, plates, asks


# --- a live press seeks the file -------------------------------------------------------------------

def test_a_live_press_points_the_tail_at_the_target_and_never_asks_the_renderer():
    tail = _Tail(edge=8.0)
    tab, session, chain, plates, asks = _tab(tail=tail)

    assert seek.on_preview_seek(tab, 0.3) is True

    assert tail.seeks == pytest.approx([3.0]), "the tail must be pointed at the target in the written output"
    assert session.watches == pytest.approx([3.0]), "the press closes on the frame the tail will read"
    assert session.tickets[-1].route == "tail"
    assert chain.seeks == [] and chain.wants == [], "no seek slot write and no wanted byte for a press"
    assert asks == [], "the display ask seam was reached - that would have run the model"
    assert plates == [], "the target exists in the file, so no unprocessed plate"


def test_a_press_past_the_produced_edge_takes_the_unprocessed_route():
    tail = _Tail(edge=2.0)
    tab, session, chain, plates, asks = _tab(tail=tail)

    assert seek.on_preview_seek(tab, 0.8) is True

    assert session.tickets[-1].route == "unprocessed"
    assert tail.seeks == [], "there is no frame at that time in the output: the tail must not be asked for one"
    assert plates == pytest.approx([8.0]), "the grey band's plate is shown at the asked moment"
    assert chain.seeks == [] and chain.wants == []
    assert asks == [], "no display ask for a past-band press either"


# --- the model-call seam is gone ------------------------------------------------------------------

def test_the_backend_has_no_on_demand_decode_or_model_pass_for_a_seek():
    source = (_ROOT / "backend" / "rve_backend" / "render_video.py").read_text(encoding="utf-8")
    assert "_seek_preview" not in source, "the backend must not render a requested timestamp"
    assert "_take_seek_request" not in source, "the render loop must not consume a pane request"
    assert "self.seekState" not in source, "the seek request block must be gone"
    assert "self._seekReader" not in source, "the resident seek decoder must be gone"
    # The streaming publish is untouched: playback is not a seek.
    assert "_publish_display" in source and "channel.wanted()" in source


def test_no_seek_route_opens_a_loan_or_a_generation():
    tail = _Tail(edge=8.0)
    tab, session, chain, plates, asks = _tab(tail=tail)
    tab._display_seek_pending = False
    tab._seek_generation = None

    seek.on_preview_seek(tab, 0.25)

    assert tab._display_seek_pending is False, "a seek does not open the pane's ask"
    assert tab._seek_generation is None, "a seek does not mint a seek-slot generation"
    assert not hasattr(tab, "_display_loan_fraction"), "a seek does not open a one-frame loan"


# --- an output that cannot be read while growing fails closed -------------------------------------

def test_an_unreadable_export_keeps_the_last_rendered_frame_and_names_the_reason(monkeypatch):
    lines: list[str] = []
    monkeypatch.setattr(seek, "_log", lambda message, level="info": lines.append(str(message)))
    tab, session, chain, plates, asks = _tab(live=False, tail=None, shown_at=3.0)

    assert seek.on_preview_seek(tab, 0.4) is True

    assert session.tickets[-1].route == "unreadable"
    assert plates == [], "a frame already stands on the pane: keep it"
    assert chain.seeks == [] and chain.wants == []
    assert asks == [], "a +faststart export cannot be seeked through a model pass"
    assert any("+faststart" in line and "no model pass" in line for line in lines), lines


def test_an_unreadable_export_with_no_frame_shows_the_plate(monkeypatch):
    lines: list[str] = []
    monkeypatch.setattr(seek, "_log", lambda message, level="info": lines.append(str(message)))
    tab, session, chain, plates, asks = _tab(live=False, tail=None, shown_at=None)

    assert seek.on_preview_seek(tab, 0.4) is True

    assert plates == pytest.approx([4.0]), "nothing was written yet: the unprocessed plate is honest"
    assert asks == [] and chain.seeks == []
    assert any("+faststart" in line for line in lines), lines
