"""A served seek closes its press with ONE joinable line.

FIXTURE, NOT A MEASUREMENT. Every ticket, session, chain and log line below is synthetic; no app is booted, no GPU job
is taken, no MCP click is made. The supervisor replays the live route with `click_at` and records the artifact.

Why these pins exist (E1, 2026-12-01): a press declared `route=display`, the backend logged its stages, but the pane
never wrote a close line for `seek_profile` to join - every such generation came out `unmatched=[close]`, so neither
press->pickup nor publish->paint could be attributed. On-demand rendering is gone now: a press reads the file the
renderer WROTE (a finished file's decoder, a queue item, a live tail) or shows the unprocessed plate, and the legacy
display-answer seam fails closed. The close-line pins below ride the decoder route, which is a route that still exists;
the display-only `ts` ordering has no successor because no display press is ever opened.
"""

from __future__ import annotations

import pathlib
import sys
import types
from types import SimpleNamespace

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
_SEARCH = str(ROOT / "harness" / "scripts")
if _SEARCH not in sys.path:
    sys.path.insert(0, _SEARCH)

import seek_profile  # noqa: E402

from src.preview.use_cases import seek  # noqa: E402
from src.preview.transport import press, telemetry  # noqa: E402


# --- synthetic collaborators ------------------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _fake_app_log(monkeypatch):
    """`seek` imports `src.Util.log` lazily; the fake keeps a synthetic press off the real app log."""
    fake = types.ModuleType("src.Util")
    fake.log = lambda *args, **kwargs: None
    monkeypatch.setitem(sys.modules, "src.Util", fake)


@pytest.fixture
def lines(monkeypatch):
    """Capture the pane's records with a fake writer and a fake clock (no file, no app process)."""
    written: list[str] = []
    monkeypatch.setattr(telemetry, "_writer", lambda line, which: written.append(line))
    monkeypatch.setattr(telemetry, "_clock", lambda: 1000.0)
    telemetry._reset(session=True)
    yield written
    telemetry._reset(session=True)


class _FakeSession:
    """One real PressTicket, handed out the way `PreviewSession.press()` hands one to the page."""

    def __init__(self) -> None:
        self.ticket: press.PressTicket | None = None
        self.watches: list[float] = []

    def press(self, **fields) -> press.PressTicket:
        self.ticket = press.PressTicket(**fields)
        return self.ticket

    def watch(self, seconds: float) -> None:
        self.watches.append(float(seconds))


class _FakeChain:
    def __init__(self, generation: int = 1) -> None:
        self.generation = generation
        self.seeks: list[float] = []
        self.wants: list[bool] = []

    def request_seek(self, seconds: float) -> int:
        self.seeks.append(float(seconds))
        return self.generation

    def set_wanted(self, wanted: bool) -> None:
        self.wants.append(bool(wanted))


class _AliveProcess:
    def poll(self):
        return None


def _display_tab(*, generation: int = 1, clip: float = 100.0, produced: float = 0.90):
    """A preview tab whose press lands INSIDE the produced band, so the display route is what answers it.

    These tests are about the close line's fields, not about the band rule: a press past the produced band now paints
    the unprocessed screen and writes nothing (2026-12-08, `test_preview_frame_on_demand`), so the fixtures keep every
    press inside the band.
    """
    session = _FakeSession()
    chain = _FakeChain(generation)
    tab = SimpleNamespace(
        isPreview=True,
        _preview_paused=True,
        max_value=100,
        currentFrame=90,
        fps=24,
        _preview_decoder=None,
        _queue_pane_decoder=None,
        _live_tail=None,
        _display=SimpleNamespace(attached=True, seq=12, media_time=62.833, seek_answer=generation),
        renderProcess=_AliveProcess(),
        _display_chain=lambda: chain,
        _clip_duration=lambda owner=None: clip,
        _live_produced_fraction=lambda: produced,
        _press_session=lambda: session,
        _next_result_generation=lambda: 99,
        _update_display_wanted=lambda: None,
        _preview_playhead=0.0,
        _press=None,
        _seek_pressed_at=None,
        _seek_generation=None,
        _seek_target_frame=None,
        _seek_target_s=None,
        _display_seek_pending=False,
    )
    tab._request_display_seek = lambda fraction, hold: seek.request_display_seek(tab, fraction, hold=hold)
    return tab, session, chain


# --- the display close ------------------------------------------------------------------------------------------


def test_a_file_seek_emits_exactly_one_close_line_with_matching_generation(lines):
    """The finished file's decoder answers a press and closes it with ONE line naming the frame it landed on.

    The old pin did this on the display route, whose on-demand frame no longer exists. The requirement survives on
    the file route: one press, one close, the generation it actually answered, and the picture's own identity.
    """
    ticket = press.PressTicket(target_s=62.831, target_frame=1508)
    ticket.decide(route="decoder", answerable=True, generation=1)

    assert ticket.settled(landed=("frame", 1515), landed_gen=1,
                          landed_time=62.833, turnaround_ms=578.2) is True
    closes = [line for line in lines if telemetry.parse(line)["_event"] == "seek"]
    assert len(closes) == 1, "one press, one close - never two lines for the same answer"
    fields = telemetry.parse(closes[0])
    assert fields["press"] == str(ticket.id)
    assert fields["target_gen"] == "1" and fields["landed_gen"] == "1", "the generation it answered, not a guess"
    assert fields["target_frame"] == "1508" and fields["landed_frame"] == "1515"
    assert fields["landed_time"] == "62.833" and fields["delta_s"] == "+0.002"
    assert fields["turnaround_ms"] == "578.2"
    assert "ts" in fields, "the wall stamp must be on the close line for the cross-process join"

    # A second settlement of the same press writes nothing more.
    assert ticket.settled(landed=("frame", 1515), landed_gen=1,
                          landed_time=62.833, turnaround_ms=1.0) is False
    assert len([line for line in lines if telemetry.parse(line)["_event"] == "seek"]) == 1


def test_a_file_frame_without_media_time_names_no_guess(lines):
    """A decoder frame with no media time still closes the press, without inventing a time or a delta.

    This used to pin the display answer; the file route keeps the same honesty rule for the picture it lands on.
    """
    ticket = press.PressTicket(target_s=2.5, target_frame=60)
    ticket.decide(route="decoder", answerable=True, generation=3)

    assert ticket.settled(landed=("frame", 44), landed_gen=3,
                          landed_time=None, turnaround_ms=120.0) is True
    fields = telemetry.parse([line for line in lines if telemetry.parse(line)["_event"] == "seek"][0])
    assert fields["landed_frame"] == "44" and fields["landed_gen"] == "3"
    assert "landed_time" not in fields and "delta_s" not in fields, "an unstamped frame is not given a guessed time"


# --- the other routes are byte-identical ------------------------------------------------------------------------


def test_decoder_close_line_keeps_the_legacy_field_order(lines):
    ticket = press.PressTicket(target_s=5.0, target_frame=120)
    ticket.decide(route="decoder", answerable=True, generation=7)
    assert ticket.settled(landed=("frame", 120), landed_time=5.0,
                          turnaround_ms=42.0, landed_gen=7) is True

    close = [line for line in lines if telemetry.parse(line)["_event"] == "seek"][0]
    assert "target_frame=120" in close and "landed_frame=120" in close and "turnaround_ms=42.0" in close
    assert close.index("ts=") < close.index("target_gen="), \
        "decoder/tail/queue must stay byte-identical: their ts is still written before target_gen"
    assert seek_profile.parse_pane(lines)[1][7]["ts"] is None


# --- failed presses write no close ------------------------------------------------------------------------------


def test_refused_superseded_abandoned_and_stale_pictures_emit_no_close(lines):
    for outcome in ("refused", "superseded", "abandoned"):
        ticket = press.PressTicket(target_s=1.0, target_frame=None)
        ticket.decide(route="display", answerable=True, generation=1)
        getattr(ticket, outcome)("synthetic" if outcome != "superseded" else 2)
        tab, _, _ = _display_tab(generation=1)
        tab._press = ticket
        tab._seek_pressed_at = 1000.0
        assert seek.settle_display_answer(tab, landed=("seq", 9), landed_gen=1,
                                          turnaround_ms=5.0) is False, f"{outcome} closed twice"

    # An open display press still refuses a streaming frame (no generation) or an older request's picture.
    tab, _, _ = _display_tab(generation=2)
    assert seek.on_preview_seek(tab, 0.5) is True
    assert seek.settle_display_answer(tab, landed=("seq", 9), landed_gen=None, turnaround_ms=5.0) is False
    assert seek.settle_display_answer(tab, landed=("seq", 9), landed_gen=1, turnaround_ms=5.0) is False
    assert tab._press.open is True
    assert not [line for line in lines if telemetry.parse(line)["_event"] in ("seek", "seek instant")]


# --- the parser and the join ------------------------------------------------------------------------------------


def test_parse_pane_finds_the_file_seek_close_and_joins_it_to_a_backend_stage_line(lines):
    """The join still works on a close line written by the route that serves a press today: the file's decoder."""
    ticket = press.PressTicket(target_s=62.831, target_frame=1508)
    ticket.decide(route="decoder", answerable=True, generation=1)
    assert ticket.settled(landed=("frame", 12), landed_gen=1,
                          landed_time=62.833, turnaround_ms=578.2) is True

    backend = (
        "BACKEND: seek: displayed the frame at 62.831s (frame pts 62.833s) (generation 1, not written to the "
        "export); stages reader=0.1ms decode=121.5ms bytes=0.0ms model=17.9ms publish=0.0ms "
        "backend_total=139.5ms pickup_wall=1000.100\n"
    )
    decides, closes = seek_profile.parse_pane(list(lines))
    served = seek_profile.parse_backend([backend])
    rows = seek_profile.join(decides, closes, served)

    assert len(rows) == 1
    row = rows[0]
    assert row["generation"] == 1 and row["press"] == ticket.id
    assert row["turnaround_ms"] == pytest.approx(578.2)
    assert row["unmatched"] == [], "decide + close + backend all present: no missing side"
    assert row["decode"] == pytest.approx(121.5) and row["model"] == pytest.approx(17.9)
    # The display-only close wrote `ts` AFTER `target_gen`, which is the only order `seek_profile` can read as
    # `publish_to_paint_ms`. With no display route there is no line in that order: the file route keeps the legacy
    # decoder format (ts first), so this join field has no successor. The rest of the join must still be complete.
    assert row["publish_to_paint_ms"] is None
