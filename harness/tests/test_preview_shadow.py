"""The engine in SHADOW: it must speak where the page and the engine disagree, and change nothing else.

Plan `previewer-engine-2026-12-03`, phase 3b. The first half of this file is pure: a scripted sequence of events and
`MismatchView`s, an injected logger and an injected clock - no Qt, no page, no pane. The second half is the wiring
proof on a real `object.__new__(ProcessTab)` double with the recording pane from `test_preview_contracts`: the shadow
adds ONE line when the sink refused a picture, and the pane's content and the sink's counters are byte-for-byte the
same with the shadow present and absent. That identity is the point of this wave - the page still decides.

Red-before: with `ShadowEngine.observe` stubbed to return `()` without comparing, every row below that expects a
mismatch line fails (recorded in DONE.md). The behaviour-identity row also fails with the stub removed only from the
wiring, i.e. the two halves are independently pinned.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_ROOT = str(Path(__file__).resolve().parents[2])
_ORIGINAL_SYS_PATH = list(sys.path)
if _ROOT in sys.path:
    sys.path.remove(_ROOT)
sys.path.insert(0, _ROOT)
sys.modules.pop("src.constants", None)

try:  # pragma: no cover - the branch depends on the interpreter
    __import__("cpuinfo")
except ModuleNotFoundError:  # pragma: no cover
    import types

    _cpuinfo = types.ModuleType("cpuinfo")
    _cpuinfo.get_cpu_info = lambda *a, **k: {}
    sys.modules["cpuinfo"] = _cpuinfo
try:  # pragma: no cover
    __import__("pypresence")
except ModuleNotFoundError:  # pragma: no cover
    import types

    _presence = types.ModuleType("pypresence")
    _presence.Presence = object
    sys.modules["pypresence"] = _presence

pytest.importorskip("PySide6")

from src.ui.ProcessTab import ProcessTab  # noqa: E402
from src.ui.preview.engine import (  # noqa: E402
    FrameArrived,
    JobFinished,
    JobStarted,
    PauseToggled,
    Press,
    Source,
    TabChanged,
    Cleared,
)
from src.ui.preview.shadow import MismatchView, ShadowEngine, source_of  # noqa: E402
from src.ui.preview.sink import FEED  # noqa: E402
from src.ui.video import telemetry  # noqa: E402

# The recording pane and the page double are the SAME helpers the contracts suite uses: one lead, one page shape.
_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)
from test_preview_contracts import _RecordingPane, _picture, _tab  # noqa: E402

sys.path[:] = _ORIGINAL_SYS_PATH


class _Clock:
    """An injectable monotonic clock: a test crosses the 5 s window without sleeping."""

    def __init__(self, now: float = 100.0) -> None:
        self.now = float(now)

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += float(seconds)


def _line(event: str, engine: str, page: str, why: str) -> dict:
    return {"event": event, "engine": engine, "page": page, "why": why}


# --- the pure comparison -------------------------------------------------------------------------------


def test_a_scripted_sequence_reports_only_real_disagreements():
    """start -> admit -> refuse -> stale -> press -> resume -> tab -> finish -> clear, one honest line."""
    rows, clock = [], _Clock()
    shadow = ShadowEngine(rows.append, clock=clock)

    script = (
        (JobStarted(preview=False, display_attached=True, rendering=True), MismatchView(paused=True)),
        # The loan's one frame: the engine admits, the page dropped it. This is the only lie in the script.
        (FrameArrived(source=Source.FEED, serial=1), MismatchView(admitted=False)),
        (FrameArrived(source=Source.FEED, serial=1), MismatchView(admitted=False)),
        (FrameArrived(source=Source.FEED, serial=0), MismatchView(admitted=False)),
        (Press(serial=2, served=True), MismatchView(minted=True)),
        (Press(serial=2, served=False), MismatchView(minted=False)),
        (FrameArrived(source=Source.FEED, serial=2), MismatchView(admitted=True)),
        (PauseToggled(paused=False), MismatchView(paused=False)),
        (TabChanged(queue_shows_item=True), MismatchView(source="queue")),
        (JobFinished(readable=True), MismatchView(source="queue")),
        (Cleared(), MismatchView(source="queue")),
    )
    for event, view in script:
        shadow.observe(event, page=view)
        clock.advance(10.0)         # every row is in its own dedupe window

    assert rows == [_line("frame", "admit", "refuse", "loan")], f"the script told one lie: {rows}"
    assert shadow.state.source is Source.QUEUE and shadow.state.has_picture is False


def test_a_frame_refused_by_the_page_but_admitted_by_the_engine_logs_exactly_one_line():
    """The strongest pure row: the one-frame loan admits, the page dropped the picture; one line, no flood."""
    rows, clock = [], _Clock()
    shadow = ShadowEngine(rows.append, clock=clock)
    shadow.observe(JobStarted(preview=False, display_attached=True, rendering=True), page=MismatchView())

    for _ in range(3):
        shadow.observe(FrameArrived(source=Source.FEED, serial=1), page=MismatchView(admitted=False))

    assert rows == [_line("frame", "admit", "refuse", "loan")], f"60 frames are one fact: {rows}"


def test_a_refused_press_with_no_mint_on_both_sides_logs_nothing():
    """A refusal that both sides agree on is silent, and it leaves the engine's mint exactly where it stood."""
    rows, clock = [], _Clock()
    shadow = ShadowEngine(rows.append, clock=clock)
    effects = shadow.observe(Press(serial=0, served=False), page=MismatchView(minted=False))
    assert effects == ()
    assert rows == []
    assert shadow.state.serial == 0 and shadow.state.loan_pending is False

    # The mirror case: the engine refuses but the page minted - one line, not a silence.
    shadow.observe(Press(serial=0, served=False), page=MismatchView(minted=True))
    assert rows == [_line("press", "no", "yes", "route")]


def test_each_named_event_kind_has_its_own_comparison():
    """Pause, tab and the job events compare only what the page named; `None` stays silent."""
    rows, clock = [], _Clock()
    shadow = ShadowEngine(rows.append, clock=clock)
    shadow.observe(JobStarted(preview=False, display_attached=True, rendering=True), page=MismatchView())

    shadow.observe(PauseToggled(paused=True), page=MismatchView(paused=True))
    shadow.observe(TabChanged(queue_shows_item=False), page=MismatchView(source=None))
    shadow.observe(JobFinished(readable=False), page=MismatchView(source=None, paused=None))
    shadow.observe(Cleared(), page=MismatchView(source=None))
    assert rows == [], f"an unreported field is not a disagreement: {rows}"

    clock.advance(10.0)
    shadow.observe(PauseToggled(paused=False), page=MismatchView(paused=True))
    clock.advance(10.0)
    shadow.observe(TabChanged(queue_shows_item=True), page=MismatchView(source="feed"))
    clock.advance(10.0)
    shadow.observe(Cleared(), page=MismatchView(source="tail"))
    assert rows == [
        _line("pause", "no", "yes", "hold"),
        _line("tab", "queue", "feed", "owner"),
        _line("clear", "queue", "tail", "source"),
    ], f"each event kind names one comparison: {rows}"


def test_the_five_second_dedupe_is_per_mismatch_key():
    """Same (event, engine, page, why) twice in 5 s is one line; after 5 s it speaks again; a new key speaks now."""
    rows, clock = [], _Clock()
    shadow = ShadowEngine(rows.append, clock=clock)
    shadow.observe(JobStarted(preview=False, display_attached=True, rendering=True), page=MismatchView())
    shadow.observe(PauseToggled(paused=False), page=MismatchView(paused=False))  # playing: every frame admits
    mismatch = FrameArrived(source=Source.FEED, serial=1)
    view = MismatchView(admitted=False)
    expected = _line("frame", "admit", "refuse", "serial")

    shadow.observe(mismatch, page=view)
    clock.advance(4.9)
    shadow.observe(mismatch, page=view)
    assert rows == [expected], "one fact per window"

    shadow.observe(Press(serial=2, served=False), page=MismatchView(minted=True))
    assert len(rows) == 2, "a different mismatch is a different fact"

    clock.advance(0.2)                 # 5.1 s from the first frame line
    shadow.observe(mismatch, page=view)
    assert rows[-1] == expected and len(rows) == 3


def test_the_default_logger_writes_one_engine_mismatch_line_at_level_one(monkeypatch):
    """The shipped seam is telemetry's own file: one `engine mismatch` line, level 1, with the four keys."""
    written = []
    monkeypatch.setattr(telemetry, "event", lambda kind, **fields: written.append((kind, fields)))
    expected = ("engine mismatch", _line("frame", "admit", "refuse", "serial"))

    def one_mismatch_at(level: int):
        monkeypatch.setattr(telemetry, "level", lambda: level)
        fresh = ShadowEngine()
        fresh.observe(JobStarted(preview=False, display_attached=True, rendering=True), page=MismatchView())
        fresh.observe(PauseToggled(paused=False), page=MismatchView(paused=False))
        fresh.observe(FrameArrived(source=Source.FEED, serial=1), page=MismatchView(admitted=False))

    one_mismatch_at(1)
    assert written == [expected]
    written.clear()
    one_mismatch_at(0)
    assert written == [], "level 0 opts out of the shadow's decision lines"
    written.clear()
    one_mismatch_at(2)
    assert written == [expected]


def test_source_names_map_once_and_only_to_a_real_source():
    """The sink's four names are the engine's four sources; a poster or a stranger is nobody, never a guess."""
    for name, expected in (("feed", Source.FEED), ("tail", Source.TAIL), ("queue", Source.QUEUE),
                           ("file", Source.FILE), ("poster", Source.NONE), (None, Source.NONE)):
        assert source_of(name) is expected


# --- the wiring: the page keeps deciding ----------------------------------------------------------------


def _primed_tab(pane, rows, *, accepting: bool):
    """A real page double with one job's epoch, primed so the engine would admit the FEED frame it is shown."""
    tab = _tab(pane, preview=False, paused=True, alive=True)
    tab._shadow = ShadowEngine(rows.append)
    tab._display = tab._display if accepting else None   # no block: the sink's policy refuses FEED
    tab._preview_paused = not accepting                  # a held pane refuses the stream before the sink sees it
    tab._result_generation = 1
    tab._shadow.observe(JobStarted(preview=False, display_attached=True, rendering=True), page=MismatchView())
    return tab


def test_a_refused_display_frame_is_the_only_line_and_the_page_fact_never_moves(qapp):
    """One display frame the sink refused: one `frame/admit/refuse` line, and no picture/counter changed."""
    pane = _RecordingPane()
    rows = []
    tab = _primed_tab(pane, rows, accepting=False)
    sink = tab._sink
    before = (list(pane.painted), list(pane.refusals), sink.dropped(FEED), sink.current_source(),
              tab._result_generation, tab._preview_paused)
    assert sink.accepts(FEED) is False

    tab._on_display_frame(_picture("#203040"))

    assert rows == [_line("frame", "admit", "refuse", "loan")], f"the refusal is the one line: {rows}"
    after = (list(pane.painted), list(pane.refusals), sink.dropped(FEED), sink.current_source(),
             tab._result_generation, tab._preview_paused)
    assert after == before, "the shadow refused nothing, painted nothing and minted nothing"
    assert after[2] == before[2] == 0, "the page refused at its gate, before the sink's counter: unchanged"


def test_the_pane_and_the_sink_are_identical_with_and_without_the_shadow(qapp):
    """The identity assertion of this wave: an ACCEPTED frame adds no line and moves every fact identically."""
    observed = []
    accepted = []
    with_shadow = _primed_tab(_RecordingPane(), observed, accepting=True)
    without = _primed_tab(_RecordingPane(), [], accepting=True)
    del without._shadow                                   # literally no shadow: the old page's path
    assert with_shadow._sink.accepts(FEED) is True

    with_shadow._on_display_frame(_picture("#405060"))
    without._on_display_frame(_picture("#405060"))

    assert observed == [], f"the page and the engine agreed: {observed}"
    def facts(tab):
        pane = tab.page_handles.proc.previewLabel
        return (
            list(pane.painted), list(pane.rows), len(pane.commits), len(pane.refusals), pane.has_frame(),
            tab._sink.dropped(FEED), tab._sink.current_source(),
            tab._result_generation, tab._preview_paused, tab._preview_playhead,
        )

    assert facts(with_shadow) == facts(without), f"the shadow changed the page: {facts(with_shadow)} vs {facts(without)}"


def test_a_fresh_engine_starts_each_job_and_a_press_is_reported_after_the_route(qapp):
    """The job start replaces the engine; the press's `served` and mint are read AFTER the route ran."""
    pane = _RecordingPane()
    rows = []
    tab = _tab(pane, preview=False, paused=True, alive=True)
    tab._shadow = ShadowEngine(rows.append)
    tab._result_generation = 3
    stale = tab._shadow
    tab._hold_pane_at_the_start(display_fed=True)

    assert tab._shadow is not stale, "a job starts a fresh shadow engine"
    assert tab._shadow.state.serial == 1 and tab._shadow.state.source is Source.FEED
    assert rows == [], f"the page's start hold agrees with the engine: {rows}"

    # The route serves this press and mints the next generation: both sides say "mint".
    assert tab._on_preview_seek(0.5) is True
    assert rows == []
    assert tab._shadow.state.serial == 2 and tab._result_generation == 4


def test_the_pause_wiring_feeds_the_shadow_the_page_hold_after_the_event(qapp):
    """The page's own hold after the event is what the shadow sees, not the argument the caller passed."""
    pane = _RecordingPane()
    rows = []
    tab = _tab(pane, preview=False, paused=False, alive=True)
    tab._shadow = ShadowEngine(rows.append)
    tab._shadow.observe(PauseToggled(paused=False), page=MismatchView(paused=False))
    assert tab._shadow.state.paused is False

    # `_tab` stubs this delegator on the double; call the shipped body so the shadow pin runs.
    ProcessTab._on_preview_pause_toggled(tab, True)

    assert rows == [], "the page applied the same hold the engine chose"
    assert tab._shadow.state.paused is True and tab._preview_paused is True
