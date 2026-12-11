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

from src.ui.tabs.ProcessTab import ProcessTab  # noqa: E402
from src.preview.engine import (  # noqa: E402
    FrameArrived,
    JobFinished,
    JobStarted,
    PauseToggled,
    Press,
    SerialMinted,
    Source,
    SourceOpened,
    TabChanged,
    Cleared,
)
from src.preview.shadow import MismatchView, ShadowEngine, source_of  # noqa: E402
from src.preview.sink import FEED, QUEUE  # noqa: E402
from src.preview.transport import telemetry  # noqa: E402

# The recording pane and the page double are the SAME helpers the contracts suite uses: one lead, one page shape.
_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)
from test_preview_contracts import _RecordingPane, _frame, _picture, _tab  # noqa: E402

sys.path[:] = _ORIGINAL_SYS_PATH


class _Clock:
    """An injectable monotonic clock: a test crosses the 5 s window without sleeping."""

    def __init__(self, now: float = 100.0) -> None:
        self.now = float(now)

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += float(seconds)


def _line(event: str, engine: str, page: str, why: str, **facts) -> dict:
    return {"event": event, "engine": engine, "page": page, "why": why, **facts}


def _owner_line(event: str, engine: str, page: str, why: str, *, serial: int | None = None) -> dict:
    """A tab/start/finish/clear line: the two source names, and the generation when the page reported one."""
    facts: dict = {"source": f"{engine}->{page}"}
    if serial is not None:
        facts["serial"] = int(serial)
    return _line(event, engine, page, why, **facts)


# --- the pure comparison -------------------------------------------------------------------------------


def test_a_scripted_sequence_writes_no_lines_and_the_engine_answers_each_frame():
    """3f step 4: the frames are the ENGINE's own decisions now, so a scripted run carries no frame line at all.

    What is left to compare is everything else (press, hold, tab, finish, clear) - and in this script the page agrees
    with the engine on all of them. The verdicts below are the engine's answers, which ARE the page's since `decide`
    is the only admission.
    """
    rows, clock = [], _Clock()
    shadow = ShadowEngine(rows.append, clock=clock)

    shadow.observe(JobStarted(preview=False, display_attached=True, rendering=True), page=MismatchView(paused=True))
    # 3f 3b: a production start is the hold the page runs - `JobStarted` and then the page's own mint.
    shadow.observe(SerialMinted(serial=1), page=MismatchView())
    verdicts = [
        shadow.decide(FrameArrived(source=Source.FEED, serial=1, seek_answer=1)),   # the loan's answer
        shadow.decide(FrameArrived(source=Source.FEED, serial=1, seek_answer=1)),   # the loan is paid: held
        shadow.decide(FrameArrived(source=Source.FEED, serial=0)),                  # a stranger epoch
    ]
    shadow.observe(Press(serial=1, served=True), page=MismatchView(minted=True))
    shadow.observe(Press(serial=2, served=False), page=MismatchView(minted=False))
    verdicts.append(shadow.decide(FrameArrived(source=Source.FEED, serial=2, seek_answer=1)))
    shadow.observe(PauseToggled(paused=False), page=MismatchView(paused=False))
    shadow.observe(TabChanged(queue_shows_item=True), page=MismatchView(source="queue"))
    shadow.observe(JobFinished(readable=True), page=MismatchView(source="queue"))
    shadow.observe(Cleared(), page=MismatchView(source="queue"))

    assert rows == [], f"every frame is a decision, not a disagreement: {rows}"
    assert verdicts[:3] == [True, False, False], f"one loan frame, then a held pane, then a stranger: {verdicts}"
    assert shadow.state.source is Source.NONE and shadow.state.has_picture is False, \
        "a clear drops the painter with the picture (the sink's clear does the same)"


def test_the_engine_answers_a_loan_frame_and_a_stranger():
    """The strongest adoption row: what used to be "the page dropped it, the engine admitted it" is now one verdict."""
    rows, clock = [], _Clock()
    shadow = ShadowEngine(rows.append, clock=clock)
    shadow.observe(JobStarted(preview=False, display_attached=True, rendering=True), page=MismatchView())
    shadow.observe(SerialMinted(serial=1), page=MismatchView())   # the page's mint (3f 3b)

    assert shadow.decide(FrameArrived(source=Source.FEED, serial=1, seek_answer=1)) is True
    assert shadow.decide(FrameArrived(source=Source.FEED, serial=1, seek_answer=None)) is False, \
        "a streaming frame is not the answer the loan waits for"
    assert rows == [], f"a decision writes no line: {rows}"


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
    assert rows == [_line("press", "no", "yes", "route", serial=0)]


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
        _owner_line("tab", "queue", "feed", "owner"),
    ], f"each event kind names one comparison (a clear names no source: it drops the painter on purpose): {rows}"


# --- the four keys the live session (2026-12-03) reported, one rule each ---------------------------------


def test_a_mint_the_page_makes_is_announced_and_never_compared():
    """Key `why=serial`: the page mints where the engine cannot see it, so its frames arrived one epoch ahead.

    Red before: `SerialMinted` did not exist and the frame of the page's own epoch was refused by the engine
    while the page admitted it. A mint has nothing to compare: it moves the engine's serial and says nothing.
    """
    rows, clock = [], _Clock()
    shadow = ShadowEngine(rows.append, clock=clock)
    shadow.observe(JobStarted(preview=False, display_attached=True, rendering=True), page=MismatchView())
    shadow.observe(SerialMinted(serial=9), page=MismatchView())
    assert rows == [], f"a mint is not a disagreement: {rows}"
    assert shadow.state.serial == 9

    assert shadow.decide(FrameArrived(source=Source.FEED, serial=9, seek_answer=2)) is True, \
        "the page's epoch is the engine's now"
    assert rows == [], f"a decision writes no line: {rows}"


def test_the_open_frame_of_a_newly_opened_decoder_is_the_only_frame_a_held_pane_takes():
    """Key `why=paused`: the first picture a decoder publishes is admitted on a held pane, the second is not.

    Red before: the engine refused the open frame (`engine=refuse page=admit why=paused`), because a held pane
    admitted nothing without an outstanding ask.
    """
    rows, clock = [], _Clock()
    shadow = ShadowEngine(rows.append, clock=clock)
    shadow.observe(JobStarted(preview=False, display_attached=True, rendering=True), page=MismatchView())
    shadow.observe(SerialMinted(serial=1), page=MismatchView())                  # the page's mint (3f 3b)
    assert shadow.decide(FrameArrived(source=Source.FEED, serial=1, seek_answer=1)) is True
    shadow.observe(JobFinished(readable=True), page=MismatchView(source="feed", paused=True))
    assert shadow.decide(FrameArrived(source=Source.FILE, serial=1)) is True

    # A decoder opens on the same pane with no ask outstanding: its own first picture is admitted ...
    shadow.observe(SourceOpened(Source.FILE), page=MismatchView())
    assert shadow.decide(FrameArrived(source=Source.FILE, serial=1)) is True
    assert rows == [], f"a decision writes no line: {rows}"
    assert shadow.state.open_frame is None and shadow.state.has_picture is True

    # ... and the decoder's NEXT picture paints too: a decoder is the pane's playback, not a stream to gate
    # (live 2026-12-03, 3d run 7: the queue item published 0.000 then 0.042 and the page painted both).
    clock.advance(10.0)
    assert shadow.decide(FrameArrived(source=Source.FILE, serial=1, moment=2.0)) is True
    assert rows == [], f"a decoder's own next picture is a decision, not a line: {rows}"
    assert shadow.state.moment == 2.0


def test_a_loan_is_paid_only_by_the_seek_answer_the_page_names():
    """Key `why=loan`: a held pane admits the frame whose seek answer is the one its ask went out with.

    Red before: the engine admitted ANY frame while a loan was pending, so the answer to an older ask closed it
    (`engine=admit page=refuse`) and the answer the page was waiting for found no ask left.
    """
    rows, clock = [], _Clock()
    shadow = ShadowEngine(rows.append, clock=clock)
    shadow.observe(JobStarted(preview=False, display_attached=True, rendering=True), page=MismatchView())
    shadow.observe(Press(serial=1, served=True, seek=5), page=MismatchView(minted=True))
    assert shadow.state.serial == 2 and shadow.state.loan_seek == 5

    assert shadow.decide(FrameArrived(source=Source.FEED, serial=2, seek_answer=4)) is False, \
        "an older answer is not the ask"
    assert rows == [], f"a decision writes no line: {rows}"
    assert shadow.state.loan_pending is True, "the ask survives the picture that was not its answer"

    clock.advance(10.0)
    assert shadow.decide(FrameArrived(source=Source.FEED, serial=2, seek_answer=5)) is True
    assert rows == [], f"the ask's own answer is a decision, not a line: {rows}"
    assert shadow.state.loan_pending is False


def test_a_finish_compares_only_the_hold_and_the_next_frame_compares_the_source():
    """Key `why=source` on `finish`: the comparison runs before the hand-over paints, so the sink still says `feed`.

    Red before: every readable finish wrote `finish/engine=file/page=feed/why=source`. The page names only the
    hold at a finish; the new source is the next frame's fact, and that frame already compares its own source.
    """
    rows, clock = [], _Clock()
    shadow = ShadowEngine(rows.append, clock=clock)
    shadow.observe(JobStarted(preview=False, display_attached=True, rendering=True), page=MismatchView())
    shadow.observe(SerialMinted(serial=1), page=MismatchView())                  # the page's mint (3f 3b)

    shadow.observe(JobFinished(readable=True), page=MismatchView(source="feed", paused=True))
    assert rows == [], f"a finish does not compare the sink's source: {rows}"
    assert shadow.state.source is Source.FILE
    assert shadow.state.loan_pending is True and shadow.state.loan_source is Source.FILE

    shadow.observe(SourceOpened(Source.FILE), page=MismatchView())
    assert shadow.decide(FrameArrived(source=Source.FILE, serial=1)) is True
    assert rows == [] and shadow.state.has_picture is True, "the file's own first frame is the new epoch's proof"

    # A stranger the file's epoch does not name is the ENGINE's refusal now, and a refusal is silent.
    assert shadow.decide(FrameArrived(source=Source.FEED, serial=1)) is False
    assert rows == [], f"a stranger is a decision, not a line: {rows}"


def test_the_five_second_dedupe_is_per_mismatch_key():
    """Same (event, engine, page, why) twice in 5 s is one line; after 5 s it speaks again; a new key speaks now.

    The key is a PRESS mismatch here: since 3f step 4 a frame is a decision, not a comparison, so the dedupe is pinned
    on a fact the shadow still compares rather than on one it no longer sees.
    """
    rows, clock = [], _Clock()
    shadow = ShadowEngine(rows.append, clock=clock)
    shadow.observe(JobStarted(preview=False, display_attached=True, rendering=True), page=MismatchView())
    shadow.observe(SerialMinted(serial=1), page=MismatchView())                  # the page's mint (3f 3b)
    mismatch = Press(serial=1, served=False)          # the engine refuses; the page says it minted
    view = MismatchView(minted=True)
    expected = _line("press", "no", "yes", "route", serial=1)

    shadow.observe(mismatch, page=view)
    clock.advance(4.9)
    shadow.observe(mismatch, page=view)
    assert rows == [expected], "one fact per window"

    shadow.observe(TabChanged(queue_shows_item=True), page=MismatchView(source="feed"))
    assert len(rows) == 2, "a different mismatch is a different fact"

    clock.advance(0.2)                 # 5.1 s from the first press line
    shadow.observe(mismatch, page=view)
    assert rows[-1] == expected and len(rows) == 3


def test_the_default_logger_writes_one_engine_mismatch_line_at_level_one(monkeypatch):
    """The shipped seam is telemetry's own file: one `engine mismatch` line, level 1, with the four keys.

    Pinned on a HOLD mismatch (`pause/no/yes/hold`): a frame is the engine's decision since 3f step 4 and writes no
    line at any level, so the logger is exercised through a comparison that still exists.
    """
    written = []
    monkeypatch.setattr(telemetry, "event", lambda kind, **fields: written.append((kind, fields)))
    expected = ("engine mismatch", _line("pause", "no", "yes", "hold"))

    def one_mismatch_at(level: int):
        monkeypatch.setattr(telemetry, "level", lambda: level)
        fresh = ShadowEngine()
        fresh.observe(PauseToggled(paused=False), page=MismatchView(paused=True))   # engine plays, page holds

    one_mismatch_at(1)
    assert written == [expected]
    written.clear()
    one_mismatch_at(0)
    assert written == [], "level 0 opts out of the shadow's decision lines"
    written.clear()
    one_mismatch_at(2)
    # Level 2 also carries the per-event trace (the 3d instrument), so the DECISION line must be present among them.
    assert expected in written


def test_source_names_map_once_and_only_to_a_real_source():
    """The sink's four names are the engine's four sources; a poster or a stranger is nobody, never a guess."""
    for name, expected in (("feed", Source.FEED), ("tail", Source.TAIL), ("queue", Source.QUEUE),
                           ("file", Source.FILE), ("poster", Source.NONE), (None, Source.NONE)):
        assert source_of(name) is expected


# --- the wiring: the page keeps deciding ----------------------------------------------------------------


def _primed_tab(pane, rows, *, accepting: bool):
    """A real page double with one job's epoch and the hold the page itself will apply.

    `accepting` is whether the pane takes the FEED frame: playing it does; held it does not, and the engine is
    told the same hold so the two describe one pane.
    """
    tab = _tab(pane, preview=False, paused=not accepting, alive=True)
    tab._shadow = ShadowEngine(rows.append)
    tab._result_generation = 1
    tab._shadow.observe(JobStarted(preview=False, display_attached=True, rendering=True), page=MismatchView())
    # 3f 3b: the production start also announces the PAGE's mint; a hand-built page must say the same number.
    tab._shadow.observe(SerialMinted(serial=int(tab._result_generation)), page=MismatchView())
    tab._shadow.observe(PauseToggled(paused=bool(tab._preview_paused)),
                        page=MismatchView(paused=bool(tab._preview_paused)))
    return tab


def test_an_adopted_refusal_paints_nothing_and_says_nothing(qapp):
    """3f step 2/4: the engine's verdict IS the page's, so a refused frame is refused once, silently.

    The row this replaces asserted a disagreement (`engine=admit page=refuse why=loan`): it could only exist while the
    page kept its own gate beside the engine. Under adoption there is one gate - a stream that names no generation is
    not the answer the start's loan waits for, so nothing paints and no line is written; the answer it DOES wait for
    paints, also silently.
    """
    pane = _RecordingPane()
    rows = []
    tab = _primed_tab(pane, rows, accepting=False)
    sink = tab._sink
    tab._display.seek_answer = None                    # a streaming frame: no answer to any ask
    before = (list(pane.painted), list(pane.refusals), sink.dropped(FEED), sink.current_source(),
              tab._result_generation, tab._preview_paused)

    tab._on_display_frame(_picture("#203040"))

    assert rows == [], f"an adopted refusal is silent: {rows}"
    assert pane.painted == [] and tab._shadow.state.has_picture is False, "the stream did not paint"
    after = (list(pane.painted), list(pane.refusals), sink.dropped(FEED), sink.current_source(),
             tab._result_generation, tab._preview_paused)
    assert after == before, "a refusal moves no page fact"

    # The answer the loan waits for: one picture, one paint, still no line.
    tab._display.seek_answer = 1
    tab._display.media_time = 0.0
    tab._on_display_frame(_picture("#203040"))
    assert rows == [], f"the answer is not a disagreement either: {rows}"
    assert pane.painted, "the loan's answer paints"
    assert tab._shadow.state.has_picture is True and tab._shadow.state.loan_pending is False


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
    """The job start replaces the engine and hands it the page's epoch; the press's mint is read AFTER the route."""
    pane = _RecordingPane()
    rows = []
    tab = _tab(pane, preview=False, paused=True, alive=True)
    tab._shadow = ShadowEngine(rows.append)
    tab._result_generation = 3
    stale = tab._shadow
    tab._hold_pane_at_the_start(display_fed=True)

    assert tab._shadow is not stale, "a job starts a fresh shadow engine"
    assert tab._shadow.state.source is Source.FEED
    assert tab._shadow.state.serial == 3, "the fresh engine is told the page's own epoch (P3d)"
    assert rows == [], f"the page's start hold agrees with the engine: {rows}"

    # The route serves this press and mints the next generation: both sides say "mint".
    assert tab._on_preview_seek(0.5) is True
    assert rows == []
    assert tab._shadow.state.serial == 4 and tab._result_generation == 4


def test_the_page_announces_its_mint_to_the_shadow(qapp):
    """`_next_result_generation` is the page's ONE mint, so it is where the engine hears about it (P3d)."""
    rows = []
    tab = _tab(_RecordingPane(), preview=False, paused=True, alive=True)
    tab._shadow = ShadowEngine(rows.append)
    tab._shadow.observe(JobStarted(preview=False, display_attached=True, rendering=True), page=MismatchView())

    minted = tab._next_result_generation()

    assert rows == [], f"a mint is announced, never compared: {rows}"
    assert minted == 1 and tab._shadow.state.serial == 1


def test_the_press_gives_the_shadow_the_seek_generation_its_ask_went_out_with(qapp):
    """The display ask's generation is the fact the loan is judged by, and the page reads it after the route."""
    pane = _RecordingPane()
    rows = []
    tab = _primed_tab(pane, rows, accepting=False)

    assert tab._on_preview_seek(0.5) is True
    assert rows == [], f"a served press that minted on both sides is silent: {rows}"
    assert tab._seek_generation is not None
    assert tab._shadow.state.loan_seek == int(tab._seek_generation), "the loan names the ask's generation"

    # The answer names the generation the ask went out with: the engine admits it, the page paints it.
    tab._display.seek_answer = int(tab._seek_generation)
    tab._display.media_time = 0.0
    tab._display.seq = 4
    pane.offer(FEED, 0.0, tab._result_generation,
               lambda: tab._on_display_frame(_picture("#306090")))

    assert rows == [], f"the ask and its answer agree: {rows}"
    assert tab._shadow.state.loan_pending is False and pane.painted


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


# --- the second live session (2026-12-03): the two remaining keys, one row each -------------------------


def test_the_start_loan_names_the_generation_it_asked_for(qapp, monkeypatch):
    """Key `loan`: `_request_display_seek` writes a generation, and the engine hears it.

    Red before: the engine's start loan carried `loan_seek=None`, so it admitted the answer to the PREVIOUS ask
    (`engine=admit page=refuse why=loan`) - and the second live session shows exactly that pair of lines, each one
    followed by `source decision why=gap`.

    The page's ask is the fact; `_request_display_seek` now says which generation went out.
    """
    written = []
    monkeypatch.setattr(telemetry, "event", lambda kind, **fields: written.append((kind, fields)))
    monkeypatch.setattr(telemetry, "level", lambda: 1)

    pane = _RecordingPane()
    tab = _tab(pane, preview=False, paused=True, alive=True)
    tab._hold_pane_at_the_start(display_fed=True)          # mints a fresh engine, then asks frame 0

    assert tab._seek_generation is not None, "the display route always names the ask it writes"
    state = tab._shadow.state
    assert state.loan_pending is True and tab._display_loan_fraction == 0.0
    assert state.loan_seek == int(tab._seek_generation), "the engine's ask names the page's generation"
    assert state.loan_target == pytest.approx(0.0), "and the moment it asked for"

    # An answer that names an OLDER generation: the page's own gate refuses it, and so must the engine.
    tab._display.seek_answer = int(tab._seek_generation) - 1
    tab._display.media_time = 0.042
    tab._display.seq = 2
    pane.offer(FEED, 0.042, tab._result_generation, lambda: tab._on_display_frame(_picture("#203040")),
               why="superseded-generation")

    assert pane.painted == [], "the pane refused the superseded answer"
    assert [kind for kind, _ in written if kind == "engine mismatch"] == [], \
        f"both sides refused it: {written}"

    # And the re-ask writes a NEW generation - the loan must follow it, not the one it superseded.
    tab.currentFrame = 5
    tab._display_loan_at = 0.0
    tab._renew_start_loan()
    assert int(tab._seek_generation) == 2, "the re-ask wrote the next generation"
    assert tab._shadow.state.loan_seek == 2, "the engine's ask follows the re-ask it just wrote"
    assert tab._shadow.state.loan_pending is True, "the ask is still outstanding"


def test_the_queue_tab_names_its_painter_before_the_hand_over_publishes(qapp):
    """Key `frame why=source`: the tab is observed BEFORE the hand-over paints, not after it runs.

    The live session's line is right after `pane owner source=queue`: the first picture the hand-over published was
    already gated as the queue's, while the engine still named the painter the tab had covered.

    Red before: `TabChanged` was observed at the END of `_on_inner_tab_changed`, after `_enter_queue_pane` /
    `_leave_queue_pane` had published (a synchronous decoder seek, a clear, a hand-back seek).
    """
    pane = _RecordingPane()
    rows = []
    tab = _tab(pane, preview=False, paused=True, alive=True)
    tab._shadow = ShadowEngine(rows.append)
    tab._shadow.observe(JobStarted(preview=False, display_attached=True, rendering=True), page=MismatchView())
    tab._shadow.observe(PauseToggled(paused=True), page=MismatchView(paused=True))
    tab._result_generation = 1
    tab._shadow.observe(SerialMinted(serial=1), page=MismatchView())
    assert tab._shadow.state.source is Source.FEED

    tab._queue_tab_index = 1
    tab._queue_pane_path = "/items/clip.mkv"
    seen = []

    def hand_over(path):
        # The FIRST thing the hand-over does: publish the item's picture (a decoder seek is queued, but a
        # hand-back seek / a clear is not, and the gate that names the source runs on both).
        seen.append(tab._shadow.state.source)
        pane.offer(QUEUE, 1.0, tab._result_generation,
                   lambda: tab._on_queue_pane_frame(_frame(1.0, index=1)))

    tab._show_queue_item = hand_over
    tab._follow_queue_source = lambda: None
    tab._on_inner_tab_changed(1)

    assert seen == [Source.QUEUE], f"the engine named the queue before the hand-over painted: {seen}"
    assert rows == [], f"the queue frame is not a disagreement: {rows}"
    assert tab._shadow.state.source is Source.QUEUE and tab._shadow.state.covered is Source.FEED

    # Leaving: the hand-back runs under the source the tab covered, not under the queue.
    restored = []
    tab._repaint_render_owner = lambda: restored.append(tab._shadow.state.source)
    tab._on_inner_tab_changed(0)

    assert restored == [Source.FEED], f"the engine restored the painter before the hand-back ran: {restored}"
    assert rows == [], f"the hand-back is not a disagreement either: {rows}"


def test_a_clear_on_an_empty_field_refuses_on_both_sides(qapp):
    """Key `frame why=loan` after a clear: the ask does not outlive the picture the pane lost.

    The live session's `frame cleared gen=5` is a clear on an empty field: `_clear_pane` empties the pane, drops the
    sink's painter and the pair, and `_queue_field_is_empty` refuses EVERY publication after it. An engine that kept
    the tab's ask admitted the next picture (`engine=admit page=refuse why=loan`).

    Red before: `Cleared()` left `loan_pending` set, so the engine admitted the queue frame the page refused.
    """
    pane = _RecordingPane()
    rows = []
    tab = _tab(pane, preview=False, paused=True, alive=False)     # no render: the empty field keeps everyone out
    tab._shadow = ShadowEngine(rows.append)
    tab._shadow.observe(JobStarted(preview=False, display_attached=True, rendering=True), page=MismatchView())
    tab._shadow.observe(PauseToggled(paused=True), page=MismatchView(paused=True))
    tab._result_generation = 1
    tab._shadow.observe(SerialMinted(serial=1), page=MismatchView())

    tab._queue_tab_index = 1
    tab._queue_pane_path = None                                   # an EMPTY field
    tab._on_inner_tab_changed(1)                                  # -> _take_the_empty_field -> _clear_pane

    assert not pane.has_frame() and tab._sink.current_source() is None
    assert tab._shadow.state.loan_pending is False, "the clear took the ask with the picture"
    assert tab._shadow.state.has_picture is False

    pane.offer(QUEUE, 2.0, tab._result_generation,
               lambda: tab._on_queue_pane_frame(_frame(2.0, index=1)),
               why=lambda: "the empty field refuses every publication")
    assert pane.painted == [], "the empty field stays empty"
    assert rows == [], f"both sides refused the late picture: {rows}"


def test_the_observed_event_sequence_is_logged_at_level_two_only(monkeypatch):
    """3d adoption needs the SEQUENCE, not only the disagreements (five sessions inferred it from the page log).

    The tracer is opt-in: level 2 writes one `engine event` line per observed event; level 1 writes none, because one
    line per frame is the flood the default level exists to avoid.
    """
    from src.preview.transport import telemetry          # the module the shadow itself imports
    from src.preview.engine import FrameArrived, JobStarted, Source
    from src.preview.shadow import MismatchView, ShadowEngine

    lines: list[str] = []
    monkeypatch.setattr(telemetry, "event", lambda kind, **fields: lines.append(kind))
    engine = ShadowEngine()

    monkeypatch.setattr(telemetry, "level", lambda: 1)
    engine.observe(JobStarted(rendering=True), page=MismatchView())
    assert "engine event" not in lines, "level 1 must not carry the per-event trace"

    monkeypatch.setattr(telemetry, "level", lambda: 2)
    engine.observe(FrameArrived(source=Source.FEED, serial=engine.state.serial, moment=1.0), page=MismatchView())
    assert lines.count("engine event") == 1, "level 2 must name every observed event"


def test_the_page_names_an_owner_change_that_happened_without_a_tab_switch():
    """3d run 6: the Render Queue tab is already current when its field fills, so no `TabChanged` is emitted.

    `_shadow_owner_named` compares the POLICY's painter with the engine's and sends `OwnerNamed` on a change. It is
    idempotent: the same painter twice is not an event, so a page tick cannot flood the engine with the same fact.
    """
    from src.preview.engine import Source
    from src.preview.shadow import ShadowEngine
    from src.ui.tabs.ProcessTab import ProcessTab

    tab = object.__new__(ProcessTab)
    tab._shadow = ShadowEngine()
    tab._queue_pane_path = "/items/a.mkv"          # the item whose field fills below
    policy = {"source": "feed"}
    tab._active_picture_source = lambda: policy["source"]

    tab._shadow_owner_named()
    assert tab._shadow.state.source is Source.FEED, "the first owner read is adopted"
    tab._shadow_owner_named()
    assert tab._shadow.state.source is Source.FEED, "the same painter is not a change"

    policy["source"] = "queue"                      # the queue field filled while its tab was already current
    tab._shadow_owner_named()
    assert tab._shadow.state.source is Source.QUEUE, "an owner change without a tab switch must reach the engine"
    assert tab._shadow.state.queue_empty is False, "the item that filled the field must be named as an item"


def test_the_owner_read_states_whether_the_queue_field_has_an_item():
    """`OwnerNamed.queue_empty` is written by BOTH producers, and the page's owner read no longer hides the change.

    `queue_pane.show_item` has always stated it (True when the field empties, False when an item lands). The page's
    100 ms owner read omitted the field and returned early on an unchanged NAME - so the one case no name change
    carries, an item leaving a field whose painter stays `queue`, never reached the engine, which then admitted
    pictures of nothing. The flag is the engine's only refusal for an empty field, so it cannot be a default.
    """
    from src.preview.engine import Source
    from src.preview.shadow import ShadowEngine
    from src.ui.tabs.ProcessTab import ProcessTab

    tab = object.__new__(ProcessTab)
    tab._shadow = ShadowEngine()
    tab._queue_pane_path = "/items/a.mkv"
    tab._active_picture_source = lambda: "queue"

    tab._shadow_owner_named()
    assert tab._shadow.state.source is Source.QUEUE, "the item's field is the painter"
    assert tab._shadow.state.queue_empty is False, "an item on the field must say so"

    tab._queue_pane_path = None                     # the field empties; the painter's NAME does not move
    tab._shadow_owner_named()
    assert tab._shadow.state.queue_empty is True, (
        "an emptying queue field must reach the engine even though the painter's name stayed `queue`")
    assert tab._shadow.state.source is Source.QUEUE, "the empty field is still the queue's painter"


def test_the_engine_names_the_painter_once_it_has_spoken_and_the_seed_stays_the_page_s_own(qapp):
    """3f step 1: `_active_picture_source` answers the ENGINE's source once it has one; the owner table is its seed.

    Two halves, both required. The adopted name is what the sink is told (so a tab hand-over after the first
    observation is governed by ONE decision), and the page's own answer stays the SEED - `_shadow_policy_source` must
    keep reading the owner table, because comparing the engine against the adopted name would compare it with itself
    and silence every disagreement the shadow exists to report.
    """
    pane = _RecordingPane()
    rows = []
    tab = _tab(pane, preview=False, paused=True, alive=True)      # a live render: the owner table may name `feed`
    tab._shadow = ShadowEngine(rows.append)

    assert tab._active_picture_source() == "feed", "with no engine answer the owner table seeds the name"
    assert tab._shadow_policy_source() == "feed"

    # The engine is given a DIFFERENT painter than the seed - an item on the queue tab.
    tab._shadow.observe(TabChanged(queue_shows_item=True), page=MismatchView(source="feed"))
    assert tab._shadow.state.source is Source.QUEUE

    assert tab._active_picture_source() == "queue", "the engine's painter is the one the sink is asked about"
    assert tab._shadow_policy_source() == "feed", "the page's own answer is the SEED, not the adopted name"


def test_an_empty_queue_field_is_the_queue_s_but_admits_no_picture(qapp):
    """3f step 1's missing fact: an idle EMPTY field is named `queue` by BOTH sides and paints nothing.

    The owner table answers `QUEUE_FILE` for an empty field (pinned by
    `test_an_empty_queue_field_with_a_live_render_is_the_feed_and_paints`: it owns the field and paints nothing), so the
    engine cannot treat "the queue tab is current" as "the item paints". `TabChanged.queue_empty` carries the
    difference, and the engine admits no frame while it is set.
    """
    from src.preview.sink import QUEUE as QUEUE_NAME

    pane = _RecordingPane()
    rows = []
    tab = _tab(pane, preview=False, paused=True, alive=False)     # no render: an empty field keeps everyone out
    tab._shadow = ShadowEngine(rows.append)
    tab._shadow.observe(JobStarted(preview=False, display_attached=True, rendering=True), page=MismatchView())
    tab._shadow.observe(PauseToggled(paused=True), page=MismatchView(paused=True))
    tab._result_generation = 1
    tab._shadow.observe(SerialMinted(serial=1), page=MismatchView())
    assert tab._shadow.state.source is Source.FEED

    tab._queue_tab_index = 1
    tab._queue_pane_path = None                                   # an EMPTY field
    tab._on_inner_tab_changed(1)                                  # -> _take_the_empty_field -> _clear_pane

    assert tab._shadow.state.source is Source.QUEUE, "the empty field IS the queue's painter"
    assert tab._shadow.state.queue_empty is True
    assert tab._shadow.state.has_picture is False
    assert tab._active_picture_source() == QUEUE_NAME, "the sink is told the field's name"
    assert rows == [], f"both sides name the queue and neither paints: {rows}"

    # A picture offered to the empty field is refused by the engine as well as the page.
    pane.offer(QUEUE, 2.0, tab._result_generation,
               lambda: tab._on_queue_pane_frame(_frame(2.0, index=1)),
               why=lambda: "the empty field refuses every publication")
    assert pane.painted == [], "the empty field stays empty"
    assert rows == [], f"both sides refused the late picture: {rows}"

    # ... and a real item fills the field: the flag clears, the queue's frames are admitted again.
    tab._queue_pane_path = "/items/clip.mkv"
    tab._on_inner_tab_changed(1)
    assert tab._shadow.state.queue_empty is False, "an item on the field ends the empty state"
