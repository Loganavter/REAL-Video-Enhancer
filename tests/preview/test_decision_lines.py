"""Phase 6b: every decision that can empty the pane now prints its inputs, losers and winner.

Before this wave the verdicts existed but the log did not: a person read `seek decide route=unprocessed` and could
not tell which rule had won, and `frame cleared` named no cause. The arbitrate line is one line per decision, deduped
on `(subject, winner)`; the busy `producer dropped` line gains the same change-key dedupe and the level contract makes
0 "decisions only", 1 "+ aggregate", 2 "+ per frame". The four replay fixtures stay byte-for-byte: they are an
oracle for the verdicts, and a new log line is not a changed verdict.

Offscreen: real arbiter, sink, engine and widgets where a verdict is needed; fake writer and clock for the lines.
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.preview.arbiter import Verdict  # noqa: E402
from src.preview import engine as engine_mod  # noqa: E402
from src.preview.engine import Cleared, EngineState, JobFinished, LoanAsked, Source, pane_verdict, step  # noqa: E402
from src.preview.frame import FrameRef  # noqa: E402
from src.preview.inputs import PreviewInputs  # noqa: E402
from src.preview.owner import owner_of  # noqa: E402
from src.preview.sink import FILE, PreviewSink  # noqa: E402
from src.preview.transport import telemetry  # noqa: E402
from src.preview.use_cases import seek as seek_use_case  # noqa: E402

pytest.importorskip("PySide6")

from src.preview.file_bridge import FileBridge, TailBridge  # noqa: E402
from src.preview.queue_pane import QueuePaneController  # noqa: E402
from src.preview.shadow import MismatchView, ShadowEngine  # noqa: E402
from src.preview.use_cases import job as job_use_case  # noqa: E402

FIXTURES = _ROOT / "tests" / "fixtures" / "preview_sessions"


@pytest.fixture(autouse=True)
def lines(monkeypatch):
    """A clean writer, level and dedupe set for each test."""
    captured: list[tuple[str, str]] = []
    monkeypatch.delenv(telemetry.ENV_NAME, raising=False)
    telemetry.set_writer(lambda line, which: captured.append((line, which)))
    telemetry.reset_decisions()
    telemetry._reset(session=True)
    yield captured
    telemetry.set_writer(None)
    telemetry.reset_decisions()


def _arbitrate(lines, *needles):
    return [line for line, which in lines if line.startswith("preview: arbitrate ")
            and all(needle in line for needle in needles)]


# -- the line itself --------------------------------------------------------------------------------


def test_one_line_names_inputs_losers_and_winner(lines):
    assert telemetry.arbitrate(
        "press=6", inputs={"source_preview": True, "target_s": 160.255},
        candidates=(("seek.park-unproduced", "park-unproduced"),),
        winner="seek.owner-route", code="owner-route") is True
    assert lines == [(
        'preview: arbitrate press=6 source_preview=True target_s=160.255 '
        '| candidates: seek.park-unproduced(park-unproduced) '
        '| winner=seek.owner-route code=owner-route', "decision")]


def test_a_second_identical_verdict_is_silent_but_a_changed_winner_speaks(lines):
    def call(winner, code):
        telemetry.arbitrate("press=6", inputs={"target_s": 160.255}, candidates=(),
                            winner=winner, code=code)

    call("seek.owner-route", "owner-route")
    call("seek.owner-route", "owner-route")
    assert len(lines) == 1
    call("seek.park-unproduced", "park-unproduced")
    assert len(lines) == 2
    assert "winner=seek.park-unproduced" in lines[-1][0]


def test_arbitrate_is_a_level_zero_decision(monkeypatch, lines):
    monkeypatch.setenv(telemetry.ENV_NAME, "0")
    assert telemetry.level() == 0
    telemetry.arbitrate("pane t=1.000", inputs={"band_s": 0.0}, winner="pane.paint", code="paint")
    assert len(lines) == 1
    assert not any(line.startswith("preview: stats ") for line, _ in lines)


def test_the_unset_level_is_one_not_zero(monkeypatch):
    """The module used to call 0 the default while `level()` answered 1; the comment now says what the code does."""
    monkeypatch.delenv(telemetry.ENV_NAME, raising=False)
    assert telemetry.level() == 1
    source = Path(telemetry.__file__).read_text(encoding="utf-8")
    assert "0 decisions only" in source and "the default" in source
    comment = next(line for line in source.splitlines() if line.startswith("#: `RVE_PREVIEW_LOG`"))
    assert "0 decisions only" in comment and "default" in comment


# -- the three decision sites ------------------------------------------------------------------------


class _Ticket:
    def __init__(self, pid=6):
        self.id = pid
        self.open = True
        self.decided = None

    def decide(self, **fields):
        self.decided = fields
        self.open = False

    def refused(self, why):
        self.decided = {"why": why}
        self.open = False


class _Session:
    def __init__(self):
        self.ticket = _Ticket()

    def press(self, **fields):
        return self.ticket

    def watch(self, target):
        return None


def _seek_tab(*, with_decoder: bool = True):
    """The hand-built page the seek use case reads: a queue item with its own decoder."""
    decoder = types.SimpleNamespace(duration=100.0, seek=lambda target: None) if with_decoder else None
    session = _Session()
    return types.SimpleNamespace(
        fps=24.0, max_value=0, videoFrameCount=0, renderProcess=None, isPreview=False,
        _preview_paused=True, _preview_playhead=0.0,
        _clip_duration=lambda *args, **kwargs: 100.0,
        _live_produced_fraction=lambda: 0.0,
        _queue_pane_owns=True, _queue_pane_decoder=decoder,
        _queue_pane_path="/media/clip.mov", _queue_pane_input="/media/clip.mov",
        _queue_pane_output="", _queue_pane_position=0.0, _queue_item_is_the_job=lambda: False,
        _press_session=lambda: session, _next_result_generation=lambda: 7,
        _show_unprocessed=lambda moment: None, _on_preview_pause_toggled=lambda value: None,
        _seek_fast_frame=None, _preview_decoder=None, _display=None,
        page_handles=types.SimpleNamespace(proc=types.SimpleNamespace(previewLabel=None)),
        currentRenderOptions=types.SimpleNamespace(inputFile="", outputPath=""),
    )


def test_the_seek_site_names_the_rule_that_won_the_press(lines):
    tab = _seek_tab()
    assert seek_use_case.on_preview_seek(tab, 0.5) is True
    found = _arbitrate(lines, "press=6", "source_preview=True", "winner=seek.owner-route")
    assert len(found) == 1, found
    assert "candidates:" in found[0] and "code=owner-route" in found[0]
    # A drag on the same press repeats the verdict: no second line. Use the SAME ticket so the subject is stable.
    session = tab._press_session()
    tab._press_session = lambda: session
    seek_use_case.on_preview_seek(tab, 0.5)
    assert len(_arbitrate(lines, "press=6")) == 1, lines


def test_the_pane_site_names_band_ceiling_and_plate_and_reduced_candidates(lines):
    facts = dict(source_preview=False, failed=False, has_picture=True, duration=406.74,
                 band_s=3.0, askable_s=406.74, moment_s=1.0, fps=24.0, source="file")
    pane_verdict(**facts)
    pane_verdict(**facts)
    found = _arbitrate(lines, "pane t=1.000", "winner=pane.paint")
    assert len(found) == 1, found
    for field in ("band_s=3.0", "askable_s=406.74", "plate=False"):
        assert field in found[0], found[0]
    pane_verdict(**{**facts, "moment_s": 2.0})
    assert len(_arbitrate(lines, "pane t=2.000")) == 1


def test_the_sink_site_names_the_picture_origin_and_both_serials(lines):
    sink = PreviewSink(active_source=lambda: FILE, current_serial=lambda: 5,
                       commit=lambda moment, image, generation: None)
    frame = FrameRef(FILE, 4, pts=1.5, origin="RESULT", instance_id=7)
    assert sink.present(FILE, frame=frame, commit=lambda: None) is False
    found = _arbitrate(lines, "instance=7", "origin=RESULT", "serial=4", "pane_serial=5",
                       "winner=frame.stale-result")
    assert len(found) == 1, found
    assert "t=1.500" in found[0] and "code=stale-result" in found[0]
    sink.present(FILE, frame=frame, commit=lambda: None)
    assert len(_arbitrate(lines, "instance=7")) == 1
    # The formatter lines stay: they count the refusal; they are not a second decision.
    assert any("why=serial" in line for line, _ in lines), lines


# -- the flood, the clear cause and the guards -------------------------------------------------------


def test_producer_dropped_counts_every_drop_but_prints_once_per_change(monkeypatch, lines):
    for _ in range(4):
        telemetry.note_drop(source="file", why="epoch", origin="RESULT", epoch=3, pane_epoch=9)
    dropped = [line for line, _ in lines if "producer dropped" in line]
    assert len(dropped) == 1, dropped
    assert "epoch=3" in dropped[0] and "pane_epoch=9" in dropped[0]
    assert telemetry.snapshot()["drops"] == 4
    telemetry.note_drop(source="file", why="epoch", origin="RESULT", epoch=4, pane_epoch=9)
    assert len([line for line, _ in lines if "producer dropped" in line]) == 2


def test_legacy_event_call_sites_get_the_same_flood_guard(lines):
    """The funnel files still call `event`; the policy lives in telemetry, not in three call sites."""
    for _ in range(3):
        telemetry.event("producer dropped", source="queue", why="instance", origin="INPUT",
                        epoch=7, pane_epoch=9)
    assert len([line for line, _ in lines if "producer dropped" in line]) == 1
    assert telemetry.snapshot()["drops"] == 3


def test_producer_dropped_is_level_one_but_the_counter_never_stops(monkeypatch, lines):
    monkeypatch.setenv(telemetry.ENV_NAME, "0")
    telemetry.note_drop(source="file", why="instance", origin="INPUT", epoch=3, pane_epoch=9)
    assert lines == [], lines
    assert telemetry.snapshot()["drops"] == 1


def test_frame_clear_names_its_cause(lines):
    telemetry.note_frame(cleared=True, cause="explicit-clear")
    assert any("frame cleared" in line and "cause=explicit-clear" in line for line, _ in lines), lines


def test_the_engine_clear_event_carries_the_cause(lines):
    step(EngineState(has_picture=True), Cleared(cause="stopped-pass"))
    found = [line for line, _ in lines if line.startswith("preview: clear ")]
    assert len(found) == 1 and "why=stopped-pass" in found[0], found


def test_the_owner_line_names_the_inputs_that_chose_the_painter(monkeypatch, lines):
    facts = dict(queue_owns=True, queue_has_item=True, queue_is_live_job=False,
                 queue_has_decoder=True, has_tail=False, has_finished_decoder=False,
                 display_attached=False, is_preview=False, rendering=True,
                 paused=True, seek_pending=False,
                 queue_decoder=object(), tail=None, finished_decoder=None,
                 display=None, feed=None, surface=None)
    owner = owner_of(PreviewInputs(**facts))
    found = [line for line, _ in lines if line.startswith("preview: owner decide ")]
    assert len(found) == 1, found
    for field in ("winner=queue_file", "queue_owns=1", "queue_has_item=1", "rendering=1",
                  "may_paint=0", "may_seek_any=1"):
        assert field in found[0], found[0]
    owner_of(PreviewInputs(**facts))
    assert len([line for line, _ in lines if line.startswith("preview: owner decide ")]) == 1
    assert owner.kind is not None


def test_loan_guards_and_handover_refusals_stop_being_silent(lines):
    step(EngineState(), LoanAsked(source=Source.NONE, serial=1))
    assert any("loan guard" in line and "why=no-loan-of-nobody" in line for line, _ in lines), lines
    step(EngineState(), JobFinished(readable=False, completed=False))
    assert any("handover refused" in line and "why=not-a-completed-readable-file" in line
               for line, _ in lines), lines
    step(EngineState(), engine_mod.JobStarted(preview=True, display_attached=False, rendering=False))
    assert any("handover refused" in line and "why=no-process-or-block" in line for line, _ in lines), lines


def test_poster_guards_name_the_reason_nothing_was_decoded(lines):
    sink = PreviewSink(active_source=lambda: None, current_serial=lambda: 0,
                       commit=lambda moment, image, generation: None)
    sink.ensure_poster("")
    assert any("poster guard" in line and "why=no-path-or-provider" in line for line, _ in lines), lines


def test_request_display_seek_names_why_the_ask_was_not_written(lines):
    tab = types.SimpleNamespace(_display=None, renderProcess=None, _clip_duration=lambda: 10.0)
    assert seek_use_case.request_display_seek(tab, 0.5, hold=True) is False
    assert any("handover refused" in line and "why=no-block" in line for line, _ in lines), lines


# -- the five residual drops (W7) ---------------------------------------------------------------------


def _drops_why(lines, why):
    return [line for line, _ in lines if "producer dropped" in line and f"why={why}" in line]


def test_the_stopped_tail_drop_names_the_tail_and_prints_once_per_change(lines):
    host = types.SimpleNamespace(_live_tail=None, _result_generation=None)
    bridge = TailBridge(host)
    frame = types.SimpleNamespace(instance_id=7, pts=1.0)
    bridge.on_frame(frame)
    bridge.on_frame(frame)
    found = _drops_why(lines, "tail-stopped")
    assert len(found) == 1, found
    for field in ("source=tail", "origin=RESULT", "tail=7", "epoch=7"):
        assert field in found[0], found[0]
    assert telemetry.snapshot()["drops"] == 2         # both frames counted, one line
    bridge.on_frame(types.SimpleNamespace(instance_id=8, pts=1.1))
    assert len(_drops_why(lines, "tail-stopped")) == 2   # a different tail is a new change


def test_the_unopenable_finished_file_names_the_path_and_prints_once(lines):
    host = types.SimpleNamespace(currentRenderOptions=None, _preview_paused=True)
    bridge = FileBridge(host)
    missing = "/definitely/not/a/real/preview-file-2026-12-12.mov"
    bridge.start(missing)
    bridge.start(missing)
    found = [line for line, _ in lines
             if "handover refused" in line and "why=cannot-open-file" in line]
    assert len(found) == 1, found
    assert f"path={missing}" in found[0] and "source=file" in found[0], found[0]


def test_the_queue_frame_guards_name_which_one_and_print_once(lines):
    facts = types.SimpleNamespace(has_sink=True)
    host = types.SimpleNamespace(facts=lambda: facts, sink_accepts=lambda source: False,
                                 generation=lambda: 9)
    pane = QueuePaneController(host)
    frame = types.SimpleNamespace(index=3, pts=1.0)
    producer = types.SimpleNamespace(origin="INPUT")
    pane.on_frame(frame, epoch=9, producer=producer, instance_id=4)
    pane.on_frame(frame, epoch=9, producer=producer, instance_id=4)
    found = _drops_why(lines, "no-painter")
    assert len(found) == 1, found
    for field in ("source=queue", "origin=INPUT", "path=-", "epoch=4", "pane_epoch=9"):
        assert field in found[0], found[0]
    assert not _drops_why(lines, "no-frame"), lines

    host.sink_accepts = lambda source: True
    pane.on_frame(None, epoch=9, producer=producer, instance_id=5)
    pane.on_frame(None, epoch=9, producer=producer, instance_id=5)
    none_found = _drops_why(lines, "no-frame")
    assert len(none_found) == 1, none_found
    assert "epoch=5" in none_found[0] and "pane_epoch=9" in none_found[0], none_found[0]
    assert telemetry.snapshot()["drops"] == 4          # all four drops counted, two lines


def test_the_empty_reopen_names_that_the_pane_has_nothing_to_reopen(lines):
    pane = QueuePaneController(types.SimpleNamespace())
    pane.reopen_at_current()
    pane.reopen_at_current()
    found = [line for line, _ in lines if "why=no-path-to-reopen" in line]
    assert len(found) == 1, found
    assert "handover refused" in found[0] and "source=queue" in found[0], found[0]
    assert "path=-" in found[0], found[0]


def test_the_incomplete_handover_names_the_code_and_keeps_the_frame(lines):
    tab = types.SimpleNamespace(
        return_codes=(1,), _render_failures=(),
        currentRenderOptions=types.SimpleNamespace(isPreview=True, outputPath=""),
        _restoreQueueAfterPreview=lambda: None,
    )
    job_use_case.on_job_finished(tab)
    job_use_case.on_job_finished(tab)
    found = [line for line, _ in lines
             if "handover refused" in line and "why=not-completed" in line]
    assert len(found) == 1, found
    assert "codes=[1]" in found[0] and "pane_frame=kept" in found[0], found[0]
    tab.return_codes = (1, 9)
    job_use_case.on_job_finished(tab)
    assert len([line for line, _ in lines if "why=not-completed" in line]) == 2


def test_the_engine_event_trace_carries_the_clear_cause(monkeypatch, lines):
    monkeypatch.setenv(telemetry.ENV_NAME, "2")
    engine = ShadowEngine()
    engine.observe(Cleared(cause="grey-band-park"), page=MismatchView())
    found = [line for line, _ in lines
             if line.startswith("preview: engine event ") and "what=Cleared" in line]
    assert len(found) == 1, found
    assert "cause=grey-band-park" in found[0], found[0]
    engine.observe(JobFinished(readable=True, completed=True), page=MismatchView())
    other = [line for line, _ in lines if "what=JobFinished" in line]
    assert other and "cause=" not in other[-1], other   # a non-clear keeps its frozen shape


# -- the oracle --------------------------------------------------------------------------------------


def test_the_replay_fixtures_are_untouched():
    for path in sorted(FIXTURES.glob("*.json")):
        raw = path.read_text(encoding="utf-8")
        assert "/home/" not in raw and "/root/" not in raw        # the sanitiser's contract
        frozen = json.loads(raw)
        assert "presses" in frozen["expected"] and "seek_replay" in frozen["expected"]
        assert len(frozen["expected"]["presses"]) == len(frozen["expected"]["seek_replay"])
    assert len(list(FIXTURES.glob("*.json"))) == 4
