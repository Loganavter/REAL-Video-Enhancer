"""The Render Queue tab's preview has a compare, and its source is the SELECTED JOB's input.

Owner, 2026-12-02: "а почему в вкладке рендера превью видео только одно без сравнения с оригом?" - the Render Queue
tab's preview offered no compare while the Process tab did. The refusal was explicit (`_on_original_requested` and
`supply.supply_compare_source` both returned while the queue owned the pane) and its rationale named the FORM's
`currentRenderOptions.inputFile`: decoding that over a queue item would show a different video. True - and beside the
point: the selected queue JOB has its own `inputFile`, so the compare has a correct source.

What is pinned here, offscreen with fakes (no GPU, no `av`, no window):

1. a queue-owned tab opens the compare decoder on the JOB's input, not on `currentRenderOptions.inputFile`;
2. `_on_original_requested` on a queue-owned tab records `_compare_watch` and asks the decoder (no early return);
3. `supply_compare_source` asks at the pane's playhead for a queue item in a pair mode, and warms the decoder in
   `single` - the guard reads the job's input, so an empty form field does not silence the queue item's compare;
4. a selection change A -> B while the decoder is open on A stops it and reopens on B's input;
5. `_show_queue_item` opens the OUTPUT of a `done` job that produced a file, and the INPUT of a pending one;
6. the crop accessor answers the last render's `BORDERS` box only for the file whose render reported it, and `None`
   for any other row (a stranger's rectangle must never crop the source);
7. an arrival that does not answer the pane's moment is re-asked in EVERY mode - the `single` flash included, whose
   cold decoder publishes the file's first frame before the seek lands (owner, 2026-12-02) - and the retry is bounded
   per target, so a decoder that keeps answering the wrong moment stops being asked.

The tab is built with `object.__new__` (the house style of `test_queue_pane.py` / `test_display_wiring.py`), so the
shipped methods are under test and only the decoder is faked.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

_ROOT = str(Path(__file__).resolve().parents[2])
# The app and the backend both live in a `src` namespace package; the suite's conftest puts the backend first. The
# app's `ProcessTab` needs the app's `src.constants`, so the app root goes first for this module (same pattern as
# `test_queue_pane.py` / `test_display_wiring.py`).
_ORIGINAL_SYS_PATH = list(sys.path)
if _ROOT in sys.path:
    sys.path.remove(_ROOT)
sys.path.insert(0, _ROOT)
sys.modules.pop("src.constants", None)

# The app's optional runtime imports: stub them ONLY when the interpreter does not have them.
try:  # pragma: no cover - the branch taken depends on the interpreter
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

from PySide6.QtCore import QObject, Signal  # noqa: E402

from src.ui.video import decode as video_decode  # noqa: E402
from src.ui.ProcessTab import ProcessTab  # noqa: E402
from src.ui.preview.source_register import SourceRegister  # noqa: E402
from src.ui.preview.use_cases import supply  # noqa: E402

# Leave the suite's path order as it was (the app modules are imported and bound now).
sys.path[:] = _ORIGINAL_SYS_PATH

_QUEUE_TAB = 2  # General, Encoder Options, Render Queue, Advanced, Logs


# --- fakes ------------------------------------------------------------------------------------------


class _Signal:
    """A Qt signal's `connect`/`disconnect`/`emit` as the wiring and the fakes use them."""

    def __init__(self) -> None:
        self.slots: list = []

    def connect(self, slot) -> None:
        self.slots.append(slot)

    def disconnect(self, *args) -> None:
        self.slots = []

    def emit(self, *args) -> None:
        for slot in list(self.slots):
            slot(*args)


class _FakeThread:
    """A QThread that never runs a loop (the fake decoder needs no event loop)."""

    def __init__(self) -> None:
        self.started = False

    def start(self) -> None:
        self.started = True

    def quit(self) -> None:
        pass

    def wait(self, *_args) -> bool:
        return True


class _FakeDecoder(QObject):
    """`VideoDecoder` as both the queue pane and the compare use it: it records the file it opened.

    `seek` does NOT emit: a queue seek would run the pane's frame handler, which is not what these tests are about.
    """

    frame_ready = Signal(object)
    opened = Signal(float, float, float)
    error = Signal(str)
    trace = Signal(str)
    instances: list["_FakeDecoder"] = []
    fps = 24.0

    def __init__(self, *args, **kwargs) -> None:
        super().__init__()
        self.kwargs = dict(kwargs)
        self.path: str | None = None
        self.requests: list[tuple[float, dict]] = []
        self.closed = False
        self.pauses = 0
        self.seeks: list[float] = []
        self.thread = None
        _FakeDecoder.instances.append(self)

    # the queue pane's surface
    def open(self, path: str) -> bool:
        self.path = str(path)
        return True

    def close(self) -> None:
        self.closed = True

    def pause(self) -> None:
        self.pauses += 1

    def play(self) -> None:
        pass

    def seek(self, seconds: float) -> None:
        self.seeks.append(float(seconds))

    # the compare's surface
    def moveToThread(self, thread) -> None:      # noqa: N802 - Qt spelling
        self.thread = thread

    def set_trace(self, on) -> None:
        self.trace_on = bool(on)

    def request_frame(self, seconds, **kwargs) -> None:
        self.requests.append((float(seconds), dict(kwargs)))

    @classmethod
    def sources(cls) -> list["_FakeDecoder"]:
        """The compare's decoders (the queue pane's own decoder carries no `content_time`)."""
        return [decoder for decoder in cls.instances if decoder.kwargs.get("content_time")]


class _Pane:
    """The pane API the compare and the queue seeker read; no widget, no paint."""

    def __init__(self, mode: str = "single", moment: float = 1.0) -> None:
        self._mode = mode
        self._moment = moment
        #: Every `set_source` payload, in order. `None` is the gap the pane paints when nothing answers its moment.
        self.sources: list = []

    def view_mode(self) -> str:
        return self._mode

    def shown_time(self) -> float:
        return self._moment

    def shown_moment(self) -> float:
        """The moment the RESULT picture shows - the one lookup `present` makes."""
        return self._moment

    def shown(self) -> str:
        return "result"

    def set_source(self, image) -> None:
        self.sources.append(image)

    def set_result(self, image, **_kwargs) -> None:
        pass

    def has_frame(self) -> bool:
        return True

    def isVisible(self) -> bool:          # noqa: N802 - Qt spelling
        return True


def _frame(pts: float, *, width: int = 4, height: int = 2, index: int = 0):
    """One decoder frame as `transport.on_original_frame` reads it: RGB888 bytes, a size, a stride and its moment."""
    return SimpleNamespace(buffer=bytes(width * height * 3), width=width, height=height,
                           stride=width * 3, pts=float(pts), index=index)


def _job(input_path: str, *, output: str = "", status: str = "pending"):
    return SimpleNamespace(inputFile=input_path, outputPath=output, state=SimpleNamespace(status=status))


def _tab(*, pane=None, jobs=None, owns=True, input_path="", output_path="", shown_path="",
         form_input="/form/other.mkv") -> ProcessTab:
    """A `ProcessTab` shell carrying exactly the state the queue pane and the compare read."""
    tab = object.__new__(ProcessTab)
    tab.page_handles = SimpleNamespace(proc=SimpleNamespace(previewLabel=pane or _Pane()))
    tab.parent = SimpleNamespace(renderQueue=SimpleNamespace(getQueue=lambda: list(jobs or [])))
    tab.currentRenderOptions = SimpleNamespace(inputFile=form_input)
    tab.isPreview = False
    tab._queue_tab_index = _QUEUE_TAB
    tab._queue_pane_owns = bool(owns)
    tab._queue_pane_path = shown_path or None
    tab._queue_pane_input = input_path or None
    tab._queue_pane_output = output_path or None
    tab._queue_pane_positions = {}
    tab._queue_pane_position = 0.0
    tab._queue_pane_duration = 0.0
    tab._queue_pane_decoder = None
    tab._queue_pane_decoder_path = None
    tab._queue_compare_no_result_for = None
    tab._compare_watch = None
    tab._compare_from_tick = False
    tab._compare_fill_stats = {"asks": 0, "arrivals": 0, "at": 0.0}
    tab._source_decoder = None
    tab._source_decoder_path = None
    tab._source_thread = None
    tab._source_register = SourceRegister(24)
    tab._source_fill_pending = None
    tab._source_fill_tries = (None, 0)
    tab._source_fill_gave_up = None
    tab._source_warm_tried = False
    tab._result_generation = 0
    tab._preview_playhead = 0.0
    tab._preview_paused = True
    tab._preview_decoder = None
    tab._preview_playback_path = None
    tab._live_tail = None
    tab._display = None
    tab._display_seek_pending = False
    tab.renderProcess = None
    tab._press = None
    tab._seek_watch = None
    tab._source_crop = None
    tab._source_crop_path = None
    tab._source_crop_unknown_logged = False
    return tab


@pytest.fixture()
def fake_decoder(monkeypatch):
    """Patch the decoder both owners build: the module object is what the lazy `from .video.decode import` reads."""
    _FakeDecoder.instances = []
    monkeypatch.setattr(video_decode, "VideoDecoder", _FakeDecoder)
    monkeypatch.setattr("PySide6.QtCore.QThread", _FakeThread)
    return _FakeDecoder


# --- (1) the compare's source is the JOB's input, not the form's field -------------------------------


def test_the_compare_decoder_opens_the_selected_jobs_input(fake_decoder):
    """A queue-owned pane decodes the JOB's `inputFile`; the form's field is another job and must not be touched."""
    pane = _Pane(mode="single")
    tab = _tab(pane=pane, input_path="/queue/job.mkv", output_path="/queue/job.out.mkv",
               shown_path="/queue/job.out.mkv", form_input="/form/another.mkv")

    assert tab._open_source_decoder() is True

    source = fake_decoder.sources()[-1]
    assert source.path == "/queue/job.mkv", (
        f"the compare opened {source.path!r}; the queue item's compare source is the JOB's input")
    assert source.path != tab.currentRenderOptions.inputFile, (
        "the form's inputFile describes another job - decoding it over a queue item is the old wrong-source bug")


# --- (2) a queue-owned ask reaches the decoder ------------------------------------------------------


def test_on_original_requested_asks_the_jobs_source_on_a_queue_pane(fake_decoder):
    """The old early return dropped the ask; now the press records the watch and reaches the source decoder."""
    pane = _Pane(mode="single", moment=1.25)
    tab = _tab(pane=pane, input_path="/queue/job.mkv", output_path="/queue/job.out.mkv",
               shown_path="/queue/job.out.mkv")

    tab._on_original_requested(1.25)

    assert tab._compare_watch == pytest.approx(1.25), "the press's watch was dropped on a queue-owned pane"
    source = fake_decoder.sources()[-1]
    assert source.requests, "the compare ask never reached the decoder"
    assert source.requests[-1][0] == pytest.approx(1.25)
    assert source.path == "/queue/job.mkv"


def test_a_queue_pane_showing_an_unproduced_input_says_so_and_asks_nothing(fake_decoder):
    """No produced output = nothing to compare against: one line, no decoder, no fabricated second picture."""
    pane = _Pane(mode="single", moment=0.5)
    tab = _tab(pane=pane, input_path="/queue/pending.mkv", shown_path="/queue/pending.mkv")
    reasons: list[str] = []
    tab._log_queue_compare_no_result = lambda: reasons.append("logged")

    tab._on_original_requested(0.5)

    assert reasons == ["logged"], "the pane claimed a compare for an input with no produced result"
    assert tab._compare_watch is None
    assert fake_decoder.instances == [], "a decoder was opened to compare an input with itself"


def test_supply_stands_down_for_a_queue_input_with_no_produced_result(fake_decoder):
    """The pair-mode tick may not warm or ask for a half that cannot paint: the honest line, and no decode."""
    pane = _Pane(mode="sbs", moment=2.0)
    tab = _tab(pane=pane, input_path="/queue/pending.mkv", shown_path="/queue/pending.mkv")
    reasons: list[str] = []
    tab._log_queue_compare_no_result = lambda: reasons.append("logged")

    supply.supply_compare_source(tab)

    assert reasons == ["logged"], "the supply claimed a compare for an input with no produced result"
    assert fake_decoder.instances == [], "a decoder was warmed for a half that can never paint"
    assert tab._compare_fill_stats["asks"] == 0, "the fill asked the decoder about a picture with no result"


# --- (3) supply reads the JOB's input (an empty form field does not silence it) ----------------------


def _supply_owner(*, mode: str) -> SimpleNamespace:
    pane = _Pane(mode=mode, moment=4.0)
    owner = SimpleNamespace(
        page_handles=SimpleNamespace(proc=SimpleNamespace(previewLabel=pane)),
        isPreview=True,
        _preview_paused=False,
        _preview_playhead=0.0,
        renderProcess=None,
        _queue_pane_owns=True,
        _queue_pane_decoder=object(),
        _queue_pane_input="/queue/job.mkv",
        _live_tail=None,
        _preview_decoder=None,
        _display=None,
        _display_seek_pending=False,
        # The form is EMPTY on purpose: the queue item's source is its job's file, and a guard reading this field
        # would return before asking (the old refusal did exactly that for a queue pane).
        currentRenderOptions=SimpleNamespace(inputFile=""),
        _source_register=SourceRegister(24),
        _result_generation=0,
        _source_fill_pending=None,
        _compare_fill_stats={"asks": 0, "arrivals": 0, "at": 0.0},
        _compare_from_tick=False,
        _source_decoder=None,
        _source_warm_tried=False,
        _asked=[],
        _opened=[],
    )
    owner._open_source_decoder = lambda: owner._opened.append(True) or True
    owner._on_original_requested = lambda seconds, span=False: owner._asked.append((float(seconds), bool(span)))
    owner._compare_playhead = lambda: 4.0
    owner._compare_fps = lambda: 24.0
    owner._compare_lead = lambda: 3.0 / 24.0
    owner._source_tolerance = lambda: supply.source_tolerance(owner)
    return owner


def test_supply_asks_the_queue_items_source_at_the_pane_playhead():
    """`sbs`/`split` on a queue item asks its JOB's input at the pane's own moment - no early return."""
    owner = _supply_owner(mode="sbs")

    supply.supply_compare_source(owner)

    assert owner._opened == [True], "the compare decoder was not warmed for a queue item"
    assert owner._asked == [(pytest.approx(4.0), False)], (
        f"the queue item's compare did not ask at the pane's playhead: {owner._asked}")


def test_supply_warms_the_queue_items_source_in_single():
    """`single` keeps the LMB flash, but the warm must still name the JOB's input (an empty form must not stop it)."""
    owner = _supply_owner(mode="single")

    supply.supply_compare_source(owner)

    assert owner._opened == [True], "single did not warm the queue item's compare decoder"
    assert owner._source_warm_tried is True
    assert owner._asked == [], "single started a standing fill"


# --- (4) a selection change repoints the source decoder ---------------------------------------------


def test_a_selection_change_reopens_the_source_decoder_on_the_new_jobs_input(fake_decoder):
    """Row A -> row B while `split` is on: A's decoder is closed (its register too) and B's input is opened."""
    input_a = "/queue/a.mkv"
    input_b = "/queue/b.mkv"
    queue = SimpleNamespace(getQueue=lambda: [_job(input_a), _job(input_b)])
    pane = _Pane(mode="split", moment=2.0)
    tab = _tab(pane=pane, jobs=[input_a, input_b])
    tab.parent = SimpleNamespace(renderQueue=queue)
    tab._queue_pane_owns = True

    tab._on_queue_row_changed(0)
    assert tab._queue_pane_input == input_a
    assert tab._open_source_decoder() is True
    first = fake_decoder.sources()[-1]
    assert first.path == input_a

    tab._on_queue_row_changed(1)

    sources = fake_decoder.sources()
    assert first.closed is True, "the previous job's source decoder stayed open beside the new picture"
    assert sources[-1] is not first
    assert sources[-1].path == input_b, (
        f"the selection change left the compare on {sources[-1].path!r} instead of {input_b!r}")
    assert tab._source_decoder_path == input_b


# --- (5) the pane shows the job's OUTPUT once it exists, its INPUT until then ------------------------


def test_show_queue_item_opens_the_output_of_a_done_job_and_the_input_of_a_pending_one(tmp_path, fake_decoder):
    """The pane's picture for a finished job is the result that job produced - the one a compare is against."""
    input_done = tmp_path / "done-in.mkv"
    output_done = tmp_path / "done-out.mkv"
    input_pending = tmp_path / "pending-in.mkv"
    for path in (input_done, output_done, input_pending):
        path.write_bytes(b"x")
    jobs = [
        _job(str(input_done), output=str(output_done), status="done"),
        _job(str(input_pending)),
    ]
    tab = _tab(jobs=jobs, owns=True)

    tab._show_queue_item(str(input_done))
    assert fake_decoder.instances[-1].path == str(output_done)
    assert tab._queue_pane_output == str(output_done)
    assert tab._queue_pane_path == str(output_done), "the opened path is the per-path playhead key"

    tab._show_queue_item(str(input_pending))
    assert fake_decoder.instances[-1].path == str(input_pending)
    assert tab._queue_pane_output is None
    assert tab._queue_pane_path == str(input_pending)


def test_a_done_job_whose_output_is_missing_still_shows_its_input(tmp_path, fake_decoder):
    """`status == done` alone is not a produced result: the file must exist, or the pane keeps the input."""
    input_path = tmp_path / "in.mkv"
    input_path.write_bytes(b"x")
    jobs = [_job(str(input_path), output=str(tmp_path / "never-written.mkv"), status="done")]
    tab = _tab(jobs=jobs, owns=True)

    tab._show_queue_item(str(input_path))

    assert fake_decoder.instances[-1].path == str(input_path)
    assert tab._queue_pane_output is None


# --- (7) an arrival that misses the pane's moment must be re-asked, in EVERY mode --------------------


def test_a_single_mode_arrival_that_misses_the_pane_moment_re_asks_and_presents_the_answer(fake_decoder):
    """The owner's case: a cold decoder answers 0.000 for a press at 0.200, and `single` must ask again.

    `sbs`/`split` re-asked on the arrival and filled; `single` asked once and the pane stayed on the gap. The register
    holds nothing for 0.200 when the file's first frame lands, the pane's moment guard rightly refuses that frame, and
    the TAB has to ask a second time - then the answer IS the pane's picture, and no third ask goes out.
    """
    pane = _Pane(mode="single", moment=0.200)
    tab = _tab(pane=pane, input_path="/queue/job.mkv", output_path="/queue/job.out.mkv",
               shown_path="/queue/job.out.mkv")
    tab._log_source_crop_unknown = lambda reason: None

    tab._on_original_requested(0.200)          # the press: one ask at the pane's own moment, on a cold decoder
    source = fake_decoder.sources()[-1]
    assert [request[0] for request in source.requests] == [pytest.approx(0.200)]

    tab._on_original_frame(_frame(0.000))      # the cold open's first frame: not the moment the pane shows

    assert pane.sources == [None], (
        "the file's first frame was presented for a pane standing on 0.200 - the moment guard must hold")
    assert [request[0] for request in source.requests] == [pytest.approx(0.200), pytest.approx(0.200)], (
        f"single asked once and stopped; the decoder was asked {[r[0] for r in source.requests]}")
    assert tab._compare_fill_stats["asks"] == 1, "the re-ask did not go through the fill"

    tab._on_original_frame(_frame(0.200))      # the seek's answer

    assert pane.sources[-1] is not None, "the answered moment was presented as a gap"
    assert pane.sources[-1].moment == pytest.approx(0.200), (
        f"the pane was handed {pane.sources[-1].moment}s for a moment of 0.200s")
    assert len(source.requests) == 2, (
        f"an answered moment kept asking: {[r[0] for r in source.requests]}")


def test_a_pair_mode_still_re_asks_once_per_arrival_and_not_twice_for_one_target(fake_decoder, monkeypatch):
    """The pair path is unchanged: each arrival is one chance to ask, and the fill's window refuses a second ask.

    The window is the fill's own (`COMPARE_FILL_WINDOW_S`); past it an unanswered target may be asked again. The clock
    is injected so the assertion is about the rule, not about how fast the test machine is.
    """
    pane = _Pane(mode="sbs", moment=0.200)
    tab = _tab(pane=pane, input_path="/queue/job.mkv", output_path="/queue/job.out.mkv",
               shown_path="/queue/job.out.mkv")
    tab._log_source_crop_unknown = lambda reason: None
    clock = [100.0]
    monkeypatch.setattr(supply, "time", SimpleNamespace(monotonic=lambda: clock[0]))

    tab._on_original_frame(_frame(0.000))
    assert tab._compare_fill_stats["asks"] == 1, "a pair mode stopped re-asking on the arrival"

    tab._on_original_frame(_frame(0.000))
    assert tab._compare_fill_stats["asks"] == 1, (
        "a second ask went out for the same target inside the one-in-flight window")

    clock[0] += 0.5                            # the window has lapsed: an unanswered target may be asked again
    tab._on_original_frame(_frame(0.000))
    assert tab._compare_fill_stats["asks"] == 2, "the lapsed window did not let the fill ask its retry"

    tab._on_original_frame(_frame(0.000))
    assert tab._compare_fill_stats["asks"] == 2, "the re-ask doubled inside the same window"


def test_a_decoder_that_keeps_answering_the_wrong_moment_stops_being_asked(fake_decoder, monkeypatch):
    """The retry is bounded: a moment the decoder cannot reach is asked for `COMPARE_FILL_MAX_TRIES` times, then not.

    Without a budget the arrival re-asks for as long as the button is held (one ask per fill window, ~12 a second) on
    a decoder that can never answer - the loop this test forbids. The clock is injected, so the count is the rule's.
    """
    pane = _Pane(mode="single", moment=0.200)
    tab = _tab(pane=pane, input_path="/queue/job.mkv", output_path="/queue/job.out.mkv",
               shown_path="/queue/job.out.mkv")
    tab._log_source_crop_unknown = lambda reason: None
    clock = [500.0]
    monkeypatch.setattr(supply, "time", SimpleNamespace(monotonic=lambda: clock[0]))

    tab._on_original_requested(0.200)          # the press asks once
    source = fake_decoder.sources()[-1]

    def _wrong_answers(count: int) -> None:
        for _ in range(count):
            clock[0] += supply.COMPARE_FILL_WINDOW_S     # every arrival lands a full window later
            tab._on_original_frame(_frame(0.000))        # and answers a moment nobody asked for

    _wrong_answers(40)
    asked = len(source.requests)
    assert asked == 1 + supply.COMPARE_FILL_MAX_TRIES, (
        f"the retry budget did not bound the asks: {asked} requests for one unreachable moment")
    assert tab._source_fill_gave_up == pytest.approx(0.200), "the abandoned moment was not recorded"

    _wrong_answers(200)
    assert len(source.requests) == asked, (
        f"a decoder that cannot reach the moment was asked again: {len(source.requests)} requests")


# --- (6) the crop applies only to the file whose render reported it ---------------------------------


def test_the_crop_accessor_answers_only_for_the_file_whose_render_reported_it():
    """After a queue render `_source_crop` holds the LAST rendered job's box: another row must not use it."""
    tab = _tab()
    tab._queue_pane_owns = True
    tab._source_crop = (640, 360, 10, 20)
    tab._source_crop_path = "/queue/rendered.out.mkv"

    tab._queue_pane_path = "/queue/rendered.out.mkv"
    assert tab._source_crop_for_pane() == (640, 360, 10, 20), "the box was dropped for its own picture"

    tab._queue_pane_path = "/queue/another.out.mkv"
    assert tab._source_crop_for_pane() is None, "a stranger's rectangle was applied to another job's picture"

    tab._queue_pane_path = "/queue/another-in.mkv"
    assert tab._source_crop_for_pane() is None

    # A box with no tag (a render that never reported which output it came from) is not usable either.
    tab._source_crop_path = None
    tab._queue_pane_path = "/queue/rendered.out.mkv"
    assert tab._source_crop_for_pane() is None
