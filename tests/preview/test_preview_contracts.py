"""The preview's contract: what reached the PANE, in which order, and was it allowed.

This is not a wiring suite (``test_display_wiring`` pins the byte/flag wiring) and not a state
matrix of flags (``test_preview_state_matrix``). Every row below is an OFFER to the pane's one
result API, and the verdict is read from the PANE's own state — an accepted picture appends a
commit, a refused one appends a refusal — never from a counter beside the pane. The pane is the
real ``VideoPreviewSurface`` subclassed only to keep that ledger, so the generation and moment
guards under test are the shipped ones, not a re-implementation in a double.

The tab is built with ``object.__new__`` (the house style): the widget/thread edges are stubbed,
every routing/guard method is the shipped method. Offscreen, no GPU, no decoder and no app boot.
"""

from __future__ import annotations

import sys
import types

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

_ROOT = str(Path(__file__).resolve().parents[2])
_ORIGINAL_SYS_PATH = list(sys.path)
if _ROOT in sys.path:
    sys.path.remove(_ROOT)
sys.path.insert(0, _ROOT)
sys.modules.pop("src.constants", None)

for _name, _attrs in (("cpuinfo", {"get_cpu_info": lambda *a, **k: {}}),
                      ("pypresence", {"Presence": object})):
    try:  # pragma: no cover - the branch depends on the interpreter
        __import__(_name)
    except ModuleNotFoundError:  # pragma: no cover
        _module = types.ModuleType(_name)
        for _attr, _value in _attrs.items():
            setattr(_module, _attr, _value)
        sys.modules[_name] = _module

pytest.importorskip("PySide6")

from PySide6.QtGui import QColor, QImage  # noqa: E402

from src.ui.tabs.ProcessTab import ProcessTab  # noqa: E402
from src.preview.sink import FEED, FILE, POSTER, QUEUE, TAIL, PreviewSink  # noqa: E402
from src.preview.source_register import ResultPicture, SourcePicture, SourceRegister  # noqa: E402
from src.preview.state import PreviewBackendKind  # noqa: E402
from src.preview.use_cases import present  # noqa: E402
from page_presenter import install_presenter  # noqa: E402
from src.preview.widgets.video_preview import VideoPreviewSurface  # noqa: E402

# The owner table is the single source of truth for scenario 9; import it, never retype it.
_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)
from test_preview_owner import TABLE as OWNER_TABLE  # noqa: E402

sys.path[:] = _ORIGINAL_SYS_PATH


# --- the recording pane: the ledger IS the pane ----------------------------------------------------


@dataclass(frozen=True)
class Row:
    """One picture offered: who offered it, what it claimed, what the PANE did about it, and why."""

    source: str
    moment: float | None
    generation: int | None
    verdict: str          # "accepted" | "refused"
    reason: str


class _RecordingPane(VideoPreviewSurface):
    """The shipped pane, plus a ledger appended by its OWN accept/refuse decisions.

    ``offers`` records the verdict from what actually happened at the pane: an accepted picture
    grows ``commits`` (the one write site, ``_accept_result``), a refused one grows ``refusals``
    (``_refuse_result``). A route that refuses BEFORE the pane (the sink's policy, the hold gate)
    produces no commit, so it is recorded as a refusal too. No assertion in this file reads a
    private tab counter.
    """

    def __init__(self) -> None:
        super().__init__()
        self.resize(160, 90)
        self.rows: list[Row] = []
        self.commits: list[tuple[float | None, int, object]] = []
        self.refusals: list[tuple[float | None, int, str]] = []

    def _accept_result(self, moment, image, generation, *args, **kwargs) -> None:
        if image is not None or kwargs.get("planes_frame") is not None:
            self.commits.append((moment, int(generation), image))
        super()._accept_result(moment, image, generation, *args, **kwargs)

    def _refuse_result(self, moment, generation, reason) -> None:
        self.refusals.append((moment, int(generation), str(reason)))
        super()._refuse_result(moment, generation, reason)

    def offer(self, source: str, moment: float | None, generation: int, produce, *, why="-") -> bool:
        """Offer one picture through `produce`, then record what the PANE did with it."""
        commits, refusals = len(self.commits), len(self.refusals)
        produce()
        accepted = len(self.commits) > commits
        if accepted:
            reason = "-"
        elif len(self.refusals) > refusals:
            reason = self.refusals[-1][2]
        else:
            reason = why() if callable(why) else why
        self.rows.append(Row(source, moment, int(generation),
                             "accepted" if accepted else "refused", reason))
        return accepted

    @property
    def painted(self) -> list[tuple[float | None, int]]:
        """The pictures that actually reached the pane's result half, in order."""
        return [(moment, generation) for moment, generation, _ in self.commits]


# --- fakes ------------------------------------------------------------------------------------------


def _picture(colour: str, size: tuple[int, int] = (4, 4)) -> QImage:
    image = QImage(size[0], size[1], QImage.Format.Format_RGBA8888)
    image.fill(QColor(colour))
    return image


def _frame(pts: float, *, index: int = 0):
    """One decoder frame as the page's preview/queue routes read it (RGB24 bytes + content time)."""
    return SimpleNamespace(buffer=bytes(4 * 2 * 3), width=4, height=2, stride=4 * 3,
                           format="rgb24", pts=float(pts), index=int(index))


class _Process:
    def __init__(self, alive: bool = True) -> None:
        self.alive = bool(alive)

    def poll(self):
        return None if self.alive else 0


class _Reader:
    """The display block's seek/wanted/answer side, without shared memory."""

    attached = True

    def __init__(self) -> None:
        self.seeks: list[float] = []
        self.wants: list[bool] = []
        self.generation = 0
        self.seek_answer: int | None = None
        self.media_time: float | None = None
        self.seq: int | None = None

    def set_wanted(self, wanted: bool) -> None:
        self.wants.append(bool(wanted))

    def request_seek(self, seconds: float) -> int:
        self.seeks.append(float(seconds))
        self.generation += 1
        return self.generation

    def seek_generation(self) -> int:
        return self.generation


class _Decoder:
    """A finished file's player (or the queue item's), as the hand-over reads it."""

    def __init__(self, duration: float = 10.0) -> None:
        self.duration = float(duration)
        self.plays = 0
        self.pauses = 0
        self.seeks: list[float] = []
        self.closed = False
        self.opened_path: str | None = None

    def open(self, path: str) -> bool:
        self.opened_path = str(path)
        return True

    def play(self) -> None:
        self.plays += 1

    def pause(self) -> None:
        self.pauses += 1

    def seek(self, seconds: float) -> bool:
        self.seeks.append(float(seconds))
        return True

    def close(self) -> None:
        self.closed = True


class _Ticket:
    """The press record the routes decide on; only the fields the shipped routes touch."""

    def __init__(self, **fields) -> None:
        self.open = True
        self.route: str | None = None
        self.generation: int | None = None
        self.target_s: float | None = None
        self.__dict__.update(fields)

    def decide(self, **fields) -> None:
        self.__dict__.update(fields)

    def refused(self, reason: str) -> None:
        self.open = False
        self.reason = reason

    def note_stream(self, **fields) -> None:
        self.stream = fields

    def close_display(self, **fields) -> bool:
        self.open = False
        self.closed = fields
        return True

    def settled(self, **fields) -> None:
        self.open = False


class _Session:
    """The pane's press session, reduced to the three calls the routes make."""

    def press(self, **fields):
        return _Ticket(**fields)

    def watch(self, seconds) -> None:
        pass

    def observe(self, event) -> None:
        pass


def _tab(pane: _RecordingPane, *, reader: _Reader | None = None, preview: bool = False,
         paused: bool = True, alive: bool = True, tail=None, decoder=None) -> ProcessTab:
    """A page with the shipped methods and only the fields those methods read."""
    tab = object.__new__(ProcessTab)
    tab.page_handles = SimpleNamespace(proc=SimpleNamespace(previewLabel=pane))
    tab.isPreview = bool(preview)
    tab._preview_paused = bool(paused)
    tab.renderProcess = _Process(alive)
    tab._display = reader if reader is not None else _Reader()
    tab._feed = None
    tab._live_tail = tail
    tab._preview_decoder = decoder
    tab._queue_pane_decoder = None
    tab._queue_pane_decoder_path = None
    tab._queue_pane_owns = False
    tab._queue_pane_path = None
    tab._queue_pane_input = None
    tab._queue_pane_position = 0.0
    tab._queue_pane_positions = {}
    tab._queue_pane_duration = 0.0
    tab._display_seek_pending = False
    tab._preview_playhead = 0.0
    tab._preview_duration = 10.0
    tab._result_generation = 0
    tab._source_register = SourceRegister(32)
    tab._source_fill_pending = None
    tab._compare_ask_seen = set()
    tab._source_decoder = None
    tab._source_crop = None
    tab._source_crop_path = None
    tab._compare_watch = None
    tab._compare_from_tick = False
    tab._press = None
    tab._seek_pressed_at = None
    tab._seek_generation = None
    tab._seek_target_frame = None
    tab._seek_target_s = None
    tab._display_loan_paid = False
    tab.currentFrame = 95          # the presses below land inside the produced band (2026-12-08: past it is the dark screen)
    tab.max_value = 100
    tab.videoFrameCount = 100
    tab.fps = 24.0
    tab.currentRenderOptions = SimpleNamespace(videoFrameCount=100, videoFps=24, fps=24.0,
                                               inputFile="/in/clip.mkv", outputPath="/out/clip.mkv",
                                               isPreview=bool(preview))
    tab.parent = None
    tab._pane_frame_stats = None
    tab._press_session = _Session
    tab._live_produced_fraction = lambda: 0.95
    tab._live_duration_estimate = lambda: 10.0
    tab._update_display_wanted = lambda: None
    tab._sync_preview_transport = lambda: None
    tab._push_preview_state = lambda: None
    tab._source_fill = lambda *a, **k: None
    tab._source_paint_pair = lambda *a, **k: None
    tab._on_preview_pause_toggled = lambda paused: None
    tab._wire_preview_strip = lambda: None
    tab._queue_jobs = lambda: []
    tab._queue_selection = lambda: tab._queue_pane_path or None
    tab._new_queue_decoder = lambda: _Decoder()
    tab._repaint_render_owner = lambda: None
    tab._stop_preview_playback = lambda: None
    # The sink, wired exactly as `_preview_sink` wires it, with a local (synchronous) poster job
    # queue so no Qt pool thread outlives the test (test_preview_sink's measured hazard).
    queued: list[object] = []
    tab._sink = PreviewSink(
        active_source=tab._active_picture_source,
        commit=tab._commit_result,
        poster_commit=lambda image, generation: tab._commit_result(0.0, image, generation),
        poster_provider=lambda path: _picture("#607020"),
        decode_runner=queued.append,
    )
    tab._poster_jobs = queued
    # W3b: the page paints, so it owns the shipped presenter. Priming it from the double's own facts keeps the
    # frames below subject to the engine the live page runs; without it `_decide_frame` raises `NoPresenter`.
    install_presenter(tab)
    return tab


# --- 1. the start is a still ------------------------------------------------------------------------


def test_a_start_is_a_still_and_no_stream_paints_over_it(qapp):
    """A start holds the pane: no streaming frame paints, and no renderer request is written to buy one.

    The one-frame loan is gone with the on-demand render - the start no longer writes a seek of 0.0 or arms
    `wanted` to get a still. What survives is the requirement the loan served: a start is a still, and the
    renderer's stream cannot paint over it. The still comes from the finished file.
    """
    pane = _RecordingPane()
    tab = _tab(pane, preview=False, paused=False, alive=True)
    tab._hold_pane_at_the_start(display_fed=True)
    reader = tab._display
    assert tab._preview_paused is True
    assert reader.seeks == [] and reader.wants == [], "the start writes no request: no model pass buys the still"
    assert tab._display_seek_pending is False and tab._result_generation == 0

    # The renderer streams while the pane is held: not a result, so no picture.
    pane.offer(FEED, 3.5, tab._result_generation,
               lambda: tab._on_display_frame(_picture("#102030")), why=lambda: "held")
    # The still from the file paints.
    pane.offer(FILE, 0.0, tab._result_generation,
               lambda: pane.set_result(ResultPicture(0.0, _picture("#306090"), 0)))
    # A later streaming frame finds a held pane and paints nothing.
    pane.offer(FEED, 4.0, tab._result_generation,
               lambda: tab._on_display_frame(_picture("#a0b0c0")), why=lambda: "held")

    assert [row.verdict for row in pane.rows] == ["refused", "accepted", "refused"]
    assert [row.reason for row in pane.rows] == ["held", "-", "held"]
    assert pane.painted == [(0.0, 0)], "the pane holds the file's still, not the stream's"


# --- 2. a press moves the pane ----------------------------------------------------------------------


def test_a_press_paints_only_its_own_answer_not_a_stream_or_a_stale_generation(qapp):
    """A held pane moved by a press accepts the file's answer and refuses everything around it.

    The press goes to the finished file's own decoder, which mints the result generation it answers; no
    display ask or loan exists. The requirement is unchanged: the stream is not the press's answer, and a
    picture minted by an older press cannot paint over the newest one.
    """
    pane = _RecordingPane()
    reader = _Reader()
    decoder = _Decoder()
    tab = _tab(pane, preview=False, paused=True, alive=True, reader=reader, decoder=decoder)
    assert tab._on_preview_seek(0.2) is True              # generation 1
    assert tab._on_preview_seek(0.5) is True              # generation 2, the one whose answer we accept
    assert decoder.seeks == [pytest.approx(2.0), pytest.approx(5.0)]
    assert reader.seeks == [] and reader.wants == [], "the display block is not asked to render a frame"
    generation = tab._result_generation
    assert generation == 2 and tab._display_seek_pending is False

    # The renderer streams beside the file: not the press's answer, so no picture.
    pane.offer(FEED, 8.0, generation, lambda: tab._on_display_frame(_picture("#111111")),
               why=lambda: "streaming")
    # The newest press's own frame from the file paints.
    pane.offer(FILE, 5.0, generation,
               lambda: pane.set_result(ResultPicture(5.0, _picture("#222222"), generation)))
    # A frame minted by the earlier press arrives late: refused by generation, not by its moment.
    pane.offer(FILE, 9.0, generation,
               lambda: pane.set_result(ResultPicture(9.0, _picture("#333333"), generation - 1)))

    assert [row.verdict for row in pane.rows] == ["refused", "accepted", "refused"]
    assert [row.reason for row in pane.rows] == ["streaming", "-", "older generation"]
    assert pane.painted == [(5.0, generation)], "the pressed moment is the one on the pane"


# --- 3. frequent seeks: the newest generation wins ---------------------------------------------------


def test_three_presses_leave_only_the_newest_generation_on_the_pane(qapp):
    """Three presses mint 1/2/3 on the file's decoder; answer 3 lands first, then 1 and 2 are refused BY GENERATION.

    The late pictures deliberately name NEWER moments (9 s and 8 s vs the winner's 2 s): a
    time-based guard would admit them, so a refusal here can only be the generation identity. A seek now mints
    the generation on the route that serves it - the finished file's decoder - not on a display ask.
    """
    pane = _RecordingPane()
    reader = _Reader()
    decoder = _Decoder()
    tab = _tab(pane, preview=False, paused=True, alive=True, reader=reader, decoder=decoder)
    for fraction in (0.2, 0.5, 0.8):
        assert tab._on_preview_seek(fraction) is True
    assert tab._result_generation == 3
    assert decoder.seeks == [pytest.approx(2.0), pytest.approx(5.0), pytest.approx(8.0)]
    assert reader.seeks == [] and reader.wants == [], "no on-demand frame was asked for"

    reader.seek_answer = 3
    reader.media_time = 2.0
    pane.offer(FEED, 2.0, 3, lambda: tab._on_display_frame(_picture("#204060")))
    # Pictures captured by the earlier asks, delivered late straight to the pane's one API.
    for generation, moment in ((1, 9.0), (2, 8.0)):
        pane.offer(FEED, moment, generation,
                   lambda g=generation, m=moment: pane.set_result(
                       ResultPicture(m, _picture("#8090a0"), g)))

    assert [row.verdict for row in pane.rows] == ["accepted", "refused", "refused"]
    assert [row.reason for row in pane.rows[1:]] == ["older generation", "older generation"]
    assert pane.painted == [(2.0, 3)]


# --- 4. a refused press changes nothing --------------------------------------------------------------


def test_a_refused_press_leaves_the_pane_and_the_request_alone(qapp):
    """With no tail, no file decoder and no process the press is refused — the whole state stands.

    The refused press used to be pinned against an outstanding one-frame loan and the renderer's wanted byte;
    neither exists now. The requirement is the same: the refusal is the point, so the picture on the pane,
    the compare register and the generation must not move, and no request may be written.
    """
    pane = _RecordingPane()
    reader = _Reader()
    decoder = _Decoder()
    tab = _tab(pane, preview=False, paused=True, alive=True, reader=reader, decoder=decoder)
    assert tab._on_preview_seek(0.5) is True        # the file's decoder takes the first press
    pane.offer(FILE, 5.0, 1,
               lambda: pane.set_result(ResultPicture(5.0, _picture("#204060"), 1)))
    assert tab._on_preview_seek(0.8) is True        # a second press from the file

    rows, painted = list(pane.rows), list(pane.painted)
    wants, seeks = list(reader.wants), list(reader.seeks)
    generation, pending = tab._result_generation, tab._display_seek_pending
    decoder_seeks = list(decoder.seeks)
    registered = len(tab._source_register)

    tab._preview_decoder = None                     # no file decoder and no process can answer
    tab.renderProcess = _Process(alive=False)
    assert tab._on_preview_seek(0.9) is False
    assert tab._press.reason == "no-render-and-no-file-decoder"

    assert pane.rows == rows and pane.painted == painted, "a refused press painted over the held picture"
    assert tab._display_seek_pending is pending is False
    assert reader.wants == wants and reader.seeks == seeks, "the refusal wrote a renderer request"
    assert decoder.seeks == decoder_seeks, "the refusal asked the file's decoder for a frame"
    assert tab._result_generation == generation, "a refused press minted a generation"
    assert len(tab._source_register) == registered, "a refused press emptied the compare register"


# --- 5. tab switch: pause and hand the pane to the item ----------------------------------------------


def test_selecting_the_item_refuses_the_render_and_releasing_repairs_the_render_file(qapp):
    """The selected queue item owns the pane: a render frame cannot paint over it.

    Releasing (the item left the queue) stops the item's decoder and hands the pane back to the finished render
    file, HELD at the render's own playhead — never at the item's moment — and that file paints again.
    """
    pane = _RecordingPane()
    reader = _Reader()
    render = _Decoder(duration=10.0)
    # The render has finished, so its FILE decoder is the painter the pane is handed back to.
    tab = _tab(pane, preview=False, paused=True, alive=False, reader=reader, decoder=render)
    # A DIFFERENT finished item: the one being rendered would hand the pane back to the render's
    # feed (owner's "нет сравнения" rule), which is not the case under test here.
    tab._queue_pane_input = "/in/other.mkv"
    tab._preview_playhead = 3.0
    tab._repaint_render_owner = lambda: ProcessTab._repaint_render_owner(tab)   # the real hand-back

    tab._ensure_queue().show_item("/items/clip.mkv")
    assert tab._queue_pane_owns is True
    item = pane.offer(QUEUE, 1.0, tab._result_generation,
                      lambda: tab._on_queue_pane_frame(_frame(1.0, index=5)))
    assert item is True, "the selected item is the picture on the pane"
    held = list(pane.painted)

    pane.offer(FEED, 6.0, tab._result_generation,
               lambda: tab._on_display_frame(_picture("#a02020")),
               why=lambda: "active=" + str(tab._sink.active_source()))
    assert pane.rows[-1].verdict == "refused" and pane.rows[-1].reason == "active=queue"
    assert pane.painted == held, "a render frame painted over the queue item"

    tab._ensure_queue().release_pane()
    assert tab._queue_pane_owns is False
    assert render.pauses >= 1 and render.seeks[-1] == pytest.approx(3.0), \
        "the render's file came back held where the RENDER stood, not at the item's 1 s"
    pane.offer(FILE, 6.0, tab._result_generation, lambda: tab._on_preview_frame(_frame(6.0), source=FILE))
    assert pane.rows[-1].verdict == "accepted", f"the returned render file is the painter again: {pane.rows}"


# --- 6. a clear beats late pictures from every producer ----------------------------------------------


def test_a_clear_refuses_late_pictures_from_every_producer_including_the_poster(qapp):
    """An empty field stays empty: no feed/tail/file/queue frame and no decode in flight repaints it.

    The poster is the interesting row: its decode was started BEFORE the clear, so `_cleared` is
    still set when the worker's answer lands and it must be dropped, not painted back.

    Breaks it: removing the `if self._cleared: return` early drop in `PreviewSink._on_poster`.
    """
    pane = _RecordingPane()
    tab = _tab(pane, preview=False, paused=False, alive=False)
    tab._queue_pane_owns = True                     # the empty Render Queue field
    tab._queue_pane_path = None
    tab._queue_pane_decoder = None

    sink = tab._sink
    sink.ensure_poster("/in/clip.mkv", generation=1)   # starts this path's patience window
    sink._poster_at -= sink.POSTER_AFTER_S + 0.1
    sink.ensure_poster("/in/clip.mkv", generation=1)   # dispatches the one decode
    assert len(tab._poster_jobs) == 1, "the poster decode is in flight when the pane is cleared"
    tab._clear_pane()
    assert not pane.has_frame()

    pane.offer(FEED, 2.0, 1, lambda: tab._on_display_frame(_picture("#101010")))
    pane.offer(TAIL, 2.0, 1, lambda: tab._on_preview_frame(_frame(2.0), source=TAIL))
    pane.offer(FILE, 2.0, 1, lambda: tab._on_preview_frame(_frame(2.0), source=FILE))
    pane.offer(QUEUE, 2.0, 1, lambda: tab._on_queue_pane_frame(_frame(2.0, index=1)))
    pane.offer(POSTER, 0.0, 1, lambda: tab._poster_jobs.pop(0).run())

    assert [row.verdict for row in pane.rows] == ["refused"] * 5, f"a late picture painted: {pane.rows}"
    assert pane.painted == [] and not pane.has_frame()


# --- 7. a hand-over names its frames by producer ------------------------------------------------------


def test_a_tail_frame_delivered_after_the_file_hand_over_is_refused_as_tail(qapp):
    """A queued tail picture must carry the TAIL name even after the environment became a FILE.

    The delivery site supplies the producer's name. Deriving it from the current `_live_tail`
    instead would call this picture `file` and let the finished decoder's frame paint over it.
    """
    pane = _RecordingPane()
    decoder = _Decoder()
    tab = _tab(pane, preview=True, paused=False, alive=False, decoder=decoder)
    assert tab._sink.active_source() == FILE

    pane.offer(TAIL, 4.0, tab._result_generation,
               lambda: tab._on_preview_frame(_frame(4.0, index=1), source=TAIL),
               why=lambda: "active=" + str(tab._sink.active_source()))
    assert pane.rows[-1] == Row(TAIL, 4.0, 0, "refused", "active=file")
    assert pane.painted == []
    # The SAME picture, honestly offered by the decoder that now owns the pane, does paint.
    pane.offer(FILE, 4.0, tab._result_generation,
               lambda: tab._on_preview_frame(_frame(4.0, index=1), source=FILE))
    assert pane.rows[-1].verdict == "accepted" and pane.painted == [(4.0, 0)]


# --- 8. a slow source cannot paint the moment that moved ----------------------------------------------


def test_a_source_for_the_previous_moment_never_paints_beside_the_new_result(qapp):
    """A source of moment M arriving after the pane moved to N is a gap, not M beside N."""
    pane = _RecordingPane()
    pane.set_view_mode("sbs")
    pane.set_result(ResultPicture(moment=1.0, picture=_picture("#204060"), generation=1))
    register = SourceRegister(32)
    register.offer(1.0, _picture("#a0b0c0"), "decoder", generation=1)
    owner = SimpleNamespace(
        page_handles=SimpleNamespace(proc=SimpleNamespace(previewLabel=pane)),
        _source_register=register,
        _result_generation=1,
        _source_tolerance=lambda: pane.source_half_frame_s(),
        _compare_playhead=lambda: float(pane.shown_moment()),
        _preview_playhead=1.0,
        _compare_ask_seen=set(),
    )
    present.sync_compare_source(owner)
    assert pane.original_shown_time() == pytest.approx(1.0)

    # The result moves to N in a new generation while the old source is still in flight.
    pane.set_result(ResultPicture(moment=2.0, picture=_picture("#406080"), generation=2))
    owner._result_generation = 2
    assert pane.shown_time() == pytest.approx(2.0)

    # A slow decoder answers with the OLD moment but stamps it in the CURRENT generation, so the
    # generation guard alone cannot save the pane: the MOMENT guard is the one under test here.
    pane.set_source(SourcePicture(moment=1.0, picture=_picture("#c0a0b0"),
                                  origin="decoder", generation=2))
    assert pane.original_shown_time() is None, "the source half is a gap, not the previous moment"
    assert pane._original is None and pane.shown_time() == pytest.approx(2.0)
    painted = pane.painted_pair()
    assert painted is None or not (painted.moment == 2.0 and painted.source is not None), \
        "a source of M was committed beside the result of N"

    # The one presentation path agrees: at N the register has no picture of N, so it hands a gap.
    present.sync_compare_source(owner)
    assert pane.original_shown_time() is None and pane.shown_time() == pytest.approx(2.0)


# --- 9. one table: the page shape and the sink's policy agree -----------------------------------------


@pytest.mark.parametrize("shape,fields,kind,may_paint,may_want,may_seek_any", OWNER_TABLE,
                         ids=[row[0] for row in OWNER_TABLE])
def test_the_owner_table_and_the_sinks_policy_are_one_decision(shape, fields, kind,
                                                               may_paint, may_want, may_seek_any):
    """`accepts(name)` is True for exactly the source the table's page shape hands the pane.

    The expected name is derived from the SAME table columns the owner test asserts (kind,
    may_paint), and from the render being alive; a second mapping in the sink would diverge here.
    """
    tab = object.__new__(ProcessTab)
    for name, value in dict(_queue_pane_owns=False, _queue_pane_decoder=None, _live_tail=None,
                            _preview_decoder=None, _display=None, _feed=None, isPreview=False,
                            _preview_paused=True, _display_seek_pending=False, renderProcess=None,
                            page_handles=SimpleNamespace(proc=SimpleNamespace(previewLabel=object()))).items():
        setattr(tab, name, value)
    for name, value in fields.items():
        setattr(tab, name, value)

    process = tab.renderProcess
    rendering = process is not None and process.poll() is None
    if may_paint and rendering:
        expected = FEED
    else:
        expected = {
            PreviewBackendKind.LIVE_TAIL: TAIL,
            PreviewBackendKind.FINISHED_FILE: FILE,
            PreviewBackendKind.QUEUE_FILE: QUEUE,
        }.get(kind)

    # W3: the sink asks the ONE comparison, so the page may NAME the feed while the comparison refuses it (a pan).
    # The expected name above is therefore the ADMITTED source, not merely the page's painter name.
    sink = PreviewSink(active_source=tab._active_picture_source, commit=lambda *a, **k: None,
                       decide=tab._admit_picture)
    for name in (FEED, TAIL, QUEUE, FILE, POSTER):
        assert sink.accepts(name) is (name == expected), f"{shape}: {name} vs policy {expected}"


# --- 10. the poster may not compare with itself -----------------------------------------------------


class _SourceHalf:
    """What the RENDERER's source half was handed, in order — the path that paints."""

    def __init__(self, pane) -> None:
        self.calls: list[float | None] = []
        self._setter = pane._renderer.set_original
        pane._renderer.set_original = self._record

    def _record(self, frame) -> None:
        self.calls.append(None if frame is None else float(getattr(frame, "pts", 0.0) or 0.0))
        self._setter(frame)


def test_the_poster_never_compares_against_the_same_input_frame(qapp):
    """With only the poster painted, the source half must not be the very frame it fell back to.

    The poster decodes frame 0 of the source path locally and commits it as the RESULT at 0 s. The
    compare decoder is pointed at that same input; its 0 s arrival must NOT become this moment's
    source, or the pane compares the poster with the input frame it was decoded from. Plan P4b: a
    poster is a fallback picture, not a frame whose original exists, so NO source half is offered
    while it is what the pane shows.

    Breaks it: dropping the poster gate in `present.sync_compare_source` (the 0 s arrival then paints
    the poster beside itself - the former strict xfail).
    """
    pane = _RecordingPane()
    pane.set_view_mode("sbs")
    tab = _tab(pane, preview=False, paused=False, alive=False)
    tab._result_generation = 1
    # The poster paints through the SHIPPED route (the sink's fallback commit): its provenance is the
    # whole question, so it is not hand-set on the pane.
    sink = tab._sink
    sink.ensure_poster("/in/clip.mkv", generation=1)   # starts this path's patience window
    sink._poster_at -= sink.POSTER_AFTER_S + 0.1
    sink.ensure_poster("/in/clip.mkv", generation=1)   # dispatches the one decode
    tab._poster_jobs.pop(0).run()                      # the pool's answer lands on the GUI thread here
    assert pane.shown_moment() == pytest.approx(0.0), "the poster is the result picture"
    assert sink.current_source() == POSTER, "the one presenter names what it painted"

    source_half = _SourceHalf(pane)
    register = tab._source_register
    # The compare decoder answers for the poster's own moment with the very input frame it came from.
    tab._source_fill = lambda seconds: (
        register.offer(seconds, _picture("#506070"), "decoder", generation=1),
        present.sync_compare_source(tab),
    )

    tab._on_original_requested(0.0)

    assert register.picture_for(0.0, pane.source_half_frame_s(), generation=1) is not None, \
        "the register DOES hold the input frame: the refusal under test is the poster rule, not an empty register"
    assert source_half.calls == [], "the poster was compared with the input it was decoded from"
    assert pane.original_shown_time() is None


# --- 11. one publication, two halves (plan P4b) -----------------------------------------------------


class _PairFeed:
    """`PreviewFeed`'s picture/identity side, including the original the display block carried (P4a).

    The real feed reads `original` / `original_index` off the reader at accept time; this double answers
    the same two questions for a hand-built publication, so the page's route is pinned without a block.
    """

    def __init__(self, image, media_time, *, original=None, original_index=None, seq: int = 7) -> None:
        self._image = image
        self._media_time = media_time
        self._original = original
        self._original_index = original_index
        self._seq = int(seq)

    def image(self):
        return self._image

    def shown(self):
        return ("seq", self._seq)

    def shown_time(self):
        return self._media_time

    def shown_seek(self):
        return None

    def original(self):
        return self._original

    def original_index(self):
        return self._original_index


def _pair_tab(pane):
    """A page whose compare fill and paint-pair are RECORDED, so "no second decode" is countable."""
    tab = _tab(pane, preview=False, paused=False, alive=True)
    asks: list[float] = []
    pairs: list[float | None] = []
    tab._source_fill = lambda seconds: asks.append(float(seconds))
    tab._source_paint_pair = lambda *a, **k: pairs.append(None)
    tab._compare_fill_stats = {"asks": 0, "arrivals": 0, "at": 0.0}
    tab._pair_asks = asks
    tab._pair_paints = pairs
    return tab


def test_one_publication_paints_both_halves_and_asks_no_decoder(qapp):
    """A feed picture that carries its original paints the result AND the source half from that one picture.

    The acceptance for plan P4b: the renderer already sent the input frame it composited, so the compare's
    left half is not a second decode. The register is not offered the picture and the fill's `asks` counter
    does not move for it.

    Breaks it: removing the `_publication_pair` branch in `_on_display_frame` (the fill is asked and the
    register path supplies - or gaps - the half).
    """
    pane = _RecordingPane()
    pane.set_view_mode("sbs")
    tab = _pair_tab(pane)
    result, original = _picture("#204060"), _picture("#a0b0c0")
    tab._feed = _PairFeed(result, 5.0, original=original, original_index=120)

    tab._on_display_frame()

    assert pane.painted == [(5.0, 0)], "the result half is the publication's picture"
    assert pane.shown_moment() == pytest.approx(5.0)
    assert pane._original is not None, "the source half was painted from the same publication"
    assert pane._original.pixelColor(0, 0) == original.pixelColor(0, 0)
    assert pane.original_shown_time() == pytest.approx(5.0), "the halves name ONE moment"
    assert tab._pair_asks == [], "the publication carried the source: the decoder must not be asked for it"
    assert tab._compare_fill_stats["asks"] == 0
    assert len(tab._source_register) == 0, "the register is not offered a picture the renderer already sent"


def test_a_publication_whose_original_is_another_moment_paints_the_result_and_a_gap(qapp, monkeypatch):
    """A pair is atomic: a neighbour's original never becomes the source half of the moment on the pane.

    The publication's result is REFUSED (older than the picture on screen), so the pane still shows 2.0
    while the publication names 1.0. Painting its original would put 1.0 beside 2.0; the answer is the
    result plus a GAP, and one `source decision why=pair` line says which two moments disagreed.

    Breaks it: handing the original over without the moment check (the pane's own `set_source` would then
    refuse it, but only AFTER the mismatched picture was offered - and its log line would blame the pane).
    """
    pane = _RecordingPane()
    pane.set_view_mode("sbs")
    tab = _pair_tab(pane)
    pane.set_result(ResultPicture(moment=2.0, picture=_picture("#204060"), generation=0))
    pane.set_source(SourcePicture(moment=2.0, picture=_picture("#a0b0c0"), origin="decoder", generation=0))
    assert pane.original_shown_time() == pytest.approx(2.0)
    events: list[tuple[str, dict]] = []
    monkeypatch.setattr("src.preview.transport.telemetry.event",
                        lambda kind, **kw: events.append((kind, kw)))

    tab._feed = _PairFeed(_picture("#304050"), 1.0, original=_picture("#506070"), original_index=24)
    tab._on_display_frame()

    assert pane.shown_moment() == pytest.approx(2.0), "the refused publication did not move the result"
    assert pane.original_shown_time() is None, "the pair is atomic: the result and a gap, never the neighbour"
    assert tab._pair_asks == [], "a paired publication is not a reason to decode"
    lines = [kw for kind, kw in events if kind == "source decision" and kw.get("why") == "pair"]
    assert len(lines) == 1, f"one line per change: {events}"
    assert lines[0]["moment"] == "1.000"
    assert lines[0]["result_moment"] == "2.000"
    assert lines[0]["original_index"] == 24

    # The SAME disagreement is not re-reported: one line per CHANGE, not per publication.
    tab._on_display_frame()
    lines = [kw for kind, kw in events if kind == "source decision" and kw.get("why") == "pair"]
    assert len(lines) == 1, f"the identical decision must not log twice: {events}"


def test_a_publication_without_an_original_keeps_the_decoder_path(qapp):
    """The flag off (a forced seek frame, an old writer, a render with no source) is today's path, untouched.

    Breaks it: gating the pair on the mode instead of on the publication's own original (the fill would stand
    down for a picture nobody sent the source of, and the left half would stay empty).
    """
    pane = _RecordingPane()
    pane.set_view_mode("sbs")
    tab = _pair_tab(pane)
    tab._feed = _PairFeed(_picture("#204060"), 3.0)          # no original: the flag is off

    tab._on_display_frame()

    assert pane.painted == [(3.0, 0)]
    assert tab._pair_asks == [pytest.approx(3.0)], "the flag-off publication still asks the source decoder"
    assert pane.original_shown_time() is None


def test_single_mode_keeps_the_flash_decoder_ask_for_a_paired_publication(qapp):
    """`single` is the LMB flash: it may ask for a moment the renderer has not produced, so it is not the pair's case.

    Breaks it: painting the pair in every mode (the flash's one decode per ask would never run, and the
    left half's flash would show nothing).
    """
    pane = _RecordingPane()                                   # default view mode is `single`
    tab = _pair_tab(pane)
    tab._feed = _PairFeed(_picture("#204060"), 4.0, original=_picture("#a0b0c0"), original_index=96)

    tab._on_display_frame()

    assert pane.painted == [(4.0, 0)]
    assert tab._pair_asks == [pytest.approx(4.0)], "single keeps its own decoder ask"
    assert pane.original_shown_time() is None, "nothing is painted beside the result in single mode"


# --- the two funnels take the same keyword set ----------------------------------------------------


def test_both_result_funnels_accept_the_epoch_the_commit_passes():
    """`commit_planes` hands the planes funnel the same `epoch` the QImage funnel takes - and it did not.

    The live path raised `TypeError: _pane_result_planes() got an unexpected keyword argument 'epoch'` on every
    committed plane frame (measured 2026-12-12 in a live pane; the offscreen suite never calls the plane funnel WITH
    an epoch, so nothing here saw it). The QImage twin gained `epoch` in wave W2; the planes twin was left behind.
    """
    import inspect

    from src.ui.tabs import ProcessTab as page_module

    planes = set(inspect.signature(page_module._pane_result_planes).parameters)
    missing = {"source", "index", "pts", "format", "color_space", "color_range", "gui_ms", "epoch"} - planes
    assert missing == set(), f"_pane_result_planes does not accept {sorted(missing)}, which commit_planes passes"
    for funnel in (page_module._pane_result, page_module._pane_result_planes):
        assert "epoch" in inspect.signature(funnel).parameters, (
            f"{funnel.__name__} lost the producer epoch the funnel is handed")
