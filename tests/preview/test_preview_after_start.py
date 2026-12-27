"""After a render STARTS the pane holds frame 0; a finished job opens HELD; the single-mode flash paints.

(2026-12-02) Two autoplay paths died here and one picture path was settled:

* **the start** (`ProcessTab._hold_pane_at_the_start`): the transport is PAUSED at 0 s for BOTH job kinds. An EXPORT
  used to turn itself to "playing" so its pane followed the display feed at the render's pace; a PREVIEW's tail used to
  run at the media rate. Now the pane is a still at 0 s, the strip scrubs it, and the ONLY thing that starts the player
  is a press on Play (`transport.on_preview_pause_toggled` -> `decoder.play()`);
* **the job end** (`preview.use_cases.job.on_job_finished`): the finished file opens HELD at 0 s - a decoder exists,
  it is paused, its position is 0 - for a preview and for an export alike;
* **the single-mode LMB flash** (`present.sync_compare_source` -> `pane.set_source` -> `_apply_source_picture` ->
  `PairWriter._flash` -> `renderer.set_original`): the path was already complete, which is why these rows assert on the
  RENDERER'S SOURCE HALF (`set_original`), not on a flag. What broke the live capture was the pane's clock: the queue
  pane's decoder named its first frame 0.083 s (the output container's raw PTS, the encoder's two-frame B-delay) while
  the compare's source decoder names content time (0.000 s), so the half-frame guard refused the picture of the SAME
  moment and `single` never painted it. `_new_queue_decoder` now opens with `content_time=True`, like the finished-file
  playback and the compare source; the guard is NOT loosened - a neighbour is still refused (test 6).

Offscreen, no GPU, no decoder: the pane is the REAL `VideoPreviewSurface` in the two flash rows (the path that paints is
its renderer), the tab is built with `object.__new__` (the house style of `test_queue_pane_compare.py`), and the
playback decoder is a recorder.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

_ROOT = str(Path(__file__).resolve().parents[2])
# The app and the backend both live in a `src` namespace package: the suite's conftest puts the backend first, so the
# app root goes first for this module (the same preamble as `test_display_wiring.py` / `test_queue_pane_compare.py`).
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

from PySide6.QtGui import QColor, QImage  # noqa: E402

from src.ui.tabs.ProcessTab import ProcessTab  # noqa: E402
from src.preview.source_register import ResultPicture, SourcePicture, SourceRegister  # noqa: E402
from src.preview.use_cases import job, present  # noqa: E402
from src.preview.use_cases import transport  # noqa: E402
from src.preview.transport.frames import FrameRef  # noqa: E402
from src.preview.widgets.video_preview import VideoPreviewSurface  # noqa: E402

sys.path[:] = _ORIGINAL_SYS_PATH

_FRAME_S = 1.0 / 24.0


# --- fakes ------------------------------------------------------------------------------------------


class _Signal:
    """A Qt signal's connect/disconnect for the decoder recorder."""

    def __init__(self) -> None:
        self.slots = []

    def connect(self, slot) -> None:
        self.slots.append(slot)

    def disconnect(self, *args) -> None:
        self.slots = []

    def emit(self, *args) -> None:
        for slot in list(self.slots):
            slot(*args)


class _Process:
    def __init__(self, alive: bool = True) -> None:
        self.alive = bool(alive)

    def poll(self):
        return None if self.alive else 0


class _Pane:
    """The pane's API as the TAB uses it (`set_result`/`set_progress`/`shown_time`), with what it was handed."""

    def __init__(self) -> None:
        self.moments: list[float | None] = []
        self.progress: list[dict] = []

    def width(self) -> int:
        return 320

    def height(self) -> int:
        return 180

    def devicePixelRatioF(self) -> float:
        return 1.0

    def set_result(self, result) -> None:
        if result is None:
            self.moments.append(None)
            return
        self.moments.append(None if result.moment is None else float(result.moment))

    def set_progress(self, **values) -> None:
        self.progress.append(values)

    def shown_time(self) -> float | None:
        return self.moments[-1] if self.moments else None


class _Reader:
    """The display block's seek/wanted side (`DisplayReader` minus the bytes)."""

    attached = True

    def __init__(self) -> None:
        self.seeks: list[float] = []
        self.wants: list[bool] = []
        self.generation = 0

    def request_seek(self, seconds: float) -> int:
        self.seeks.append(float(seconds))
        self.generation += 1
        return self.generation

    def set_wanted(self, wanted: bool) -> None:
        self.wants.append(bool(wanted))

    def seek_generation(self) -> int:
        return self.generation


class _Decoder:
    """`VideoDecoder` as `_start_preview_playback` drives it, recording what a hand-over asks for."""

    made: list["_Decoder"] = []

    def __init__(self, **kwargs) -> None:
        self.kwargs = dict(kwargs)
        self.plays = 0
        self.pauses = 0
        self.seeks: list[float] = []
        self.closed = False
        self.opened_path: str | None = None
        self.frame_ready = _Signal()
        self.opened = _Signal()
        self.error = _Signal()
        _Decoder.made.append(self)

    def open(self, path: str) -> bool:
        self.opened_path = str(path)
        return True

    def seek(self, seconds: float) -> bool:
        self.seeks.append(float(seconds))
        return True

    def play(self) -> None:
        self.plays += 1

    def pause(self) -> None:
        self.pauses += 1

    def close(self) -> None:
        self.closed = True


def _picture(colour: str = "#204060", size: tuple[int, int] = (8, 8)) -> QImage:
    image = QImage(size[0], size[1], QImage.Format.Format_RGBA8888)
    image.fill(QColor(colour))
    return image


def _tab(*, pane=None, preview: bool = False, paused: bool = False, alive: bool = True,
         reader=None) -> ProcessTab:
    """The tab's fields, with the shipped methods (only the widget/thread edges are stubbed)."""
    tab = object.__new__(ProcessTab)
    tab.page_handles = SimpleNamespace(proc=SimpleNamespace(previewLabel=pane or _Pane()))
    tab.isPreview = bool(preview)
    tab._preview_paused = bool(paused)
    tab.renderProcess = _Process(alive)
    tab._display = reader
    tab._feed = None
    tab._live_tail = None
    tab._preview_decoder = None
    tab._queue_pane_decoder = None
    tab._queue_pane_owns = False
    tab._playback_tail = False
    tab._display_seek_pending = False
    tab._preview_playhead = 0.0
    tab._preview_duration = 0.0
    tab.currentFrame = 0
    tab.max_value = 0
    tab._source_register = SourceRegister(8)
    tab._result_generation = 0
    tab._source_fill_pending = None
    tab._compare_ask_seen = set()
    tab.currentRenderOptions = SimpleNamespace(videoFrameCount=100, videoFps=10, inputFile="/in/clip.mkv",
                                               isPreview=bool(preview), outputPath="/out/clip.mkv")
    tab._pane_display_box = lambda: (320, 180)
    tab._sync_preview_transport = lambda: None
    tab._push_preview_state = lambda: None
    tab._source_paint_pair = lambda *args, **kwargs: None
    return tab


# --- row 1: the START holds at 0 s, and nothing plays -------------------------------------------------


def test_a_render_start_pauses_the_transport_at_zero_and_starts_nothing():
    """`_hold_pane_at_the_start`: PAUSED at 0 s. The old export path turned the transport to playing here.

    Breaks it: the deleted `if not self.isPreview and self._preview_paused: self._preview_paused = False` block (an
    export autoplayed its own feed), and any start path that opens a player instead of standing on frame 0.
    """
    pane = _Pane()
    tab = _tab(pane=pane, preview=False, paused=False, alive=True, reader=_Reader())
    # A previous job's player must not be started (or kept playing) by the next job's start.
    leftover = _Decoder()
    tab._preview_decoder = leftover
    tab._preview_playhead = 12.5
    tab._display_seek_pending = True

    tab._hold_pane_at_the_start()

    assert tab._preview_paused is True, "a start must leave the transport PAUSED"
    assert tab._preview_playhead == 0.0, "a start stands on 0 s"
    assert tab._display_seek_pending is False, "a held pane starts with no frame loan outstanding"
    assert leftover.plays == 0, "a start must not call play() on any decoder"


def test_the_still_at_zero_is_the_previews_tail_first_frame():
    """The PREVIEW half of the still: a tail built while paused reads until its first frame, then holds it.

    Breaks it: a start that resumes the tail (media-rate autoplay) or a hold that leaves the pane showing nothing -
    the first picture must name 0.0 s, because the file's own names are content times (the tail subtracts the
    container's start, `tail.py`).
    """
    pane = _Pane()
    tab = _tab(pane=pane, preview=True, alive=True, reader=_Reader())
    tab._live_tail = SimpleNamespace(produced_seconds=0.0)
    tab.max_value = 200
    tab._hold_pane_at_the_start()
    # The tail NAMES itself when it is built (wave W2): a start can only name what already exists, and this tab's
    # tail exists now - the same event `TailBridge.ensure` emits on the GUI tick in the shipped page.
    from src.preview.engine import TailChanged
    from src.preview.shadow import MismatchView

    tab._shadow_observe(TailChanged(available=True), MismatchView())

    frame = FrameRef(buffer=bytes(2 * 2 * 3), width=2, height=2, format="rgb24", stride=6, pts=0.0, index=0)
    tab._on_preview_frame(frame)

    assert pane.moments == [0.0], f"the held pane's first picture must name 0 s, got {pane.moments}"
    assert tab._preview_paused is True, "the first picture does not start the transport"


def test_a_display_fed_export_start_holds_without_asking_the_renderer_for_frame_zero():
    """The EXPORT half of the start: the pane is held at 0 s, and no on-demand frame is asked for.

    The renderer used to be asked for frame 0 and armed for one frame to publish it. There is no model pass to
    produce that frame now, so the start only parks the transport: the still comes from the file, not from a request.
    """
    reader = _Reader()
    tab = _tab(preview=False, alive=True, reader=reader)

    tab._hold_pane_at_the_start(display_fed=True)

    assert reader.seeks == [], "no on-demand frame is asked for: no model pass buys the still"
    assert reader.wants == [], "the held pane never arms the request byte"
    assert tab._display_seek_pending is False and tab._seek_generation is None
    assert tab._preview_paused is True and tab._preview_playhead == 0.0


# --- row 2: the JOB END hand-over opens the file HELD, and Play is the only start ----------------------


@pytest.mark.parametrize("preview", [True, False], ids=["preview", "export"])
def test_the_job_end_hand_over_opens_the_finished_file_held_and_only_play_starts_it(monkeypatch, tmp_path, preview):
    """`on_job_finished` opens the output HELD; a Play is the only thing that starts it.

    The POSITION differs by job, and that is the user's own rule: a PREVIEW's finished file opens at 0 s, while an
    EXPORT is held WHERE THE RENDER STOOD (2026-11-25: "the finished file is the pane's source, held at the position the
    render stood on") - today's request (2026-12-02: "не включать автоматическое воспроизведение") removes the PLAYBACK,
    not that position. Breaks it: the pre-fix branch that started playing on the hand-over.
    """
    output = tmp_path / "finished.mkv"
    output.write_bytes(b"not empty")
    _Decoder.made.clear()
    monkeypatch.setattr("src.preview.transport.decode.VideoDecoder", _Decoder)

    tab = _tab(preview=preview, paused=False, alive=False)
    tab.currentRenderOptions = SimpleNamespace(isPreview=bool(preview), outputPath=str(output))
    tab.return_codes = [0]
    tab.userKilled = False
    tab._preview_playhead = 7.5                      # where the render stood
    tab._restoreQueueAfterPreview = lambda: None

    job.on_job_finished(tab)

    assert len(_Decoder.made) == 1, "the finished file is opened exactly once"
    decoder = _Decoder.made[0]
    assert decoder.opened_path == str(output)
    assert decoder.plays == 0, "the hand-over must NOT start the media-rate player"
    expected = 0.0 if preview else 7.5
    assert decoder.seeks == [expected], (
        f"a {'preview' if preview else 'export'} hand-over must open HELD at {expected} s, got seeks {decoder.seeks}"
    )
    assert tab._preview_paused is True

    # The one thing that starts it: the transport's Play.
    tab._on_preview_pause_toggled(False)
    assert decoder.plays == 1, "a press on Play is the only thing that starts the playback"


def test_the_hand_over_keeps_the_moment_that_was_on_screen_not_the_produced_edge(monkeypatch, tmp_path):
    """The user's report (2026-12-04): a scrub during the render was lost when the render ended.

    A person who drags the strip to 10 s while the render still writes sees that picture; the finished file belongs
    at that moment. The produced edge is only the FALLBACK - it is what saves the case where nothing is named (a
    paused export whose hold left the playhead at 0, 2026-12-02), and it must not override a moment the pane named.
    """
    output = tmp_path / "finished.mkv"
    output.write_bytes(b"not empty")
    _Decoder.made.clear()
    monkeypatch.setattr("src.preview.transport.decode.VideoDecoder", _Decoder)

    tab = _tab(preview=False, paused=True, alive=False)
    tab.currentRenderOptions = SimpleNamespace(isPreview=False, outputPath=str(output))
    tab.return_codes = [0]
    tab.userKilled = False
    tab._preview_playhead = 10.306                   # the scrub the person made
    tab._live_produced_fraction = lambda: 1.0        # and the render ran to the end
    tab._clip_duration = lambda owner=None: 20.646
    tab._restoreQueueAfterPreview = lambda: None

    job.on_job_finished(tab)

    decoder = _Decoder.made[0]
    assert decoder.seeks == [pytest.approx(10.306)], (
        f"the finished file must stand where the picture stood, not at the produced edge: {decoder.seeks}")


def test_an_unnamed_pane_still_falls_back_to_the_produced_edge(monkeypatch, tmp_path):
    """The 2026-12-02 case: the hold left the playhead at 0 while the render was at 100 % - 0 would be wrong."""
    output = tmp_path / "finished.mkv"
    output.write_bytes(b"not empty")
    _Decoder.made.clear()
    monkeypatch.setattr("src.preview.transport.decode.VideoDecoder", _Decoder)

    tab = _tab(preview=False, paused=True, alive=False)
    tab.currentRenderOptions = SimpleNamespace(isPreview=False, outputPath=str(output))
    tab.return_codes = [0]
    tab.userKilled = False
    tab._preview_playhead = 0.0
    tab._live_produced_fraction = lambda: 1.0
    tab._clip_duration = lambda owner=None: 20.646
    tab._restoreQueueAfterPreview = lambda: None

    job.on_job_finished(tab)

    decoder = _Decoder.made[0]
    assert decoder.seeks == [pytest.approx(20.646)], (
        f"nothing named a moment, so the produced edge speaks: {decoder.seeks}")


def test_the_finished_file_keeps_the_decoder_it_opened_and_a_release_still_clears_it():
    """A held hand-over is a real decoder, not a paused flag: it exists, and it is what a release stops."""
    tab = _tab(preview=True, paused=True, alive=False)
    tab._preview_playhead = 0.0
    playback = _Decoder()
    tab._preview_decoder = playback
    tab._preview_playback_path = "/out/old.mkv"

    tab._stop_preview_playback()

    assert playback.closed is True, "the hand-over's decoder is the object a release closes"
    assert tab._preview_decoder is None and tab._preview_playback_path is None


# --- rows 3/4: the single-mode flash paints through the pane's source half -----------------------------


def _flash_tab(pane: VideoPreviewSurface, *, generation: int = 0, playhead: float | None = None) -> SimpleNamespace:
    """The presenter's owner: the pane's own moment is the clock, and the register is real."""
    moment = pane.shown_moment()
    return SimpleNamespace(
        page_handles=SimpleNamespace(proc=SimpleNamespace(previewLabel=pane)),
        _source_register=SourceRegister(8),
        _result_generation=int(generation),
        _source_tolerance=lambda: pane.source_half_frame_s(),
        _compare_playhead=lambda: float(moment if playhead is None else playhead),
        _preview_playhead=float(moment if playhead is None else playhead),
        _compare_ask_seen=set(),
    )


class _SourceHalf:
    """What the RENDERER was handed for the source half, in order - the path that PAINTS, not a pane flag."""

    def __init__(self, pane: VideoPreviewSurface) -> None:
        self.calls: list[float | None] = []
        self._setter = pane._renderer.set_original
        pane._renderer.set_original = self._record

    def _record(self, frame) -> None:
        self.calls.append(None if frame is None else float(getattr(frame, "pts", 0.0) or 0.0))
        self._setter(frame)


def test_the_single_mode_flash_paints_through_the_panes_source_half(qapp):
    """A register picture for the pane's own moment reaches `renderer.set_original`; a gap leaves the result painted.

    This is which path paints in `single`, settled with file:line: `present.sync_compare_source` -> `pane.set_source`
    (`present.py:101`) -> `_apply_source_picture` (`video_preview.py:723`) -> `PairWriter.offer_source` stores
    `_flash` (`pair.py:243`) -> `paint()` -> `_paint_single` (`pair.py:389`) -> `_paint` -> `sink.set_original`
    (`pair.py:429`). The `set_original` fallback in `present.py:107` is for a pane WITHOUT `set_source` and never runs
    on the shipped pane - the flash already rides the `set_source` path.

    Breaks it: a presenter that hands the picture only on a mode/picture branch, and any change that drops the flash
    when a result repaints.
    """
    pane = VideoPreviewSurface()
    pane.resize(128, 96)
    pane.set_view_mode("single")
    moment = 0.0
    pane.set_result(ResultPicture(moment=moment, picture=_picture("#204060"), generation=0))
    source = _SourceHalf(pane)
    tab = _flash_tab(pane, generation=0)
    tab._source_register.offer(moment, _picture("#402060", (4, 4)), "decoder", generation=0)

    present.sync_compare_source(tab)

    assert source.calls == [moment], f"the flash must reach the renderer's source half, got {source.calls}"
    painted = pane._pair.painted()
    assert painted is not None and painted.source is not None, "the flash is the committed source half"
    assert pane._original is not None, "the pane holds the source picture"

    # A GAP is a gap: the result stays on screen, the source half goes.
    tab._source_register.clear()
    present.sync_compare_source(tab)

    assert source.calls[-1] is None, "a gap hands None to the source half"
    assert pane._original is None
    assert pane.has_frame() and pane.shown_time() == moment, "a gap never clears the RESULT picture"


def test_the_finished_file_handover_keeps_the_source_paired_at_the_shown_moment(qapp):
    """A mint moves the tab's generation while the picture on the pane does not: no one-frame blank.

    The 2026-12-21 capture: at job finish `owner decide winner=queue_file` minted generation 12 and emptied the
    register, `source decision why=gap pane_moment=30.989292 pane_gen=9` took the source half off for one frame,
    then `source delivered pts=30.989` brought it back. The pane's own source, paired at the moment it still shows,
    is the only picture that cannot be a neighbour, so it bridges the mint. A plain register clear at the SAME
    generation is still a gap (the test above) - that is the discriminator, not a new `may_*` flag.
    """
    pane = VideoPreviewSurface()
    pane.resize(128, 96)
    pane.set_view_mode("single")
    moment = 0.125
    pane.set_result(ResultPicture(moment=moment, picture=_picture("#204060"), generation=9))
    tab = _flash_tab(pane, generation=9)
    tab._source_register.offer(moment, _picture("#402060", (4, 4)), "decoder", generation=9)
    present.sync_compare_source(tab)
    assert pane._original is not None

    # The hand-over: the file decoder opens, minting a generation and clearing the register.
    tab._result_generation = 12
    tab._source_register.clear()
    source = _SourceHalf(pane)

    retained = pane._original
    present.sync_compare_source(tab)

    # The pair needs no new paint: the same source half stays beside the same result. What MUST NOT happen is a
    # `set_original(None)` - that is the one-frame blank the owner saw before the new-generation frame arrived.
    assert all(call is not None for call in source.calls), f"the hand-over blanked the source half: {source.calls}"
    assert pane._original is retained and pane._original is not None
    assert pane.shown_time() == pytest.approx(moment), "the retained half must not move the result"


def test_the_reposition_after_a_one_shot_uses_the_stills_rounding():
    """The decoder must stand on the SAME frame the still painted, not its one-frame neighbour.

    Owner capture 2026-12-21: the one-shot painted 139.512 (`delta_s=+0.000`), then the decoder's reposition
    `rewind target=139.512 landed=139.473 exact=0` published the frame BEFORE it and the pane adopted that frame.
    ffmpeg's `-ss` is a ceil (first frame at/after); a decoder seek's playback rounding is a floor (last frame at
    or before). The reposition follows the still, so it must ask for the ceil too.
    """
    seeks: list[tuple] = []
    tab = _tab()
    tab._preview_decoder = SimpleNamespace(seek=lambda seconds, **kw: seeks.append((float(seconds), kw)))

    tab._reposition_after_still("file", 139.512)

    assert seeks == [(139.512, {"exact": True})], (
        f"the decoder repositioned with the playback floor instead of the still's ceil: {seeks}")


def test_a_seek_neighbour_is_not_the_frame_the_one_shot_painted():
    """The arithmetic of the 2026-12-21 capture, as a pure rule (`decode.frame_at_or_after`)."""
    from src.preview.transport.decode import frame_at_or_after, frame_belongs_to

    target = 139.512
    neighbour, painted = 139.473, 139.514       # 24 fps: one frame apart
    assert frame_belongs_to(neighbour, target) is True, "playback's floor picks the neighbour"
    assert frame_at_or_after(neighbour, target) is False
    assert frame_at_or_after(painted, target) is True, "the still's ceil picks the frame the one-shot painted"


def test_the_queue_panes_flash_rides_the_same_call_and_the_moment_guard_refuses_a_neighbour(qapp):
    """The queue pane's flash uses the same hand-over; a picture two frames off is refused (the live 0.083/0.000 gap).

    Breaks it: a "fix" that widens `set_source`'s half-frame guard (a neighbour is not a match), or a queue path that
    bypasses the presenter and writes the pane itself.
    """
    pane = VideoPreviewSurface()
    pane.resize(128, 96)
    pane.set_view_mode("single")
    result_moment = 0.083                      # the output container's raw first-frame time (two frames late)
    pane.set_result(ResultPicture(moment=result_moment, picture=_picture("#204060"), generation=0))
    source = _SourceHalf(pane)
    tab = _flash_tab(pane, generation=0)
    tab._queue_pane_owns = True                # the queue tab's item is the pane's picture
    tab._queue_pane_path = "/out/clip.mkv"

    # The SAME picture named by the compare's content-time decoder: 0.000 s. It must not paint as 0.083 s's source.
    tab._source_register.offer(0.0, _picture("#402060", (4, 4)), "decoder", generation=0)
    present.sync_compare_source(tab)
    assert [moment for moment in source.calls if moment is not None] == [], (
        f"a two-frame neighbour is refused, never drawn as this moment's source: {source.calls}")
    assert pane._original is None

    # Its own moment does paint, through the one call the host uses for an arrival.
    tab._source_register.offer(result_moment, _picture("#402060", (4, 4)), "decoder", generation=0)
    present.sync_compare_source(tab)
    assert source.calls[-1] == result_moment, f"the matched picture must paint, got {source.calls}"
    painted = pane._pair.painted()
    assert painted is not None and painted.source is not None
    assert pane.shown_time() == result_moment, "the result half is untouched by the source hand-over"


def test_the_queue_panes_decoder_names_content_time_like_the_compare_source(monkeypatch):
    """`_new_queue_decoder` opens CONTENT time, so the pane's moment and the source's answer share one grid.

    The live capture (`asked 0.083 s` -> `the source frame is 0.000 s idx=0 -> gap`) is a clock disagreement: the
    render's output container starts at the encoder's B-frame delay while its first frame is the source's first. The
    finished-file playback already opens `content_time=True` for exactly this reason (`_start_preview_playback`); the
    queue pane's decoder did not, so it named its first frame 0.083 s and asked the compare for the source's THIRD
    frame. `decode._pack` also derives the `.srcpts` ordinal from that same subtraction, so without it a file WITH a
    sidecar names every picture two frames ahead.

    Breaks it: `VideoDecoder(pixel_format="rgb24", max_size=...)` without `content_time=True`.
    """
    seen: dict = {}

    class _Recorder:
        def __init__(self, **kwargs) -> None:
            seen.update(kwargs)
            self.frame_ready = _Signal()
            self.opened = _Signal()
            self.error = _Signal()

    monkeypatch.setattr("src.preview.transport.decode.VideoDecoder", _Recorder)
    tab = _tab(preview=False, alive=True, reader=_Reader())

    decoder = tab._new_queue_decoder()

    assert isinstance(decoder, _Recorder)
    assert seen.get("content_time") is True, f"the queue pane must name content time, got {seen}"
    assert seen.get("pixel_format") == "rgb24"


# --- row 5: the plate that makes an invisible flash visible ------------------------------------------


def test_the_hold_shows_a_plate_that_names_the_original(qapp):
    """The flash is REAL and, on a faithful upscale, invisible: measured 2026-12-04 at the user's pane size,
    2.59 % of pixels above 8 levels (0.00 % on a small pane). A state the eye cannot verify reads as "it did not
    switch", so the pane states it - a plate in the corner while the button is down.

    The plate is the pure translated ORIGINAL word (2026-12-27): no moment suffix in any mode or language.
    Breaks it: a flash that paints but says nothing (the user's report: "абсолютно всегда заедает на апскейльнутом
    варианте"), or a plate that outlives the release.
    """
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    from src.ui.text.i18n import tr

    pane = VideoPreviewSurface()
    pane.resize(320, 240)
    pane.set_view_mode("single")
    pane.set_result(ResultPicture(moment=0.083, picture=_picture("#204060"), generation=0))

    badge = pane._original_badge
    # `isHidden()` is the explicit flag: the pane itself is never shown offscreen, so `isVisible()` is false either way.
    assert badge.isHidden() is True, "no plate before a press"

    QTest.mousePress(pane, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(160, 120))
    try:
        assert pane._showing_original is True, "the press starts the compare"
        # The plate names what is ON SCREEN, so it waits for the source: while the RESULT is still painted a plate
        # saying ORIGINAL would be the very lie this wave exists to remove.
        assert badge.isHidden() is True, "no plate until the original is the picture in hand"
        pane.set_original(_picture("#402060"), media_time=0.083)
        assert badge.isHidden() is False, "the source landed: the pane says so"
        assert badge.text() == tr("ORIGINAL"), f"the plate is the pure identity word: {badge.text()!r}"
        # A label over the picture must never take the press that owns the flash.
        assert badge.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents) is True
        assert badge.focusPolicy() == Qt.FocusPolicy.NoFocus
    finally:
        QTest.mouseRelease(pane, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(160, 120))

    assert pane._showing_original is False
    assert badge.isHidden() is True, "the plate never outlives the hold"


def test_a_lost_leave_ends_the_plate_with_the_flash(qapp):
    """The lost-release path already ends the flash; the plate must go with it, not stay over the result."""
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    pane = VideoPreviewSurface()
    pane.resize(320, 240)
    pane.set_view_mode("single")
    pane.set_result(ResultPicture(moment=0.5, picture=_picture("#204060"), generation=0))
    QTest.mousePress(pane, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(160, 120))
    pane.set_original(_picture("#402060"), media_time=0.5)
    assert pane._original_badge.isHidden() is False

    # The hold is left without a release: `leaveEvent` is what the pane has (the flash's own lost-release rule).
    pane._showing_original = False
    pane._update_original_badge()

    assert pane._original_badge.isHidden() is True


def test_the_original_plate_is_the_pure_translated_word_in_every_mode(qapp):
    """Measured 2026-12-27: the plate names the ORIGINAL identity, never the moment being compared.

    No time suffix in any mode or language; restyling on theme/scale/language keeps the word in force.
    """
    from src.ui.text import i18n
    from src.ui.text.i18n import tr

    pane = VideoPreviewSurface()
    pane.resize(800, 600)
    pane.set_result(ResultPicture(moment=0.083, picture=_picture("#204060"), generation=0))
    badge = pane._original_badge

    for mode in ("single", "sbs", "split"):
        pane.set_view_mode(mode)
        if mode == "single":
            pane._showing_original = True
        pane.set_original(_picture("#402060"), media_time=0.083)
        assert badge.isHidden() is False, f"{mode}: the original is on screen"
        assert badge.text() == tr("ORIGINAL"), f"{mode}: {badge.text()!r}"
        assert "0.08" not in badge.text() and "s" not in badge.text()

    previous = i18n.current_language()
    try:
        i18n.emit_language_changed("ru")
        assert badge.text() == "ОРИГИНАЛ", badge.text()
        assert badge.isHidden() is False, "retranslation keeps the plate visible"
        i18n.emit_language_changed("en")
        assert badge.text() == "ORIGINAL", badge.text()
    finally:
        i18n.emit_language_changed(previous)


def test_the_original_plate_follows_the_original_region_and_never_blocks_the_pane(qapp):
    """The plate appears only where the original is painted, and moves with mode, divider and resize (2026-12-27)."""
    from PySide6.QtCore import Qt

    pane = VideoPreviewSurface()
    pane.resize(800, 600)
    badge = pane._original_badge
    pane.set_result(ResultPicture(moment=1.0, picture=_picture("#204060"), generation=0))

    # No source: no plate in any mode.
    for mode in ("single", "sbs", "split"):
        pane.set_view_mode(mode)
        assert badge.isHidden() is True, f"{mode}: no source means no plate"

    # single: only with the LMB hold and the landed source.
    pane.set_view_mode("single")
    pane.set_original(_picture("#402060"), media_time=1.0)
    assert badge.isHidden() is True, "a source in hand without the hold is not on screen in single"
    pane._showing_original = True
    pane._update_original_badge()
    assert badge.isHidden() is False
    assert badge.x() >= 0 and badge.geometry().right() <= pane.width()

    # sbs: standing left half; the plate stays inside that half.
    pane.set_view_mode("sbs")
    assert badge.isHidden() is False
    assert badge.geometry().right() <= pane.width() / 2.0, f"sbs left half: {badge.geometry()}"

    # split: follows the divider, clamped inside the original (left) side.
    pane.set_view_mode("split")
    assert badge.isHidden() is False
    clip = pane._original_clip_rect()
    assert badge.x() >= clip.left() and badge.geometry().right() <= clip.right() + 0.5
    pane.set_split_fraction(0.30)
    narrow_clip = pane._original_clip_rect()
    assert badge.isHidden() is True or badge.geometry().right() <= narrow_clip.right() + 0.5
    pane.set_split_fraction(0.5)
    assert badge.isHidden() is False

    # A resize repositions: the badge stays inside the pane and the original region.
    pane.resize(400, 300)
    pane._resettle_view()
    assert badge.isHidden() is False
    assert badge.geometry().right() <= pane._original_clip_rect().right() + 0.5

    # Click-through, no focus, raised over the pane; also on the source leaving (a cleared pane).
    assert badge.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents) is True
    assert badge.focusPolicy() == Qt.FocusPolicy.NoFocus
    pane.set_result(None)
    pane.set_original(None)
    assert badge.isHidden() is True, "no original on screen: no plate"


def test_each_hold_re_hands_the_renderers_texture(qapp):
    """Two holds in a row, no seek between: BOTH must put the source in the renderer's shared texture.

    `single` draws the flash from a flag over one texture, so the second hold (same moment, nothing "changed") used to
    flip the flag without an upload: the screen kept the result and the log said `half=original` (2026-12-04).
    The pane forces the hand-over at both flips - the press and the release.
    """
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    pane = VideoPreviewSurface()
    pane.resize(320, 240)
    pane.set_view_mode("single")
    pane.set_result(ResultPicture(moment=0.083, picture=_picture("#204060"), generation=0))
    renderer = pane._renderer

    for attempt in (1, 2):
        QTest.mousePress(pane, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(160, 120))
        pane.set_original(_picture("#402060"), media_time=0.083)
        assert renderer._original is not None, (
            f"hold {attempt}: the flash must be in the renderer's texture, not only in the pane's field")
        assert renderer._result_dirty is True, f"hold {attempt}: and the shared texture must be re-uploaded"

        QTest.mouseRelease(pane, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(160, 120))
        assert renderer._original is None, f"hold {attempt}: the release re-hands the result"
        assert renderer._result_dirty is True, f"hold {attempt}: and marks the texture dirty on the way back"


# --- row 6: the pan gesture's cursor and its dead moves ----------------------------------------------


def test_a_middle_button_pan_takes_the_hand_and_gives_it_back(qapp):
    """The hand belongs to the GESTURE, not to one button: a middle-button pan kept the arrow.

(2026-12-04) Breaks it: a pan armed without `_set_pan_cursor(True)`.
    """
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    pane = VideoPreviewSurface()
    pane.resize(400, 300)
    pane.set_result(ResultPicture(moment=0.0, picture=_picture("#204060", (8, 6)), generation=0))

    QTest.mousePress(pane, Qt.MouseButton.MiddleButton, Qt.KeyboardModifier.NoModifier, QPoint(200, 150))
    assert pane._panning is True
    assert pane.cursor().shape() == Qt.CursorShape.ClosedHandCursor, "a middle-button pan is a pan: it takes the hand"

    QTest.mouseRelease(pane, Qt.MouseButton.MiddleButton, Qt.KeyboardModifier.NoModifier, QPoint(200, 150))
    assert pane._panning is False
    assert pane.cursor().shape() == Qt.CursorShape.ArrowCursor, "and the release gives the pointer back"


def test_an_empty_press_arms_nothing_and_a_lost_release_ends_a_real_pan(qapp):
    """The zone is the picture's drawn rect, and a pan whose release was stolen still ends.

    Re-derived 2026-12-08 from `test_a_pan_whose_release_happened_outside_does_not_keep_panning`: that test pressed
    the EMPTY pane and expected a pan, which is the defect the gesture-zone rule removes. The lost-release half is
    kept, but its pan now starts ON the picture. A press on the letterbox arms nothing and never takes the hand; a
    press on the picture still pans; a motion with no button down ends that pan and moves nothing.
    """
    from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtTest import QTest

    pane = VideoPreviewSurface()
    pane.resize(400, 300)
    pane.set_result(ResultPicture(moment=0.0, picture=_picture("#204060", (1600, 900)), generation=0))

    # Fitted: the 400x225 picture leaves the letterbox above it, and that empty band is not a drag surface.
    pane.reset_view()
    empty = QPointF(20.0, 20.0)
    assert not pane._over_picture(empty)
    QTest.mousePress(pane, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(20, 20))
    QTest.mouseRelease(pane, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(20, 20))
    assert pane._left_press is None, "the letterbox armed no drag"
    assert pane._panning is False
    assert pane.cursor().shape() != Qt.CursorShape.ClosedHandCursor

    # 1:1 overflows the pane, so a pan ON the picture really moves the view; its release then happens outside.
    pane.reset_view(actual_size=True)
    QTest.mousePress(pane, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(200, 150))
    QTest.mouseMove(pane, QPoint(260, 180))
    assert pane._panning is True, "a press on the picture still pans"
    assert pane.cursor().shape() == Qt.CursorShape.ClosedHandCursor
    pane._mouse_held = lambda: False                # the release happened outside: no button is down any more
    pane.leaveEvent(QEvent(QEvent.Type.Leave))
    assert pane._panning is False, "the lost release ends the gesture"
    assert pane._pan != [0.0, 0.0], "the pan that ran is the last motion's, not lost"

    lost = QMouseEvent(QEvent.Type.MouseMove, QPointF(280, 190), QPointF(280, 190),
                       Qt.MouseButton.NoButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier)
    before = tuple(pane._pan)
    pane.mouseMoveEvent(lost)

    assert pane._panning is False, "a motion with no button ends the gesture it cannot belong to"
    assert tuple(pane._pan) == before, f"and moves nothing after the end: {pane._pan}"
    assert pane.cursor().shape() == Qt.CursorShape.ArrowCursor


def test_a_pan_the_clamp_ate_costs_no_repaint(qapp):
    """A queue item is decoded at the pane's box, so at Fit and 1:1 the pan is pinned to zero already.

    Every drag over such a picture was a full RHI pass for a movement that never happened (the user's "лёгкая
    операция подлагивает"). Breaks it: `pan_by` that calls `update()` before asking whether anything moved.
    """
    pane = VideoPreviewSurface()
    pane.resize(400, 300)
    pane.set_result(ResultPicture(moment=0.0, picture=_picture("#204060", (32, 24)), generation=0))
    pane.reset_view()                           # Fit: the picture is exactly the pane
    pane._zoom = pane._fit_scale()              # (the doubles do not go through a real paint)
    pane.pan_by(0.0, 0.0)

    paints: list[int] = []
    pane.update = lambda *args, **kwargs: paints.append(1)   # type: ignore[method-assign]

    assert pane.pan_by(12.0, 9.0) is False, "the fitted picture cannot move"
    assert paints == [], f"so the pane must not repaint for it: {len(paints)} pass(es)"


# --- row 7: frame-locked coalescing ---------------------------------------------------------------


def test_pan_motions_accumulate_and_one_pass_applies_all_of_them(qapp):
    """The mouse reports faster than the pane paints, so a per-event pan threw the deltas between two paints away.

    The user's drag measured 85 motion/s against 6-17 passes/s; with one `pan_by` per event, every delta that
    arrived between two paints moved the view for a fraction of a frame and was then overwritten by the next.
    `pan_motion` accumulates and `_apply_pending_pan` (called at the start of a pass) folds them in, so the picture
    follows the HAND, not the event rate (review 2026-12-04, "frame-locked coalescing").

    Breaks it: a motion path that calls `pan_by` directly, or an accumulator that is never consumed.
    """
    pane = VideoPreviewSurface()
    pane.resize(400, 300)
    pane.set_result(ResultPicture(moment=0.0, picture=_picture("#204060", (64, 48)), generation=0))
    pane.reset_view(actual_size=True)
    pane._zoom = 8.0                             # room to move: 1:1 of a 64x48 picture clamps to zero
    pane._pan = [0.0, 0.0]

    pane.pan_motion(5.0, 3.0)
    pane.pan_motion(4.0, 2.0)                    # two motions, zero paints
    assert tuple(pane._pan) == (0.0, 0.0), "an unconsumed motion must not move the view yet"
    assert tuple(pane._pan_pending) == (9.0, 5.0), f"both deltas accumulated: {pane._pan_pending}"

    assert pane._apply_pending_pan() is True
    assert tuple(pane._pan) == (9.0, 5.0), f"the pass folds the SUM, not the last delta: {pane._pan}"
    assert tuple(pane._pan_pending) == (0.0, 0.0), "and the accumulator is spent"
    assert pane._apply_pending_pan() is False, "a second pass with nothing pending applies nothing"


def test_a_sub_step_drag_does_not_move_the_picture_before_one_device_step(qapp):
    """A slow drag is a stream of sub-pixel events; the drawn picture waits for a whole device pixel and keeps the rest.

    The pan's stability is the device-pixel lattice (`_snapped_pan`), not a filter switch: a nearest tap cannot answer
    a fractional phase, so the drawn box moves in whole physical pixels while the raw `_pan` accumulates every
    fraction. Breaks it: a snapped ACCUMULATOR (the residual is lost and a slow drag never moves) or a raw fractional
    phase drawn through nearest (the pixel pop commit bbbf0cb2 masked with linear-while-panning).
    """
    pane = VideoPreviewSurface()
    pane.resize(400, 300)
    pane.set_result(ResultPicture(moment=0.0, picture=_picture("#204060", (64, 48)), generation=0))
    pane.reset_view(actual_size=True)
    pane._zoom = 8.0                             # room to move: 1:1 of a 64x48 picture clamps to zero
    pane._pan = [0.0, 0.0]

    dpr = max(1.0, float(pane.devicePixelRatioF() or 1.0))
    step = 1.0 / dpr
    rest = pane._frame_rect()

    pane.pan_by(step * 0.2, 0.0)
    pane.pan_by(step * 0.2, 0.0)
    assert pane._frame_rect().left() == pytest.approx(rest.left()), (
        "two sub-step events, still short of half a device pixel: the drawn picture has not moved")
    assert pane._pan[0] == pytest.approx(step * 0.4), "the raw pan keeps both residuals"

    pane.pan_by(step * 0.6, 0.0)                 # the accumulated delta reaches one whole device step
    assert pane._frame_rect().left() - rest.left() == pytest.approx(step), (
        "and the picture moves exactly one device pixel, not two and not a fraction")


def test_a_pan_the_clamp_ate_is_reported_by_the_accumulator_too(qapp):
    """The clamp still speaks after coalescing: a fitted picture accumulates, then applies to nothing."""
    pane = VideoPreviewSurface()
    pane.resize(400, 300)
    pane.set_result(ResultPicture(moment=0.0, picture=_picture("#204060", (400, 300)), generation=0))
    pane.reset_view()                            # Fit: exactly the pane, nothing to pan

    pane.pan_motion(12.0, 9.0)
    assert pane._apply_pending_pan() is False, "the clamp swallowed the delta and the pass says so"
    assert tuple(pane._pan) == (0.0, 0.0)


def test_the_pane_ends_a_stolen_pan_on_focus_window_and_hide(qapp):
    """`is_panning()` must not outlive the grab: the widget ends its own gesture when it loses the surface.

    A grab stolen by a popup/focus change or a window deactivation/hide delivers no `mouseReleaseEvent`, so the only
    enders are the pane's own. The page calls the SAME public `end_pan()` for its page-side enders (review 2026-12-04,
    §4.1); the motion watchdog and `leaveEvent` were already there.

    Red before: `end_pan` did not exist (AttributeError) and a `focusOutEvent` left `_panning` armed.
    """
    from PySide6.QtCore import QEvent, QPointF, Qt
    from PySide6.QtGui import QFocusEvent, QHideEvent

    pane = VideoPreviewSurface()
    pane.resize(400, 300)
    pane.set_result(ResultPicture(moment=0.0, picture=_picture("#204060", (64, 48)), generation=0))

    def arm():
        pane._panning = True
        pane._pan_anchor = QPointF(200.0, 150.0)
        pane._set_pan_cursor(True)
        assert pane.is_panning() is True

    # The public ender is part of the interface the page calls.
    arm()
    pane.end_pan()
    assert pane.is_panning() is False
    assert pane._left_press is None
    assert pane.cursor().shape() == Qt.CursorShape.ArrowCursor, "the hand goes back with the flag"

    for name, event in (
        ("focusOutEvent", QFocusEvent(QEvent.Type.FocusOut)),
        ("WindowDeactivate", QEvent(QEvent.Type.WindowDeactivate)),
        ("Hide", QEvent(QEvent.Type.Hide)),
        ("hideEvent", QHideEvent()),
    ):
        arm()
        if name == "WindowDeactivate" or name == "Hide":
            pane.changeEvent(event)
        else:
            getattr(pane, name)(event)
        assert pane.is_panning() is False, f"{name} must end a pan whose release was stolen"
        assert pane._left_press is None, f"{name} leaves no half-armed gesture behind"
