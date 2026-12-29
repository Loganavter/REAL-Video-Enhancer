"""`QueuePaneController` owns the queue pane's five inputs and its own frame gate (plan P5b-1).

The page's behaviour tests (`test_queue_pane.py`, `test_queue_pane_compare.py`) are the contract for WHAT the
Render Queue tab does; these three pin the extraction itself:

(a) the controller is the ONLY writer of the five fields `inputs()` reports - a page double records every direct
    assignment to those names and must stay untouched after the controller changed its own state;
(b) losing the selection releases the pane: the host is asked to pause exactly once, and the pane's source goes
    from the queue item to the render owner on the hand-back;
(c) `on_frame` refuses a picture while the controller does not own the pane (a decoder's queued delivery is not
    a painter).

The host here is a plain double with the declared surface (plus the thin internal hooks the moved methods call); no
window, no app construction and no real decoder - only the patch that lets `new_decoder` build a fake one.
"""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest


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

from src.preview.transport import decode as video_decode  # noqa: E402
from src.preview.queue_pane import QueuePaneController  # noqa: E402
from src.preview.sink import FILE, QUEUE as QUEUE_SOURCE, PreviewSink  # noqa: E402



#: The five fields the controller's `inputs()` reports; a host double must never be written through them.
_INPUT_FIELDS = ("_queue_pane_owns", "_queue_pane_path", "_queue_pane_input",
                 "_queue_pane_output", "_queue_pane_decoder")


class _Signal:
    def __init__(self) -> None:
        self.slots: list = []

    def connect(self, slot) -> None:
        self.slots.append(slot)

    def emit(self, *args) -> None:
        for slot in list(self.slots):
            slot(*args)


class _Decoder:
    """A decoder that answers one held frame at its seek - the route a queue item is shown through."""

    #: Every decoder the controller built in this test (`decoder` fixture clears it), with the path it was asked for.
    instances: list = []

    def __init__(self, *args, **kwargs) -> None:
        type(self).instances.append(self)
        self.frame_ready = _Signal()
        self.opened = _Signal()
        self.error = _Signal()
        self.path: str | None = None
        self.seeks: list[float] = []
        self.closed = False

    def open(self, path: str) -> bool:
        self.path = str(path)
        return True

    def pause(self) -> None:
        pass

    def seek(self, seconds: float) -> None:
        self.seeks.append(float(seconds))
        self.frame_ready.emit(SimpleNamespace(buffer=bytes(12), width=2, height=2, stride=6,
                                              format="rgb24", pts=float(seconds), index=0))

    def close(self) -> None:
        self.closed = True


class _Tail:
    """The live tail as the hand-back reads it: seek, pause and its produced head."""

    def __init__(self) -> None:
        self.seeks: list[tuple[float, bool]] = []
        self.paused = []

    def seek(self, seconds: float, *, attempt_past_edge: bool = False) -> None:
        self.seeks.append((float(seconds), bool(attempt_past_edge)))

    def set_paused(self, paused: bool) -> None:
        self.paused.append(bool(paused))


class _Host:
    """The controller's host: declares the six public methods and records what the controller asks for.

    `__setattr__` records any write to the five input names on the host - exactly the second writer test (a) forbids.
    """

    def __init__(self, *, jobs=None, released: str | None = None, playhead: float = 0.0) -> None:
        object.__setattr__(self, "jobs", list(jobs or []))
        object.__setattr__(self, "pauses", [])
        object.__setattr__(self, "pictures", [])
        object.__setattr__(self, "picture_epochs", [])
        object.__setattr__(self, "playbacks", [])
        object.__setattr__(self, "writes", [])
        object.__setattr__(self, "released", released)
        object.__setattr__(self, "playhead", float(playhead))
        object.__setattr__(self, "live_tail", None)
        object.__setattr__(self, "preview_decoder", None)
        object.__setattr__(self, "painted", [])
        object.__setattr__(self, "wanted", [])
        object.__setattr__(self, "controller", None)

    def __setattr__(self, name, value) -> None:
        if name in _INPUT_FIELDS:
            self.writes.append(name)
        object.__setattr__(self, name, value)

    # -- the six declared public host methods -------------------------------------------------------

    def pause(self) -> None:
        self.pauses.append(True)

    def show_picture(self, source, moment, image, **kwargs) -> None:
        self.pictures.append((source, moment))
        self.picture_epochs.append(kwargs.get("epoch"))

    def open_playback(self, path, position) -> None:
        self.playbacks.append((path, position))
        # The page's finished-file playback publishes its first held frame when it is re-opened.
        self.show_picture(FILE, position, object())

    def close_playback(self) -> None:
        pass

    def pane_box(self) -> tuple[int, int]:
        return (960, 540)

    def source_name(self) -> str:
        return ""

    # -- the thin internal hooks the moved methods call ---------------------------------------------

    def facts(self):
        return SimpleNamespace(
            has_queue=True, has_sink=False, sink_source=None,
            live_tail=self.live_tail, preview_decoder=self.preview_decoder,
            preview_playhead=self.playhead, playback_path=None, playback_tail=False,
            source_decoder=None, source_decoder_path=None, rendering=False,
            form_input="", form_output="", display_attached=False,
        )

    def queue_jobs(self):
        return self.jobs

    def selection(self):
        return self.controller.selection()

    def show_item(self, path) -> None:
        self.controller.show_item(path)

    def new_decoder(self):
        return self.controller.new_decoder()

    def repaint_owner(self) -> None:
        self.controller.repaint_render_owner()

    def follow_source(self) -> None:
        pass

    def reset_press(self) -> None:
        pass

    def wire_strip(self) -> None:
        pass

    def sync_transport(self) -> None:
        pass

    def observe_owner(self, event, view=None) -> None:
        pass

    def name_owner(self) -> None:
        pass

    def observe_source_opened(self) -> None:
        pass

    def begin_frame(self) -> None:
        pass

    def observe_frame(self, source) -> None:
        pass

    def observe_painted(self, pts, index) -> None:
        self.painted.append((pts, index))

    def clear_pane(self) -> None:
        pass

    def update_wanted(self) -> None:
        self.wanted.append("wanted")

    def mint_generation(self) -> int:
        return 0

    def forget_source_crop(self) -> None:
        pass

    def stop_source_decoder(self) -> None:
        pass

    def open_source_decoder(self) -> bool:
        return False

    def compare_mode_active(self) -> bool:
        return False

    def stop_playback_tail(self) -> None:
        pass

    def render_head(self, tail) -> float:
        return 8.0

    def clip_duration(self) -> float:
        return 20.0

    def produced_fraction(self) -> float:
        return 0.0

    def request_seek(self, fraction) -> bool:
        return False

    def hold_render(self) -> None:
        pass

    def item_is_the_job(self) -> bool:
        return False

    def shown_time(self):
        return None

    def sink_accepts(self, source) -> bool:
        return True

    def push_state(self) -> None:
        pass

    def _preview_session_existing(self):
        return None


@pytest.fixture()
def decoder(monkeypatch):
    _Decoder.instances = []
    monkeypatch.setattr(video_decode, "VideoDecoder", _Decoder)
    return _Decoder


def _job(path: str):
    return SimpleNamespace(inputFile=path, outputPath="", state=SimpleNamespace(status="pending"))


def test_the_controller_is_the_only_writer_of_its_inputs_fields(decoder):
    """(a) After the controller changes every input field, the host double records no direct assignment."""
    host = _Host(jobs=[_job("/in/a.mkv")])
    controller = QueuePaneController(host)
    host.controller = controller

    controller.on_row_changed(0)            # writes owns, path, input, output and the decoder

    assert host.writes == [], f"the host was written through the input names: {host.writes}"
    owns, path, shown_input, output, queue_decoder = controller.inputs()
    assert (owns, path, shown_input, output) == (True, "/in/a.mkv", "/in/a.mkv", None)
    assert queue_decoder is not None, "show_item opened the controller's one decoder"


def test_release_pauses_once_and_hands_the_pane_back_to_the_render_decoder(decoder):
    """(b) Selecting captures without a host pause; losing the selection pauses once and hands back.

    The hand-back goes to the render's finished-file decoder, held at the pane's own moment - the queue item's
    decoder is stopped entirely, so nothing of it can paint after the release.
    """
    host = _Host(jobs=[_job("/in/a.mkv")], playhead=2.0)
    render_decoder = _Decoder()
    host.preview_decoder = render_decoder
    controller = QueuePaneController(host)
    host.controller = controller

    controller.on_row_changed(0)
    assert host.pauses == [], "capturing the pane by selection asks the host for no pause"
    queue_decoder = decoder.instances[-1]
    assert host.pictures[-1] == (QUEUE_SOURCE, pytest.approx(0.0))

    host.jobs.clear()
    controller.on_row_changed(-1)

    assert host.pauses == [True], "the release asks the host to pause exactly once"
    assert controller.owns() is False
    assert queue_decoder.closed is True, "the item's decoder is stopped entirely on the hand-back"
    assert render_decoder.seeks == [pytest.approx(2.0)], (
        "the render's decoder stands where the pane stood, held")


def test_the_hand_back_restores_the_pane_moment_not_the_render_head():
    """Measured 2026-12-08: leaving the queue tab on a live render jumped the picture to the render head.

    `repaint_render_owner` asked `render_head(tail)` (the produced edge) while the pane's own moment - untouched by
    the queue item - stood elsewhere, so a switch with nothing to do with the previewer looked like a restart. The
    hand-back now seeks where the pane stood; the head is only the fallback for a pane with no moment yet.
    """
    host = _Host(playhead=3.0)
    host.live_tail = _Tail()
    controller = QueuePaneController(host)
    host.controller = controller

    controller.repaint_render_owner()

    assert host.live_tail.seeks == [(3.0, False)], (
        f"the hand-back must keep the pane's moment 3.0s (the render head is 8.0s), got {host.live_tail.seeks}")
    assert host.live_tail.paused == [True], "the hand-back holds, it never plays"


def test_a_pane_standing_on_frame_zero_keeps_zero_instead_of_jumping_to_the_head():
    """(2026-12-09, the user's log) `playhead 0.000s -> 4.963s` on leaving the queue tab.

    A render that has just started stands on frame 0, and 0 was read as "no moment yet", so the hand-back seeked the
    picture forward to the produced edge. The flag says a moment EXISTS; a known 0 is a position like any other.
    """
    host = _Host(playhead=0.0)
    host.live_tail = _Tail()
    host.facts = lambda: SimpleNamespace(
        live_tail=host.live_tail, preview_decoder=None, display_attached=False,
        preview_playhead=0.0, pane_moment_known=True, playback_path=None)
    controller = QueuePaneController(host)
    host.controller = controller

    controller.repaint_render_owner()

    assert host.live_tail.seeks == [], f"a known 0 must not become a seek, got {host.live_tail.seeks}"
    assert host.live_tail.paused == [True], "the hand-back still holds the tail"


def test_the_hand_back_falls_back_to_the_render_head_when_the_pane_has_no_moment():
    """A pane that has never painted has no moment to keep; the produced head is then the honest landing."""
    host = _Host(playhead=0.0)
    host.live_tail = _Tail()
    controller = QueuePaneController(host)
    host.controller = controller

    controller.repaint_render_owner()

    assert host.live_tail.seeks == [(8.0, True)], host.live_tail.seeks


def test_progressive_queue_frames_paint_but_stale_behind_and_overshoot_frames_are_dropped(decoder):
    """Rapid arrow seeks leave frames of old targets in the delivery queue. Frames between the shown picture and the
    open target paint progressively; a frame behind the picture or past the target never reaches the pane."""
    from src.preview.session import Painted, PreviewSession

    class _Clock:
        def seek_to(self, seconds: float) -> bool:
            return True

    session = PreviewSession()
    session.bind(clock=_Clock(), duration=20.0, reach=20.0, frame_interval=1.0 / 24.0)
    host = _Host(jobs=[_job("/in/a.mkv")])
    host._preview_session_existing = lambda: session
    controller = QueuePaneController(host)
    host.controller = controller
    controller.on_row_changed(0)
    queue_decoder = decoder.instances[-1]
    session.observe(Painted(media_time=5.0, index=0))
    assert session.seek_to(8.0) is True
    session.press(target_s=8.0).decide(route="queue", answerable=True)
    session.watch(8.0)

    def frame(pts, index):
        return SimpleNamespace(buffer=bytes(12), width=2, height=2, stride=6, format="rgb24", pts=pts, index=index)

    pictures_before, painted_before = len(host.pictures), len(host.painted)
    controller.on_frame(frame(1.043, 1), producer=queue_decoder, instance_id=queue_decoder.instance_id)
    assert (len(host.pictures), len(host.painted)) == (pictures_before, painted_before), (
        "a frame behind the shown picture reached the pane")

    controller.on_frame(frame(6.5, 2), producer=queue_decoder, instance_id=queue_decoder.instance_id)
    assert host.pictures[-1] == (QUEUE_SOURCE, pytest.approx(6.5)), "a progressive frame toward the target must paint"
    assert host.painted[-1] == (6.5, 2)
    session.observe(Painted(media_time=6.5, index=2))

    after_progress = (len(host.pictures), len(host.painted))
    controller.on_frame(frame(5.5, 3), producer=queue_decoder, instance_id=queue_decoder.instance_id)
    controller.on_frame(frame(9.0, 4), producer=queue_decoder, instance_id=queue_decoder.instance_id)
    assert (len(host.pictures), len(host.painted)) == after_progress, (
        "a behind-shown or overshoot frame reached the pane")

    controller.on_frame(frame(7.98, 5), producer=queue_decoder, instance_id=queue_decoder.instance_id)
    assert host.pictures[-1] == (QUEUE_SOURCE, pytest.approx(7.98))
    assert host.painted[-1] == (7.98, 5)


def test_a_reused_decoder_keeps_its_instance_across_a_mint(decoder):
    """A killed pass mints a new epoch; the reused decoder keeps the id it was constructed with.

    Measured 2026-12-12: after a stopped pass the hand-back reopened the item's own file on the same decoder, born
    before the finish minted a generation, so each of its INPUT frames was judged by the RESULT fence and the pane
    stayed on the rendered frame although a stopped pass shows its INPUT. A result generation fences RESULTS only.
    """
    host = _Host(jobs=[_job("/out/job.mkv")])
    state = {"generation": 2}

    def generation() -> int:
        return state["generation"]

    host.generation = generation
    controller = QueuePaneController(host)
    host.controller = controller
    controller._queue_pane_owns = True
    controller.show_item("/out/job.mkv")
    first = decoder.instances[-1].instance_id
    assert first >= 1, "instance ids start at 1 and are issued at construction"

    state["generation"] = 3                      # the finish hand-over's mint
    controller.show_item("/out/job.mkv")         # the same file: the decoder is REUSED
    assert decoder.instances[-1] is not None and len(decoder.instances) == 1, (
        f"the same path must reuse its decoder: {decoder.instances}")
    assert decoder.instances[-1].instance_id == first, (
        "a reused decoder keeps its id; a mint must not rewrite a producer's identity")
    before = len(host.pictures)
    frame = SimpleNamespace(buffer=bytes(12), width=2, height=2, stride=6, pts=7.5, index=0)
    controller.on_frame(frame, producer=decoder.instances[-1], instance_id=first)
    assert len(host.pictures) == before + 1, "a killed pass's INPUT frame is admitted after the mint"


def test_the_current_decoder_paints_in_the_panes_epoch_after_any_mint(decoder):
    """A killed pass leaves a reused decoder whose birth number is older than every later mint.

    Measured 2026-12-12 on the user's log: after `job=Failed` the hand-back reopened the item's own file, the
    generation kept climbing (`pane_epoch` 8 -> 201 within seconds), and EVERY original frame was refused
    (`producer dropped ... why=epoch epoch=3 pane_epoch=201`) - so the pane stayed on placeholders. The queue's
    identity is the decoder INSTANCE; its picture carries the pane's CURRENT epoch, which is what the sink's one
    comparison reads.
    """
    host = _Host(jobs=[_job("/out/job.mkv")])
    state = {"generation": 2}
    host.generation = lambda: state["generation"]
    controller = QueuePaneController(host)
    host.controller = controller
    controller._queue_pane_owns = True
    controller.show_item("/out/job.mkv")
    current = controller._queue_pane_decoder

    state["generation"] = 57                 # a seek/sweep mints; the decoder is the same instance
    frame = SimpleNamespace(buffer=bytes(12), width=2, height=2, stride=6, pts=7.5, index=0)
    controller.on_frame(frame, producer=current, instance_id=current.instance_id)
    assert host.pictures[-1] == (QUEUE_SOURCE, pytest.approx(7.5)), (
        "the current decoder's INPUT frame is admitted whatever the generation climbed to")
    assert host.picture_epochs[-1] == 57, (
        f"its epoch is written as the pane's CURRENT value, for the record only: {host.picture_epochs}")

    replaced = object()
    before = len(host.pictures)
    controller.on_frame(frame, producer=replaced, instance_id=999)
    assert len(host.pictures) == before, "a REPLACED instance's queued frame is refused by instance"


def test_a_frame_after_the_handover_is_refused():
    """(c) A decoder's queued delivery while the controller owns nothing cannot paint the pane."""
    host = _Host()
    controller = QueuePaneController(host)
    host.controller = controller
    assert controller.owns() is False

    frame = SimpleNamespace(buffer=bytes(12), width=2, height=2, stride=6, pts=1.5, index=0)
    controller.on_frame(frame)

    assert host.pictures == [], "a pane the controller does not own refused the late picture"


def test_reopening_the_item_holds_the_moment_the_pane_stands_on(decoder):
    """Measured 2026-12-10: the reopen after a 1:1 press landed at `position=0.000s` over a frame shown at 3.670s.

    While the render feeds the pane the queue controller's own clock (`_queue_pane_position`) is still 0.0, so the
    reopen that follows a FIT <-> ZOOM transition used that clock and put the viewer back at the start. The pane's
    playhead is the moment being watched; the controller's clock is only the fallback for a pane that reports none.
    Pins `4a714766`.
    """
    host = _Host(jobs=[_job("/out/job.mkv")], playhead=3.670)
    controller = QueuePaneController(host)
    host.controller = controller
    controller._queue_pane_owns = True
    controller._queue_pane_path = "/out/job.mkv"
    controller._queue_pane_position = 0.0       # the queue's own clock: still at the start

    controller.reopen_at_current()

    assert decoder.instances[-1].seeks == [pytest.approx(3.670)], (
        "the reopened decoder must seek to the PANE's moment, not to the queue clock's 0.0")
    assert controller.playhead() == pytest.approx(3.670), "and the item's playhead follows the pane"
    assert host.pictures[-1] == (QUEUE_SOURCE, pytest.approx(3.670)), (
        f"the picture lands on the moment the pane stood on: {host.pictures}")


def test_reopening_after_a_seek_keeps_the_queue_playhead_not_the_render_clock(decoder):
    """Measured 2026-12-26: zooming after a finished-file seek jumped back to the render's old position.

    A finished 2880x2160 queue item was sought to 135.052 s; `_preview_playhead` still held the moment the live render
    stood on (359.568 s). A FIT <-> ZOOM transition reopens the queue decoder at the current box; it read the render
    clock instead of the queue decoder's own position, so it decoded 359.568 s and pulled the scrubber back
    (`scrub snapback asked_s=135.038 shown_s=359.568`). With the queue decoder present its own playhead is the
    authoritative moment; the page playhead is only the fallback while a live render feeds the pane.
    """
    host = _Host(jobs=[_job("/out/job.mkv")], playhead=359.568)
    controller = QueuePaneController(host)
    host.controller = controller
    controller._queue_pane_owns = True
    controller._queue_pane_path = "/out/job.mkv"
    controller._queue_pane_position = 135.052
    controller._queue_pane_decoder = SimpleNamespace()      # the finished item's own decoder is the painter

    controller.reopen_at_current()

    assert decoder.instances[-1].seeks == [pytest.approx(135.052)], (
        "the zoom reopen must keep the queue item's seek, not the stale render playhead")
    assert host.pictures[-1] == (QUEUE_SOURCE, pytest.approx(135.052)), (
        f"the reopened picture must stay at the sought moment: {host.pictures}")


def test_showing_a_queue_item_re_asserts_the_request_byte(decoder):
    """Pins 421681d8: entering the tab took the EMPTY field (which answers `may_want` for a live render), and showing
    an item then left the renderer's last request byte at True while the queue owned the pane - the renderer was asked
    to stage nothing. `show_item` re-asserts the byte for the item it just put on the pane; the furthest read a test
    can make without a window is the host verb the page writes through (`_update_display_wanted`).
    """
    host = _Host(jobs=[_job("/out/job.mkv")])
    controller = QueuePaneController(host)
    host.controller = controller
    controller._queue_pane_owns = True

    controller.show_item("/out/job.mkv")

    assert host.wanted == ["wanted"], (
        f"showing an item must re-assert the request byte for the new owner, got {host.wanted}")


def test_a_one_shot_still_lands_where_a_decoded_frame_lands():
    """The paused press's still is a PICTURE like the decoder's - it must move the same playhead and close the press.

    `show_still` exists so the one-shot (`src/preview/transport/fast_seek.py`) paints through the queue pane's own bookkeeping
    instead of a second publication point: the frame gate, the per-path playhead, `observe_painted` and the state
    push. Without that, a still would paint while the bar stayed on the previous moment.
    """
    host = _Host()
    controller = QueuePaneController(host)
    host.controller = controller
    controller._queue_pane_owns = True
    controller._queue_pane_path = "/out/job.mkv"

    controller.show_still(12.5, image=object(), index=301)

    assert host.pictures == [(QUEUE_SOURCE, 12.5)], "a still uses the queue pane's own publication point"
    assert controller.playhead() == pytest.approx(12.5), "the still moves the item's playhead"
    assert controller._queue_pane_positions["/out/job.mkv"] == pytest.approx(12.5), (
        "and the per-path memory, which is what a tab switch returns to")
    assert host.painted == [(12.5, 301)], "the press closes on the picture"


def test_a_still_after_the_handover_is_refused_like_a_frame():
    """The one-shot runs on a worker: a tab switch between the press and the picture must drop it, not paint it."""
    host = _Host()
    controller = QueuePaneController(host)
    host.controller = controller

    controller.show_still(3.0, image=object())

    assert host.pictures == [] and host.painted == []


def _done_job(input_path: str, output_path: str):
    return SimpleNamespace(inputFile=input_path, outputPath=output_path,
                           state=SimpleNamespace(status="done"))


def test_showing_the_same_file_at_the_same_moment_again_does_not_reseek(decoder):
    """A cancelled queue-owned pass reaches `show_item` three times in one finish at the same position.

    Measured 2026-12-19 after Cancel: `queue decoder rewind target=40.123 landed=40.123 exact=0` twice in a row, so
    the pane re-decoded the moment it was already showing. The same file at the same moment is already on the pane:
    only a new position or a new file seeks.
    """
    host = _Host(jobs=[SimpleNamespace(inputFile="/in/a.mkv", outputPath="/out/a.mkv",
                                       state=SimpleNamespace(status="cancelled"))])
    controller = QueuePaneController(host)
    host.controller = controller
    controller._queue_pane_owns = True

    controller.show_item("/in/a.mkv", position=40.123)
    queue_decoder = decoder.instances[-1]
    assert queue_decoder.seeks == [pytest.approx(40.123)]

    controller.show_item("/in/a.mkv", position=40.123)
    controller.show_item("/in/a.mkv", position=40.123)
    assert queue_decoder.seeks == [pytest.approx(40.123)], (
        f"the same moment was re-seeked on the same open decoder: {queue_decoder.seeks}")
    assert len(decoder.instances) == 1, "and the decoder is reused, never reopened"

    controller.show_item("/in/a.mkv", position=41.0)
    assert queue_decoder.seeks == [pytest.approx(40.123), pytest.approx(41.0)], (
        "a different moment still seeks")


def test_a_finished_job_hands_over_to_its_output_at_the_same_moment(decoder, tmp_path):
    """The pane shows a job's INPUT while it renders and its OUTPUT once it is done - at the SAME clip moment.

    The two are different paths, so the output had no remembered playhead and the pane opened it at 0 s: the user
    read that as "at the end of the render it seeks itself back to the start" (2026-12-04). The moment carries.
    The sequence is the real one: the item is asked for while it runs, then asked for again once it is done.
    """
    output = tmp_path / "out.mkv"
    output.write_bytes(b"x")
    job = SimpleNamespace(inputFile="/in/a.mkv", outputPath=str(output),
                          state=SimpleNamespace(status="running"))
    host = _Host(jobs=[job])
    controller = QueuePaneController(host)
    host.controller = controller
    controller._queue_pane_owns = True

    controller.show_item("/in/a.mkv")                   # while it runs: the INPUT goes on the pane
    assert controller.current_path() == "/in/a.mkv"

    job.state.status = "done"                           # the render finishes
    # The finish PASSES the moment the pane stands on: the output is a new path with no memory of its own.
    controller.show_item("/in/a.mkv", position=12.5)

    assert controller.current_path() == str(output), "a done job is shown as its produced file"
    assert controller._queue_pane_position == pytest.approx(12.5), "the moment on the pane carries over"
    assert host.pictures and host.pictures[-1][1] == pytest.approx(12.5), (
        f"and the picture is asked at that moment, not at 0: {host.pictures}")


def test_another_item_still_starts_at_its_own_playhead(decoder, tmp_path):
    """The carry-over is for the SAME job's hand-over, never for a selection: another file starts where it stood."""
    first = tmp_path / "a.mkv"
    second = tmp_path / "b.mkv"
    first.write_bytes(b"x")
    second.write_bytes(b"x")
    host = _Host(jobs=[_done_job("/in/a.mkv", str(first)), _done_job("/in/b.mkv", str(second))])
    controller = QueuePaneController(host)
    host.controller = controller
    controller._queue_pane_owns = True
    controller._queue_pane_position = 12.5
    host.shown_time = lambda: 12.5

    controller.show_item("/in/a.mkv")                   # the item that was on the pane
    controller.show_item("/in/b.mkv")                   # another row

    assert controller.current_path() == str(second)
    assert controller._queue_pane_position == pytest.approx(0.0), (
        "another job's file has no carried moment: it opens at its own remembered playhead (0 here)")


def test_the_carried_moment_is_what_the_pane_shows(decoder, tmp_path):
    """While a job renders the picture comes from the DISPLAY route, so a scrub moves the pane, not the queue counter.

    Carrying `_queue_pane_position` alone would therefore hand over at the frame the queue decoder last held (0.042 s
    in the user's session) while the person was looking at 10 s. The finish passes the page's own playhead, which is
    the picture the eye is on.
    """
    output = tmp_path / "out.mkv"
    output.write_bytes(b"x")
    job = SimpleNamespace(inputFile="/in/a.mkv", outputPath=str(output),
                          state=SimpleNamespace(status="running"))
    host = _Host(jobs=[job])
    controller = QueuePaneController(host)
    host.controller = controller
    controller._queue_pane_owns = True

    controller.show_item("/in/a.mkv")         # while it runs: the input on the pane
    controller._queue_pane_position = 0.042   # the queue decoder's own last frame

    job.state.status = "done"
    controller.show_item("/in/a.mkv", position=10.3)

    assert controller.current_path() == str(output)
    assert host.pictures[-1][1] == pytest.approx(10.3), (
        f"the hand-over stands where the pane stood, not where its decoder's counter was: {host.pictures}")


# --- a cancelled item: the placeholder, and no file read ---------------------------------------------

class _NeverBuilt:
    """A decoder that fails the test if it is built: a cancelled item must not be opened at all."""

    def __init__(self, *args, **kwargs) -> None:
        raise AssertionError("a cancelled queue item must not be read")

    # The controller wires these before it opens anything; a refusal must happen before that anyway.
    class _Sig:
        def connect(self, *_args, **_kwargs) -> None:
            raise AssertionError("a cancelled queue item must not be read")

    frame_ready = opened = error = trace = _Sig()


def _cancelled_job(input_path: str, output_path: str = ""):
    return SimpleNamespace(inputFile=input_path, outputPath=output_path,
                           state=SimpleNamespace(status="cancelled"))


def _host_that_records_the_clear(jobs):
    host = _Host(jobs=jobs)
    cleared: list = []
    host.clear_pane = lambda: cleared.append(True)
    return host, cleared


def test_a_stopped_item_answers_its_input_and_never_its_output():
    """`job_paths` is the ONE resolver: the OUTPUT only for a `done` job with a readable file.

    A stopped pass leaves a PARTIAL output, and a partial file presented as the clip is a fragment whose produced
    prefix shows and whose rest is the plate (measured 2026-12-11). Both stopped statuses fall back to the input, which
    is the whole video in the original.
    """
    host = _Host()
    controller = QueuePaneController(host)

    assert controller.job_paths(_cancelled_job("/in/a.mkv", "/out/a.mkv")) == ("/in/a.mkv", "/in/a.mkv"), (
        "a cancelled job must not resolve to its partial output")
    assert controller.job_paths(SimpleNamespace(inputFile="/in/a.mkv", outputPath="/out/a.mkv",
                                                state=SimpleNamespace(status="failed"))) == ("/in/a.mkv", "/in/a.mkv")
    assert controller.job_paths(SimpleNamespace(inputFile="/in/a.mkv", outputPath="",
                                                state=SimpleNamespace(status="pending"))) == ("/in/a.mkv", "/in/a.mkv"), (
        "a pending item shows its input: it is what the job will process")


def test_selecting_a_stopped_item_shows_its_input(decoder, tmp_path):
    """A stopped item shows the WHOLE clip, in the original - never the partial output its attempt left behind.

    Measured 2026-12-11: the pane painted the partial file, so its produced prefix showed frames and the rest showed
    the plate - a fragment presented as the clip. `job_paths` answers the OUTPUT only for a `done` job, so a stopped
    one opens its INPUT and the whole video is browseable with no result beside it.
    """
    output = tmp_path / "a.mkv"
    output.write_bytes(b"partial")
    job = SimpleNamespace(inputFile="/in/a.mkv", outputPath=str(output),
                          state=SimpleNamespace(status="cancelled"))
    host = _Host(jobs=[job])
    controller = QueuePaneController(host)
    host.controller = controller

    controller.on_row_changed(0)

    assert decoder.instances[-1].path == "/in/a.mkv", (
        f"the pane opened {[d.path for d in decoder.instances]!r} instead of the clip itself")
    assert controller.current_path() == "/in/a.mkv"
    assert controller._queue_pane_output is None, "a stopped job has no result to compare against"
    assert host.pictures and host.pictures[-1][0] == QUEUE_SOURCE, host.pictures


def test_selecting_a_failed_row_shows_the_input_not_the_fragment(decoder, tmp_path):
    """The cross leaves `failed`; the same rule applies, and the row stays the selection with its memory."""
    output = tmp_path / "out.mkv"
    output.write_bytes(b"partial")
    job = SimpleNamespace(inputFile="/in/a.mkv", outputPath=str(output),
                          state=SimpleNamespace(status="failed"))
    host = _Host(jobs=[job])
    controller = QueuePaneController(host)
    host.controller = controller
    controller._queue_pane_owns = True

    controller.on_row_changed(0)

    assert decoder.instances[-1].path == "/in/a.mkv", (
        f"a failed row opened {[d.path for d in decoder.instances]!r}")
    assert controller._queue_pane_input == "/in/a.mkv"
    assert controller._queue_pane_output is None, "a failed job has no result to compare against"
    assert controller.current_path() == "/in/a.mkv", "the selection memory survives - it is the row, not a picture"


def test_a_rendering_item_still_shows_its_input_while_it_runs(decoder):
    """The other side of the rule: a job in flight shows what it processes - the pane is how you watch it start."""
    host = _Host(jobs=[_job("/in/a.mkv")])
    controller = QueuePaneController(host)
    host.controller = controller
    controller._queue_pane_owns = True

    controller.on_row_changed(0)

    assert controller.current_path() == "/in/a.mkv"
    assert controller._queue_pane_decoder is not None


# --- the declared origin travels with the frame into the sink ---------------------------------------


class _SinkHost(_Host):
    """A host whose `show_picture` is the page's one funnel into a REAL sink.

    The queue pane declares the origin where the decoder opened its file and stamps it on the picture it hands to
    `show_picture`. This host builds the sink's frame from that stamp, so the sink reads the declaration instead of
    defaulting the QUEUE source to RESULT (`_ORIGIN_BY_SOURCE`). No new keyword is added to `show_picture`: the host
    reads the stamp off the picture, exactly as the page's funnel reads the picture's other facts.
    """

    def __init__(self, generation: int, *, jobs=None) -> None:
        super().__init__(jobs=jobs)
        self.serial = [int(generation)]
        self.active = [QUEUE_SOURCE]
        self.sink_painted: list[int] = []
        self.sink = PreviewSink(active_source=lambda: self.active[0],
                                current_serial=lambda: self.serial[0],
                                commit=lambda moment, image, value: None)

    def generation(self) -> int:
        return int(self.serial[0])

    def facts(self):
        facts = super().facts()
        facts.has_sink = True
        facts.sink_source = self.sink.current_source()
        return facts

    def sink_accepts(self, source) -> bool:
        return self.sink.accepts(source)

    def show_picture(self, source, moment, image, **kwargs) -> None:
        self.pictures.append((source, moment))
        epoch = kwargs.get("epoch")
        self.picture_epochs.append(epoch)
        frame = SimpleNamespace(source=source,
                                serial=0 if epoch is None else int(epoch),
                                pts=moment,
                                origin=getattr(image, "origin", None),
                                instance_id=getattr(image, "instance_id", None),
                                path_key=None, seek_answer=None)
        admitted = self.sink.present(source, frame=frame)
        if admitted:
            self.sink_painted.append(int(self.sink._generation))


def _frame_at(pts: float = 7.5):
    return SimpleNamespace(buffer=bytes(12), width=2, height=2, stride=6, pts=pts, index=0)


def test_stale_serial_input_queue_frame_is_admitted_by_identity_alone(decoder, tmp_path):
    """Pins the declared-origin fix: a stopped pass's INPUT survives a mint that made its serial look stale.

    The frame's serial is 1 while the pane's generation has climbed to 57. The sink admits it anyway: its origin is
    INPUT, declared at decoder creation from the item's own (partial-output) file, so the epoch written on the
    picture is a RECORD of the pane's current generation, not the fence. The old crutch - `show_still` re-stamping the
    current epoch as the identity - is not what makes this pass; the frame arrives with serial 1 and is still admitted.
    """
    partial = tmp_path / "partial.mkv"
    partial.write_bytes(b"x")
    job = SimpleNamespace(inputFile="/in/a.mkv", outputPath=str(partial),
                          state=SimpleNamespace(status="cancelled"))
    host = _SinkHost(generation=2, jobs=[job])
    controller = QueuePaneController(host)
    host.controller = controller
    controller._queue_pane_owns = True
    controller.show_item("/in/a.mkv")               # the stopped pass opens its own file, not the fragment

    queue_decoder = decoder.instances[-1]
    assert queue_decoder.origin == "INPUT", "a stopped pass opens its INPUT, so the decoder declares INPUT"
    host.serial[0] = 57                             # a seek/sweep minted long after this file was opened
    host.sink_painted.clear()
    frame = _frame_at()
    controller.on_frame(frame, epoch=1, producer=queue_decoder,
                        instance_id=queue_decoder.instance_id)

    assert frame.origin == "INPUT", "the declaration travels with the frame into the sink"
    assert host.sink_painted == [57], "the stale-serial INPUT is admitted and paints with the CURRENT epoch"
    assert host.picture_epochs[-1] == 57, "the generated epoch on the picture is a record, not the gate"


def test_stale_serial_result_queue_frame_is_refused_at_both_gates(decoder, tmp_path):
    """The other half: the job's own OUTPUT is a RESULT, fenced by the epoch it was produced in.

    The same stale serial that an INPUT survives must be refused here - first at the queue gate (the producer is
    current but its RESULT is older than the pane), and at the sink as well. This is what stops a superseded job's
    finished file from painting over the current one, without ever defaulting the fact from the source name.
    """
    output = tmp_path / "out.mkv"
    output.write_bytes(b"x")
    host = _SinkHost(generation=2, jobs=[_done_job("/in/a.mkv", str(output))])
    controller = QueuePaneController(host)
    host.controller = controller
    controller._queue_pane_owns = True
    controller.show_item("/in/a.mkv")               # a done job resolves to its OUTPUT, which exists

    queue_decoder = decoder.instances[-1]
    assert queue_decoder.origin == "RESULT", "the job's own output file is declared RESULT from the file it opened"
    host.serial[0] = 57
    host.sink_painted.clear()
    before = len(host.pictures)
    frame = _frame_at()
    controller.on_frame(frame, epoch=1, producer=queue_decoder,
                        instance_id=queue_decoder.instance_id)

    assert len(host.pictures) == before, "a RESULT with a stale serial is refused by the queue gate"
    assert host.sink_painted == [], "and the stale RESULT never reached the pane"

    result_frame = SimpleNamespace(source=QUEUE_SOURCE, serial=1, pts=1.0, origin="RESULT",
                                   instance_id=queue_decoder.instance_id, path_key=None, seek_answer=None)
    assert host.sink.present(QUEUE_SOURCE, frame=result_frame) is False, "the sink fences a stale RESULT too"
    assert host.sink_painted == []


# --- wave B2: the queue decoder on native planes / the display-feed copy budget ----------------------

class _RecordingDecoder:
    """A decoder double that records the constructor kwargs and emits nothing on its own."""

    instances: list = []

    def __init__(self, *args, **kwargs) -> None:
        type(self).instances.append(self)
        self.kwargs = dict(kwargs)
        self.frame_ready = _Signal()
        self.opened = _Signal()
        self.error = _Signal()
        self.path: str | None = None
        self.seeks: list[float] = []
        self.closed = False

    def open(self, path: str) -> bool:
        self.path = str(path)
        return True

    def pause(self) -> None:
        pass

    def seek(self, seconds: float) -> None:
        self.seeks.append(float(seconds))

    def close(self) -> None:
        self.closed = True


class _PlanarHost(_Host):
    """A host double that answers the GPU-pane capability and records the planes publication path."""

    def __init__(self, *, jobs=None, generation: int = 3, prefer_planes: bool = True) -> None:
        super().__init__(jobs=jobs)
        self._generation = int(generation)
        self._prefer_planes = bool(prefer_planes)
        self.planes_calls: list[dict] = []

    def generation(self) -> int:
        return int(self._generation)

    def pane_prefers_planes(self) -> bool:
        return bool(self._prefer_planes)

    def show_picture_planes(self, source, moment, planes, strides, width, height, **kwargs) -> None:
        self.planes_calls.append({"source": source, "moment": moment, "planes": tuple(planes),
                                  "strides": tuple(strides), "width": int(width), "height": int(height),
                                  **kwargs})


@pytest.mark.parametrize("stream_format,expected", [
    ("yuv420p10le", "yuv420p10le"),
    ("yuv420p", "yuv420p"),
    ("p010le", "yuv420p10le"),
    ("yuv422p", "yuv422p"),
    ("yuv444p", "yuv444p"),
    ("yuv444p10le", "yuv444p10le"),
    ("p210le", "yuv422p10le"),
    (None, "rgb24"),
])
def test_queue_decoder_requests_native_planar_planes_on_a_gpu_pane(monkeypatch, stream_format, expected):
    """Wave B2: the queue decoder follows the compare selector: native 4:2:0 planes on GPU, rgb24 otherwise.

    Native planes mean `max_size=None` for the planar formats (no swscale CPU downscale; the shader scales), while
    the `rgb24` fallback keeps the pane-box cap exactly as before.
    """
    from src.preview.transport import frames as frames_module

    probed: list[str] = []
    monkeypatch.setattr(frames_module, "probe_stream_format",
                        lambda path: probed.append(str(path)) or stream_format)
    _RecordingDecoder.instances = []
    monkeypatch.setattr(video_decode, "VideoDecoder", _RecordingDecoder)
    host = _PlanarHost(jobs=[_job("/in/clip.mkv")], prefer_planes=True)
    controller = QueuePaneController(host)
    host.controller = controller

    controller.show_item("/in/clip.mkv")

    assert probed == ["/in/clip.mkv"], "a GPU pane probes the file's stream format once"
    decoder = _RecordingDecoder.instances[-1]
    assert decoder.kwargs["pixel_format"] == expected
    assert decoder.kwargs["content_time"] is True
    if expected == "rgb24":
        assert decoder.kwargs["max_size"] == (960, 540), "the rgb24 fallback keeps the pane-box scale"
    else:
        assert decoder.kwargs["max_size"] is None, "native planes are not CPU-downscaled to the pane box"


def test_queue_decoder_stays_rgb24_and_skips_the_probe_on_a_raster_pane(monkeypatch):
    """A raster `ImageLabel` pane cannot upload planes: request rgb24 at the pane box without probing the stream."""
    from src.preview.transport import frames as frames_module

    probed: list[str] = []
    monkeypatch.setattr(frames_module, "probe_stream_format",
                        lambda path: probed.append(str(path)) or "yuv420p10le")
    _RecordingDecoder.instances = []
    monkeypatch.setattr(video_decode, "VideoDecoder", _RecordingDecoder)
    host = _PlanarHost(jobs=[_job("/in/clip.mkv")], prefer_planes=False)
    controller = QueuePaneController(host)
    host.controller = controller

    controller.show_item("/in/clip.mkv")

    assert probed == [], "a raster pane never asks the selector: rgb24 is requested by construction"
    decoder = _RecordingDecoder.instances[-1]
    assert decoder.kwargs["pixel_format"] == "rgb24"
    assert decoder.kwargs["max_size"] == (960, 540)


def test_on_frame_routes_planar_frames_to_the_planes_path_without_building_a_q_image(monkeypatch):
    """Wave B2: a planar queue frame stays planes: no QImage, no RGBA conversion, same bookkeeping and gates."""
    import PySide6.QtGui as qt_gui

    class _BombQImage:
        def __init__(self, *args, **kwargs):
            raise AssertionError("a planar queue frame must not construct a QImage on the GUI thread")

    monkeypatch.setattr(qt_gui, "QImage", _BombQImage)
    host = _PlanarHost(jobs=[_job("/in/clip.mkv")], prefer_planes=True)
    controller = QueuePaneController(host)
    host.controller = controller
    controller._queue_pane_owns = True
    controller._queue_pane_path = "/in/clip.mkv"
    producer = SimpleNamespace(origin="INPUT")
    controller._queue_pane_decoder = producer

    width, height = 8, 6
    chroma_w, chroma_h = (width + 1) // 2, (height + 1) // 2
    planes = (bytes(width * height * 2), bytes(chroma_w * chroma_h * 2), bytes(chroma_w * chroma_h * 2))
    strides = (width * 2, chroma_w * 2, chroma_w * 2)
    frame = SimpleNamespace(format="yuv420p10le", planes=planes, strides=strides,
                            width=width, height=height, pts=1.25, index=3,
                            color_space="bt709", color_range="tv", buffer=b"\x00")

    controller.on_frame(frame, producer=producer, instance_id=42)

    assert host.pictures == [], "the QImage publication funnel was not used for a planar frame"
    assert len(host.planes_calls) == 1, host.planes_calls
    call = host.planes_calls[0]
    assert call["source"] == QUEUE_SOURCE
    assert call["moment"] == pytest.approx(1.25)
    assert call["planes"] == planes and call["strides"] == strides
    assert (call["width"], call["height"]) == (width, height)
    assert call["format"] == "yuv420p10le"
    assert call["color_space"] == "bt709" and call["color_range"] == "tv"
    assert call["index"] == 3
    assert call["epoch"] == 3, "the planar path carries the same pane epoch as the QImage path"
    assert call["origin"] == "INPUT" and call["instance_id"] == 42
    assert controller.playhead() == pytest.approx(1.25)
    assert host.painted == [(1.25, 3)]


@pytest.mark.parametrize("fmt,width,height,expected", [
    ("yuv422p", 6, 4, (6, 3, 3)),
    ("yuv422p10le", 6, 4, (12, 6, 6)),
    ("yuv444p", 5, 3, (5, 5, 5)),
    ("yuv444p10le", 5, 3, (10, 10, 10)),
])
def test_on_frame_planar_fallback_strides_follow_the_format_layout(fmt, width, height, expected):
    """A planar frame without `strides` gets layout-derived fallback strides, not a hard-coded 4:2:0 pair."""
    from src.preview.transport.frames import SAMPLE_BYTES, plane_sizes

    host = _PlanarHost(jobs=[_job("/in/clip.mkv")], prefer_planes=True)
    controller = QueuePaneController(host)
    host.controller = controller
    controller._queue_pane_owns = True
    controller._queue_pane_path = "/in/clip.mkv"
    producer = SimpleNamespace(origin="INPUT")
    controller._queue_pane_decoder = producer
    sample = SAMPLE_BYTES[fmt]
    (luma_w, luma_h), (chroma_w, chroma_h) = plane_sizes(fmt, width, height)
    planes = (bytes(luma_w * luma_h * sample), bytes(chroma_w * chroma_h * sample),
              bytes(chroma_w * chroma_h * sample))
    frame = SimpleNamespace(format=fmt, planes=planes, width=width, height=height,
                            pts=1.25, index=2, color_space="bt709", color_range="tv")

    controller.on_frame(frame, producer=producer, instance_id=7)

    assert len(host.planes_calls) == 1, host.planes_calls
    assert host.planes_calls[0]["strides"] == expected


def test_a_planar_frame_from_a_replaced_decoder_is_refused_before_the_planes_path(monkeypatch):
    """The same instance gate runs before the planar branch: a replaced decoder's queued plane frame never paints."""
    import PySide6.QtGui as qt_gui

    class _BombQImage:
        def __init__(self, *args, **kwargs):
            raise AssertionError("a refused planar frame must not construct a QImage")

    monkeypatch.setattr(qt_gui, "QImage", _BombQImage)
    host = _PlanarHost(jobs=[_job("/in/clip.mkv")])
    controller = QueuePaneController(host)
    host.controller = controller
    controller._queue_pane_owns = True
    controller._queue_pane_path = "/in/clip.mkv"
    controller._queue_pane_decoder = SimpleNamespace(origin="INPUT")

    frame = SimpleNamespace(format="yuv420p", planes=(b"y", b"u", b"v"), strides=(4, 2, 2),
                            width=4, height=4, pts=2.0, index=1, color_space="bt709", color_range="tv")
    controller.on_frame(frame, producer=SimpleNamespace(origin="INPUT"), instance_id=9)

    assert host.planes_calls == [] and host.pictures == []
    assert controller.playhead() == pytest.approx(0.0)


def test_a_planar_rgb_frame_still_takes_the_qimage_fallback(monkeypatch):
    """The planar branch is format-gated: an `rgb24` frame (the raster/fallback format) still reaches `show_picture`."""
    host = _PlanarHost(jobs=[_job("/in/clip.mkv")], prefer_planes=True)
    controller = QueuePaneController(host)
    host.controller = controller
    controller._queue_pane_owns = True
    controller._queue_pane_path = "/in/clip.mkv"
    producer = SimpleNamespace(origin="INPUT")
    controller._queue_pane_decoder = producer
    frame = SimpleNamespace(format="rgb24", buffer=bytes(12), width=2, height=2, stride=6,
                            pts=4.5, index=6)

    controller.on_frame(frame, producer=producer, instance_id=1)

    assert host.planes_calls == []
    assert host.pictures == [(QUEUE_SOURCE, pytest.approx(4.5))]
