"""The seek/transport/job use cases, proven with a namespace owner (no window, no GPU, no render).

Why these pins exist. The three modules under test were carved out of a 4,193-line tab class, and the split is only
safe if the behaviour moved with the bodies. Two 2026-11-27 fixes live inside those bodies and are pinned here by
effect, not by comment:

* a REFUSED strip press is a no-op (audit §6.3, `b33df4c1`) - the result generation and the compare register are
  untouched, and an accepted press mints the ONE token exactly once;
* the route ANSWERS (audit §6.4) - True from an accepting route, False from every refusal path - and that answer is what
  the adapter, the session and the controller read, so a refused press no longer parks the marker on a request nothing
  will answer until the 1.5 s deadline gives up on it. Proven red-before by reverting the three source files: the six
  tests of that section went red and the rest of the file stayed green (2026-11-27);
* the decoder's picture arrival writes the compare's `arrivals` counter (audit §6 / `rules.md` §6).

Every extracted function also has one test that fails if its body is replaced by `pass`, so the delegation cannot go
silently hollow.

The owner is a `SimpleNamespace` carrying only the attributes the function reads, plus stub methods for the helpers
the tab keeps (the shape of `test_display_wiring.py`'s `_tab()` helper, without constructing a page).
"""

from __future__ import annotations

import pathlib
import sys
import types
from types import SimpleNamespace

import pytest

_ROOT = str(pathlib.Path(__file__).resolve().parents[2])
_ORIGINAL_SYS_PATH = list(sys.path)
if _ROOT in sys.path:
    sys.path.remove(_ROOT)
sys.path.insert(0, _ROOT)
# The app and the backend both live in a `src` namespace package; the app's `src.constants` is the one the use cases
# and `ProcessTab` resolve (same pattern as `test_display_wiring.py`).
sys.modules.pop("src.constants", None)

# The app's optional runtime imports: stub them ONLY when the interpreter does not have them. The use cases import
# `src.Util` lazily (for the log), so a namespace-owner call reaches these.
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


from src.preview.backends import HostPlaybackBackend  # noqa: E402
from src.preview.controller import PreviewController  # noqa: E402
from src.preview.session import PreviewSession  # noqa: E402
from src.preview.state import PreviewBackendKind, PreviewCommand  # noqa: E402
from src.preview.use_cases import job, seek, transport  # noqa: E402

sys.path[:] = _ORIGINAL_SYS_PATH


# --- the owner and its collaborators ---------------------------------------------------------------

class _Register:
    """The compare register's two facts here: what was offered, and that a clear was asked for."""

    def __init__(self, held: int = 0) -> None:
        self.held = held
        self.offers: list[tuple] = []
        self.clears = 0

    def __len__(self) -> int:
        return self.held

    def clear(self) -> None:
        self.clears += 1
        self.held = 0

    def offer(self, moment, image, origin, *, generation):
        self.offers.append((float(moment), origin, int(generation)))
        self.held += 1
        return object()          # an arrival, as `SourceRegister.offer` returns a picture handle


class _Ticket:
    def __init__(self) -> None:
        self.route = None
        self.refusals: list[str] = []
        self.open = True

    def decide(self, **fields) -> None:
        self.route = fields.get("route")

    def refused(self, reason: str) -> None:
        self.refusals.append(reason)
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


def _owner(**overrides) -> SimpleNamespace:
    """The tab shape the three use cases read: no window, no page, only the attributes they touch."""
    owner = SimpleNamespace(
        page_handles=SimpleNamespace(proc=SimpleNamespace(previewLabel=None)),
        isPreview=False,
        _preview_paused=True,
        _preview_decoder=None,
        _queue_pane_decoder=None,
        _live_tail=None,
        _display=None,
        renderProcess=None,
        _result_generation=0,
        _source_register=_Register(),
        currentFrame=0,
        max_value=0,
        _press=None,
        _press_session=_Session,
        _clip_duration=lambda owner=None: 0.0,
        _live_produced_fraction=lambda: 0.0,
        # A served press mints, and the unprocessed route is served too (2026-12-08): a hand-built page needs the
        # mint the shipped one has.
        _next_result_generation=lambda: 1,
    )
    owner.__dict__.update(overrides)
    return owner


class _Chain:
    def __init__(self) -> None:
        self.seeks: list[float] = []
        self.wants: list[bool] = []

    def request_seek(self, seconds: float) -> int:
        self.seeks.append(float(seconds))
        return 4

    def set_wanted(self, wanted: bool) -> None:
        self.wants.append(bool(wanted))


class _Process:
    def __init__(self, alive: bool = True) -> None:
        self._alive = alive

    def poll(self):
        return None if self._alive else 0


# --- the refused press is a no-op (§6.3) ----------------------------------------------------------

def test_a_refused_press_leaves_the_generation_and_the_register_untouched():
    """The preview has no usable block, so the press cannot be served; nothing identity-bearing may move.

    Before the fix the bump ran at the top of the handler, so a refusal took generation 7 -> 8 and the register
    3 -> 0 (audit §6.3, probe B), and every source offer was then refused as the wrong generation.
    """
    register = _Register(held=3)
    session = _Session()
    bumped = []

    def next_generation():
        bumped.append(1)
        return 99

    tab = _owner(
        isPreview=True, _result_generation=7, _source_register=register,
        _press_session=lambda: session, _next_result_generation=next_generation,
    )

    seek.on_preview_seek(tab, 0.4)

    assert tab._result_generation == 7, "a refused press must not mint a token"
    assert bumped == [], "the generation mint was reached by a refusal"
    assert register.clears == 0 and len(register) == 3, "a refused press destroyed the compare register"
    assert session.tickets and session.tickets[-1].refusals == ["preview-without-a-block"]


def test_an_accepted_press_mints_the_token_exactly_once_per_press():
    """A drag emits many presses; each accepted one mints ONE token, and no press mints more than one."""
    session = _Session()
    bumped = []
    answers = []

    def next_generation():
        bumped.append(1)
        tab._result_generation += 1
        return tab._result_generation

    tail = SimpleNamespace(produced_seconds=5.0, seeks=[], seek=lambda target: tail.seeks.append(float(target)))

    def live_produced_fraction() -> float:
        return 0.5

    tab = _owner(
        _live_tail=tail,
        _result_generation=0,
        _source_register=_Register(held=2),
        _press_session=lambda: session,
        _next_result_generation=next_generation,
        _clip_duration=lambda owner=None: 10.0,
        _live_timeline=lambda edge: 10.0,
        _live_produced_fraction=live_produced_fraction,
        currentFrame=50,
        max_value=100,
    )

    for fraction in (0.1, 0.2, 0.3):
        answers.append(seek.on_preview_seek(tab, fraction))

    assert answers == [True, True, True], "an accepted press reports its acceptance to the session"
    assert len(bumped) == 3, "one mint per accepted press (a drag is three presses, not one and not six)"
    assert tab._result_generation == 3
    assert [ticket.route for ticket in session.tickets] == ["tail", "tail", "tail"]
    assert tail.seeks == pytest.approx([1.0, 2.0, 3.0])
    assert session.watches == pytest.approx([1.0, 2.0, 3.0])


# --- an EXPORT's press reads its own growing file -------------------------------------------------

def test_an_export_press_starts_the_tail_on_the_file_the_renderer_wrote():
    """A press during an export has no tail until someone asks for one: the press does.

    Measured 2026-12-13: the tail was created only by Play, so a scrub during an export had no file route at all and
    the pane kept a stale frame although the mkv already held the asked moment. The tail start is NOT a job change for
    the press that asked for it (live 2026-12-14: `seek abandoned reason=job-changed` on the press's own tail).
    """
    tail = SimpleNamespace(produced_seconds=0.0, seeks=[], seek=lambda target: tail.seeks.append(float(target)))
    started: list[tuple] = []
    session = _Session()

    def ensure() -> None:
        tab._live_tail = tail

    tab = _owner(
        currentRenderOptions=SimpleNamespace(outputPath="/tmp/out/clip.mkv"),
        renderProcess=_Process(alive=True),
        _clip_duration=lambda owner=None: 30.0,
        _start_live_tail=lambda path, **kw: started.append((path, kw)),
        _ensure_live_tail=ensure,
        _press_session=lambda: session,
        _result_generation=0,
    )

    assert seek.on_preview_seek(tab, 0.25) is True

    assert started == [("/tmp/out/clip.mkv", {"reset_press": False})], (
        "the press starts the one reader that can answer it and is not reset as a job change")
    assert tail.seeks == pytest.approx([7.5]), "and asks it for the moment, not for the render's newest frame"
    assert session.watches == pytest.approx([7.5]), "the watch names the time the tail was asked for"
    assert session.tickets[-1].route == "tail"


def test_an_mp4_export_press_keeps_the_last_frame_and_says_why():
    """`+faststart` writes the index at close: until then there is nothing to read, and nothing is rendered."""
    tail = SimpleNamespace(produced_seconds=0.0, seeks=[], seek=lambda target: tail.seeks.append(float(target)))
    started: list[str] = []
    session = _Session()
    tab = _owner(
        currentRenderOptions=SimpleNamespace(outputPath="/tmp/out/clip.mp4"),
        renderProcess=_Process(alive=True),
        _clip_duration=lambda owner=None: 30.0,
        _start_live_tail=lambda path: started.append(path),
        _ensure_live_tail=lambda: None,
        _press_session=lambda: session,
        _result_generation=0,
    )

    assert seek.on_preview_seek(tab, 0.25) is True

    assert started == [], "an unreadable container is not opened"
    assert tail.seeks == [], "and no frame is asked of it"
    assert session.tickets[-1].route == "unreadable", "the press is recorded as served by the last frame"


# --- the display seek refuses without an answerer, writes nothing ---------------------------------

def test_request_display_seek_returns_false_and_writes_nothing_without_a_process_or_a_clip():
    chain = _Chain()

    no_block = _owner(_display=None)
    assert seek.request_display_seek(no_block, 0.5, hold=True) is False

    dead = _owner(_display=SimpleNamespace(attached=True), renderProcess=_Process(alive=False),
                  _display_chain=lambda: chain)
    assert seek.request_display_seek(dead, 0.5, hold=True) is False

    unknown_clip = _owner(_display=SimpleNamespace(attached=True), renderProcess=_Process(alive=True),
                          _clip_duration=lambda owner=None: 0.0, _display_chain=lambda: chain)
    assert seek.request_display_seek(unknown_clip, 0.5, hold=True) is False

    assert chain.seeks == [], "a request nobody can answer must not touch the seek slot"
    assert chain.wants == []
    assert getattr(unknown_clip, "_seek_generation", None) is None
    assert getattr(unknown_clip, "_display_seek_pending", False) is False


def test_request_display_seek_fails_closed_even_with_a_live_process_and_clip():
    """A block, a live render and a known length used to make this ask succeed; now none of them can answer it.

    The request writes no seek slot, no wanted byte, no ask and no generation: no backend renders a frame on demand.
    """
    chain = _Chain()
    tab = _owner(
        _display=SimpleNamespace(attached=True),
        renderProcess=_Process(alive=True),
        _clip_duration=lambda owner=None: 10.0,
        _display_chain=lambda: chain,
        _preview_paused=True,
        _preview_playhead=0.0,
        _seek_pressed_at=1.0,
    )

    assert seek.request_display_seek(tab, 0.5, hold=True) is False

    assert chain.seeks == [], "no on-demand frame is asked for, even with a process to answer a request"
    assert chain.wants == [], "the held pane never arms the renderer for a frame it will not render"
    assert getattr(tab, "_seek_generation", None) is None
    assert getattr(tab, "_display_seek_pending", False) is False
    assert tab._preview_playhead == 0.0


# --- the pause toggle must not drop an in-flight request (audit §6.8) -----------------------------

@pytest.mark.xfail(strict=True, reason=(
    "audit §6.8 is still open: `_on_preview_pause_toggled` clears `_display_seek_pending` on ANY transport change, "
    "so a pause during an in-flight display seek drops the one-frame paint permission `owner_of` derives from it "
    "and the press waits for its deadline instead of showing the requested frame."))
def test_a_pause_toggle_leaves_an_in_flight_display_request_pending():
    pending: list[bool] = []
    tab = _owner(
        _preview_paused=False,
        _display_seek_pending=True,
        _playback_tail=False,
        currentRenderOptions=None,
        _stop_live_tail=lambda: None,
        _start_live_tail=lambda path: None,
        _ensure_live_tail=lambda: None,
        _resume_tail_at_the_pane=lambda tail: None,
        _update_display_wanted=lambda: pending.append(True),
        _sync_preview_transport=lambda: None,
    )

    transport.on_preview_pause_toggled(tab, True)

    assert tab._display_seek_pending is True, "the request that is in flight was cleared by a pause"


# --- one pass-replacement test per extracted function ---------------------------------------------

def test_sync_preview_transport_pushes_the_bar_state_and_paints_no_second_widget(qapp):
    """ONE transport (phase 5b-6): the sync publishes the bar's state; there is no page-owned button to paint.

    Replaces `test_sync_preview_transport_paints_the_button_and_its_reach`: the hidden pause button was deleted from
    the page (construction, handle and `toggled` connection), so the bar's PLAY_PAUSE is the only transport and this
    function's whole job is the state push the bars render.
    """
    pushes = []
    tab = _owner(
        page_handles=SimpleNamespace(proc=SimpleNamespace(previewLabel=None)),
        _preview_paused=True,
        renderProcess=_Process(alive=True),
        _push_preview_state=lambda: pushes.append(1),
    )

    transport.sync_preview_transport(tab)

    assert pushes == [1], "the bar reads one state push per change, and no second timer"
    assert not hasattr(tab.page_handles.proc, "previewPauseButton"), (
        "the page owns no pause button: the bar's PLAY_PAUSE is the one transport")


def test_on_original_frame_offers_the_decoder_picture_and_counts_the_arrival():
    """The offer names the decoder origin and the generation; the counter is written where a picture arrives."""
    register = _Register()
    arrivals = []
    synced = []
    pane = SimpleNamespace(
        shown_time=lambda: 1.0,
        shown=lambda: "result",
        set_source=lambda image: None,
        view_mode=lambda: "single",
    )
    frame = SimpleNamespace(buffer=bytes(4 * 2 * 3), width=4, height=2, stride=12, pts=1.0, index=0)
    tab = _owner(
        page_handles=SimpleNamespace(proc=SimpleNamespace(previewLabel=pane)),
        _source_register=register,
        _result_generation=3,
        _source_crop=None,
        _source_decoder=None,
        _compare_watch=None,
        _compare_fill_note_arrival=lambda: arrivals.append(1),
        _sync_compare_source=lambda: synced.append(1),
        _log_source_crop_unknown=lambda reason: None,
        _source_fill=lambda playhead: None,
    )

    transport.on_original_frame(tab, frame)

    assert register.offers == [(1.0, "decoder", 3)]
    assert len(arrivals) == 1, "the compare's arrivals counter lost its only write site once already"
    assert synced == [1], "the arrived picture must be presented through the one presentation path"


def test_next_result_generation_mints_one_token_and_clears_the_register():
    register = _Register(held=2)
    tab = _owner(_result_generation=7, _source_register=register)

    assert job.next_result_generation(tab) == 8
    assert tab._result_generation == 8
    assert register.clears == 1 and len(register) == 0, "a new generation makes every held source stale"


def test_on_job_finished_hands_a_finished_export_to_the_pane(tmp_path):
    output = tmp_path / "finished.mkv"
    output.write_bytes(b"not empty")
    calls = []
    tab = _owner(
        currentRenderOptions=SimpleNamespace(isPreview=False, outputPath=str(output)),
        return_codes=[0],
        userKilled=False,
        _preview_paused=False,
        _restoreQueueAfterPreview=lambda: calls.append("restore"),
        _start_preview_playback=lambda path: calls.append(("play", path)),
        _sync_preview_transport=lambda: calls.append("sync"),
    )

    job.on_job_finished(tab)

    assert calls == ["restore", ("play", str(output)), "sync"]
    assert tab._preview_paused is True, "the finished file is held at the render's position"


def test_on_job_finished_opens_an_export_where_the_render_stopped(tmp_path):
    """The export hand-over's POSITION is the render's own produced edge, not the hold's 0 (2026-11-25).

    Measured live (2026-12-02): the start's hold leaves `_preview_playhead` at 0, so a 60 s export opened its
    finished file at frame 0 - the "held where the render stopped" line was true only when the feed happened to
    have moved the playhead. The produced counters are the render's answer, and they survive the hold.
    """
    output = tmp_path / "finished.mkv"
    output.write_bytes(b"not empty")
    calls = []
    tab = _owner(
        currentRenderOptions=SimpleNamespace(isPreview=False, outputPath=str(output)),
        return_codes=[0],
        userKilled=False,
        _preview_paused=True,
        _restoreQueueAfterPreview=lambda: calls.append("restore"),
        _start_preview_playback=lambda path: calls.append(("play", path)),
        _sync_preview_transport=lambda: calls.append("sync"),
        _live_produced_fraction=lambda: 0.75,
        _clip_duration=lambda owner=None: 8.0,
    )

    job.on_job_finished(tab)

    assert calls == ["restore", ("play", str(output)), "sync"]
    assert abs(float(tab._preview_playhead) - 6.0) < 1e-9, (
        f"the export opened at {tab._preview_playhead!r}s instead of where the render stopped (6.0s)")
    assert tab._preview_paused is True


def test_on_job_finished_starts_a_preview_job_from_its_own_file():
    calls = []
    tab = _owner(
        currentRenderOptions=SimpleNamespace(isPreview=True, outputPath="/out/preview.mkv"),
        return_codes=[],
        userKilled=False,
        _restoreQueueAfterPreview=lambda: calls.append("restore"),
        _start_preview_playback=lambda path: calls.append(("play", path)),
        _sync_preview_transport=lambda: calls.append("sync"),
    )

    job.on_job_finished(tab)

    assert calls == ["restore", ("play", "/out/preview.mkv")]


# --- audit §6.4: the press route answers, and the answer travels -----------------------------------
#
# Before the fix the route recorded a refusal on the ticket and in the log but returned nothing, and the adapter above
# it answered True "whenever a handler exists". So the session and the controller read an ACCEPTED press, the marker
# stood on a request nothing would answer, and 1.5 s later the deadline wrote `gave up` (audit §6.4, `session.py:52`).
# The three tests below pin the ANSWER at its three layers: the route, the adapter, and the session/controller seam.

def _refused(tab, fraction: float, reason: str):
    """A press the route refuses: False, and the record says why (the ticket's reason is what the status line shows)."""
    assert seek.on_preview_seek(tab, fraction) is False, f"{reason}: the route reported an acceptance"
    ticket = tab._press
    assert ticket is not None and ticket.open is False and ticket.reason == reason, (
        f"{reason}: the record must name the reason, got {None if ticket is None else ticket.reason!r}")


def test_a_press_answers_every_case_the_audit_names():
    """The three §6.4 cases still report an answer in the record - never silence, never a bare `return`.

    A preview with no route refuses. The other two used to refuse because nothing would render a frame on demand;
    now they ARE answered - by the unprocessed plate and by keeping the last rendered frame - and the record names
    which rule served the press. The audit's requirement is the ANSWER, not which route supplies it.
    """
    # A preview without a usable block: its tail is all there is, and this press cannot reach it.
    session = PreviewSession()
    no_block = _owner(isPreview=True, _press_session=lambda: session,
                      _clip_duration=lambda owner=None: 10.0, _live_produced_fraction=lambda: 0.9)
    _refused(no_block, 0.4, "preview-without-a-block")

    # A preview whose render is gone: a press past the written band shows the plate; no frame is rendered for it.
    no_process = _owner(isPreview=True, _display=SimpleNamespace(attached=True), renderProcess=None,
                        _press_session=lambda: PreviewSession(),
                        _clip_duration=lambda owner=None: 10.0, _live_produced_fraction=lambda: 0.9)
    no_process._request_display_seek = lambda fraction, hold: seek.request_display_seek(
        no_process, fraction, hold=hold)
    assert seek.on_preview_seek(no_process, 0.4) is True
    ticket = no_process._press
    assert (ticket.route, ticket.reason) == ("unprocessed", "the frame is not in the written output yet")

    # An export with a live render but an unknown clip length: no share can become seconds, but the last rendered
    # frame (or the plate) is still an answer, and the growing MP4's index is named as the reason.
    unknown_clip = _owner(isPreview=False, _display=SimpleNamespace(attached=True),
                          renderProcess=_Process(alive=True), _press_session=lambda: PreviewSession(),
                          _clip_duration=lambda owner=None: 0.0, _live_produced_fraction=lambda: 0.9,
                          _update_display_wanted=lambda: None, _display_seek_pending=True)
    unknown_clip._request_display_seek = lambda fraction, hold: seek.request_display_seek(
        unknown_clip, fraction, hold=hold)
    assert seek.on_preview_seek(unknown_clip, 0.4) is True
    ticket = unknown_clip._press
    assert ticket.route == "unreadable" and "faststart" in ticket.reason


def test_the_decoder_route_answers_an_acceptance_and_watches_the_asked_time():
    """The other accepting route (the tail's is above): a finished file's own decoder takes the press and says so."""
    session = _Session()
    decoder = SimpleNamespace(fps=24.0, duration=10.0, seeks=[], seek=lambda seconds: decoder.seeks.append(float(seconds)))
    tab = _owner(
        _preview_decoder=decoder,
        _preview_duration=10.0,
        _press_session=lambda: session,
        _next_result_generation=lambda: 1,
        _clip_duration=lambda owner=None: 10.0,
    )

    assert seek.on_preview_seek(tab, 0.5) is True

    assert decoder.seeks == pytest.approx([5.0])
    assert session.tickets[-1].route == "decoder"
    assert session.watches == pytest.approx([5.0]), "the landing watch asks the time the decoder was given"


def test_a_press_asks_the_compare_source_half_at_press_time_not_three_seconds_later():
    """(2026-11-27) after a render, a seek on the strip dropped the pair for ~3.5 s.

    The finished-file decoder takes 2.9-3.1 s for that press (a GOP of 2880x2160 10-bit HEVC), and the compare's source
    half was only asked for the new moment AFTER the result landed - so the pane held the old pair, the valve expired,
    the result painted alone and the left half stayed empty. The source needs ~0.5 s for the same target: asking it at
    press time puts its picture in the register before the result arrives, and the pair commits in one paint.
    """
    session = _Session()
    decoder = SimpleNamespace(fps=24.0, duration=10.0, seeks=[], seek=lambda seconds: decoder.seeks.append(float(seconds)))
    fills: list[float] = []
    tab = _owner(
        _preview_decoder=decoder,
        _preview_duration=10.0,
        _press_session=lambda: session,
        _next_result_generation=lambda: 1,
        _clip_duration=lambda owner=None: 10.0,
        _source_fill=lambda seconds: fills.append(float(seconds)),
    )
    tab.page_handles = SimpleNamespace(proc=SimpleNamespace(previewLabel=SimpleNamespace(view_mode=lambda: "sbs")))

    assert seek.on_preview_seek(tab, 0.5) is True

    assert fills == pytest.approx([5.0]), "the source half is asked for the SAME target, at press time"
    assert decoder.seeks == pytest.approx([5.0]), "and the result decoder still gets its own seek"


def test_no_press_asks_the_source_half_when_the_pane_is_not_comparing():
    """`single` has no second half: asking would decode a picture nobody shows."""
    session = _Session()
    decoder = SimpleNamespace(fps=24.0, duration=10.0, seeks=[], seek=lambda seconds: decoder.seeks.append(float(seconds)))
    fills: list[float] = []
    tab = _owner(
        _preview_decoder=decoder,
        _preview_duration=10.0,
        _press_session=lambda: session,
        _next_result_generation=lambda: 1,
        _clip_duration=lambda owner=None: 10.0,
        _source_fill=lambda seconds: fills.append(float(seconds)),
    )
    tab.page_handles = SimpleNamespace(proc=SimpleNamespace(previewLabel=SimpleNamespace(view_mode=lambda: "single")))

    assert seek.on_preview_seek(tab, 0.5) is True

    assert fills == [], "a single-surface pane does not decode a compare half"


def test_the_host_adapter_answers_what_the_route_decided_and_false_without_a_handler():
    """`_HostBackend.seek_to` used to answer True whenever a handler EXISTED (audit §6.4) - now it answers the route."""

    class Page:
        def __init__(self, answer) -> None:
            self.answer = answer
            self.asked: list[float] = []

        def _clip_duration(self) -> float:
            return 20.0

        def _on_preview_seek(self, fraction: float):
            self.asked.append(float(fraction))
            return self.answer

    accepting = Page(True)
    assert HostPlaybackBackend(accepting).seek_to(4.0) is True
    assert accepting.asked == pytest.approx([0.2]), "the press still reaches the page in its own share of the clip"

    refusing = Page(False)
    assert HostPlaybackBackend(refusing).seek_to(4.0) is False, "a refused press must not be reported as accepted"
    assert refusing.asked == pytest.approx([0.2]), "the refusal is still recorded: the press DID reach the route"

    no_handler = SimpleNamespace(_clip_duration=lambda: 20.0)
    assert HostPlaybackBackend(no_handler).seek_to(4.0) is False, "no handler is an answer too, and it is not 'accepted'"


def test_the_session_reads_the_route_answer_through_the_adapter_and_names_the_reason():
    """The shipped path TODAY: `ProcessTab._on_preview_seek` is a one-line delegator that returns nothing.

    The adapter must not read that silence as an acceptance or as a refusal: the record the route writes is the
    answer (an accepted press leaves its ticket open, a refusal closes it with a reason), and the session's status
    line carries that reason instead of its generic "nothing can show X s".
    """
    session = PreviewSession()
    tail = SimpleNamespace(produced_seconds=10.0, seeks=[], seek=lambda target: tail.seeks.append(float(target)))
    accepted_page = _owner(
        _live_tail=tail,
        _preview_session_existing=lambda: session,
        _press_session=lambda: session,
        _next_result_generation=lambda: 1,
        _clip_duration=lambda owner=None: 10.0,
        _live_produced_fraction=lambda: 1.0,
        _live_timeline=lambda edge: 10.0,
    )

    class Delegator:
        """`ProcessTab._on_preview_seek` as it is in this tree: it routes the press and answers nothing."""

        def __init__(self, owner) -> None:
            self.owner = owner

        def _clip_duration(self) -> float:
            return 10.0

        def _preview_session_existing(self) -> PreviewSession:
            return session

        def _on_preview_seek(self, fraction: float) -> None:
            seek.on_preview_seek(self.owner, fraction)

    session.bind(clock=HostPlaybackBackend(Delegator(accepted_page)), duration=10.0, reach=10.0,
                 frame_interval=1 / 24)

    assert session.seek_to(5.0) is True, "the tail took the press: the record says so even without a returned answer"
    assert tail.seeks == pytest.approx([5.0])
    assert session.refusal() is None

    refused_session = PreviewSession()
    refused_page = _owner(isPreview=True, _preview_session_existing=lambda: refused_session,
                          _press_session=lambda: refused_session,
                          _clip_duration=lambda owner=None: 10.0,
                          # The press must be INSIDE the produced band for the route to be the one refusing it: past
                          # the band the pane shows the unprocessed screen and serves the press (2026-12-08).
                          _live_produced_fraction=lambda: 1.0)

    class RefusingDelegator(Delegator):
        def _preview_session_existing(self) -> PreviewSession:
            return refused_session

    refused_session.bind(clock=HostPlaybackBackend(RefusingDelegator(refused_page)), duration=10.0, reach=10.0,
                         frame_interval=1 / 24)

    assert refused_session.seek_to(5.0) is False, "a refused press is not an accepted one"
    assert refused_session.refusal() == "preview-without-a-block", (
        "the session's one status line carries the ROUTE's reason, not the generic 'nothing can show 5.000 s'")


def test_the_controller_playhead_does_not_stand_on_a_refused_press(qapp):
    """The user-visible half of §6.4: a refused press must not move the marker (and must say why on the status line).

    Breaks it: `_HostBackend.seek_to` returning True whenever the handler exists (the pre-fix line) - the playhead then
    moves to 4.0 s on a press nothing answered, which is the marker standing on the request until `gave up`.
    """

    class Page:
        def __init__(self) -> None:
            self.answer = False
            self.asked: list[float] = []

        def _clip_duration(self) -> float:
            return 20.0

        def _on_preview_seek(self, fraction: float) -> bool:
            self.asked.append(float(fraction))
            return self.answer

    page = Page()
    controller = PreviewController()
    controller.register_backend(PreviewBackendKind.LIVE_TAIL, HostPlaybackBackend(page))
    controller.set_backend(PreviewBackendKind.LIVE_TAIL)
    controller.observe(is_playing=True, has_picture=True, playhead=2.0, played=2.0,
                       duration=20.0, produced=20.0, fps=24.0, seek_ceiling=20.0)
    lines: list[str] = []
    controller.status.connect(lines.append)

    controller.dispatch(PreviewCommand.SEEK_TO, 4.0)

    assert page.asked == pytest.approx([0.2]), "the press still reached the page"
    assert controller.state().playhead == pytest.approx(2.0), (
        "the playhead stood on a refused target - the marker parks on the request until the deadline gives up")
    assert controller.session().refusal() is not None
    assert [line for line in lines if "refused" in line], f"a refused press must say so, got {lines}"

    page.answer = True
    controller.dispatch(PreviewCommand.SEEK_TO, 6.0)
    assert controller.state().playhead == pytest.approx(6.0), "an accepted press still stands on its request"



def test_a_paused_finished_file_press_is_answered_by_the_one_shot_seek_too():
    """The decoder's walk is seconds on a long GOP; the one-shot answers the same moment in under one.

    Owner's own 4K output (2026-12-03): keyframes at 8.43 and 15.77 s, presses at 13.3 / 14.8 s measured 2564 / 3232
    ms, while `ffmpeg -ss` read 607 / 748 ms. The decoder still gets its own seek - playback continues from there - but
    the still the press settles on comes from the one-shot.
    """
    session = _Session()
    decoder = SimpleNamespace(fps=24.0, duration=10.0, seeks=[], seek=lambda seconds: decoder.seeks.append(float(seconds)))
    fast: list[tuple] = []
    tab = _owner(
        _preview_decoder=decoder,
        _preview_duration=10.0,
        _preview_playback_path="/out/render.mkv",
        _preview_paused=True,
        _press_session=lambda: session,
        _next_result_generation=lambda: 1,
        _clip_duration=lambda owner=None: 10.0,
        _seek_fast_frame=lambda path, seconds, source: fast.append((path, round(float(seconds), 3), source)),
    )

    assert seek.on_preview_seek(tab, 0.5) is True

    assert fast == [("/out/render.mkv", 5.0, seek.FILE)], "the paused press must ask the one-shot for its still"
    assert decoder.seeks == [], (
        "and NOT seek the decoder in the same breath: both reading the same frames is what cost 2535 ms "
        "(the page repositions it after the picture lands)")


def test_a_playing_finished_file_press_stays_with_its_decoder():
    """A playing pane is a stream, not a still: the one-shot would paint one frame into a running picture."""
    session = _Session()
    decoder = SimpleNamespace(fps=24.0, duration=10.0, seeks=[], seek=lambda seconds: decoder.seeks.append(float(seconds)))
    fast: list[tuple] = []
    tab = _owner(
        _preview_decoder=decoder,
        _preview_duration=10.0,
        _preview_playback_path="/out/render.mkv",
        _preview_paused=False,
        _press_session=lambda: session,
        _next_result_generation=lambda: 1,
        _clip_duration=lambda owner=None: 10.0,
        _seek_fast_frame=lambda path, seconds, source: fast.append((path, round(float(seconds), 3), source)),
    )

    assert seek.on_preview_seek(tab, 0.5) is True

    assert fast == [], "a playing pane must not get a one-shot still"
    assert decoder.seeks == pytest.approx([5.0])


class _Mint:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self) -> int:
        self.calls += 1
        return self.calls


def _queue_owner(**overrides):
    """A page whose owner is a queue ITEM (the item's own decoder is the clock and the painter)."""
    queue_decoder = SimpleNamespace(fps=24.0, duration=20.6, seeks=[],
                                    seek=lambda seconds: queue_decoder.seeks.append(float(seconds)))
    fields = dict(
        _queue_pane_owns=True,
        _queue_pane_decoder=queue_decoder,
        _next_result_generation=_Mint(),
        _queue_pane_path="/out/job.mkv",
        _queue_pane_output="/out/job.mkv",
        _preview_paused=True,
        _press_session=_Session,
        _clip_duration=lambda owner=None: 20.6,
    )
    fields.update(overrides)
    return _owner(**fields), queue_decoder


def test_a_finished_queue_item_press_is_answered_by_the_one_shot_too():
    """A queue item is a finished file with the SAME long-GOP walk (live 1257 ms at 14.968 s, 2026-12-03)."""
    fast: list[tuple] = []
    tab, queue_decoder = _queue_owner(
        _seek_fast_frame=lambda path, seconds, source: fast.append((path, round(float(seconds), 3), source)))

    assert seek.on_preview_seek(tab, 0.5) is True

    assert fast == [("/out/job.mkv", 10.3, seek.QUEUE)], "the shown OUTPUT asks the one-shot for its still"
    assert queue_decoder.seeks == [], (
        "the item's decoder is repositioned AFTER the picture (two decoders on one walk was the slow path)")
    assert tab._next_result_generation.calls == 1, (
        "a served queue press MINTS like every other route: the engine mints on a press, and a page that does not "
        "would leave every following queue picture one epoch behind and refused")


def test_a_queue_item_still_being_written_keeps_its_decoder():
    """A file mid-render has no index a one-shot could trust; the decoder holding it is the only safe answer."""
    fast: list[tuple] = []
    tab, queue_decoder = _queue_owner(
        _queue_pane_path="/in/source.mkv", _queue_pane_output="",
        _seek_fast_frame=lambda path, seconds, source: fast.append((path, round(float(seconds), 3), source)))

    assert seek.on_preview_seek(tab, 0.5) is True

    assert fast == [], "an unfinished item must not be answered by ffmpeg's seek"
    assert queue_decoder.seeks == pytest.approx([10.3])


def test_a_drag_step_ahead_keeps_the_decoder_alone():
    """A drag is many presses a few frames apart, and the decoder answers each in ~100-160 ms forward.

    Asking `ffmpeg -ss` for every one of those would run two decodes for a picture already on its way (measured
    crossover: a forward step of twelve frames costs less than one process start), so the cheap window stays the
    decoder's. The same rule decides the route inside `VideoDecoder.seek` - one predicate, two readers.
    """
    fast: list[tuple] = []
    tab, queue_decoder = _queue_owner(
        _queue_pane_position=16.9, _preview_playhead=16.9,
        _seek_fast_frame=lambda path, seconds, source: fast.append((path, round(float(seconds), 3), source)))

    assert seek.on_preview_seek(tab, 0.85) is True     # 17.51 s: 0.61 s ahead, inside the cheap window

    assert fast == [], "a cheap forward step must not spawn a second decoder"
    assert queue_decoder.seeks == pytest.approx([17.51], abs=1e-3), "the decoder still takes the press"
