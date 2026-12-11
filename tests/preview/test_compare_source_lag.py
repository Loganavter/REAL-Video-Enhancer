"""The compare's source ask: which arrival answers it, which is only a walk frame, and which generation it belongs to.

The owner's 2026-12-02 log is the brief, and its numbers are the fixtures:

* ``compare: the source frame is 6.048s idx=145 for an ask of 6.548s (delta -0.500s, 12.0 frames at 24.00 fps)`` -
  6.048 is exactly ``6.548 - COMPARE_LEAD_FRAMES / 24 fps``. It is the FIRST frame of the walk the decoder publishes
  on purpose (``decode.VideoDecoder._seek_and_publish`` emits every frame at or after ``target - tail_s``), not an
  answer that came back half a second late. ``ProcessTab._on_original_requested`` used to pass the lead as ``tail_s``
  even for a POINT ask, so a point ask's first arrival was always twelve frames behind it.
* ``compare fill asks=0 arrivals=0 held=13 held_decoder=13 playhead=6.548 held_newest=6.548`` while the pair never
  committed: a seek bumps ``_result_generation`` and empties the register (``job.next_result_generation``), and the
  picture decoded for the ask that was in flight when the seek landed arrives afterwards. Stamped with the tab's
  CURRENT generation it became answerable in the new one; the pane stood on 6.507, the stale picture at 6.548 was one
  source frame away - inside the fill's loose 1.5-frame coverage, outside the pane's half-frame identity - so the fill
  stood down and the pair held the result alone (``pair hold half=result why=no-source``).

The tests below pin the three answers: the walk frame does not consume the watch, a real miss still says so once, and
a seek that lands mid-flight keeps the pane honest (a gap for the previous moment, and its OWN moment asked for).

No window, no decoder, no ``ProcessTab.__init__``: a ``SimpleNamespace`` owner carrying only the attributes the use
cases read, plus one ``object.__new__(ProcessTab)`` shell for the ask's own arguments.
"""

from __future__ import annotations

import sys
import types

import pytest

# The app's optional runtime imports: stub them only when this interpreter does not carry them (the house pattern
# in `test_use_case_present.py`). `ProcessTab` imports `DiscordRPC`, which imports `pypresence`.
try:  # pragma: no cover - the branch taken depends on the interpreter
    import pypresence  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    _presence = types.ModuleType("pypresence")
    _presence.Presence = object
    sys.modules["pypresence"] = _presence

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtGui import QColor, QImage  # noqa: E402

from src.preview.source_register import SourceRegister  # noqa: E402
from src.preview.use_cases import job, present, supply, transport  # noqa: E402

FPS = 24.0
LEAD_FRAMES = 12                     # ProcessTab.COMPARE_LEAD_FRAMES
ASK = 6.548                          # the owner's ask, and the moment the pane shows
WALK = 6.048                         # the first frame of the ask's walk: ASK - 12 frames / 24 fps


def _picture(tag: int, size: int = 4) -> QImage:
    image = QImage(size, size, QImage.Format.Format_RGBA8888)
    image.fill(QColor(tag, tag // 2, 255 - tag))
    return image


def _frame(pts: float, *, index: int | None = None):
    """One decoder frame as `transport.on_original_frame` reads it: RGB888 bytes, a size, a stride and its moment."""
    return types.SimpleNamespace(buffer=bytes(4 * 2 * 3), width=4, height=2, stride=4 * 3,
                                 pts=float(pts), index=index)


class Pane:
    """The pane's side of the compare contract: its own moment, its mode, and the one source API."""

    def __init__(self, moment: float | None, mode: str = "sbs") -> None:
        self._moment = moment
        self._mode = mode
        self.sources: list[object] = []

    def shown_time(self) -> float | None:
        return self._moment

    def shown_moment(self) -> float | None:
        return self._moment

    def shown(self) -> str:
        return "result"

    def view_mode(self) -> str:
        return self._mode

    def set_source(self, snapshot) -> None:
        self.sources.append(snapshot)


def _tab(pane: Pane, register: SourceRegister, *, generation: int = 3, paused: bool = True):
    """A compare owner carrying exactly what transport/supply/present read, with the REAL supply fill wired in."""
    tab = types.SimpleNamespace(
        page_handles=types.SimpleNamespace(proc=types.SimpleNamespace(previewLabel=pane)),
        _source_register=register,
        _result_generation=int(generation),
        _source_decoder=types.SimpleNamespace(fps=lambda: FPS),
        _source_crop_for_pane=lambda: None,
        _log_source_crop_unknown=lambda reason: None,
        _compare_watch=None,
        _compare_watch_at=None,
        _compare_ask_generation=None,
        _compare_from_tick=False,
        _compare_fill_stats={"asks": 0, "arrivals": 0, "at": 0.0},
        _source_fill_pending=None,
        _source_fill_tries=(None, 0),
        _source_fill_gave_up=None,
        _source_fill_last=None,
        _preview_paused=bool(paused),
        _preview_playhead=0.0,
        _arrivals=[],
        _asked=[],
    )
    tab._source_tolerance = lambda: 0.5 / FPS
    tab._compare_fps = lambda: FPS
    tab._compare_lead = lambda: LEAD_FRAMES / FPS
    tab._compare_playhead = lambda: float(pane.shown_moment())
    tab._on_original_requested = lambda seconds, span=False: tab._asked.append((float(seconds), bool(span)))
    tab._source_fill = lambda playhead: supply.source_fill(tab, playhead)
    tab._compare_fill_note_arrival = lambda: tab._arrivals.append(1)
    tab._sync_compare_source = lambda: present.sync_compare_source(tab)
    return tab


def _lines(monkeypatch) -> list[str]:
    lines: list[str] = []
    # `_log(message, level=...)`: the collectors below take the message only, so the double accepts the kwarg
    monkeypatch.setattr(transport, "_log", lambda message, level="info": lines.append(message))
    return lines


# --- (0) a hand-over's generation bump does not eat the flash --------------------------------------------


def test_the_panes_moment_restamps_an_arrival_the_hand_over_bumped():
    """The finished-file hand-over mints a new generation while the SAME moment stays on screen.

    The ask was made in the old generation; its frame arrives after the bump. The pane's half-frame identity still
    names it as the picture of the moment on screen, so it is offered in the CURRENT generation - otherwise the LMB
    flash painted nothing after the render ended (measured 2026-12-02).
    """
    register = SourceRegister(capacity=48)
    pane = Pane(moment=ASK)
    tab = _tab(pane, register, generation=4)      # the hand-over bumped 3 -> 4
    tab._compare_watch = ASK
    tab._compare_watch_at = transport._now()
    tab._compare_ask_generation = 3               # the ask was made in the old generation

    transport.on_original_frame(tab, _frame(ASK, index=1))

    assert register.picture_for(ASK, tab._source_tolerance(), generation=4) is not None, (
        "the ask's own moment was not re-stamped into the current generation")
    assert pane.sources, "the flash kept an empty source half"


def test_another_moment_keeps_the_ask_generation():
    """The re-stamp is only for the pane's own moment: a picture of another moment cannot answer the new generation."""
    register = SourceRegister(capacity=48)
    pane = Pane(moment=ASK)
    tab = _tab(pane, register, generation=4)
    tab._compare_watch = ASK
    tab._compare_watch_at = transport._now()
    tab._compare_ask_generation = 3

    transport.on_original_frame(tab, _frame(WALK, index=145))

    assert register.picture_for(WALK, tab._source_tolerance(), generation=3) is not None
    assert register.picture_for(WALK, tab._source_tolerance(), generation=4) is None


# --- (1) a walk frame is not the ask's answer ------------------------------------------------------------


def test_a_walk_frame_behind_the_ask_does_not_consume_the_watch(monkeypatch):
    """The owner's exact numbers: an ask at 6.548, a walk frame at 6.048, and 6.548 already in the register.

    The 6.048 frame is the first picture of the ask's own walk (`ASK - lead`). It is a real picture of an earlier
    moment and must still reach the register, but it is NOT what the ask asked for: the watch stays open, no gap line
    is written, and the pane keeps painting the moment it holds.
    """
    register = SourceRegister(capacity=48)
    held = register.offer(ASK, _picture(200), "decoder", generation=3)
    pane = Pane(moment=ASK)
    tab = _tab(pane, register)
    tab._compare_watch = ASK
    tab._compare_watch_at = transport._now()          # the ask was just made: the deadline has not passed
    tab._compare_ask_generation = 3
    lines = _lines(monkeypatch)

    transport.on_original_frame(tab, _frame(WALK, index=145))

    assert lines == [], f"a walk frame was reported as the ask's outcome: {lines}"
    assert tab._compare_watch == pytest.approx(ASK), "the watch was consumed by a frame that is not the answer"
    assert tab._arrivals == [1], "the picture did come back and must still be counted as an arrival"
    assert pane.sources and pane.sources[-1] is held, "the asked moment's picture stopped being painted"
    assert register.picture_for(WALK, tab._source_tolerance(), generation=3) is not None, (
        "the walk frame belongs to an earlier moment and must still be offered to the register")


def test_the_answering_frame_closes_the_watch_and_names_the_ask(monkeypatch):
    """The other half of the same rule: a frame AT the asked moment closes the watch, with no invented gap."""
    register = SourceRegister(capacity=48)
    pane = Pane(moment=ASK)
    tab = _tab(pane, register)
    tab._compare_watch = ASK
    tab._compare_watch_at = transport._now()
    tab._compare_ask_generation = 3
    lines = _lines(monkeypatch)

    transport.on_original_frame(tab, _frame(ASK, index=157))

    assert tab._compare_watch is None, "the answer did not close the ask"
    assert len(lines) == 1, lines
    assert "the source frame is 6.548s" in lines[0] and "ask of 6.548s" in lines[0]
    assert "gap +0.000s" in lines[0], f"an exact answer was reported with a gap: {lines[0]}"
    assert pane.sources and pane.sources[-1].moment == pytest.approx(ASK)


# --- (2) a REAL miss still says so, once, and the fill asks again ----------------------------------------


def test_a_real_miss_logs_one_gap_line_and_the_fill_asks_again(monkeypatch):
    """Nothing answers 6.548: the ask outlives the watch deadline, so the newest walk frame IS the miss.

    The register is empty (no picture of the pane's moment), the decoder produced only 6.048, and the deadline has
    passed. One line says what came back and that nothing reached the ask - and the fill asks for the pane's own
    moment again rather than standing down, which is the only thing that can repair the half.
    """
    register = SourceRegister(capacity=48)             # EMPTY: the ask is a genuine miss
    pane = Pane(moment=ASK)
    tab = _tab(pane, register)
    tab._compare_watch = ASK
    tab._compare_watch_at = transport._now() - (transport.COMPARE_WATCH_DEADLINE_S + 1.0)
    tab._compare_ask_generation = 3
    lines = _lines(monkeypatch)

    transport.on_original_frame(tab, _frame(WALK, index=145))

    assert len(lines) == 1, f"a real miss must be one line, not {len(lines)}: {lines}"
    assert "-0.500s" in lines[0] and "gap -0.500s" in lines[0], lines[0]
    assert "nothing at or after the asked moment" in lines[0], (
        f"a deadline miss is not named as one: {lines[0]}")
    assert tab._compare_watch is None, "the miss kept the watch open"
    assert tab._asked == [(pytest.approx(ASK), False)], (
        f"the fill did not ask for the pane's own moment after the miss: {tab._asked}")
    assert tab._compare_fill_stats["asks"] == 1, "the re-ask did not go through the fill's counter"

    transport.on_original_frame(tab, _frame(WALK, index=145))
    assert len(lines) == 1, f"the miss was reported again: {lines}"


# --- (3) a seek that lands mid-flight: generation handshake + the paused pane asks for its own moment -----


def test_a_paused_pane_holding_only_a_neighbour_asks_for_its_own_moment():
    """The stuck hold: 6.507 on the pane, 6.548 in the register, one source frame apart.

    `covered` (1.5 frames) is satisfied, `strict` (half a frame - what the pane's own guard accepts) is not. Before
    this fix the paused branch returned without asking, so the left half stayed empty for the rest of the hold.
    """
    register = SourceRegister(capacity=48)
    register.offer(ASK, _picture(200), "decoder", generation=4)   # THIS generation: "held_newest=6.548"
    pane = Pane(moment=6.507)
    tab = _tab(pane, register, generation=4, paused=True)
    tab._source_fill_last = 6.507

    supply.source_fill(tab, 6.507)

    assert tab._asked == [(pytest.approx(6.507), False)], (
        f"a paused pane whose own moment is a gap asked nothing: {tab._asked} (held 6.548, wanted 6.507)")


def test_a_seek_landing_on_an_in_flight_source_is_not_answered_by_it(monkeypatch):
    """The in-flight picture answers the PREVIOUS ask: it may not become this generation's answer.

    Sequence: generation 3 holds 6.548; the seek bumps to 4 and empties the register; the 6.548 frame decoded for the
    ask that was in flight arrives afterwards. Offered as generation 3 it answers nothing for the pane's 6.507 (a gap,
    said out loud), the paused fill asks for 6.507, and that answer completes the pair.
    """
    register = SourceRegister(capacity=48)
    register.offer(ASK, _picture(200), "decoder", generation=3)
    pane = Pane(moment=6.507)
    tab = _tab(pane, register, generation=3)
    tab._compare_ask_generation = 3                  # the ask the in-flight picture belongs to
    _lines(monkeypatch)

    # The seek: a new result generation, and the register is emptied (job.next_result_generation).
    assert job.next_result_generation(tab) == 4
    assert len(register) == 0, "the seek did not empty the register"

    transport.on_original_frame(tab, _frame(ASK, index=157))   # the in-flight answer lands AFTER the bump

    assert register.picture_for(6.507, tab._source_tolerance(), generation=4) is None, (
        "a picture decoded for the previous ask became answerable in the new generation")
    assert register.picture_for(ASK, tab._source_tolerance(), generation=3) is not None, (
        "the in-flight picture was not offered at all - it belongs to the ask that asked for it")
    assert pane.sources and pane.sources[-1] is None, "the pane was handed a neighbour instead of a gap"

    supply.source_fill(tab, 6.507)                   # the paused pane asks for its own moment
    assert tab._asked == [(pytest.approx(6.507), False)], tab._asked

    tab._compare_ask_generation = 4                  # the new ask, in the new generation
    transport.on_original_frame(tab, _frame(6.507, index=156))

    assert pane.sources[-1] is not None and pane.sources[-1].moment == pytest.approx(6.507), (
        "the new generation's answer did not complete the pair")


# --- the ask's own arguments: the walk starts at the lead, the watch stays on the ask --------------------


class _RecordingDecoder:
    """The decoder's request slot as `_on_original_requested` uses it: one call, every argument kept."""

    def __init__(self) -> None:
        self.requests: list[tuple[float, dict]] = []

    def request_frame(self, seconds, **kwargs) -> None:
        self.requests.append((float(seconds), dict(kwargs)))


def test_a_point_ask_names_its_own_frame_and_a_span_ask_keeps_the_lead():
    """The owner's 11-frame case (2026-12-03): `the source frame is 6.006s for an ask of 6.467s`.

    A point ask (the LMB flash) names ONE frame; handing it the compare's LEAD made the walk start at
    `target - lead`, and the pane's moment gate refused the only arrival - the flash stayed empty. A SPAN ask
    (the continuous fill) keeps the lead, because it keeps the next pair's source decoded.
    """
    from src.ui.tabs.ProcessTab import ProcessTab

    tab = object.__new__(ProcessTab)
    tab.page_handles = types.SimpleNamespace(proc=types.SimpleNamespace(previewLabel=Pane(ASK)))
    tab.currentRenderOptions = types.SimpleNamespace(inputFile="/in.mkv")
    tab._source_register = SourceRegister(capacity=48)
    tab._result_generation = 7
    tab._source_decoder = _RecordingDecoder()
    tab._compare_from_tick = True                    # the fill's own path: straight to the decoder
    tab._queue_pane_owns = False

    tab._on_original_requested(ASK, span=False)

    seconds, kwargs = tab._source_decoder.requests[-1]
    assert seconds == pytest.approx(ASK)
    assert kwargs["span"] is False
    assert kwargs["tail_s"] == 0.0, (
        "a point ask carried the compare's lead: its walk starts at target - lead, not at the asked frame")
    walk_start = ASK - kwargs["tail_s"]
    assert walk_start == pytest.approx(ASK, abs=1e-9), (
        f"the point ask's walk starts {ASK - walk_start:.3f}s before the frame it names")
    assert tab._compare_watch == pytest.approx(ASK), "the watch moved to the walk's start instead of the ask"
    assert tab._compare_ask_generation == 7, "the ask did not record which generation it answers for"
    assert isinstance(tab._compare_watch_at, float), "the ask did not record when it was made"

    tab._on_original_requested(ASK + LEAD_FRAMES / FPS, span=True)

    seconds, kwargs = tab._source_decoder.requests[-1]
    assert kwargs["span"] is True
    assert kwargs["tail_s"] == pytest.approx(LEAD_FRAMES / FPS), (
        "the continuous fill lost its lead: the next pair's source would not be decoded ahead")


# --- (4) the two halves are distinct pictures; the 32x18 hash is a log key, not an identity test ----------


def _source_like(width: int = 64, height: int = 48) -> QImage:
    """A frame with gradients and detail, the kind a photo-ish source has (a flat fill hides every difference)."""
    image = QImage(width, height, QImage.Format.Format_RGB888)
    for y in range(height):
        for x in range(width):
            image.setPixelColor(x, y, QColor(
                min(255, int(110 + 90 * x / width + 20 * y / height)),
                min(255, int(80 + 70 * y / height + 20 * x / width)),
                min(255, int(90 + 60 * (x * y) / (width * height) + ((x * 5 + y * 11) % 17)))))
    return image


def test_the_two_halves_are_distinct_pictures_although_the_32x18_hash_can_collide():
    """`result_fp == original_fp` is the fingerprinter's limitation, not a source picture that IS the result.

    `VideoPreviewSurface._fingerprint` (`video_preview.py:536`) scales the picture to **32x18** with
    `FastTransformation` (nearest) and hashes the grey bytes with blake2b-6. That is a 576-point sample used to join
    two logs by pixels, and it is BLIND to a plain resample: a 2x nearest-neighbour upscale samples the same source
    pixels, so it hashes identically to its input. The pane itself nearest-upscales the source to the result's size
    (`_apply_source_picture`), so an upscale pair can collide by construction. The halves are still distinct pictures,
    and this test proves it the way the log's own `source frame` line does at level 2: by the pixels at full
    resolution, not by the hash.
    """
    source = _source_like()
    result = source.scaled(source.width() * 2, source.height() * 2,
                           Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation)
    fitted_source = source.scaled(result.size(), Qt.AspectRatioMode.IgnoreAspectRatio,
                                  Qt.TransformationMode.FastTransformation)
    nearest_twice = source.scaled(source.width() * 2, source.height() * 2,
                                  Qt.AspectRatioMode.IgnoreAspectRatio,
                                  Qt.TransformationMode.FastTransformation)

    from src.preview.widgets.video_preview import VideoPreviewSurface

    fingerprint = VideoPreviewSurface._fingerprint

    # The RESULT is twice the source's pixels; the pane fits the source up to that size so the halves compare.
    assert (result.width(), result.height()) == (2 * source.width(), 2 * source.height())
    assert fitted_source.size() == result.size()

    # The limitation, stated: a plain nearest 2x resample is invisible to the 32x18 point sample.
    assert fingerprint(nearest_twice) == fingerprint(source), (
        "the hash changed for a plain resample - then the owner's equal line would mean something else")
    assert fingerprint(fitted_source) == fingerprint(source)

    # A detail-adding 2x result does hash differently - so the hash cannot be told to be an identity test in general.
    assert fingerprint(result) != fingerprint(fitted_source)

    # Distinctness, proved by pixels (the three-point sample the level-2 `source frame` line writes).
    points = ((1, 1), (source.width() // 2, source.height() // 2),
              (source.width() - 2, source.height() - 2))
    differing = [point for point in points
                 if fitted_source.pixelColor(*point) != result.pixelColor(*point)]
    assert differing == list(points), (
        "the fitted source and the 2x result agree at the sampled pixels; they are the same picture")


# --- the clock a press is compared at: the asked moment, before its picture lands ---------------------


def test_an_open_press_names_the_moment_its_flash_is_compared_at():
    """(2026-12-03) and every flash compared the held 0 s still.

    The pane names the picture on screen, which while a press is in flight is still the PREVIOUS one. The pair then
    asked for that frame's source instead of the frame the person scrubbed to. While the ticket is open its target is
    the result's stand (the marker already reads it that way); once the answer paints, the pane's own time wins again.
    """
    from types import SimpleNamespace

    from src.ui.tabs.ProcessTab import ProcessTab

    pane = SimpleNamespace(shown_time=lambda: 0.042)
    tab = object.__new__(ProcessTab)
    tab.page_handles = SimpleNamespace(proc=SimpleNamespace(previewLabel=pane))
    tab._press = SimpleNamespace(open=True, target_s=6.548)

    assert tab._compare_playhead() == pytest.approx(6.548), (
        "the flash was compared at the held picture, not at the moment the press named")

    tab._press.open = False
    assert tab._compare_playhead() == pytest.approx(0.042), (
        "a closed press must hand the clock back to the pane's own picture")


def test_a_refused_press_leaves_an_earlier_loan_alone():
    """2026-12-03 review: the export refusal cleared `_display_seek_pending` and re-asserted `wanted`.

    A press nothing could answer therefore cancelled the one-frame loan an EARLIER press had in flight; its answer
    then arrived with the pending flag gone. A refusal is a no-op for a loan it did not ask for.
    """
    from src.preview.use_cases import seek as seek_uc

    class _Ticket:
        def refused(self, reason: str) -> None:
            self.reason = reason

        def decide(self, **kwargs) -> None:
            pass

    class _Session:
        def press(self, **kwargs):
            return _Ticket()

        def watch(self, seconds) -> None:
            pass

    tab = types.SimpleNamespace(
        _next_result_generation=lambda: None,
        _seek_pressed_at=None, _seek_target_frame=None, _seek_target_s=None,
        max_value=0, videoFrameCount=0, currentFrame=0,
        _preview_decoder=None, _preview_duration=0.0,
        _live_tail=None, isPreview=False, fps=24.0,
        _press_session=lambda: _Session(),
        _clip_duration=lambda *args, **kwargs: 0.0,
        _live_produced_fraction=lambda: 0.0,
        _request_display_seek=lambda fraction, hold: False,
        _display_seek_pending=True,
        wanted_calls=[],
    )
    tab._update_display_wanted = lambda: tab.wanted_calls.append(1)

    assert seek_uc.on_preview_seek(tab, 0.5) is False
    assert tab._display_seek_pending is True, "a refusal cancelled a loan it did not ask for"
    assert tab.wanted_calls == [], "the refusal re-asserted the request byte of a different press"
