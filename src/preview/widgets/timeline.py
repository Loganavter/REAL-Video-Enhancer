"""The scrubber: the toolkit `Slider` with the preview's own track.

The track is a timeline, not a progress bar, and it carries three facts at once:

* the whole clip (the unfilled groove, the theme's dark track),
* the band the renderer has actually produced, in the theme's blue - ONE bar, no second fill, and the render head is
  its right edge,
* the thumb, standing where the playhead is.

Why one bar and not a "produced" tint plus a brighter "played" fill: the boundary between those two colours sat exactly
under the thumb, so every seek looked like the bar was split by the hand, and at produced=100 % the right half was a
dull tint (measured 2026-11-26). The played position is carried by the thumb and by the time readout; the
played FILL number survives in `scrub_report()` for diagnosis, it is simply not painted.

The widget is a `sli_ui_toolkit` `Slider`, so the track/thumb geometry, the keyboard edit mode (`Enter`) and the
theme repaint are the toolkit's; only the band painting is ours (`setTrackPainter`). A press or drag emits
`seekRequested(seconds)`; a refusal is the controller's answer, never this widget's (it never re-emits on a release).

The THUMB has three authorities, in this order: the pointer while a drag is in flight, the seek this control emitted
next (until the picture comes to it, the ask is past what the pane says it can show, or it stands unanswered past
`ASK_HOLD_WINDOW_S`), and the state's playhead last. The order is the fix for `rve-timeline-drag-glue-2026-11-27`: a
state pass used to be able to write the picture's old moment over a released drag (the thumb parked under the press
while the picture ran on), and a drag whose release never arrived owned the thumb for the rest of the session.
"""

from __future__ import annotations

import math
import time
from dataclasses import replace

from PySide6.QtCore import QEvent, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QGuiApplication, QPainter, QPen

from sli_ui_toolkit.i18n import translatable_callback
from sli_ui_toolkit.theme import ThemeManager
from sli_ui_toolkit.widgets import Slider

from ...ui.text import i18n
from ..transport import telemetry as _telemetry
from ..state import PreviewCommand, PreviewState
#: `output_missing` lives in `verbs.py` now (one definition for the transport gate and the plate); re-exported here
#: because the painters and this package's public names have always asked `timeline.output_missing`.
from ..verbs import can_run, output_missing  # noqa: F401 - the re-export is part of this module's surface

#: The toolbar's slider range: a 0..1000 integer track is finer than a millisecond at any realistic clip length.
TRACK_STEPS = 1000
#: The render head: the mockup's `.ceiling` is a 1 px line at `rgba(255,255,255,.5)`, standing above and below the
#: groove. A dark rule on the finished band was invisible, which made "produced" look like nothing at all.
MARKER_WIDTH = 1
MARKER_ALPHA = 0.5

#: The scrubber's screen-reader transport map (restated on every language switch).
SCRUBBER_DESCRIPTION = (
    "Scrubber. Space plays or pauses; Left/Right seek one second, Shift ten; "
    "comma and period step one frame; Home and End go to the ends. "
    "Enter enters edit mode and captures the position; arrows then seek; "
    "Enter commits and Esc reverts."
)
SCRUBBER_DESCRIPTION_KEY = "ui.preview.timeline.description_scrubber"

#: How many recent scrub actions the widget keeps for the control surface (`state:preview_timeline` -> `scrub`).
#: The preview's own telemetry is `preview-log.txt`; this is the same session's answer for THIS control, in memory, so a
#: diagnosis is one call instead of a screenshot argument ("the thumb did not move" vs "the press never landed").
RECENT_SCRUB_ACTIONS = 16

#: How long after asking a position a mismatch still counts as a refusal of THAT ask, seconds.
SNAP_BACK_WINDOW_S = 3.0

#: How long an emitted ask may stand on the thumb when the state never agrees with it, seconds. Same window as the
#: snap-back report: an ask the pane will not show is NAMED there, it is not allowed to own the thumb for ever.
ASK_HOLD_WINDOW_S = SNAP_BACK_WINDOW_S

#: How many state passes a claimed drag survives with no mouse button down before it is treated as a lost release.
#: Two ticks (~200 ms at the page's 10 Hz): a real drag always carries the button through them, so this cannot cut a
#: gesture short, and a release that never arrived stops owning the thumb instead of pinning it for the session.
DRAG_LOST_TICKS = 2

#: The colours the scrubber paints, by role. Nothing here is a literal RGBA; a missing token falls back neutral.
#: `played` is the theme's ACTIVE blue (the mockup's `#4f8df0 -> #74adff`); `produced` is the same blue at
#: `PRODUCED_ALPHA` (the mockup's `rgba(91,157,255,.28)`); the head is `accent` at `MARKER_ALPHA` (the mockup's
#: `rgba(255,255,255,.5)`). `accent` must never be the PLAYED fill: this app's theme resolves it to white, which is
#: why the bar used to show a white "played" bar and a solid blue band - both roles swapped against the design.
TIMELINE_TOKENS = {
    # NEUTRAL is "not upscaled yet", blue is "produced": the pointer plays no part in either (measured 2026-11-26). The
    # track token is the theme's own unfilled groove, not the darker background, so the unproduced part reads as grey
    # next to the blue instead of disappearing into the panel.
    "track": "slider.track.unfilled",
    # What the bar states while the pane's output is INCOMPLETE - nothing written yet, or a run that has not reached the
    # end: the user's "полоса ... должна быть белой" (2026-12-04), the theme's neutral separator rather than the
    # accent blue (`slider.track.filled`), which is what "produced" means and must never be claimed here.
    "unprocessed": "separator.color",
    "produced": "slider.track.filled",
    "played": "slider.track.filled",
    "marker": "accent",
}

#: The bar's opacity. 1.0 on purpose: the band IS the progress, and a tinted band put a second colour boundary under
#: the thumb (see the module docstring). Kept as a named constant so the decision is visible, not buried in a literal.
PRODUCED_ALPHA = 1.0


def format_content_time(seconds: float | None) -> str:
    """`m:ss.mmm` - the mockup's content clock (one-minute field, milliseconds always shown)."""
    if seconds is None:
        return "\u2014:\u2014.\u2014\u2014\u2014"
    try:
        value = float(seconds)
    except (TypeError, ValueError):
        return "\u2014:\u2014.\u2014\u2014\u2014"
    if not math.isfinite(value) or value < 0.0:
        return "\u2014:\u2014.\u2014\u2014\u2014"
    total_ms = int(round(value * 1000.0))
    minutes, rest = divmod(total_ms, 60_000)
    whole_seconds, milliseconds = divmod(rest, 1_000)
    return f"{minutes:d}:{whole_seconds:02d}.{milliseconds:03d}"


def output_unfinished(state: PreviewState) -> bool:
    """Whether the pane's output is still being made: something of the timeline does not exist yet.

    The ONE reading is the state's own `produced` band (seconds the upscaler has written) against the clip's length -
    the same number the blue band is painted from, so the white part of the track and the blue part cannot disagree.
    A finished file and a queue item with its output have `produced == duration`; a run in progress and a queue item
    with no output at all do not.
    """
    duration = max(0.0, float(getattr(state, "duration", 0.0) or 0.0))
    produced = max(0.0, float(getattr(state, "produced", 0.0) or 0.0))
    return duration > 0.0 and produced + 1e-6 < duration


#: The fields the clock-only fast path delivers. Every other `PreviewState` field is structural: changing one runs
#: the full pass (visibility, enabled, checked, glyph and layout), while a tick that moves only these repaints the
#: time readout and the scrubber without walking the action catalog.
CLOCK_FIELDS = ("playhead", "produced", "played")


def _clock_only_change(previous: PreviewState | None, state: PreviewState) -> bool:
    """Whether `state` differs from `previous` only in clock numbers the controls paint.

    `output_missing` is included because it is a derived gate (`produced <= 0` on a queue item) that changes the
    transport's enabled state; a clock pass that crosses it is structural after all and takes the full path.
    """
    if previous is None or state is None:
        return False
    if output_missing(previous) != output_missing(state):
        return False
    if (previous.playhead == state.playhead and previous.produced == state.produced
            and previous.played == state.played):
        return False
    normalised_previous = replace(previous, playhead=0.0, produced=0.0, played=None)
    normalised_state = replace(state, playhead=0.0, produced=0.0, played=None)
    return normalised_previous == normalised_state


def position_unprocessed(state: PreviewState) -> bool:
    """Whether the moment the pane stands on is past what the upscaler has produced.

    At every position while nothing is produced (`produced <= 0`), which is the queue item selected before its job
    has written a frame; past the band's edge during a run, where the boundary advances with the renderer. The pane's
    own `playhead` is the moment being looked at - no second clock is read here.

    A SOURCE PREVIEW is the exception and it is not a moment past the band: the pane is playing the queued item's own
    file while nothing renders (measured 2026-12-10: the user asked to watch any queued video, not a plate), so a
    moment always exists and nothing is "not processed" yet.
    """
    if bool(getattr(state, "source_preview", False)):
        return False
    duration = max(0.0, float(getattr(state, "duration", 0.0) or 0.0))
    if duration <= 0.0:
        return False
    produced = max(0.0, float(getattr(state, "produced", 0.0) or 0.0))
    if produced <= 0.0:
        return True
    playhead = max(0.0, float(getattr(state, "playhead", 0.0) or 0.0))
    return playhead > produced + state.frame_interval()


def not_ready(state: PreviewState) -> bool:
    """THE one "video is not ready" state, read by both painters (the dark screen and the caption).

    Two facts make a pane not ready, and both mean the same thing to a viewer:

    * the moment is past the produced band (`position_unprocessed`) - a scrub into the grey part, or an item whose
      job has written nothing;
    * the pane holds NO picture while the output is still being made (`output_unfinished` without `state.picture`) -
      a stopped or just-started render, where the pane is already the dark matte but the caption used to be absent.

    Measured 2026-12-08: the caption and the dark screen were toggled by separate paths, so either could be seen
    alone. They read this one function now; `PreviewControls.set_state` is its only caller.

    The RULE lives in the arbiter's pane verdict, reached through `engine.plate_of` (W3 delegates its body there):
    this function is the Qt-side reading of a `PreviewState` for callers that hold no engine (the controller's
    fallback, a test). A SOURCE PREVIEW is not
    "not ready" - unless the job FAILED, where the pane has to say so instead of holding a stale frame.
    """
    from ..engine import plate_of

    return plate_of(
        source_preview=bool(getattr(state, "source_preview", False)),
        failed=bool(getattr(state, "failed", False)),
        has_picture=bool(getattr(state, "picture", False)),
        produced=float(getattr(state, "produced", 0.0) or 0.0),
        duration=float(getattr(state, "duration", 0.0) or 0.0),
        playhead=float(getattr(state, "playhead", 0.0) or 0.0),
        fps=float(getattr(state, "fps", 0.0) or 0.0),
    )


def _token(name: str, fallback: str) -> QColor:
    try:
        return QColor(ThemeManager.get_instance().get_color(TIMELINE_TOKENS[name]))
    except Exception:
        return QColor(fallback)


def _log(message: str, level: str = "info") -> None:
    """One diagnostic line through the preview package's own seam (`diagnostics`).

    The timeline's key route writes `[nav-timeline]` lines (same vocabulary as the sibling app's timeline trace) so a
    report of "Space/arrows did nothing on the scrubbed bar" can be answered from `log.txt` without a harness.
    """
    from ..diagnostics import log

    log(message, level=level)


def _key_name(key: int) -> str:
    """Canonical Qt key name (`Key_Left`, `Key_Space`, ...) for the trace lines."""
    try:
        name = Qt.Key(key).name
    except (TypeError, ValueError):
        name = ""
    return name if name and not name.isdigit() else f"0x{int(key):X}"


def frame_step_for_event(event) -> int | None:
    """`-1` for a comma (frame back), `+1` for a period (frame forward), `None` for anything else.

    The CHARACTER the layout produced decides first (`event.text()`): on a Russian layout the comma is
    Shift + the period key, so the key code may still be `Key_Period` and `ShiftModifier` is part of typing the
    comma, not a different chord. A layout-modified punctuation key that produced something else (US Shift+Comma =
    `<`, Shift+Period = `>`) is not ours and yields `None`. Only synthetic/empty-text events fall back to the key
    code (`Key_Comma` / `Key_Period`). Ctrl/Alt/Meta chords are never frame steps.
    """
    mods = event.modifiers()
    if mods & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier
               | Qt.KeyboardModifier.MetaModifier):
        return None
    text = str(event.text() or "")
    if text == ",":
        return -1
    if text == ".":
        return 1
    if text:
        return None
    key = event.key()
    if key == Qt.Key.Key_Comma:
        return -1
    if key == Qt.Key.Key_Period:
        return 1
    return None


class FrameStepGuard:
    """Keeps one HELD comma/period key's frame-step direction stable when a modifier changes mid-hold.

    On the Russian layout the comma is Shift + the period key. If Shift is released while the key is still down
    (or an auto-repeat arrives after it), Windows/Qt delivers a PERIOD KeyPress for the SAME physical key
    (`Key_Period`, text `.`, with the same native virtual key + scan code); the period route then fired
    `STEP_FORWARD` and cancelled the `STEP_BACK` the gesture started with (measured 2026-12-19: releasing one key
    mid-hold reversed the step). A press of the same native key while it is still held may
    repeat the starting direction, never reverse it. A KeyRelease of that physical key ends the gesture, so pressing
    comma then period quickly as two deliberate presses still steps back then forward. Synthetic events without a
    native key identity (native vk == scan == 0) are not tracked and always pass.
    """

    def __init__(self) -> None:
        self._held: tuple[int, int, int] | None = None   # (native virtual key, native scan code, direction)

    @staticmethod
    def _identity(event) -> tuple[int, int]:
        try:
            vk = int(event.nativeVirtualKey() or 0)
        except Exception:
            vk = 0
        try:
            scan = int(event.nativeScanCode() or 0)
        except Exception:
            scan = 0
        return vk, scan

    def allow(self, event, frames: int) -> bool:
        """True when this press may step; False for an opposite-direction repeat of the same still-held key."""
        ident = self._identity(event)
        if ident == (0, 0):
            return True
        if self._held is not None and self._held[:2] == ident:
            return self._held[2] == int(frames)
        self._held = (ident[0], ident[1], int(frames))
        return True

    def release(self, event) -> None:
        ident = self._identity(event)
        if ident == (0, 0):
            return
        if self._held is not None and self._held[:2] == ident:
            self._held = None


class PreviewTimeline(Slider):
    """The bottom bar's scrubber: produced band + render head + played fill, thumb as the playhead."""

    seekRequested = Signal(float)      # content seconds
    #: The focused scrubber's own transport map: the pane's `WidgetShortcut`s only fire when the PANE holds focus,
    #: so a viewer who Tabbed/arrowed onto the timeline used to get dead Space/Left/Right/comma/period/Home/End.
    playPauseRequested = Signal()
    seekByRequested = Signal(float)     # relative seconds, clamped by PreviewControls.seek_by
    seekEdgeRequested = Signal(str)     # "start" | "end"
    stepRequested = Signal(int)         # -1 frame | +1 frame

    #: Same steps the pane's own shortcuts use (controls.py `SEEK_STEP`/`SEEK_JUMP`): one second, Shift ten.
    SEEK_STEP = 1.0
    SEEK_JUMP = 10.0

    def __init__(self, parent=None) -> None:
        super().__init__(Qt.Orientation.Horizontal, parent, show_value_fill=False, wheel_requires_focus=True)
        self.setRange(0, TRACK_STEPS)
        # The toolkit paints the edit state (groove border + thumb ring in the accent). That affordance is visible but
        # silent, so the keys are stated for a screen reader through the accessible description - NOT as a hover
        # bubble: the strip sits in the transport row, where a bubble covers the picture on every pass of the pointer
        # (measured 2026-12-08). Enter remains the explicit value-edit gate (NAVIGATION.md §1.1); the transport keys
        # work directly while the scrubber holds focus, exactly like the focused timeline in the sibling app.
        self.setAccessibleDescription(i18n.translate(SCRUBBER_DESCRIPTION_KEY))
        self._state = PreviewState()
        #: Whether a structural `set_state` has run: `apply_clock` before it takes the full pass, never a partial one.
        self._has_state = False
        self._frame_step_guard = FrameStepGuard()
        self._duration = 0.0
        self._produced_fraction = 0.0
        #: The played FILL and the THUMB are two facts (see `PreviewState.played`): the fill follows the picture, the
        #: thumb stands on the host's playhead - which is the requested time while a press has no answer yet.
        self._played_fraction = 0.0
        self._playhead_fraction = 0.0
        self._scrubbing = False
        #: The last value the widget ASKED for: a press and a release at one point are one seek, not two.
        self._last_emitted: int | None = None
        #: `(track value, monotonic stamp, direction)` of the seek this control emitted and the state has not agreed
        #: with yet. THE USER OF THE THUMB after a release: the visible thumb stands on what the pane was asked for,
        #: not on whatever the last state pass says the picture is. Without it a drag that asked backward was undone
        #: by the next tick - the thumb went back to the picture's old moment and stayed there
        #: (`rve-timeline-drag-glue`). `direction` is +1 when the ask is AHEAD of the picture (playback will carry
        #: the picture onto it and past it) and -1 when it is BEHIND (the decoder has to come back to it).
        self._pending_ask: tuple[int, float, int] | None = None
        #: State passes since the last one that saw a mouse button down while a drag was claimed (`DRAG_LOST_TICKS`).
        self._drag_ticks_without_button = 0
        #: (seconds, monotonic stamp) of the last ASK - what the host was asked to show.
        self._asked: tuple[float, float] | None = None
        #: The last value/fill this widget APPLIED from a state: what the user sees after this control's own state.
        self._applied_value: int | None = None
        self._applied_fill = 0.0
        self._applied_playhead = 0.0
        self._state_finished = False
        self._state_fill_source = ""
        #: A small ring of what this control did, read back through the control surface.
        self._recent: list[dict] = []
        #: What the last `_paint_track` actually drew, role by role: the answer to "where is what drawn" without a
        #: screenshot. Filled by the painter, read by `scrub_report()`.
        self._last_paint: list[dict] = []
        self.setTrackPainter(self._paint_track)
        self.sliderPressed.connect(self._on_pressed)
        self.sliderReleased.connect(self._on_released)
        self.sliderMoved.connect(self._on_moved)
        # The same fact from the other producer: a drag whose value moves without `sliderMoved` still asks (deduped).
        self.valueChanged.connect(self._on_value_changed)
        translatable_callback(self, self._retranslate_accessible)

    # -- language --------------------------------------------------------------------------------

    def _retranslate_accessible(self, language: str | None = None) -> None:
        """Restate the scrubber's accessible description in the language in force."""
        self.setAccessibleDescription(i18n.translate(SCRUBBER_DESCRIPTION_KEY))

    # -- state -----------------------------------------------------------------------------------

    def set_state(self, state: PreviewState) -> None:
        """Full structural pass: adopt the state's numbers; the thumb follows ONE authority at a time.

        The blue band reads `PreviewState.produced`, which the page fills from the ONE `decide_pane` verdict's
        `band_s` (W3); this widget never derives a band of its own.

        The order is: the pointer (a drag in flight), then the last seek this control emitted (until the state agrees
        with it, or it is past what the pane can show, or it has stood unanswered past `ASK_HOLD_WINDOW_S`), then the
        state's playhead. It used to be only the last of those, with a `_scrubbing` exception - so the first pass after
        the release wrote the page's playhead into the widget, and while a press was unanswered that playhead was the
        REQUESTED time of the press (the page keeps the marker on the request), which is why the thumb parked under the
        press while the picture ran on.
        """
        self._has_state = True
        before_value = int(self.value())
        before_fill = float(self._played_fraction)
        self._state = state
        self._duration = max(0.0, float(state.duration))
        self._produced_fraction = max(0.0, min(1.0, state.progress_percent()))
        self._played_fraction = state.played_fraction()
        self._playhead_fraction = state.playhead_fraction()
        self._state_finished = bool(state.finished())
        self._state_fill_source = str(getattr(state, "fill_source", "") or "")
        # A queue item whose job has written nothing has no timeline of produced frames to scrub or play
        # (measured 2026-12-04): the bar still SHOWS its length, white, and the pane states why. W3.5: the scrubber is
        # the `SEEK_TO` site, so its enabled state is the one predicate's transport answer.
        self.setEnabled(can_run(PreviewCommand.SEEK_TO, state))
        self._reconcile_drag()
        # State passes never move the thumb under an explicit edit either: the viewer captured this value with Enter
        # and is steering the picture from the keyboard; a 10 Hz tick must not yank the thumb back mid-adjust.
        if not self._scrubbing and not self.is_editing():
            self._set_silent_value(self._thumb_value(state))
        self.update()
        self._note_apply(state, before_value=before_value, before_fill=before_fill)

    def apply_clock(self, state: PreviewState) -> None:
        """Clock-only fast path: update the time/band/thumb numbers and repaint without structural work.

        Safe before the first structural `set_state`: it initializes through the full pass instead of painting a
        half-adopted state. It never emits a seek and reuses the same ask/glyph handling as `set_state`.
        """
        if not self._has_state or not _clock_only_change(self._state, state):
            self.set_state(state)
            return
        before_value = int(self.value())
        before_fill = float(self._played_fraction)
        self._state = state
        self._produced_fraction = max(0.0, min(1.0, state.progress_percent()))
        self._played_fraction = state.played_fraction()
        self._playhead_fraction = state.playhead_fraction()
        self._state_finished = bool(state.finished())
        self._reconcile_drag()
        if not self._scrubbing and not self.is_editing():
            self._set_silent_value(self._thumb_value(state))
        self.update()
        self._note_apply(state, before_value=before_value, before_fill=before_fill)

    def produced_fraction(self) -> float:
        return self._produced_fraction

    def _preview_state(self) -> PreviewState:
        """The state the last `set_state` adopted - the only source the painter's colours read."""
        return getattr(self, "_state", PreviewState())

    # -- who owns the thumb ------------------------------------------------------------------------

    def _thumb_value(self, state: PreviewState) -> int:
        """The track value the thumb stands on: the last ASK while it is outstanding, else the state's playhead.

        "Outstanding" ends in the three ways a seek can stop being a question: the picture reached the asked moment
        (within a tick's worth of frames, so the two are one number again and playback drives the thumb), the ask is
        past what the pane says it can show (a refusal - the snap-back report names it), or it has been outstanding
        for `ASK_HOLD_WINDOW_S` (nothing answered it either). A forward ask is also answered by the picture passing
        it: that is a seek that landed and kept playing.
        """
        ask = self._pending_ask
        if ask is None or self._duration <= 0.0:
            return round(self._playhead_fraction * TRACK_STEPS)
        value, stamp, direction = ask
        asked_s = float(value) / float(TRACK_STEPS) * self._duration
        shown_s = float(self._playhead_fraction) * self._duration
        # Three frames, not the session's two: the state arrives at 10 Hz, so a seek that landed perfectly can be a
        # tick old by the time the bar sees it (2.4 frames at 24 fps), and "the picture is at the ask" must not hinge
        # on which half of a tick it landed in.
        tolerance = max(0.05, 3.0 * state.frame_interval())
        if abs(shown_s - asked_s) <= tolerance:
            self._pending_ask = None            # landed: the state and the thumb are the same number from here on
            return round(self._playhead_fraction * TRACK_STEPS)
        if direction > 0 and shown_s > asked_s:
            # A forward ask the picture has already passed: playback answered it. (A backward ask is NOT closed by
            # the picture being ahead - that is the ordinary state before a backward seek lands.)
            self._pending_ask = None            # landed: the state and the thumb are the same number from here on
            return round(self._playhead_fraction * TRACK_STEPS)
        if asked_s > state.seekable_ceiling() + tolerance:
            self._pending_ask = None            # the pane cannot show it: the state wins, and `snapback` says so
            return round(self._playhead_fraction * TRACK_STEPS)
        if (time.monotonic() - float(stamp)) > ASK_HOLD_WINDOW_S:
            self._pending_ask = None            # nobody answered: bounded, so a dead ask cannot own the thumb
            return round(self._playhead_fraction * TRACK_STEPS)
        return int(value)

    def _reconcile_drag(self) -> None:
        """End a claimed drag whose release never arrived, and log it instead of silently owning the thumb.

        `_scrubbing` is set by one signal and cleared by another; a release lost between them (the pointer left the
        window, a grab was cancelled, an event went missing) left it true, and from then on no state could move the
        thumb - the permanent pin the user saw. The pointer itself is the fact that cannot go missing: while a real
        drag is in flight Qt reports the left button down on every pass. `DRAG_LOST_TICKS` passes of "no button" is a
        drag nobody is holding, so it ends - and the last ask keeps the thumb where the finger left it.
        """
        if not self._scrubbing:
            self._drag_ticks_without_button = 0
            return
        buttons = QGuiApplication.mouseButtons()
        held = bool(buttons & Qt.MouseButton.LeftButton)
        self._drag_ticks_without_button = 0 if held else self._drag_ticks_without_button + 1
        if self._drag_ticks_without_button < DRAG_LOST_TICKS:
            return
        self._drag_ticks_without_button = 0
        self._scrubbing = False
        self._note("release-lost", value=int(self.value()))

    def playhead_fraction(self) -> float:
        return self._playhead_fraction

    def played_fraction(self) -> float:
        """The fill's share: the PICTURE's position, which lags the thumb while a seek is in flight."""
        return self._played_fraction

    def is_scrubbing(self) -> bool:
        return self._scrubbing

    # -- what this control did (the preview's `preview-log.txt`, one file for both) -----------------

    def scrub_report(self) -> dict:
        """The control surface's single answer: the two fractions, whether a drag is in flight, who asked what last,
        and the recent actions. Numbers, because a screenshot cannot tell "ignored" from "never delivered"."""
        asked_s = None if self._asked is None else float(self._asked[0])
        asked_age_ms = None if self._asked is None else (time.monotonic() - self._asked[1]) * 1000.0
        return {
            "duration": float(self._duration),
            "value": int(self.value()),
            "thumb": {"fraction": float(self._playhead_fraction), "seconds": self._playhead_fraction * self._duration},
            "fill": {"fraction": float(self._played_fraction), "seconds": self._played_fraction * self._duration},
            "produced": {"fraction": float(self._produced_fraction), "seconds": self._produced_fraction * self._duration},
            "scrubbing": bool(self._scrubbing),
            # `holding` is the thumb's authority, spelled out: True means the widget is standing the thumb on the
            # ask because the state has not agreed with it yet (a released drag, or a seek in flight) - the live proof
            # reads this instead of inferring "pinned" from a screenshot.
            "asked": None if asked_s is None else {
                "seconds": asked_s, "age_ms": round(asked_age_ms or 0.0, 1),
                "holding": bool(self._pending_ask is not None),
            },
            "finished": bool(self._state_finished),
            "paint": self._paint_summary(),
            "recent": [{key: value for key, value in entry.items() if key != "_t"} for entry in self._recent],
        }

    def _paint_summary(self) -> dict:
        """Where each thing is drawn and from which number - the report a screenshot cannot give.

        Four rects in paint order (track, produced band, played fill, render head), each with its px span, its fraction,
        the colour and the ALPHA actually used, and the state number it came from. `glued` says whether the fill and the
        thumb are the same point, and `why_not_glued` carries the page's reason (`fill_source`) when they are not -
        which is the difference between "the picture lags the request" and "the two are literally one number".
        """
        played = float(self._played_fraction)
        # The thumb the user SEES is the widget's value, not the last state's playhead: while the mouse is down the
        # widget owns it and a state cannot move it. Comparing the fill to the state's playhead would report "glued"
        # for a picture that is visibly apart from the thumb under the pointer.
        painted_thumb = max(0.0, min(1.0, float(self.value()) / float(TRACK_STEPS)))
        tolerance = 1.0 / float(TRACK_STEPS)
        # ... and `glued` is a claim about ONE number being on screen: while a drag is in flight the pointer is moving
        # the thumb, so equal numbers are a coincidence, not a glue. It resumes when the drag ends and the picture has
        # come to the asked moment.
        glued = (not self._scrubbing) and abs(played - painted_thumb) <= tolerance
        if glued:
            why = None
        elif self._scrubbing:
            why = "scrubbing (the mouse owns the thumb)"
        else:
            why = self._state_fill_source or "unknown"
        return {
            "width_px": round(float(self.width()), 1),
            "one_bar": True,
            "duration": round(float(self._duration), 3),
            "finished": bool(self._state_finished),
            "rects": list(self._last_paint),
            "glued": bool(glued),
            "why_not_glued": why,
            "state": {
                "thumb_value": int(self.value()),
                "thumb_fraction": round(painted_thumb, 4),
                "state_playhead_fraction": round(float(self._playhead_fraction), 4),
                "fill_fraction": round(played, 4),
                "produced_fraction": round(float(self._produced_fraction), 4),
            },
        }

    def _note(self, kind: str, **fields) -> None:
        """Record one action twice: the preview's own file (greppable, beside the preview's lines) and the widget's
        ring, which `state:preview_timeline` reads back."""
        clean = {key: value for key, value in fields.items() if value is not None}
        if not (kind == "apply" and _telemetry.level() < 2):
            _telemetry.event(f"scrub {kind}", **clean)
        entry = {"kind": kind, "age_ms": 0.0}
        entry.update({key: (round(value, 4) if isinstance(value, float) else value) for key, value in clean.items()})
        now = time.monotonic()
        for old in self._recent:
            old["age_ms"] = round((now - float(old.get("_t", now))) * 1000.0, 1)
        entry["_t"] = now
        self._recent.append(entry)
        del self._recent[:-RECENT_SCRUB_ACTIONS]

    def _note_apply(self, state: PreviewState, *, before_value: int, before_fill: float) -> None:
        """Log what a STATE did to this control - only when it moved something.

        Two facts that used to be indistinguishable in a report: the fill/thumb the state asks for, and whether the
        thumb was allowed to follow (a drag in flight owns it). A press the host refuses shows up as `snapback`, naming
        the asked time, what the state showed instead, and the ceiling if the state carries one.
        """
        after_value = int(self.value())
        moved_thumb = bool(after_value != before_value)
        moved_fill = abs(float(self._played_fraction) - float(before_fill)) > 1e-6
        if not moved_thumb and not moved_fill:
            return
        self._applied_value = after_value
        self._applied_fill = float(self._played_fraction)
        self._applied_playhead = float(self._playhead_fraction)
        glued = abs(float(self._played_fraction) - float(self._playhead_fraction)) <= 1.0 / float(TRACK_STEPS)
        self._note("apply", value=after_value, thumb=round(self._playhead_fraction, 4),
                   fill=round(self._played_fraction, 4), produced=round(self._produced_fraction, 4),
                   scrubbing=int(bool(self._scrubbing)), finished=int(bool(self._state_finished)),
                   glued=int(glued))
        if self._asked is None or self._scrubbing or not moved_thumb:
            return
        asked_s, asked_at = self._asked
        age = time.monotonic() - asked_at
        tolerance = max(0.05, state.frame_interval())
        shown = float(self._playhead_fraction) * float(self._duration)
        if age <= SNAP_BACK_WINDOW_S and abs(shown - asked_s) > tolerance:
            snap_key = (asked_s, asked_at)
            if getattr(self, "_snapback_key", None) != snap_key:
                self._snapback_key = snap_key
                ceiling = state.seekable_ceiling()
                self._note("snapback", asked_s=round(float(asked_s), 3), shown_s=round(shown, 3),
                           age_ms=round(age * 1000.0, 1),
                           ceiling_s=None if ceiling is None else round(float(ceiling), 3),
                           produced_s=round(float(self._produced_fraction) * float(self._duration), 3),
                           why="ask-not-shown")

    # -- keyboard: the focused timeline owns the transport keys ---------------------------------------

    def accepts_idle_arrows(self) -> bool:
        """Tell the toolkit's row sections that focused Left/Right are the timeline's, not row navigation.

        The value-edit contract gates arrows behind Enter for a slider whose idle arrows STEP ITS VALUE. This widget's
        idle Left/Right do not touch the slider value at all: they emit `seekByRequested` (+/-1 s, Shift +/-10 s), the
        same keys the pane owns. Up/Down still yield in `keyPressEvent` (ignored while idle), so the column walk
        bar -> scrubber -> time codes is untouched.
        """
        return True

    def event(self, event):
        # Claim bare Space before Qt's shortcut map: a window/host QShortcut for playback must not swallow the press
        # while the timeline itself holds focus (same rule as the the sibling app timeline). Modified Space is declined so
        # host chords keep working.
        if event.type() == QEvent.Type.ShortcutOverride:
            key = event.key()
            mods = event.modifiers()
            if key == Qt.Key.Key_Space:
                if mods == Qt.KeyboardModifier.NoModifier:
                    _log(f"[nav-timeline] ShortcutOverride key={_key_name(key)} mods={mods} "
                         "-> accept (claim from QShortcut)")
                    event.accept()
                    return True
                _log(f"[nav-timeline] ShortcutOverride key={_key_name(key)} mods={mods} -> decline")
        return super().event(event)

    def _seconds_at(self, value: int) -> float:
        return max(0.0, min(1.0, float(value) / float(TRACK_STEPS))) * float(self._duration)

    def keyPressEvent(self, event):
        key = event.key()
        mods = event.modifiers()
        editing = self.is_editing()
        if key in (Qt.Key.Key_Space, Qt.Key.Key_Left, Qt.Key.Key_Right, Qt.Key.Key_Home, Qt.Key.Key_End,
                   Qt.Key.Key_Comma, Qt.Key.Key_Period, Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Escape,
                   Qt.Key.Key_Up, Qt.Key.Key_Down):
            _log(f"[nav-timeline] KeyPress key={_key_name(key)} mods={mods} value={int(self.value())}/{TRACK_STEPS} "
                 f"seconds={self._seconds_at(int(self.value())):.3f} editing={editing} duration={self._duration:.3f}")
        if editing:
            if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                super().keyPressEvent(event)
                _log(f"[nav-timeline] -> edit committed value={int(self.value())} "
                     f"seconds={self._seconds_at(int(self.value())):.3f}")
                return
            if key == Qt.Key.Key_Escape:
                before = int(self.value())
                super().keyPressEvent(event)
                after = int(self.value())
                if after != before:
                    # `_leave_edit_mode` clears the editing flag BEFORE restoring the entry value, so valueChanged
                    # arrives with is_editing() already False and `_on_value_changed` cannot ask on its own: re-ask
                    # here so the picture follows the thumb back to the captured moment.
                    self._emit_value()
                _log(f"[nav-timeline] -> edit reverted value {before} -> {after} "
                     f"seconds={self._seconds_at(after):.3f}")
                return
            if key in self._EDIT_ADJUST_KEYS or key in (Qt.Key.Key_Home, Qt.Key.Key_End,
                                                         Qt.Key.Key_PageUp, Qt.Key.Key_PageDown):
                # Edit mode belongs to the toolkit Slider: arrows/WASD adjust the track value (valueChanged ->
                # `_on_value_changed` -> seek request, because is_editing() is True), Enter commits, Esc reverts.
                super().keyPressEvent(event)
                return
            # Other transport keys (Space, comma, period) still work during an edit; they do not move the value.

        if key in (Qt.Key.Key_Up, Qt.Key.Key_Down):
            # Up/Down are the column walk (bar <-> scrubber <-> time codes): never step the timeline while idle.
            event.ignore()
            return
        if key in (Qt.Key.Key_PageUp, Qt.Key.Key_PageDown):
            # QAbstractSlider would silently move the thumb without a seek ask; not a key of this control.
            event.ignore()
            return
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            super().keyPressEvent(event)          # enters edit mode (Slider captures the entry value)
            _log(f"[nav-timeline] -> edit entered value={int(self.value())} "
                 f"seconds={self._seconds_at(int(self.value())):.3f}")
            return
        if key == Qt.Key.Key_Escape:
            super().keyPressEvent(event)
            return
        if key in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            extra = mods & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier
                            | Qt.KeyboardModifier.MetaModifier)
            if extra:
                event.ignore()
                return
            shift = bool(mods & Qt.KeyboardModifier.ShiftModifier)
            step = self.SEEK_JUMP if shift else self.SEEK_STEP
            delta = -step if key == Qt.Key.Key_Left else step
            self.seekByRequested.emit(delta)
            _log(f"[nav-timeline] -> seekByRequested delta={delta:+.1f}s (key={_key_name(key)} mods={mods})")
            event.accept()
            return
        if key in (Qt.Key.Key_Home, Qt.Key.Key_End):
            if mods & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier
                       | Qt.KeyboardModifier.MetaModifier | Qt.KeyboardModifier.ShiftModifier):
                event.ignore()
                return
            edge = "start" if key == Qt.Key.Key_Home else "end"
            self.seekEdgeRequested.emit(edge)
            _log(f"[nav-timeline] -> seekEdgeRequested edge={edge} (key={_key_name(key)})")
            event.accept()
            return
        frames = frame_step_for_event(event)
        if frames is not None:
            # Character-first: a Russian layout types comma as Shift + the period key (text == ","), so the key
            # code / ShiftModifier alone would misread or drop it (measured 2026-12-19: the period key also answers).
            if not self._frame_step_guard.allow(event, frames):
                _log(f"[nav-timeline] -> step suppressed frames={frames:+d} (same key still held, modifier changed; "
                     f"key={_key_name(key)} mods={mods} text={event.text()!r})")
                event.accept()
                return
            self.stepRequested.emit(frames)
            _log(f"[nav-timeline] -> stepRequested frames={frames:+d} (key={_key_name(key)} mods={mods} "
                 f"text={event.text()!r})")
            event.accept()
            return
        if key == Qt.Key.Key_Space:
            if mods == Qt.KeyboardModifier.NoModifier:
                self.playPauseRequested.emit()
                _log("[nav-timeline] -> playPauseRequested emitted")
                event.accept()
                return
            super().keyPressEvent(event)          # modified Space falls through to host shortcuts
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event):
        self._frame_step_guard.release(event)
        super().keyReleaseEvent(event)

    # -- interaction -----------------------------------------------------------------------------

    def _on_pressed(self) -> None:
        self._scrubbing = True
        self._drag_ticks_without_button = 0
        # The press ALWAYS asks: a refused press must be re-askable at the same point.
        self._emit_value(force=True)

    def _on_moved(self, value: int) -> None:
        if self._scrubbing:
            self._emit_value(value)

    def _on_value_changed(self, value: int) -> None:
        """The second producer of "the pointer moved" - the toolkit's `setValue` during a drag or edit.

        `sliderMoved` is how a drag *should* announce itself, but the base class emits it only while the toolkit's own
        pressed flag is up; a drag whose move reaches the value and not that flag moved the thumb and asked the host
        for nothing (in the live run the reported `value` never left the press). `_emit_value` dedupes on
        `_last_emitted`, so whichever of the two signals arrives first IS the ask and the second is a no-op.

        In edit mode (Enter) arrows and WASD adjust the slider value; that change must ask the host for the seek too.
        Without the `is_editing()` half the thumb moved while the picture stayed put and the next state pass snapped the
        thumb back - the accessible description ("arrows then seek") was a promise the widget did not keep.
        """
        if self._scrubbing or self.is_editing():
            self._emit_value(value)

    def _on_released(self) -> None:
        # The release is the commit (the controller refuses what it cannot show, and the next state puts the thumb
        # back). A click that never moved asked once, at the press: asking again here sent the same seek twice and the
        # host answered it twice (two decodes, and the second one re-armed the seek marker).
        self._scrubbing = False
        self._drag_ticks_without_button = 0
        self._emit_value()

    def _emit_value(self, value: int | None = None, *, force: bool = False) -> None:
        if self._duration <= 0.0:
            return
        raw = self.value() if value is None else int(value)
        if not force and self._last_emitted is not None and int(raw) == self._last_emitted:
            return
        self._last_emitted = int(raw)
        seconds = max(0.0, min(1.0, raw / float(TRACK_STEPS))) * self._duration
        asked_at = time.monotonic()
        self._asked = (float(seconds), asked_at)
        # The thumb stands on this value until the state AGREES with it (`_thumb_value`): after a release the ask - not
        # the picture's last position - is what the user is looking at. The direction says which answer closes it: an
        # ask AHEAD of the picture is answered by the picture reaching or passing it (a forward seek while playing),
        # an ask BEHIND it only by the picture coming back (the decoder has to seek backwards).
        ahead = 1 if float(raw) / float(TRACK_STEPS) > float(self._played_fraction) else -1
        self._pending_ask = (int(raw), asked_at, ahead)
        # The press is the ONE moment the split is certain: the thumb goes to the asked position while the picture is
        # still where it was. Without the fill in this line the log showed a clean "apply" afterwards and nothing about
        # the 1.9 s in between (user's log, 2026-11-26: press 15.3 %, landed after 1856 ms, no line said the picture
        # was still at 99.6 % while the thumb stood at 15.3 %).
        asked_fraction = max(0.0, min(1.0, raw / float(TRACK_STEPS)))
        fill_now = float(self._played_fraction)
        self._note("ask", value=int(raw), seconds=round(float(seconds), 3),
                   thumb=round(asked_fraction, 4), fill=round(fill_now, 4),
                   glued=int(abs(fill_now - asked_fraction) <= 1.0 / float(TRACK_STEPS)),
                   gap_s=round(abs(fill_now - asked_fraction) * float(self._duration), 3),
                   produced=round(float(self._produced_fraction), 4),
                   finished=int(bool(self._state_finished)), scrubbing=int(bool(self._scrubbing)))
        self.seekRequested.emit(float(seconds))

    def _set_silent_value(self, value: int) -> None:
        value = max(self.minimum(), min(self.maximum(), int(value)))
        if value == self.value():
            return
        self.blockSignals(True)
        try:
            self.setValue(value)
        finally:
            self.blockSignals(False)

    # -- painting --------------------------------------------------------------------------------

    def _paint_track(self, painter: QPainter, rect: QRectF) -> None:
        """Whole clip, produced band, played fill, render head - in that order, inside the groove's clip.

        Every rect is recorded in `_last_paint` as it is drawn (role, px span, fraction, colour, alpha, source), so
        `scrub_report()` can answer "where is what drawn, and from which number" instead of a screenshot being read by
        eye. The paint is the only place that knows what the user actually sees.
        """
        drawn: list[dict] = []

        def record(role: str, fraction: float, span: QRectF, colour: QColor, source: str) -> None:
            drawn.append({
                "role": role,
                "x": round(float(span.left()), 1),
                "w": round(float(span.width()), 1),
                "fraction": round(float(fraction), 4),
                "colour": colour.name(),
                "alpha": round(float(colour.alphaF()), 2),
                "from": source,
            })

        painter.save()
        painter.setPen(Qt.PenStyle.NoPen)
        # WHITE while the output is incomplete (measured 2026-12-04): the neutral separator colour, never the accent,
        # because the accent blue is what "produced" already means. A finished file paints the whole groove blue
        # below, so this only ever shows where nothing has been upscaled yet.
        unfinished = output_unfinished(self._preview_state())
        track = _token("unprocessed" if unfinished else "track", "#3a3d44")
        painter.setBrush(QBrush(track))
        painter.drawRect(rect)
        record("track", 1.0, rect, track,
               "not produced yet" if unfinished else "the whole clip")

        produced = max(0.0, min(1.0, self._produced_fraction))
        if produced > 0.0:
            # One blue, two roles: the band is the played colour at 28 %, exactly the mockup's `rgba(91,157,255,.28)`.
            # A fully produced clip therefore tints the WHOLE bar and the played fill is the bright part of it.
            band = _token("produced", "#0096ff")
            band.setAlphaF(PRODUCED_ALPHA)
            span = QRectF(rect.left(), rect.top(), rect.width() * produced, rect.height())
            painter.setBrush(QBrush(band))
            painter.drawRect(span)
            record("produced", produced, span, band, "produced / duration")

        # NO second fill on purpose: the played fraction is a diagnostic number (it tells "the picture is behind the
        # request"), not a colour. Painting it put the only visible boundary of the bar under the thumb, which is the
        # seam the user read as "someone glued the colours to the seeker".

        if produced > 0.0:
            # The render head is the produced band's right edge: a 1 px light rule reads as "the renderer is here"
            # without a second marker colour competing with the thumb.
            x = rect.left() + rect.width() * produced
            head = _token("marker", "#ffffff")
            head.setAlphaF(MARKER_ALPHA)
            painter.setPen(QPen(head, MARKER_WIDTH))
            painter.drawLine(int(x), int(rect.top()), int(x), int(rect.bottom()))
            record("head", produced, QRectF(x, rect.top(), 1.0, rect.height()), head, "produced / duration")
        painter.restore()
        self._last_paint = drawn
