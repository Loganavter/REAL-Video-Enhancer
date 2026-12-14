"""The pane's ONE answer to "may this verb run in this state?"

Why this module exists. Seven places can start a preview verb, and before W3.5 each answered in its own words:

* the bar's catalog (`actions.py`) had two predicates, `_picture` and `_timeline`;
* `PreviewControls.set_state` wrote a THIRD answer for the play button (`output_missing` on top of `_timeline`);
* the timeline enabled itself with a fourth spelling of the same three facts;
* the catalog's `QShortcut` routes, the pane's transport keys and the overflow menu asked nothing at all, so a disabled
  button could be bypassed by its own key;
* the control channel's `mode:` verb dispatched straight to the controller, whose only gate was the phase.

A viewer's press, a keyboard chord and a probe's verb are one question - *may this run now* - asked about one frozen
`PreviewState`. `can_run(verb, state)` is that one answer; `actions.enabled_for`, the timeline's `setEnabled`, every
shortcut/menu handler and the control channel's `mode:` report all call it. The site table and the `(verb, state)` matrix
are pinned in `tests/preview/test_preview_verbs.py`; `tests/contracts/test_preview_boundary.py` fails a site that spells
its own gate again.

No Qt, no page, no clock, no I/O: a command and a snapshot in, a `Verdict` out, so the table is testable with no window.
"""

from __future__ import annotations

from dataclasses import dataclass

from .state import PreviewBackendKind, PreviewCommand, PreviewPhase, PreviewState

__all__ = ["TRANSPORT_VERBS", "PICTURE_VERBS", "WINDOW_VERBS", "Verdict", "output_missing", "verdict", "can_run"]

#: The verbs that move a clock: they need a picture AND a timeline of produced frames to move through.
TRANSPORT_VERBS = frozenset({
    PreviewCommand.PLAY_PAUSE,
    PreviewCommand.STEP_BACK,
    PreviewCommand.STEP_FORWARD,
    PreviewCommand.SEEK_TO,
    PreviewCommand.SEEK_FRACTION,
})

#: The verbs that are a claim about the picture: a mode or a zoom needs something on the pane to claim.
PICTURE_VERBS = frozenset({
    PreviewCommand.SET_MODE,
    PreviewCommand.ZOOM_IN,
    PreviewCommand.ZOOM_OUT,
    PreviewCommand.ZOOM_FIT,
    PreviewCommand.ZOOM_ONE,
})

#: The window verb is not about the clip: an empty pane can go fullscreen, as it could before this wave.
WINDOW_VERBS = frozenset({PreviewCommand.TOGGLE_FULLSCREEN})


@dataclass(frozen=True)
class Verdict:
    """The one answer: may it run, a short code for the log, and the refusal in words a person can read."""

    allowed: bool
    code: str
    why: str


_ALLOW = Verdict(True, "ok", "")


def output_missing(state: PreviewState) -> bool:
    """Whether the pane's item has NO produced output at all: a queue item whose job has not written yet.

    Moved here from `timeline.py` in W3.5: the transport gate and the "not processed yet" plate are the same fact, and
    the fact had a gate spelling in `controls.py`, another in `timeline.py` and a third in this module's first draft.
    One definition, read by `can_run` and re-exported by `timeline` for the painters.

    A queue item is a finished file the queue owns (`QUEUE_FILE`), so `produced <= 0` on that clock can only mean the
    job it stands for has no output - the "ещё не апскейленное видео". A render's own feed/tail is a different kind and
    is not blocked by this: its band grows while the run writes. A SOURCE PREVIEW is not "missing" either: the pane is
    playing the item's own file while nothing renders, so the transport has a whole clip to play.
    """
    if bool(getattr(state, "source_preview", False)):
        return False
    return (state.backend is PreviewBackendKind.QUEUE_FILE
            and max(0.0, float(getattr(state, "duration", 0.0) or 0.0)) > 0.0
            and max(0.0, float(getattr(state, "produced", 0.0) or 0.0)) <= 0.0)


def has_timeline(state: PreviewState) -> bool:
    """Whether there is a timeline of produced frames to move through: a picture, a length, and output that exists.

    This is the old `_timeline` predicate with C7 folded in. `has_picture()` alone was true for a queue item whose job
    had written nothing (the render's own child kept the phase non-IDLE), so the transport's button and its shortcut
    disagreed about whether the item could be played.
    """
    return bool(state.has_picture()) and float(state.duration) > 0.0 and not output_missing(state)


def verdict(verb: PreviewCommand | str, state: PreviewState, value: object = None) -> Verdict:
    """May `verb` run against `state`? One table; every refusal names the fact that refused it.

    `value` is carried for parity with the command dispatch (a toggle carries its mode); the gate is about the verb and
    the state, and a malformed value is the controller's own refusal, not a second rule here.
    """
    try:
        command = PreviewCommand(verb)
    except ValueError:
        return Verdict(False, "unknown-verb", f"unknown preview command {verb!r}")
    if state.phase is PreviewPhase.CLOSED:
        return Verdict(False, "closed", "the pane was closed")
    if command in TRANSPORT_VERBS:
        if not state.has_picture():
            return Verdict(False, "no-picture", "no picture on the pane")
        if float(state.duration) <= 0.0:
            return Verdict(False, "no-timeline", "the clip length is unknown")
        if output_missing(state):
            return Verdict(False, "output-missing", "the item has no produced output yet")
        return _ALLOW
    if command in PICTURE_VERBS:
        if not state.has_picture():
            return Verdict(False, "no-picture", "no picture on the pane")
        if command is PreviewCommand.SET_MODE and str(value or "") in ("sbs", "split"):
            # A two-half view is a claim about a PAIR, not about the picture alone. With no source frame the cell has
            # no other half: the menu, the shortcut and the control channel must all refuse the same switch the bar
            # hides (measured 2026-12-14).
            if not bool(state.has_pair):
                return Verdict(False, "no-pair", "no source frame to pair in this cell")
        return _ALLOW
    if command in WINDOW_VERBS:
        return _ALLOW
    return Verdict(False, "no-rule", f"no gate is stated for {command.value}")


def can_run(verb: PreviewCommand | str, state: PreviewState, value: object = None) -> bool:
    """The boolean every site asks. `verdict(...)` is the same answer with its reason for a log line."""
    return verdict(verb, state, value).allowed
