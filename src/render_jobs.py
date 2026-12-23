"""The strings a queue row's state produces - pure, no Qt.

    Not yet started
    75% 3m2s of 2hr1m. Duration: 2m of 1hr2m
    100% end for 5m1s, 18hr ago. Duration: 7min
    50% failed after 3m12s. killed by SIGTERM (stopped from outside the app)

Kept Qt-free so `tests/test_render_jobs.py` can run on the portable interpreter; the painting half lives in
`src/ui/queue/queue_rows.py`.

Every user-visible sentence is an English catalogue key passed through an injected `tr`/`trf` callable (the UI passes
`i18n.translate`/`i18n.trf`); the defaults are the identity so portable callers and English output stay byte-identical.
"""

from __future__ import annotations

import re

#: A hover is read at a glance: the failure reason is bounded to this many characters, ellipsis included.
FAILURE_REASON_LIMIT = 90

# Module-level catalogue keys for the helper body: the scanner resolves names and checks them against the RU table,
# while the bodies themselves contain no raw prose literal.
_KEY_SIGTERM_HOVER = "stopped from outside the app"
_KEY_SIGKILL_HOVER = "a forced stop or the memory killer"
_KEY_SIGSEGV_HOVER = "the backend crashed"
_KEY_KILLED_HEAD = "the render process was killed by "
_KEY_CODE_HEAD = "the backend exited with code "
_KEY_COUNT_MARKER = "; first: "
_KEY_FAILED_COUNT = "{failed} of {total} failed; "
_KEY_FAILED_AFTER = "{percent}% failed after {duration}."
_KEY_CANCELLED = "Cancelled at {percent}% after {duration}. Put it back to work from the queue menu."
_KEY_NOT_YET_STARTED = "Not yet started"
_KEY_JUST_NOW = "just now"
_KEY_AGO = "{duration} ago"
_KEY_END_FOR = "100% end for {duration}, {ended}. Duration: {source_duration}"
_KEY_AT_FPS = " at {fps}"
_KEY_RENDERING = ("{percent}% {elapsed} of {estimate}{speed}. "
                  "Duration: {produced_duration} of {source_duration}")
_KEY_KILLED_BY = "killed by {name}"


def tr(text: str, **fields) -> str:
    """The key table's identity seam: module-level tables hold English source keys, injected at call time."""
    return text.format(**fields) if fields else text


def _identity(text: str, **fields) -> str:
    """Default translator: English source in, English source out (templates are filled with their fields)."""
    return text.format(**fields) if fields else text


#: What a killed render means in the few words a hover has room for - the long form lives in `render_failure._SIGNAL_WHY`
#: (and in the record), where a popup and the log can afford it.
_SIGNAL_HOVER = {
    "SIGTERM": tr(_KEY_SIGTERM_HOVER),
    "SIGKILL": tr(_KEY_SIGKILL_HOVER),
    "SIGSEGV": tr(_KEY_SIGSEGV_HOVER),
}

#: The app's OWN composed sentences (`render_failure.describe_exit`): the part after their first ": " is the backend's
#: last line, never part of a reason a person needs in a tooltip.
_KILLED_HEAD = tr(_KEY_KILLED_HEAD)
_CODE_HEAD = tr(_KEY_CODE_HEAD)
_COMPOSED_HEADS = (_KILLED_HEAD, _CODE_HEAD)

#: An ffmpeg-style tag: `[out#0/rawvideo @ 0x55d678352c40]` - a pointer is not a reason.
_POINTER_TAG = re.compile(r"\[[^\]]*@\s*0x[0-9a-fA-F]+\]\s*")


def failure_reason(error: str, *, limit: int = FAILURE_REASON_LIMIT,
                   tr=None, trf=None) -> str:
    """The reason a job failed, as ONE short sentence - never the backend's tail.

    `JobState.error` is the render's whole composed failure text: a sentence about how the process ended, a colon, and
    the backend's last line (`[out#0/rawvideo @ 0x55d6...] Error closing file: Broken pipe`). Measured 2026-12-08: that
    whole paragraph was the failed row's hover. A hover states the reason; the record keeps the detail.

    `error` itself is never changed - the job's own record, the properties window and `logs-terminal.txt` still carry
    every line this function drops.
    """
    tr = tr or _identity
    trf = trf or _identity
    text = " ".join(str(error or "").split())
    if not text:
        return ""
    # "2 of 3 render processes failed (codes: 1, 15); first: <reason>" - the reason is what a hover is for.
    count = ""
    marker = _KEY_COUNT_MARKER
    translated_marker = tr(_KEY_COUNT_MARKER)
    if translated_marker and translated_marker != marker:
        for candidate in (marker, translated_marker):
            if candidate in text:
                marker = candidate
                break
    if marker in text:
        head, text = text.split(marker, 1)
        numbers = re.match(r"(\d+) of (\d+)", head) or re.match(r"(\d+) из (\d+)", head)
        if numbers:
            count = trf(_KEY_FAILED_COUNT, failed=numbers.group(1), total=numbers.group(2))
    heads = (_KILLED_HEAD, _CODE_HEAD)
    translated_heads = tuple(tr(head) for head in heads)
    for head in heads + translated_heads:
        if head and text.startswith(head):
            text = text.split(": ", 1)[0]
            break
    text = _POINTER_TAG.sub("", text).strip()
    # The signal's long parenthetical ("outside the app - on this machine usually ... (earlyoom)") becomes the phrase
    # that says the same thing in a tooltip's width.
    killed_heads = (_KILLED_HEAD, tr(_KILLED_HEAD))
    for head in killed_heads:
        if head and text.startswith(head):
            name = text[len(head):].split(" ", 1)[0].strip(" ,;:()")
            phrase = _SIGNAL_HOVER.get(name)
            text = trf(_KEY_KILLED_BY, name=name)
            if phrase:
                text += f" ({tr(phrase)})"
            break
    text = count + text
    if len(text) > limit:
        text = text[: max(0, limit - 1)].rstrip(" ,;:-") + "\u2026"
    return text


def short_duration(seconds: float) -> str:
    """`45s`, `5m1s`, `2hr1m`, `18hr` - as short as the unit allows, no zero parts."""
    seconds = max(0.0, float(seconds))
    if seconds < 60:
        return f"{int(round(seconds))}s"
    minutes, rest = divmod(int(round(seconds)), 60)
    if minutes < 60:
        return f"{minutes}m{rest}s" if rest else f"{minutes}m"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}hr{minutes}m" if minutes else f"{hours}hr"


def percentage(state) -> int:
    value = state.progress if state.progress is not None else 0.0
    return max(0, min(100, int(round(100.0 * float(value)))))


def task_rate(state) -> float:
    """The task's frame rate as the PROCESSING CORE published it - 0 when it has published none.

    ONE reader for the one number (defect 3, 2026-12-08). The backend measures the rate where a frame is actually
    finished (`RenderVideo._status_snapshot`, published through the render-status block); `JobState.fps` is where the
    app keeps it, written once by `RenderQueue.update_progress(fps=...)`. Every surface that prints a rate - the queue
    cell, the run card, the once-a-second log line and the row's summary - calls this and nothing else. The row used
    to divide `progress * frames / elapsed` itself, which is how one moment read 24.6 fps on the row and 24 on the card.
    """
    try:
        return max(0.0, float(getattr(state, "fps", 0.0) or 0.0))
    except (TypeError, ValueError):
        return 0.0


def fps_number(value) -> str:
    """The rate's bare number, the run card's spelling (`24.0`, `23.4`): always one decimal; the label carries the unit."""
    rate = max(0.0, float(value or 0.0))
    if rate <= 0:
        return ""
    return f"{min(rate, 99.9):.1f}"


def fps_text(value) -> str:
    """The rate with its unit, the row's spelling (`24.0fps`): one decimal, two integer digits at most."""
    rate = max(0.0, float(value or 0.0))
    if rate <= 0:
        return ""
    return f"{min(rate, 99.9):.1f}fps"


def state_text(state, *, now: float | None = None, tr=None, trf=None) -> str:
    """The hover line for one job."""
    import time as _time

    tr = tr or _identity
    trf = trf or _identity
    now = _time.time() if now is None else now
    if state is None:
        return tr(_KEY_NOT_YET_STARTED)
    if state.status == "pending":
        return tr(_KEY_NOT_YET_STARTED)
    if state.status == "failed":
        line = trf(_KEY_FAILED_AFTER, percent=percentage(state),
                   duration=short_duration(state.elapsed()))
        reason = failure_reason(state.error, tr=tr, trf=trf)
        return f"{line} {reason}" if reason else line
    if state.status == "cancelled":
        # The row stays in the queue: say how far it got and what to do next (measured 2026-12-03).
        return trf(_KEY_CANCELLED, percent=percentage(state),
                   duration=short_duration(state.elapsed()))
    if state.status == "done":
        age = 0.0 if state.finished_wall is None else max(0.0, now - state.finished_wall)
        ended = tr(_KEY_JUST_NOW) if age < 5 else trf(_KEY_AGO, duration=short_duration(age))
        return trf(_KEY_END_FOR, duration=short_duration(state.duration()), ended=ended,
                   source_duration=short_duration(state.source_seconds))
    # rendering: how far, how long it has run, how long it is estimated to take, and the media produced so far
    progress = max(0.001, float(state.progress or 0.0))
    elapsed = state.elapsed()
    estimate = elapsed / progress
    rate = task_rate(state)
    speed = trf(_KEY_AT_FPS, fps=fps_text(rate)) if rate > 0 else ""
    return trf(_KEY_RENDERING, percent=percentage(state), elapsed=short_duration(elapsed),
               estimate=short_duration(estimate), speed=speed,
               produced_duration=short_duration(state.produced_seconds()),
               source_duration=short_duration(state.source_seconds))
