"""The strings a queue row's state produces - pure, no Qt.

    Not yet started
    75% 3m2s of 2hr1m. Duration: 2m of 1hr2m
    100% end for 5m1s, 18hr ago. Duration: 7min
    50% failed after 3m12s. killed by SIGTERM (stopped from outside the app)

Kept Qt-free so `tests/test_render_jobs.py` can run on the portable interpreter; the painting half lives in
`src/ui/queue/queue_rows.py`.
"""

from __future__ import annotations

import re

#: A hover is read at a glance: the failure reason is bounded to this many characters, ellipsis included.
FAILURE_REASON_LIMIT = 90

#: What a killed render means in the few words a hover has room for - the long form lives in `render_failure._SIGNAL_WHY`
#: (and in the record), where a popup and the log can afford it.
_SIGNAL_HOVER = {
    "SIGTERM": "stopped from outside the app",
    "SIGKILL": "a forced stop or the memory killer",
    "SIGSEGV": "the backend crashed",
}

#: The app's OWN composed sentences (`render_failure.describe_exit`): the part after their first ": " is the backend's
#: last line, never part of a reason a person needs in a tooltip.
_KILLED_HEAD = "the render process was killed by "
_CODE_HEAD = "the backend exited with code "
_COMPOSED_HEADS = (_KILLED_HEAD, _CODE_HEAD)

#: An ffmpeg-style tag: `[out#0/rawvideo @ 0x55d678352c40]` - a pointer is not a reason.
_POINTER_TAG = re.compile(r"\[[^\]]*@\s*0x[0-9a-fA-F]+\]\s*")


def failure_reason(error: str, *, limit: int = FAILURE_REASON_LIMIT) -> str:
    """The reason a job failed, as ONE short sentence - never the backend's tail.

    `JobState.error` is the render's whole composed failure text: a sentence about how the process ended, a colon, and
    the backend's last line (`[out#0/rawvideo @ 0x55d6...] Error closing file: Broken pipe`). Measured 2026-12-08: that
    whole paragraph was the failed row's hover. A hover states the reason; the record keeps the detail.

    `error` itself is never changed - the job's own record, the properties window and `logs-terminal.txt` still carry
    every line this function drops.
    """
    text = " ".join(str(error or "").split())
    if not text:
        return ""
    # "2 of 3 render processes failed (codes: 1, 15); first: <reason>" - the reason is what a hover is for.
    count = ""
    marker = "; first: "
    if marker in text:
        head, text = text.split(marker, 1)
        numbers = re.match(r"(\d+) of (\d+)", head)
        if numbers:
            count = f"{numbers.group(1)} of {numbers.group(2)} failed; "
    if text.startswith(_COMPOSED_HEADS):
        text = text.split(": ", 1)[0]
    text = _POINTER_TAG.sub("", text).strip()
    # The signal's long parenthetical ("outside the app - on this machine usually ... (earlyoom)") becomes the phrase
    # that says the same thing in a tooltip's width.
    if text.startswith(_KILLED_HEAD):
        name = text[len(_KILLED_HEAD):].split(" ", 1)[0].strip(" ,;:()")
        phrase = _SIGNAL_HOVER.get(name)
        text = f"killed by {name}" + (f" ({phrase})" if phrase else "")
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


def state_text(state, *, now: float | None = None) -> str:
    """The hover line for one job."""
    import time as _time

    now = _time.time() if now is None else now
    if state is None:
        return "Not yet started"
    if state.status == "pending":
        return "Not yet started"
    if state.status == "failed":
        line = f"{percentage(state)}% failed after {short_duration(state.elapsed())}."
        reason = failure_reason(state.error)
        return f"{line} {reason}" if reason else line
    if state.status == "cancelled":
        # The row stays in the queue: say how far it got and what to do next (measured 2026-12-03).
        return (f"Cancelled at {percentage(state)}% after {short_duration(state.elapsed())}. "
                f"Put it back to work from the queue menu.")
    if state.status == "done":
        age = 0.0 if state.finished_wall is None else max(0.0, now - state.finished_wall)
        ended = "just now" if age < 5 else f"{short_duration(age)} ago"
        return (f"100% end for {short_duration(state.duration())}, {ended}. "
                f"Duration: {short_duration(state.source_seconds)}")
    # rendering: how far, how long it has run, how long it is estimated to take, and the media produced so far
    progress = max(0.001, float(state.progress or 0.0))
    elapsed = state.elapsed()
    estimate = elapsed / progress
    rate = task_rate(state)
    speed = f" at {fps_text(rate)}" if rate > 0 else ""
    return (f"{percentage(state)}% {short_duration(elapsed)} of {short_duration(estimate)}{speed}. "
            f"Duration: {short_duration(state.produced_seconds())} of {short_duration(state.source_seconds)}")
