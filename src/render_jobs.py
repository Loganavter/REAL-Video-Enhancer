"""The strings a queue row's state produces - pure, no Qt.

    Not yet started
    75% 3m2s of 2hr1m. Duration: 2m of 1hr2m
    100% end for 5m1s, 18hr ago. Duration: 7min
    50% failed after 3m12s. killed by SIGTERM (stopped from outside the app)

Kept Qt-free so `tests/render/test_render_jobs.py` can run on the portable interpreter; the painting half lives in
`src/ui/widgets/queue_table/`. The pass verdict (`PassVerdict`, `pass_verdict`, `pane_keeps_its_frame`, `job_ok`)
lives here too: pure and Qt-free, so the preview hand-over and the job controller read one rule without an import cycle.

Every user-visible sentence is a semantic JSON-pack key passed through an injected `tr`/`trf` callable (the UI passes
`i18n.translate`/`i18n.trf`); the Qt-free defaults resolve the English reference pack so portable callers and English
output stay byte-identical.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

#: A hover is read at a glance: the failure reason is bounded to this many characters, ellipsis included.
FAILURE_REASON_LIMIT = 90

#: Semantic JSON-pack keys for the helper bodies/tables (injected translators resolve them at call time).
_KEY_SIGTERM_HOVER = "ui.render.jobs.sigterm_hover"
_KEY_SIGKILL_HOVER = "ui.render.jobs.sigkill_hover"
_KEY_SIGSEGV_HOVER = "ui.render.jobs.sigsegv_hover"
_KEY_KILLED_HEAD = "ui.render.jobs.killed_head"
_KEY_CODE_HEAD = "ui.render.jobs.code_head"
_KEY_COUNT_MARKER = "ui.render.jobs.count_marker"
_KEY_FAILED_COUNT = "ui.render.jobs.failed_count"
_KEY_FAILED_AFTER = "ui.render.jobs.failed_after"
_KEY_CANCELLED = "ui.render.jobs.cancelled"
_KEY_NOT_YET_STARTED = "ui.render.jobs.not_yet_started"
_KEY_JUST_NOW = "ui.render.jobs.just_now"
_KEY_AGO = "ui.render.jobs.ago"
_KEY_END_FOR = "ui.render.jobs.end_for"
_KEY_AT_FPS = "ui.render.jobs.at_fps"
_KEY_RENDERING = "ui.render.jobs.rendering"
_KEY_KILLED_BY = "ui.render.jobs.killed_by"

_PACK_PATH = Path(__file__).resolve().parent / "ui" / "text" / "i18n_packs" / "en" / "ui" / "queue.json"
_EN_PACK: dict | None = None


def _english_text(key: str) -> str:
    """Resolve a semantic key through the English JSON pack without importing Qt."""
    global _EN_PACK
    if _EN_PACK is None:
        try:
            parsed = json.loads(_PACK_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            parsed = {}
        _EN_PACK = parsed if isinstance(parsed, dict) else {}
    current = _EN_PACK
    for part in str(key).split("."):
        if not isinstance(current, dict) or part not in current:
            return key
        current = current[part]
    return current if isinstance(current, str) else key


def tr(text: str, **fields) -> str:
    """The key table's Qt-free default seam: resolves a semantic key through the English pack."""
    translated = _english_text(text)
    return translated.format(**fields) if fields else translated


#: Alias for the same Qt-free translator seam (semantic key in, English pack text out).
_identity = tr


#: What a killed render means in the few words a hover has room for - the long form lives in `render_failure._SIGNAL_WHY`
#: (and in the record), where a popup and the log can afford it. Values are semantic pack keys translated at use time.
_SIGNAL_HOVER = {
    "SIGTERM": _KEY_SIGTERM_HOVER,
    "SIGKILL": _KEY_SIGKILL_HOVER,
    "SIGSEGV": _KEY_SIGSEGV_HOVER,
}

#: The app's OWN composed sentences (`render_failure.describe_exit`): the part after their first ": " is the backend's
#: last line, never part of a reason a person needs in a tooltip.
_KILLED_HEAD = tr(_KEY_KILLED_HEAD)
_CODE_HEAD = tr(_KEY_CODE_HEAD)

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
    marker = _english_text(_KEY_COUNT_MARKER)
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
    translated_heads = (tr(_KEY_KILLED_HEAD), tr(_KEY_CODE_HEAD))
    for head in heads + translated_heads:
        if head and text.startswith(head):
            text = text.split(": ", 1)[0]
            break
    text = _POINTER_TAG.sub("", text).strip()
    # The signal's long parenthetical ("outside the app - on this machine usually ... (earlyoom)") becomes the phrase
    # that says the same thing in a tooltip's width.
    killed_heads = (_KILLED_HEAD, tr(_KEY_KILLED_HEAD))
    for head in killed_heads:
        if head and text.startswith(head):
            name = text[len(head):].split(" ", 1)[0].strip(" ,;:()")
            phrase_key = _SIGNAL_HOVER.get(name)
            text = trf(_KEY_KILLED_BY, name=name)
            if phrase_key:
                text += f" ({tr(phrase_key)})"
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


#: The exit codes a completed pass may carry: a clean 0, and the Windows ncnn code the backend reports as success.
COMPLETED_EXIT_CODES = (0, 3221225477)


def job_ok(code, failure: str = "") -> bool:
    """Whether ONE job of a pass exited cleanly: an accepted code AND no failure line of its own.

    The worker's own answer (`render_job`'s reader loop): a backend that printed `Error ...`/`Traceback` and then
    exited 0 did not process the clip, and the row must say so.
    """
    return code in COMPLETED_EXIT_CODES and not failure


@dataclass(frozen=True)
class PassVerdict:
    """THE one verdict of a finished pass: what the log says, what the card says, what the pane keeps.

    Three consumers used to answer "did this pass succeed" independently - the worker (`job_ok`, which knew the
    backend's own failure line), the log/card (`all(codes) or userKilled`, which knew neither the failure nor that an
    empty code list is not a success), and the pane (`pane_keeps_its_frame`, codes only). Measured 2026-12-12 on the
    user's log: a SIGTERM at 4.5 s printed `render failed: ... SIGTERM`, then `All render processes completed
    successfully`, and the pane kept a frame of a clip that was never produced - three answers to one question.

    * `completed` - every job exited with an accepted code AND the pass recorded no failure line;
    * `stopped` - the person stopped it (the ✕). NOT a failure, but NOT "completed successfully" either;
    * `failed` - neither: the pass stopped before its clip, and the person must be told;
    * `keep_frame` - may the pane keep its last picture: a completed pass may, and a pass with NO job at all may too
      (there is no picture of this pass to clear).
    """

    completed: bool
    failed: bool
    stopped: bool
    keep_frame: bool


def pass_verdict(return_codes, *, failures=(), user_killed: bool = False) -> PassVerdict:
    """By the pass's own facts, the verdict above - one reading for the log, the card, the popup and the pane."""
    codes = [int(code) for code in (return_codes or ())]
    recorded = bool(failures)
    completed = bool(codes) and all(job_ok(code) for code in codes) and not recorded
    stopped = bool(user_killed) and not completed
    return PassVerdict(
        completed=completed,
        # `[]` (no job ran) is neither a success nor a failure: there is no pass to judge.
        failed=bool(codes) and not completed and not stopped,
        stopped=stopped,
        # `[]` keeps: no job ran, so there is no result of this pass to take off the pane.
        keep_frame=completed or not codes,
    )


def pane_keeps_its_frame(return_codes, *, failures=()) -> bool:
    """Whether a finished pass may leave its last picture on the pane: only a COMPLETED clip may.

    Anything else - a kill from outside (`-15`, the memory killer or the transport's cross), a cancel, a crash, a
    backend error line - stopped before the clip was complete, so the pane has no result to keep. The rule is
    `pass_verdict`'s (`keep_frame`), not a second spelling of the code check.
    """
    return pass_verdict(return_codes, failures=failures).keep_frame
