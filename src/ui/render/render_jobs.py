"""How a queue row looks and what its hover line says - the job's state, not just its file name.

The queue rows are painted by the host: `TextListWidget` stays a text list and takes a row painter plus a tooltip
provider (measured 2026-11-22). Everything here is a pure function of the job's `JobState`, so the strings are testable without a window.

The three states the user asked for:

    Not yet started
    75% 3m2s of 2hr1m. Duration: 2m of 1hr2m
    100% end for 5m1s 18hr ago. Duration: 7min
"""

from __future__ import annotations

import pathlib

from ...render_jobs import failure_reason, fps_number, fps_text, percentage, short_duration, state_text, task_rate

__all__ = ["fps_number", "fps_text", "task_rate", "percentage", "short_duration", "state_text", "failure_reason"]


#: Semantic JSON-pack keys for `missing_input` (injectable translator; the default resolves the English pack).
_KEY_NO_INPUT = "ui.render.jobs.no_input_file"
_KEY_MISSING_INPUT = "ui.render.jobs.missing_input"


def _identity(text: str, **fields) -> str:
    from ..text import i18n

    translated = i18n.translate(text, "en")
    return translated.format(**fields) if fields else translated


def missing_input(jobs, *, tr=None, trf=None) -> str:
    """The first job whose input cannot be read, named for the reader - or an empty string when every job has one.

    `""` (nothing chosen) and a path that is not a file are both refusals: the backend cannot probe either, and its
    failure reads as a crash. A directory is not a file here either, so a mistyped folder is refused the same way.
    """
    tr = tr or _identity
    trf = trf or _identity
    for job in jobs or ():
        path = str(getattr(job, "inputFile", "") or "").strip()
        if not path:
            return tr(_KEY_NO_INPUT)
        if not pathlib.Path(path).is_file():
            return trf(_KEY_MISSING_INPUT, name=pathlib.Path(path).name)
    return ""


def no_pending_job(jobs) -> bool:
    """True when no row of this queue can be started: every one is done, failed or cancelled.

    The pass takes `pending` rows only (`RenderQueue.take_next_pending`), so a start on such a queue switches the whole
    page into "rendering", opens the Render Queue tab and ends in the same tick with no process at all - reported
    2026-12-11 as "it tries to start for a moment and then rolls back because the only video is failed". A start is
    refused before any state change instead, and the refusal says which state the rows are in.

    An EMPTY queue also answers True; the caller keeps its own "queue is empty" sentence for that case, because the two
    are different things to tell a person.
    """
    for job in jobs or ():
        state = getattr(job, "state", None)
        if str(getattr(state, "status", "pending") or "pending") == "pending":
            return False
    return True


def queue_tooltip(queue, *, tr=None, trf=None):
    """A `TextListWidget` tooltip provider: the job's state line for the row under the cursor.

    `tr`/`trf` are the injected catalogue translators (the UI passes `i18n.translate`/`i18n.trf`); the default is
    English identity, so the portable helper stays Qt-free.
    """

    def tip(index: int) -> str:
        jobs = queue.getQueue()
        if not 0 <= int(index) < len(jobs):
            return ""
        return state_text(getattr(jobs[int(index)], "state", None), tr=tr, trf=trf)

    return tip
