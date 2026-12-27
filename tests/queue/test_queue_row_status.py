"""The queue row's two state surfaces: a hover that reads at a glance, and a status column that says what happened.

Measured 2026-12-08 in the running app:

* hovering a failed job's percentage stated one ~250-character paragraph. `state_text` appended `state.error`, and
  `state.error` is the render's whole composed failure text (`render_failure.describe_failure`), backend tail included:
  `the render process was killed by SIGTERM (... (earlyoom)): [out#0/rawvideo @ 0x55d678352c40] Error closing file:
  Broken pipe`. A hover is a summary; the raw tail belongs to the record, not the tooltip.
* a row that stopped stated only a duration: `cancelled` returned `("Cancelled", "")` - the word took the TIME slot and
  the bottom was empty - and `done`/`failed` returned `(duration, "")`, so after a render stopped the row said how long
  it took and nothing about what happened.

The rules pinned here: the hover is ONE bounded sentence naming the reason (no `0x` pointer, no backend tail, no
repeated parenthetical stack), the full text stays in `state.error` (and so in the properties window and
`logs-terminal.txt`), and the status column states the time over the word - through the row's translate path, so a
Russian row says it in Russian.

Most of this is a pure function of the job's state; the last pin builds the real table because "the switch repaints the
word" is a widget fact.
"""

from __future__ import annotations

import sys
import time
import types

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")

for _name, _attrs in (("cpuinfo", {"get_cpu_info": lambda *a, **k: {}}),
                      ("pypresence", {"Presence": object})):
    try:  # pragma: no cover - the branch depends on the interpreter
        __import__(_name)
    except ModuleNotFoundError:  # pragma: no cover
        _module = types.ModuleType(_name)
        for _attr, _value in _attrs.items():
            setattr(_module, _attr, _value)
        sys.modules[_name] = _module

from src.render_jobs import failure_reason, state_text  # noqa: E402
from src.ui.text import i18n
from src.ui.render.RenderQueue import JobState, RenderQueue  # noqa: E402
from src.ui.widgets.queue_table import (  # noqa: E402
    QueueRowSource,
    RenderQueueTable,
    queue_row_status,
    queue_row_text,
    queue_tooltip,
)

#: A composed failure text as the app produces it: `render_failure.describe_failure` puts the sentence, a colon, and
#: the backend's last line together.
OWNER_ERROR = ("the render process was killed by SIGTERM (outside the app - on this machine usually the system's "
               "memory killer (earlyoom)): [out#0/rawvideo @ 0x55d678352c40] Error closing file: Broken pipe")

#: The whole hover (`28% failed after 1m25s. ` + the reason) stays a line one reads at a glance.
HOVER_LIMIT = 120

#: The reason alone is the bounded part (~90 chars in the brief).
REASON_LIMIT = 90


def _failed(**overrides) -> JobState:
    fields = dict(status="failed", progress=0.28, source_seconds=3600.0, started_mono=0.0,
                  finished_mono=85.0, finished_wall=1000.0, error=OWNER_ERROR)
    fields.update(overrides)
    return JobState(**fields)


def _settle(qapp, rounds: int = 8) -> None:
    for _ in range(rounds):
        qapp.processEvents()


def _toolkit(qapp):
    from src.ui.theme import toolkit_boot
    from src.ui.theme import toolkit_theme

    toolkit_boot.ensure()
    toolkit_theme.install(qapp)
    i18n.configure_i18n("en")


# --- (a) the hover ----------------------------------------------------------------------------------


def test_a_failed_hover_is_one_bounded_sentence_without_the_backend_tail():
    """The paragraph becomes `28% failed after 1m25s. killed by SIGTERM (stopped from outside the app)`."""
    text = state_text(_failed(), now=85.0)
    assert text.startswith("28% failed after 1m25s."), text
    assert "killed by SIGTERM" in text, f"the hover must name the reason in words: {text}"
    assert "(stopped from outside the app)" in text, f"the short why is the whole parenthetical: {text}"
    assert "0x" not in text, f"a backend pointer reached the hover: {text}"
    assert "Error closing file" not in text, f"the backend's tail reached the hover: {text}"
    assert "earlyoom" not in text, f"the long parenthetical stack reached the hover: {text}"
    assert ":" not in text, f"a hover is not a `reason: detail` pair any more: {text}"
    assert "\n" not in text and len(text) <= HOVER_LIMIT, f"the hover is not one short line: {text!r}"


def test_the_reason_helper_is_bounded_on_its_own():
    reason = failure_reason(OWNER_ERROR)
    assert reason == "killed by SIGTERM (stopped from outside the app)", reason
    assert len(reason) <= REASON_LIMIT


def test_a_failed_hover_names_a_plain_error_code():
    """When the reason is a code (no signal), the sentence is the code in words - still without the backend's line."""
    state = _failed(progress=0.5, finished_mono=192.0,
                    error="the backend exited with code 1: Error while opening encoder for output stream #0:0")
    text = state_text(state, now=192.0)
    assert text == "50% failed after 3m12s. the backend exited with code 1", text
    assert "Error while opening encoder" not in text


def test_any_long_reason_is_bounded_with_an_ellipsis():
    """A reason the app did not compose itself is still bounded - and says so, rather than lying about a full sentence."""
    reason = failure_reason("x" * 300)
    assert len(reason) <= REASON_LIMIT, reason
    assert reason.endswith("\u2026"), reason


def test_the_full_failure_text_stays_in_the_jobs_record():
    """The hover is a summary, never a truncation at the source: the record keeps every word the hover drops."""
    state = _failed()
    state_text(state, now=85.0)
    assert state.error == OWNER_ERROR, "the job's own record must still hold the backend's text"


def test_the_rows_hover_is_the_same_bounded_line(qapp):
    """The row (and the tab's tooltip provider) show the bounded line, not only a direct `state_text` call."""
    job = types.SimpleNamespace(inputFile="D:/videos/clip.mkv", outputPath="", videoFps=30,
                                videoFrameCount=493, interpolateTimes=1, state=_failed())
    text = queue_row_text(job)
    assert text.tooltip == state_text(job.state), "the row's hover drifted from the state line"
    assert len(text.tooltip) <= HOVER_LIMIT and "0x" not in text.tooltip, text.tooltip

    provider = queue_tooltip(types.SimpleNamespace(getQueue=lambda: [job]))
    assert provider(0) == text.tooltip, "the tab's tooltip provider states a different line than the row"


# --- (b) the status column --------------------------------------------------------------------------


def _job(**overrides):
    fields = dict(inputFile="D:/videos/clip.mkv", outputPath="", videoFps=30, videoFrameCount=493,
                  interpolateTimes=1)
    fields.update(overrides)
    return types.SimpleNamespace(**fields)


def _state(status: str, elapsed: float, progress: float = 0.42, fps: float = 0.0):
    return types.SimpleNamespace(status=status, progress=progress, elapsed=lambda: elapsed,
                                 duration=lambda: elapsed, source_seconds=20.0, finished_wall=None,
                                 fps=fps)


def test_a_finished_row_states_the_duration_over_the_word():
    assert queue_row_status(_job(), _state("done", 301.0, 1.0)) == ("5m1s", "Finished")


def test_a_failed_row_states_the_duration_over_the_word():
    assert queue_row_status(_job(), _state("failed", 85.0)) == ("1m25s", "Failed")


def test_a_cancelled_row_states_the_time_it_ran_over_the_word():
    """The word used to take the time slot (`("Cancelled", "")`); the time belongs on top and the word under it."""
    assert queue_row_status(_job(), _state("cancelled", 24.0)) == ("24s", "Cancelled")


def test_a_cancelled_row_that_never_started_still_says_the_word():
    """A job stopped before it started has no time to state, so the word keeps the only slot."""
    assert queue_row_status(_job(), _state("cancelled", 0.0)) == ("Cancelled", "")


def test_a_pending_row_keeps_the_em_dash():
    assert queue_row_status(_job(), _state("pending", 0.0)) == ("\u2014", "")


def test_a_running_row_keeps_the_estimate_over_the_rate():
    """The estimate on top, the rate the processing core published under it (`JobState.fps`, 2026-12-08).

    The rate is no longer this row's arithmetic: `progress * frames / elapsed` is the second computation that made
    one moment read 24.6 fps here and 24 on the run card. The state carries the core's number now, and the row only
    spells it.
    """
    top, bottom = queue_row_status(_job(), _state("rendering", 10.0, 0.5, fps=24.65))
    assert top == "10s" and bottom == "24.6fps", (top, bottom)


def test_a_running_row_states_no_rate_the_core_has_not_published():
    """No rate in the state means no rate on the row - even at 50 % - because the row may not measure its own."""
    top, bottom = queue_row_status(_job(), _state("rendering", 10.0, 0.5))
    assert (top, bottom) == ("10s", ""), (top, bottom)


def test_the_terminal_rows_state_the_word_through_the_row(qapp):
    """`queue_row_text` hands the word to the status column - the painting path, not just the helper."""
    job = _job(state=_state("done", 301.0, 1.0))
    text = queue_row_text(job)
    assert (text.status_top, text.status_bottom) == ("5m1s", "Finished")


# --- (c) the words are translated -------------------------------------------------------------------


def test_the_words_come_through_the_translate_path():
    """The row's `translate` callable decides the word; the catalogue carries it for Russian."""
    ru = lambda key: i18n.translate(key, "ru")  # noqa: E731 - the row's own callable shape
    assert queue_row_status(_job(), _state("done", 301.0, 1.0), translate=ru) == ("5m1s", "Завершено")
    assert queue_row_status(_job(), _state("failed", 85.0), translate=ru) == ("1m25s", "Ошибка")
    assert queue_row_status(_job(), _state("cancelled", 24.0), translate=ru) == ("24s", "Отменено")
    assert not hasattr(i18n, "TRANSLATIONS")
    for key, expected in (
        ("ui.queue.rows.status_finished", "Завершено"),
        ("ui.queue.rows.status_failed", "Ошибка"),
        ("ui.queue.rows.status_cancelled", "Отменено"),
    ):
        assert i18n.translate(key, "ru") == expected, f"the ru pack lost the status word {key!r}"


def test_a_language_switch_repaints_the_status_word(qapp):
    """The real table: switching the row's language changes the word on the next restate, and only the word."""
    _toolkit(qapp)
    table = RenderQueueTable(visible_rows=3)
    queue = RenderQueue(table)
    table.bind(QueueRowSource(queue))
    job = _job(state=None)
    queue.add(job)
    job.state.status = "done"
    job.state.progress = 1.0
    job.state.started_mono = time.monotonic() - 301.0
    job.state.finished_mono = job.state.started_mono + 301.0
    job.state.finished_wall = time.time()
    table.refresh()
    table.resize(480, 260)
    table.show()
    _settle(qapp)

    english = table.row_at(0).row_text()
    assert (english.status_top, english.status_bottom) == ("5m1s", "Finished"), english

    table.set_language("ru")
    _settle(qapp)
    russian = table.row_at(0).row_text()
    assert russian.status_bottom == "Завершено", russian
    assert russian.status_top == english.status_top, "the duration does not depend on the language"

    table.set_language("en")
    _settle(qapp)
    assert table.row_at(0).row_text().status_bottom == "Finished"
