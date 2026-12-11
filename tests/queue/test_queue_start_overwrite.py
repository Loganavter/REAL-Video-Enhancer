"""Starting a pass: what runs, what is refused, and the overwrite answer the command actually carries.

Two defects measured 2026-12-11, one root each:

* a start on a queue whose every row is done/failed/cancelled switched the page into "rendering" and ended in the same
  tick with no process at all. The pass takes `pending` rows only, so the refusal has to happen before anything moves;
* re-queueing a FAILED row and starting it again died with the app's "Rendering failed: the backend exited with code 1"
  dialog and no reason anywhere. The command's `--overwrite` comes from `ProcessTab.isOverwrite`, a page flag only the
  modal ever set, while a row remembers `overwrite_approved`. A retry after a failed attempt therefore ran without
  `--overwrite` over the partial file its own attempt had left, and the backend's `checkArguments` raised "Output file
  already exists!" into a top-level handler that exits 1 without printing a line.

Both sides are pure enough to pin offscreen: the row predicate and `checkForOverwrite` read names and `os.path.isfile`
and nothing else. The page is built with `object.__new__` (the house style of `test_queue_pane.py`).
"""

from __future__ import annotations

import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

_ROOT = str(Path(__file__).resolve().parents[2])
_ORIGINAL_SYS_PATH = list(sys.path)
if _ROOT in sys.path:
    sys.path.remove(_ROOT)
sys.path.insert(0, _ROOT)
sys.modules.pop("src.constants", None)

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

from src.ui.tabs.ProcessTab import ProcessTab, overwrite_prompt_path  # noqa: E402
from src.ui.render.render_jobs import no_pending_job  # noqa: E402

sys.path[:] = _ORIGINAL_SYS_PATH


def _row(output: str, *, status: str = "pending", approved: bool = False):
    return SimpleNamespace(outputPath=output, overwrite_approved=approved,
                          state=SimpleNamespace(status=status))


class _Queue:
    def __init__(self, rows) -> None:
        self.rows = list(rows)

    def getQueue(self):
        return list(self.rows)


def _page(*, answers=()):
    """A page whose overwrite modal is a scripted answer list; records the MODALS it actually opened.

    The double mirrors `ProcessTab.askForOverwrite`'s own contract: a path that does not exist asks nothing and answers
    yes, an existing one opens the modal, and the answer is what `isOverwrite` becomes.
    """
    import os

    tab = object.__new__(ProcessTab)
    tab.isOverwrite = False
    asked: list = []
    answers = list(answers)

    def ask(path):
        if not os.path.isfile(str(path)):
            return True
        asked.append(str(path))
        tab.isOverwrite = bool(answers.pop(0)) if answers else True
        return bool(tab.isOverwrite)

    tab.askForOverwrite = ask
    tab.asked = asked
    return tab


# --- what a start would do --------------------------------------------------------------------------

def test_a_queue_of_only_finished_rows_has_nothing_to_start():
    """The predicate the window and the control verb both refuse on: no `pending` row means no job."""
    assert no_pending_job([]) is True, "an empty queue has nothing to start (the caller has its own sentence)"
    assert no_pending_job([_row("/out/a.mkv", status="failed")]) is True
    assert no_pending_job([_row("/out/a.mkv", status="cancelled"),
                          _row("/out/b.mkv", status="done")]) is True
    assert no_pending_job([_row("/out/a.mkv", status="done"),
                          _row("/out/b.mkv")]) is False, "one pending row is a start"
    assert no_pending_job([SimpleNamespace(inputFile="/in/a.mkv")]) is False, "a row with no state object is pending"


# --- the overwrite answer the command carries -------------------------------------------------------

def test_a_retry_after_a_failed_attempt_carries_the_approval_it_was_given(tmp_path):
    """The reported one: the row was approved, the file it left behind exists, the retry must pass `--overwrite`.

    Breaks it: `checkForOverwrite` skipping approved rows without setting `isOverwrite` - the command then runs without
    `--overwrite`, the backend refuses the existing output, and the dialog reports only the exit code.
    """
    output = tmp_path / "out.mkv"
    output.write_bytes(b"partial")
    row = _row(str(output), approved=True)
    tab = _page()

    assert tab.checkForOverwrite(_Queue([row])) is True
    assert tab.isOverwrite is True, "an approved row whose output exists must approve the pass"
    assert tab.asked == [], "the person already answered for this row: asking again is not allowed"


def test_an_approved_row_whose_output_is_gone_does_not_ask_for_overwrite(tmp_path):
    """Nothing to replace: the pass answer stays False, so the command states no `--overwrite`."""
    row = _row(str(tmp_path / "gone.mkv"), approved=True)
    tab = _page()

    assert tab.checkForOverwrite(_Queue([row])) is True
    assert tab.isOverwrite is False


def test_a_row_never_asked_is_asked_and_its_yes_is_remembered(tmp_path):
    """The first conflict with a real file asks once and records the answer on THAT row."""
    output = tmp_path / "out.mkv"
    output.write_bytes(b"x")
    row = _row(str(output))
    tab = _page(answers=[True])

    assert tab.checkForOverwrite(_Queue([row])) is True
    assert tab.asked == [str(output)], "the modal's own path is the row's output"
    assert tab.isOverwrite is True
    assert row.overwrite_approved is True, "the answer is remembered on the row it was asked about"


def test_a_no_stops_the_start_and_never_leaves_yes_behind(tmp_path):
    """A refusal must not leave a pass that overwrites: the flag goes back to False and nothing is marked approved."""
    output = tmp_path / "out.mkv"
    output.write_bytes(b"x")
    row = _row(str(output))
    tab = _page(answers=[False])

    assert tab.checkForOverwrite(_Queue([row])) is False
    assert tab.isOverwrite is False
    assert row.overwrite_approved is False


def test_a_pass_that_needs_no_question_does_not_inherit_the_previous_pass_answer(tmp_path):
    """`isOverwrite` is per pass: an approval from an earlier pass must not make this one overwrite silently."""
    first = tmp_path / "first.mkv"
    first.write_bytes(b"x")
    tab = _page(answers=[True])
    assert tab.checkForOverwrite(_Queue([_row(str(first))])) is True
    assert tab.isOverwrite is True

    second = _row(str(tmp_path / "second.mkv"))              # does not exist: no question, no overwrite
    assert tab.checkForOverwrite(_Queue([second])) is True
    assert tab.isOverwrite is False, "the previous pass's yes leaked into a command that had nothing to replace"


def test_a_failed_row_approves_nothing_because_this_pass_will_not_run_it(tmp_path):
    """A start is not blocked (and not made to overwrite) by the leftovers of a row the pass will not touch."""
    output = tmp_path / "out.mkv"
    output.write_bytes(b"partial")
    failed = _row(str(output), status="failed")
    pending = _row(str(tmp_path / "next.mkv"))
    tab = _page()

    assert tab.checkForOverwrite(_Queue([failed, pending])) is True
    assert tab.asked == [], "a failed row's partial output is not this pass's question"
    assert tab.isOverwrite is False


# --- the control verb asks the same questions -------------------------------------------------------

def test_the_verb_predicate_skips_rows_the_pass_will_not_run(tmp_path):
    """`overwrite_prompt_path` must mirror `checkForOverwrite`: otherwise the verb refuses a start nobody would ask."""
    output = tmp_path / "out.mkv"
    output.write_bytes(b"partial")
    assert overwrite_prompt_path(_Queue([_row(str(output), status="failed")])) is None
    assert overwrite_prompt_path(_Queue([_row(str(output))])) == str(output)
    assert overwrite_prompt_path(_Queue([_row(str(output), approved=True)])) is None
