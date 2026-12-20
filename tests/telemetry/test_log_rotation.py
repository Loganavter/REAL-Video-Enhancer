"""One log per session: a new run erases the previous run's file and its old generations.

Why this exists (measured 2026-12-14): the app logs had grown into multi-session files - a 29 MB `preview-log.txt`
beside a 33 MB `preview-log.txt.1`, and `log.txt` with `.prev`/`.prev2` - so the session under investigation was buried
under runs nobody was reading. The loggers reset at the session boundary instead of rotating.
"""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.log_rotation import reset  # noqa: E402


def _write(path: pathlib.Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def test_a_new_session_erases_the_previous_file_and_its_generations(tmp_path):
    log = tmp_path / "log.txt"
    _write(log, "run 1\n")
    _write(tmp_path / "log.txt.prev", "older 1\n")
    _write(tmp_path / "log.txt.prev2", "older 2\n")
    _write(tmp_path / "log.txt.1", "size rotation\n")

    removed = reset(log)
    assert set(removed) == {log, tmp_path / "log.txt.prev", tmp_path / "log.txt.prev2",
                            tmp_path / "log.txt.1"}
    for path in removed:
        assert not path.exists(), path

    _write(log, "run 2\n")
    assert log.read_text(encoding="utf-8") == "run 2\n"
    assert not (tmp_path / "log.txt.prev").exists(), "no previous session is kept"


def test_a_missing_log_is_a_no_op(tmp_path):
    assert reset(tmp_path / "log.txt") == []


def test_an_empty_log_is_removed_too(tmp_path):
    """A run that died before its first line still belongs to the old session and must not survive the reset."""
    log = tmp_path / "log.txt"
    _write(log, "")
    reset(log)
    assert not log.exists()


def test_the_terminal_log_resets_once_per_run_not_once_per_job(tmp_path, monkeypatch):
    """A render job constructs its own `TerminalLog`; only the FIRST open of a process is the session boundary.

    Four jobs used to rotate the first job's stream out of the old two-generation buffer. The erasure is per run:
    the first construction wipes the previous session, and later jobs append to the run's own file.
    """
    from src.ui.render import terminal_log as module

    monkeypatch.setattr(module, "_RESET", set())
    path = tmp_path / "logs-terminal.txt"
    _write(path, "old session\n")

    first = module.TerminalLog(path)
    first.write("job 1 more\n")
    first.close()

    assert "old session" not in path.read_text(encoding="utf-8"), "the previous run survived the reset"
    assert "job 1 more" in path.read_text(encoding="utf-8")
    assert not (tmp_path / "logs-terminal.txt.prev").exists(), "the old generation is erased, not kept"

    second = module.TerminalLog(path)
    second.write("job 2\n")
    second.close()

    text = path.read_text(encoding="utf-8")
    assert "job 1 more" in text, "the first job's stream must survive the second job's construction"
    assert "job 2" in text
