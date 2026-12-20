"""The backend's terminal stream is kept in its own file, verbatim, one session per file.

Why (measured 2026-11-25): the backend's records go to the Logs
tab, not to `log.txt` - a deliberate split, but it left no file to read after the window closed, and several
diagnoses in this session had to be reconstructed from telemetry alone.
"""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ui.render.terminal_log import TerminalLog  # noqa: E402


def test_the_stream_is_mirrored_verbatim_with_one_header(tmp_path):
    path = tmp_path / "logs-terminal.txt"
    writer = TerminalLog(path)
    writer.write("BACKEND: seek: displayed the frame at 8.105s (frame pts 8.136s)\n")
    writer.write("   spaces kept inside\n")
    writer.close()

    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("# backend stream "), "one header per run, so two streams are never mistaken"
    assert lines[1] == "BACKEND: seek: displayed the frame at 8.105s (frame pts 8.136s)"
    assert lines[2] == "   spaces kept inside", "only the trailing newline is trimmed - the reader wants what was printed"
    assert sum(1 for line in lines if line.startswith("# backend stream ")) == 1


def test_an_empty_job_does_not_push_the_previous_stream_out(tmp_path):
    """A render that never starts opens the log and writes nothing; it must cost nothing either.

    The reset happens once per PROCESS, so the second open is another job of the same run: nothing is erased, and the
    line stays where a reader looks for it.
    """
    path = tmp_path / "logs-terminal.txt"
    first = TerminalLog(path)
    first.write("run 1 line")
    first.close()

    unused = TerminalLog(path)      # opened, nothing written (a render that never started)
    unused.close()

    assert "run 1 line" in path.read_text(encoding="utf-8"), "the evidence is still in the run's file"


def test_a_new_run_erases_the_previous_stream(tmp_path, monkeypatch):
    """Two RUNS do not keep two generations: the second process erases the first run's stream.

    A test that simulates two runs resets the per-process state, which is what a process boundary does.
    """
    from src.ui.render import terminal_log as module

    path = tmp_path / "logs-terminal.txt"
    for index in (1, 2):
        monkeypatch.setattr(module, "_RESET", set())        # a new process = a new run
        writer = TerminalLog(path)
        writer.write(f"run {index} line")
        writer.close()

    text = path.read_text(encoding="utf-8")
    assert "run 2 line" in text
    assert "run 1 line" not in text, "the previous session's stream survived the reset"
    assert not (tmp_path / "logs-terminal.txt.prev").exists(), "no previous generation is kept"
