"""The hang instrument: a stack dump on SIGUSR1, and no litter from launches that never hang.

Measured 2026-12-08: seven 0-byte `hang-stack-<stamp>.txt` in the app's root, every one of them from ONE session
(2026-11-22), while nothing in the tree installed the handler - the files were an install that never existed, and the
instrument a hang needs was not there at all. The properties that matter:

* a real signal writes a real stack (both the asking thread and the others);
* a launch that never hangs leaves nothing behind (the empty file of a previous run is removed on the next install);
* installing twice in one process is a no-op;
* the dumps live in `hang-stacks/`, not in the repo root.
"""

from __future__ import annotations

import os
import signal
import sys

import pytest

#: The instrument IS a `SIGUSR1` handler (`faulthandler.register(signal.SIGUSR1, ...)`), and `fault_stack.install`
#: answers `None` where the signal does not exist. A platform without it has nothing to install, fire or prune, so the
#: rows below cannot hold there. Restored by: a platform that defines `signal.SIGUSR1` (POSIX).
needs_sigusr1 = pytest.mark.skipif(
    not hasattr(signal, "SIGUSR1"),
    reason="the hang instrument registers a SIGUSR1 handler through faulthandler; this platform has no SIGUSR1, so "
           "there is no dump to take. Run on a POSIX platform (or one that defines signal.SIGUSR1).",
)


def _fresh(tmp_path):
    from src.ui.devtools import fault_stack

    # the module keeps its "installed" flag on `sys`; clear it so a second test can install again
    if hasattr(sys, fault_stack.INSTALLED_ATTR):
        delattr(sys, fault_stack.INSTALLED_ATTR)
    return fault_stack


@needs_sigusr1
def test_a_real_signal_writes_the_threads_stacks(tmp_path):
    fault_stack = _fresh(tmp_path)
    path = fault_stack.install(str(tmp_path))
    assert path is not None, "the handler must install where SIGUSR1 exists"
    assert os.path.basename(os.path.dirname(path)) == fault_stack.DUMP_DIRNAME, (
        f"the dump must live in {fault_stack.DUMP_DIRNAME}/, not the repo root: {path}")
    assert os.path.getsize(path) == 0, "nothing is written until the signal arrives"

    os.kill(os.getpid(), signal.SIGUSR1)      # the documented trigger

    text = open(path, encoding="utf-8", errors="replace").read()
    assert text.strip(), "the signal wrote nothing: the instrument a hang needs is blind"
    assert "Thread 0x" in text or "Current thread" in text, f"not a faulthandler dump: {text[:200]!r}"


@needs_sigusr1
def test_a_launch_that_never_hangs_leaves_nothing_behind(tmp_path):
    fault_stack = _fresh(tmp_path)
    root = tmp_path / fault_stack.DUMP_DIRNAME
    root.mkdir()
    stale = root / "hang-stack-19990101-000000.txt"
    stale.write_text("", encoding="utf-8")            # a previous launch that never received the signal
    kept = root / "hang-stack-19990101-000001.txt"
    kept.write_text("Thread 0x0000 (most recent call first):\n  ...\n", encoding="utf-8")

    fault_stack.install(str(tmp_path))

    assert not stale.exists(), "an empty dump from an earlier launch survived"
    assert kept.exists(), "a real dump from an earlier launch was deleted"


@needs_sigusr1
def test_installing_twice_is_a_no_op(tmp_path):
    fault_stack = _fresh(tmp_path)
    first = fault_stack.install(str(tmp_path))
    second = fault_stack.install(str(tmp_path))
    assert first is not None and second is None, "a second install would open a second file for one process"


@needs_sigusr1
def test_the_dump_directory_is_created_on_demand(tmp_path):
    fault_stack = _fresh(tmp_path)
    assert not (tmp_path / fault_stack.DUMP_DIRNAME).exists()
    fault_stack.install(str(tmp_path))
    assert (tmp_path / fault_stack.DUMP_DIRNAME).is_dir()
