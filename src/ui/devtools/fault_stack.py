"""Dump every thread's Python stack on SIGUSR1 - the only way to sample a hung window without ptrace.

The GUI thread froze after a render (measured 2026-11-22) and there was no way to look inside it: `py-spy`/`gdb` need ptrace,
and this host runs `kernel.yama.ptrace_scope=1`, so nothing but a parent (root) may attach. A signal handler is allowed
from the same user, and `faulthandler` writes the stacks from *inside* the process.

    kill -USR1 <pid>          # dumps into <cache_root>/logs/fault-stack/hang-stack-<stamp>.txt and to the log
    cat <cache_root>/logs/fault-stack/hang-stack-*.txt

Always installed: registering a handler costs nothing until the signal arrives, and a hang is exactly when a build has no
other instrument. The files live in a subdirectory of the service logs dir, NOT in the repo root: registering the
handler opens its file, so a launch that never hangs leaves an EMPTY file, and one empty file per launch turned the
repo root into a list that looked like seven hangs (measured 2026-12-08: seven 0-byte files, all from one 2026-11-22
session, while nothing in the tree installed the handler at all). An empty file carries no information, so `install`
removes the empty ones it finds and names the real dump by its stamp.
"""

from __future__ import annotations

import faulthandler
import os
import signal
import sys
import time

from ... import app_paths

INSTALLED_ATTR = "_fault_stack_installed"

#: Where the dumps go under `logs/` (or under an explicit `directory` override). Created on demand.
DUMP_DIRNAME = "fault-stack"


def _is_app_root(directory: str) -> bool:
    """The entry points pass the app root or cwd; those are legacy placeholders, not dump locations."""
    roots = {os.path.abspath(os.getcwd())}
    if sys.argv and sys.argv[0]:
        roots.add(os.path.dirname(os.path.abspath(sys.argv[0])))
    return os.path.abspath(directory) in roots


def dump_dir(directory: str | None = None) -> str:
    if directory is None or _is_app_root(directory):
        return app_paths.fault_stack_dir()
    return os.path.join(directory, DUMP_DIRNAME)


def stack_path(directory: str | None = None) -> str:
    return os.path.join(dump_dir(directory), f"hang-stack-{time.strftime('%Y%m%d-%H%M%S')}.txt")


def prune_empty(directory: str | None = None) -> list[str]:
    """Remove the dumps of runs that never received the signal. An empty file is not evidence of a hang."""
    removed: list[str] = []
    root = dump_dir(directory)
    try:
        names = os.listdir(root)
    except OSError:
        return removed
    for name in names:
        if not (name.startswith("hang-stack-") and name.endswith(".txt")):
            continue
        path = os.path.join(root, name)
        try:
            if os.path.isfile(path) and os.path.getsize(path) == 0:
                os.remove(path)
                removed.append(path)
        except OSError:
            continue
    return removed


def install(directory: str | None = None) -> str | None:
    """Register the SIGUSR1 dump; returns the file it will write (``None`` when the signal is unavailable)."""
    if getattr(sys, INSTALLED_ATTR, False):
        return None
    if not hasattr(signal, "SIGUSR1"):
        return None
    root = dump_dir(directory)
    try:
        os.makedirs(root, exist_ok=True)
    except OSError:
        return None
    prune_empty(directory)
    path = stack_path(directory)
    try:
        handle = open(path, "a", buffering=1, encoding="utf-8")  # noqa: SIM115 - kept open by faulthandler
    except OSError:
        return None
    faulthandler.register(signal.SIGUSR1, file=handle, all_threads=True, chain=False)
    setattr(sys, INSTALLED_ATTR, True)
    return path
