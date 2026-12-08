"""Dump every thread's Python stack on SIGUSR1 - the only way to sample a hung window without ptrace.

The GUI thread froze after a render (owner, 2026-11-22) and there was no way to look inside it: `py-spy`/`gdb` need ptrace,
and this host runs `kernel.yama.ptrace_scope=1`, so nothing but a parent (root) may attach. A signal handler is allowed
from the same user, and `faulthandler` writes the stacks from *inside* the process.

    kill -USR1 <pid>          # dumps into <repo>/hang-stacks/hang-stack-<stamp>.txt and to the log
    cat hang-stacks/hang-stack-*.txt

Always installed: registering a handler costs nothing until the signal arrives, and a hang is exactly when a build has no
other instrument. The files live in a subdirectory next to the app's `log.txt`, NOT in the repo root: registering the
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

INSTALLED_ATTR = "_fault_stack_installed"

#: Where the dumps go: a subdirectory of the app's own directory, so the repo root is not littered with one file per
#: launch. It is created on demand.
DUMP_DIRNAME = "hang-stacks"


def dump_dir(directory: str | None = None) -> str:
    return os.path.join(directory or os.getcwd(), DUMP_DIRNAME)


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
    print(f"[stack] kill -USR1 {os.getpid()} dumps every thread's Python stack to {path}", flush=True)
    return path
