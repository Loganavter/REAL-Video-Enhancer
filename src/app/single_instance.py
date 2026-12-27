"""One running RVE instance, with explicit escape hatches.

The old `QLockFile` block in `REAL-Video-Enhancer.py::main` was commented out, so every double-click / launcher
start opened another full window on the same settings/render state. The lock is back as one small helper:
`acquire()` takes a per-user `QLockFile` in the temp directory, `alternative_allowed()` names the two documented ways
to bypass it - the launch key `--allow-multiple` (alias `--unlock`, the historical spelling) or the environment
variable `RVE_ALLOW_MULTIPLE=1` - and headless test sessions (`QT_QPA_PLATFORM=offscreen|minimal`) skip the guard so
the test suite and probes never collide with a live desktop window. The lock object must stay referenced for the
lifetime of the process; `main()` unlocks it before its hard exit.
"""

from __future__ import annotations

import getpass
import os
import re
import sys

from PySide6.QtCore import QDir, QLockFile

ALLOW_FLAGS = ("--allow-multiple", "--unlock")
ENV_VAR = "RVE_ALLOW_MULTIPLE"
HEADLESS_PLATFORMS = ("offscreen", "minimal")


def _truthy(value) -> bool:
    return str(value or "").strip().lower() in ("1", "true", "yes", "on")


def alternative_allowed(argv=None, env=None) -> bool:
    """True when the launch explicitly asks for another instance (`--allow-multiple`/`--unlock` or env override)."""
    args = sys.argv[1:] if argv is None else list(argv)
    environ = os.environ if env is None else env
    if any(flag in args for flag in ALLOW_FLAGS):
        return True
    return _truthy(environ.get(ENV_VAR, ""))


def headless_session(env=None) -> bool:
    """Test/offscreen platforms must not fight a live desktop instance for the lock."""
    environ = os.environ if env is None else env
    return str(environ.get("QT_QPA_PLATFORM", "")).strip().lower() in HEADLESS_PLATFORMS


def lock_path() -> str:
    """Per-user lock file in the OS temp directory (two Linux users in /tmp must not block each other)."""
    user = re.sub(r"[^A-Za-z0-9_.-]", "_", getpass.getuser() or "user") or "user"
    return QDir.tempPath() + f"/REAL-Video-Enhancer-{user}.lock"


def acquire(path: str | None = None) -> QLockFile | None:
    """Lock the instance file; return the held `QLockFile`, or None when another RVE instance owns it."""
    lock = QLockFile(str(path) if path else lock_path())
    if lock.tryLock(100):
        return lock
    return None
