"""One log per session: a new run erases the previous run's file.

Measured 2026-12-14: the app logs had grown into multi-session files - a 29 MB `preview-log.txt` beside a 33 MB
`preview-log.txt.1`, and `log.txt` with `.prev`/`.prev2` generations - so the session under investigation was buried
under runs nobody was reading. A log belongs to ONE session: `reset()` removes the active file and every generation the
old rotation policy left (`*.prev*`, `*.1`, ...), and the caller opens a fresh one. Within a process the callers keep
appending; only a session boundary resets.

Pure filesystem, no imports from the app: `src/Util.py` calls it at import time, and the terminal/preview writers call it
on their first open of a process. A path that cannot be removed is left alone - a read-only tree must not stop the app.
"""

from __future__ import annotations

import pathlib


def _generation_paths(source: pathlib.Path) -> list[pathlib.Path]:
    """``source`` and the files an older rotation left beside it: ``name.prev*`` and ``name.<digits>``."""
    siblings: list[pathlib.Path] = []
    try:
        candidates = source.parent.glob(source.name + ".*")
    except OSError:
        return [source]
    for candidate in candidates:
        suffix = candidate.name[len(source.name) + 1:]
        if suffix.startswith("prev") or suffix.isdigit():
            siblings.append(candidate)
    return [source, *sorted(siblings)]


def reset(path: str | pathlib.Path) -> list[pathlib.Path]:
    """Erase the previous session: remove ``path`` and its generations; return what was removed.

    A missing file is a no-op. Removing the ACTIVE file (not emptying it) means the caller's first open creates a new
    inode, so a writer that still holds the old handle cannot append yesterday's lines to today's file.
    """
    removed: list[pathlib.Path] = []
    for candidate in _generation_paths(pathlib.Path(path)):
        try:
            candidate.unlink()
        except FileNotFoundError:
            continue
        except OSError:
            continue
        removed.append(candidate)
    return removed
