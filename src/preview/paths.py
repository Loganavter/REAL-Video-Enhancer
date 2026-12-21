"""Path identity, resolved once per spelling.

The preview asks "are these two spellings one file?" dozens of times per rendered frame: the owner decision's
queue-live-job check (`inputs_of`), the queue pane's shows-result identity, the row-status lookup and the frame path
key all compare inputs, outputs and playback paths. `os.path.realpath` walks every path component with `lstat` and
resolves symlinks on each call; on the Shinda NTFS/FUSE inputs a single `lstat` costs tens of microseconds, so the
per-frame re-resolution saturated the GUI thread (measured 2026-12-21 on an SBS playback: 232 `lstat` calls per
result frame, 46 112 `realpath` calls in `inputs_of` alone over one session, paints coalesced to ~5/s and the 33 ms
tick starved for up to 2 s).

A spelling resolves to the same path for as long as no symlink on it is retargeted, so the map is memoised per
process and bounded. `same_file` is the one comparison; `resolved` is the one resolution for a caller that keeps
the key. A missing path still resolves the way `os.path.realpath` answers it (the normalised absolute path), which is
what every identity comparison here has always used.
"""

from __future__ import annotations

import os
from functools import lru_cache

__all__ = ["forget", "resolved", "same_file"]

#: How many distinct spellings are remembered. The page compares a handful of files (job input, job output, queue
#: item, playback path); a few hundred leaves room for a long queue without letting the map grow with path churn.
_CAPACITY = 512


@lru_cache(maxsize=_CAPACITY)
def _resolve(text: str) -> str:
    try:
        return os.path.realpath(text)
    except Exception:
        return text


def resolved(path) -> str:
    """`os.path.realpath` of `path`, memoised; `""` for a missing path, the raw text when resolution fails."""
    text = str(path or "")
    if not text:
        return ""
    return _resolve(text)


def same_file(first, second) -> bool:
    """Whether two spellings name one file (`realpath` equality); both empty is False."""
    left = resolved(first)
    right = resolved(second)
    return bool(left) and left == right


def forget() -> None:
    """Drop the memoised resolutions (a test's temp dirs, or a host that retargeted a symlink mid-session)."""
    _resolve.cache_clear()
