"""Compatibility shim: `video_scan` moved to `src.media.video_scan` (Qt-free exit).

Import from `src.media.video_scan`; this module only re-exports the former path's names.
"""

from ...media.video_scan import (
    VIDEO_EXTENSIONS as VIDEO_EXTENSIONS,
    probe_many as probe_many,
    video_files as video_files,
)

__all__ = [
    "VIDEO_EXTENSIONS",
    "video_files",
    "probe_many",
]
