"""The PTS-gap verdict must work with the bundled ffmpeg alone (Windows ships no ffprobe).

Windows installs have only `bin/ffmpeg.exe`; `MediaCount.source_has_pts_gaps` used to return None when
ffprobe was absent. The render loop then treated every source as possibly gapped and copied the held
12.44 MB payload on every frame (~3 ms/frame in `tail after pack`). The ffmpeg-only fallback reads packet
pts from ffmpeg's framecrc muxer (`-c copy`, no decode), so a gap-free source answers False on Windows
just as ffprobe answers False on Linux.
"""

from __future__ import annotations

import os
import shutil
import subprocess

import pytest

from backend.rve_backend.utils import MediaCount as mc

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FFMPEG = shutil.which("ffmpeg") or os.path.join(ROOT, "bin", "ffmpeg")

pytestmark = pytest.mark.skipif(not os.path.exists(FFMPEG), reason="no ffmpeg binary on this host")


def _ffmpeg(*args: str) -> None:
    subprocess.run([FFMPEG, "-v", "error", *args], check=True)


def _clip(path: str, frames: int = 10, fps: int = 10) -> None:
    _ffmpeg("-f", "lavfi", "-i", f"testsrc2=size=64x64:rate={fps}:duration={frames / fps}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-y", path)


def _gap_clip(tmp_path) -> str:
    source = str(tmp_path / "slots.mp4")
    gap = str(tmp_path / "gap.mkv")
    _clip(source, frames=10)
    _ffmpeg("-i", source, "-vf", "select='not(eq(n,5))'", "-fps_mode", "passthrough",
            "-c:v", "libx264", "-y", gap)
    return gap


def test_without_ffprobe_framecrc_still_answers_gap_free_and_gapped(tmp_path, monkeypatch):
    monkeypatch.setattr(mc, "ffprobe_path", lambda *_args: None)
    source = str(tmp_path / "slots.mp4")
    _clip(source, frames=10)
    gap = _gap_clip(tmp_path)

    assert mc.source_has_pts_gaps(FFMPEG, source) is False, (
        "without ffprobe the bundled ffmpeg's framecrc packets must answer 'no gaps' for a uniform clip"
    )
    assert mc.source_has_pts_gaps(FFMPEG, gap) is True, (
        "the dropped packet leaves a >1.5x step that the ffmpeg-only fallback must still see"
    )


def test_the_fallback_returns_none_when_ffmpeg_cannot_read_the_file(tmp_path, monkeypatch):
    monkeypatch.setattr(mc, "ffprobe_path", lambda *_args: None)
    assert mc.source_has_pts_gaps(FFMPEG, str(tmp_path / "missing.mov")) is None
