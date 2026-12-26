"""One frame at one moment, by ffmpeg's OWN seek: the press path for a long-GOP file.

Why this exists (measured 2026-12-03). A press on a paused pane asks the file decoder for one still, and the decoder
walks from the nearest KEYFRAME - cheap on a short GOP, seconds on a long one. The user's own 2880x2160 output has
keyframes at 0.08 / 5.09 / 6.55 / 8.43 / 15.77 / 20.44 s, so his presses at 4.7 / 13.3 / 14.8 s measured 2393 / 2564
/ 3232 ms. `ffmpeg -ss <t> -i <file> -frames:v 1` answers the same three moments in 580 / 607 / 748 ms on that file:
the demuxer's index plus all decoder threads, instead of one frame-threaded walk.

The picture comes back at the PANE's size (a 4K frame would be 24.9 MB of RGB for a 300 px pane) and the caller paints
it through the same sink every other file picture goes through, so the press still settles on its own moment.
"""

from __future__ import annotations

import subprocess

from PySide6.QtGui import QImage

#: Default cap for a fitted/poster still (row thumbnails, Fit view): a 4K frame would be 24.9 MB of RGB the fitted
#: pane only scales down. A zoomed pane passes its own cap so the still matches the native decoder frame's size.
CAP_PX = 960
#: A one-shot seek that takes longer than this is a broken file, not a slow one: the caller keeps its decoder walk.
TIMEOUT_S = 20.0


def _ffmpeg_path() -> str:
    # The app's configured binary, from the neutral constants module - not from the page class: the transport layer
    # used to read `ProcessTab.FFMPEG_PATH`, which made a pure seek helper depend on the widget package's module.
    from ...constants import FFMPEG_PATH

    return str(FFMPEG_PATH)


def frame_size(video_size, box, *, cap: int = CAP_PX) -> tuple[int, int]:
    """The picture's size for a one-shot decode: the pane's box, capped, aspect kept, never upscaled."""
    width, height = (int(video_size[0]), int(video_size[1])) if video_size else (0, 0)
    cap_w = max(2, min(int(cap), int(box[0] or cap)))
    cap_h = max(2, min(int(cap), int(box[1] or cap)))
    if width <= 0 or height <= 0:
        return cap_w, cap_h
    scale = min(cap_w / float(width), cap_h / float(height), 1.0)
    return max(2, int(round(width * scale))), max(2, int(round(height * scale)))


def decode_once(path: str, seconds: float, box, *, video_size=None, cap: int = CAP_PX,
                runner=None, ffmpeg: str | None = None) -> QImage | None:
    """Decode the frame at `seconds` with ffmpeg's own seek; `None` when the file or the seek answers nothing.

    `runner` is injectable so the size rule and the payload check can be tested without a 4K file.
    """
    if not path or seconds is None:
        return None
    width, height = frame_size(video_size, box, cap=cap)
    command = [ffmpeg or _ffmpeg_path(), "-v", "error", "-ss", f"{max(0.0, float(seconds)):.3f}",
               "-i", str(path), "-frames:v", "1",
               "-vf", f"scale={width}:{height}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    try:
        finished = (runner or subprocess.run)(
            command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=TIMEOUT_S)
    except Exception:
        return None
    raw = getattr(finished, "stdout", b"") or b""
    if len(raw) < width * height * 3:
        return None
    return QImage(raw[: width * height * 3], width, height, width * 3, QImage.Format.Format_RGB888).copy()
