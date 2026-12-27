"""The two rules around reading a video's metadata, kept free of Qt so they can be tested anywhere.

Both rules came from one traceback (measured 2026-11-22):

    SettingsTab.updateFFMpegCommand -> VideoLoader.getData -> total_frames / fps -> ZeroDivisionError

* the settings page re-probes the input on every encoder change, and the field can hold the batch sentinel
  (`{ MULTIPLE_FILES }`), an empty string or a folder - the backend answers none of those, so `fps` came back as `0.0`;
* `getData()` divided by that `fps` without asking whether it was there.

Python-only on purpose: `src/constants.py` imports PySide6, so anything reachable from there cannot be exercised by the
portable harness interpreter. The one backend import below (`utils.pixel_depth`) is stdlib-only for the same reason.
"""

from __future__ import annotations

import os

#: The bit-depth rule itself lives in the backend tree, where the renderer's pipe decision reads it
#: (`backend/rve_backend/utils/video_info.py:get_bit_depth`); this module re-exports it so the app and the
#: backend answer the same depth for the same name. See `backend/rve_backend/utils/pixel_depth.py` for why
#: the direction is app -> backend and not the reverse.
from backend.rve_backend.utils.pixel_depth import source_bit_depth as _source_bit_depth


def is_probeable_input(path: str) -> bool:
    """True when `path` is something the backend can be asked about.

    A URL counts (the backend fetches it and `loadVideo` accepts one); the batch sentinel, an empty field, a bare
    separator and a folder do not.
    """
    text = (path or "").strip()
    if len(text) < 2 or "{" in text or "}" in text:
        return False
    if text.startswith(("http://", "https://")):
        return True
    return os.path.isfile(text)


def duration_seconds(total_frames: int, fps: float, fps_rational=None) -> float:
    """`frames / fps`, or ``0.0`` when the probe reported no frame rate.

    Zero fps means "the backend could not tell us", not "an infinitely short video": the division raised
    ZeroDivisionError through the settings page and, on the single-file path, through `loadVideo`.

    When the probe carries the rate's exact form (`24000/1001`) the division uses it - `frames x 1001 / 24000` - and
    the decimal is only the display value. Same rule as the backend's `MediaCount.seconds_from_frames`.
    """
    try:
        frames = int(total_frames)
    except (TypeError, ValueError):
        return 0.0
    if fps_rational:
        try:
            numerator, denominator = (int(part) for part in fps_rational)
        except (TypeError, ValueError):
            numerator = denominator = 0
        if numerator > 0 and denominator > 0:
            return frames * denominator / numerator
    try:
        rate = float(fps)
    except (TypeError, ValueError):
        return 0.0
    if not rate:
        return 0.0
    return frames / rate


def hdr_mode_wanted(auto_hdr: str, is_hdr, bit_depth) -> bool:
    """Whether a render takes the HDR pipeline: the SIGNAL decides it, never the bit depth.

    A 10-bit clip is not an HDR clip. Treating "more than 8 bits" as HDR made the backend describe the pipe as
    `bt2020nc` while the encoder was told `bt709`, so ffmpeg converted the matrix on the CPU for every frame -
    measured 2026-12-09 on a 10-bit bt709 clip (`clip1.mov`, MediaInfo: bt709): 14 fps through the queue against
    25 fps with the flag off, frame 93.0 vs 40.1 ms, and a file whose HDR tags lied about its own pixels.

    `bit_depth` stays in the signature because the callers read it for the DELIVERY decision (10-bit output); this
    rule deliberately ignores it.

    The `is_hdr` argument must be the transfer/primaries SIGNAL, not a substring search over the probe text:
    `is_hdr_signal()` below is what a caller that has the tags should pass.
    """
    del bit_depth
    return str(auto_hdr) == "True" and bool(is_hdr)


#: The two transfer functions a consumer display cannot show without tone mapping. Everything else (`bt709`,
#: `bt2020-10`, `smpte170m`, `iec61966-2-1`) is SDR, however many bits the samples take.
from backend.rve_backend.utils.color_signal import HDR_TRANSFERS, is_hdr_signal  # noqa: E402,F401  (one definition)



#: The delivery depth, re-exported rather than re-implemented: `backend/rve_backend/utils/pixel_depth.py`
#: holds the ONE rule and the renderer's pipe decision answers through the same function
#: (`backend/rve_backend/utils/video_info.py:get_bit_depth`). The direction is app -> backend because the
#: backend runs with `backend/` as `src` and cannot import this tree (see the module docstring
#: there). One file must not be 8-bit in the pipe and 10-bit on the card (measured 2026-12-09:
#: `p010le`, `yuv420p12le` and `rgb48le` all read 8 through the old `"p10le" in text` test).
source_bit_depth = _source_bit_depth


__all__ = [
    "HDR_TRANSFERS",
    "duration_seconds",
    "hdr_mode_wanted",
    "is_hdr_signal",
    "is_probeable_input",
    "source_bit_depth",
]
