"""The two rules around reading a video's metadata, kept free of Qt so they can be tested anywhere.

Both rules came from one traceback (owner, 2026-11-22):

    SettingsTab.updateFFMpegCommand -> VideoLoader.getData -> total_frames / fps -> ZeroDivisionError

* the settings page re-probes the input on every encoder change, and the field can hold the batch sentinel
  (`{ MULTIPLE_FILES }`), an empty string or a folder - the backend answers none of those, so `fps` came back as `0.0`;
* `getData()` divided by that `fps` without asking whether it was there.

Python-only on purpose: `src/constants.py` imports PySide6, so anything reachable from there cannot be exercised by the
portable harness interpreter.
"""

from __future__ import annotations

import os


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


def duration_seconds(total_frames: int, fps: float) -> float:
    """`frames / fps`, or ``0.0`` when the probe reported no frame rate.

    Zero fps means "the backend could not tell us", not "an infinitely short video": the division raised
    ZeroDivisionError through the settings page and, on the single-file path, through `loadVideo`.
    """
    try:
        frames = int(total_frames)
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
    measured 2026-12-09 on a 10-bit bt709 clip (`Untitled1.mov`, MediaInfo: bt709): 14 fps through the queue against
    25 fps with the flag off, frame 93.0 vs 40.1 ms, and a file whose HDR tags lied about its own pixels.

    `bit_depth` stays in the signature because the callers read it for the DELIVERY decision (10-bit output); this
    rule deliberately ignores it.
    """
    del bit_depth
    return str(auto_hdr) == "True" and bool(is_hdr)
