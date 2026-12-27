"""The one HDR rule: a transfer function, not a substring.

Measured 2026-12-09: `FFMpegInfoWrapper.is_hdr` searched the ffmpeg text for `bt2020` and called a
bt2020 clip with an SDR transfer (`bt2020-10`) HDR, while `src/video_probe.is_hdr_signal` and
`backend/rve_backend/io/ffmpeg_write.is_hdr_signal` each stated the correct pair test. `getCurrentRenderOptions`
consumed the substring, so that clip ran the HDR pipeline while the facts card - which reads the
transfer - said SDR.

This module is the single definition. Both the backend and the app import it; nothing restates it.
"""
from __future__ import annotations

#: The two transfer functions a consumer display cannot show without tone mapping. Everything else
#: (`bt709`, `bt2020-10`, `smpte170m`, `iec61966-2-1`) is SDR, however many bits the samples take.
HDR_TRANSFERS = ("smpte2084", "arib-std-b67")


def is_hdr_signal(color_transfer, color_primaries) -> bool:
    """PQ (`smpte2084`) or HLG (`arib-std-b67`) with bt2020 primaries - the only declaration that means HDR."""
    transfer = str(color_transfer or "").strip().lower()
    primaries = str(color_primaries or "").strip().lower()
    return transfer in HDR_TRANSFERS and primaries.startswith("bt2020")
