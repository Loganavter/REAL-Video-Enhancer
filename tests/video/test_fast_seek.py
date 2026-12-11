"""The one-shot seek's own arithmetic: which size the picture comes back at, and what a short payload means.

`ffmpeg -ss <t> -i <file> -frames:v 1` is the press path for a long GOP (see `src/preview/transport/fast_seek.py`). The size
rule is the poster's: the pane's box, capped, aspect kept, never upscaled - a 4K frame is 24.9 MB of RGB the pane
would throw away.
"""

from __future__ import annotations

import pytest

pytest.importorskip("PySide6")

from src.preview.transport import fast_seek


def test_the_picture_has_the_panes_aspect_inside_the_cap():
    width, height = fast_seek.frame_size((2880, 2160), (302, 636))
    assert width == 302, (width, height)
    assert height == pytest.approx(round(2160 * (302 / 2880)))


def test_a_smaller_source_is_never_upscaled():
    assert fast_seek.frame_size((200, 150), (302, 636)) == (200, 150)


def test_an_unknown_source_size_falls_back_to_the_box():
    assert fast_seek.frame_size(None, (400, 300)) == (400, 300)
    assert fast_seek.frame_size((0, 0), (400, 300)) == (400, 300)


def test_the_cap_bounds_a_box_that_is_larger_than_it():
    width, height = fast_seek.frame_size((4000, 4000), (2000, 2000), cap=960)
    assert (width, height) == (960, 960)


def test_a_short_payload_is_a_miss_not_a_picture():
    class _Done:
        stdout = b"\x00" * 10

    assert fast_seek.decode_once("/x.mkv", 1.0, (100, 100), runner=lambda *a, **k: _Done()) is None


def test_a_runner_that_raises_is_a_miss():
    def boom(*_a, **_k):
        raise OSError("no ffmpeg")

    assert fast_seek.decode_once("/x.mkv", 1.0, (100, 100), runner=boom) is None


def test_a_good_payload_comes_back_as_an_rgb_picture_of_the_asked_size():
    width, height = 8, 6

    class _Done:
        stdout = bytes([7]) * (width * height * 3)

    image = fast_seek.decode_once("/x.mkv", 1.0, (width, height), video_size=(width, height),
                                  runner=lambda *a, **k: _Done())
    assert image is not None and (image.width(), image.height()) == (width, height)
