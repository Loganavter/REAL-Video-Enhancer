"""The draw line's `half=` is a claim about the two pictures, and it must be derived from them.

(2026-11-27) after seeing the upscale vanish: "затерся, а апскейл справа больше не появлялся". The log for that
minute said `half=pair` on every compare paint - including two whose `result_fp` was `-`, i.e. paints with no right
half at all. The instrument asserted a pair it did not have, which is how a real defect reads as "nothing happened".
"""

from __future__ import annotations

import sys
import types

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage

if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")


@pytest.fixture()
def pane(qapp):
    from src.preview.widgets.video_preview import VideoPreviewSurface

    widget = VideoPreviewSurface()
    widget.resize(400, 300)
    yield widget
    widget.close()


@pytest.fixture()
def draws(monkeypatch):
    from src.preview.transport import telemetry

    captured: list[dict] = []

    def fake_event(kind, **fields):
        if kind == "draw":
            captured.append(fields)

    monkeypatch.setattr(telemetry, "event", fake_event)
    return captured


def _image(fill=Qt.GlobalColor.red) -> QImage:
    image = QImage(32, 32, QImage.Format.Format_RGBA8888)
    image.fill(fill)
    return image


def test_both_pictures_are_a_pair(pane, draws):
    pane.set_view_mode("sbs")
    pane._log_draw_two(_image(), _image(Qt.GlobalColor.blue), present=True)

    assert draws and draws[-1]["half"] == "pair"


def test_a_missing_result_is_named_as_such(pane, draws):
    pane.set_view_mode("sbs")
    # `present` is the CALLER's planes-aware verdict on the result half (see `_on_rhi_draw`), so "no result" is
    # `present=False` - a YUV result has no QImage and is still a picture.
    pane._log_draw_two(None, _image(), present=False)

    assert draws[-1]["half"] == "lone:source", "the line said 'pair' while the right half was missing"


def test_a_missing_original_is_named_as_such(pane, draws):
    pane.set_view_mode("sbs")
    pane._log_draw_two(_image(), None, present=True)

    assert draws[-1]["half"] == "lone:result"


def test_a_picture_with_no_committed_pair_is_named_held(pane, draws):
    """Entering a compare mode KEEPS the picture that was on screen while it waits for the first pair.

    Calling that retained picture "lone:result" reported a defect the user cannot see (the pane is still showing a
    whole picture, just not yet a pair of this mode) - and the blank alternative made "ни одного кадра нет"
    (2026-11-27). The line says `half=pair_held`, not the register's `held`.
    """
    pane.set_view_mode("sbs")
    pane._log_draw_two(_image(), _image(Qt.GlobalColor.blue), present=True, pair_held=True)

    assert draws and draws[-1]["half"] == "pair_held"


def test_fingerprints_are_cached_by_picture_identity_and_recompute_after_a_change(pane, draws, monkeypatch):
    """D2: logging the same picture twice reuses its fingerprint; mutating the QImage invalidates the cache."""
    from src.preview.widgets.video_preview import VideoPreviewSurface

    calls: list[int] = []
    pure = VideoPreviewSurface._fingerprint

    def counting(image):
        calls.append(image.cacheKey())
        return pure(image)

    monkeypatch.setattr(VideoPreviewSurface, "_fingerprint", staticmethod(counting))

    picture = _image(Qt.GlobalColor.red)
    expected = pure(picture)
    pane._log_draw(half="result", picture=picture)
    pane._log_draw(half="result", picture=picture)

    assert len(calls) == 1, f"the same picture was fingerprinted {len(calls)} times"
    assert draws[-1]["fp"] == expected, "caching must not change the emitted field"
    assert draws[0]["fp"] == draws[1]["fp"] == expected

    picture.fill(Qt.GlobalColor.blue)
    changed = pure(picture)
    pane._log_draw(half="result", picture=picture)
    assert len(calls) == 2, "a changed picture is a new identity and must be fingerprinted again"
    assert changed != expected
    assert draws[-1]["fp"] == changed


def test_the_two_half_draw_line_reuses_fingerprints_for_both_halves(pane, draws, monkeypatch):
    from src.preview.widgets.video_preview import VideoPreviewSurface

    calls: list[int] = []
    pure = VideoPreviewSurface._fingerprint

    def counting(image):
        calls.append(image.cacheKey())
        return pure(image)

    monkeypatch.setattr(VideoPreviewSurface, "_fingerprint", staticmethod(counting))

    pane.set_view_mode("sbs")
    result = _image(Qt.GlobalColor.red)
    original = _image(Qt.GlobalColor.blue)
    pane._log_draw_two(result, original, present=True)
    pane._log_draw_two(result, original, present=True)

    assert len(calls) == 2, f"two pictures logged twice were fingerprinted {len(calls)} times"
    assert draws[-1]["result_fp"] == pure(result)
    assert draws[-1]["original_fp"] == pure(original)
