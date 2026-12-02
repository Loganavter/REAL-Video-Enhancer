"""An empty pane promises nothing: no pan, no hand cursor, no request for an original it cannot show.

Owner, 2026-11-26: "при пустом экране можно зажать пустое место и курсор реально сменится - это неверно". The compare
press armed a pan and set `ClosedHandCursor` regardless of whether the pane held a picture, and `pan_by` then clamped
to zero - a gesture that claims something the pane cannot do, the same class as the checked ring on an empty pane.

The other half is equally important: with a picture, the gesture is unchanged - compare modes still pan on LMB, single
mode still asks for the original on LMB, and the middle button still pans everywhere.
"""

from __future__ import annotations

import sys
import types

import pytest
from PySide6.QtCore import QEvent, QPoint, Qt
from PySide6.QtGui import QImage
from PySide6.QtTest import QTest

if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")


@pytest.fixture()
def pane(qapp):
    from src.ui.widgets.video_preview import VideoPreviewSurface

    widget = VideoPreviewSurface()
    widget.resize(400, 300)
    widget.show()
    yield widget
    widget.close()


def _picture(widget) -> None:
    image = QImage(64, 64, QImage.Format.Format_RGBA8888)
    image.fill(Qt.GlobalColor.red)
    widget.set_frame(image, index=1, media_time=0.0, generation=1)


def test_a_source_for_the_moment_on_screen_survives_a_generation_bump(pane):
    """The pane's own MOMENT is the source identity; the generation token guards only an UNNAMED result.

    After a finished-file hand-over the pane still shows the same moment while the tab has minted new tokens; the
    LMB flash's answer then arrived with an older token and was refused, so the flash painted nothing (owner,
    2026-12-02: "лог врёт - ничего не переключается"; probe: snap_gen=3, pane_gen=1).
    """
    from src.ui.preview.source_register import ResultPicture, SourcePicture

    result = QImage(64, 64, QImage.Format.Format_RGBA8888)
    result.fill(Qt.GlobalColor.red)
    pane.set_result(ResultPicture(moment=0.0, picture=result, generation=1))
    source = QImage(64, 64, QImage.Format.Format_RGBA8888)
    source.fill(Qt.GlobalColor.blue)

    pane.set_source(SourcePicture(moment=0.0, picture=source, origin="decoder", generation=3))
    assert pane._original is not None, "the flash's own answer was refused across the hand-over's generation bump"

    # Another moment in the new generation is still a gap: the moment check is not weakened.
    pane.set_source(SourcePicture(moment=0.5, picture=source, origin="decoder", generation=3))
    assert pane._original is None, "a source for another moment painted beside the result"


def test_an_unnamed_result_keeps_the_generation_guard(pane):
    """With no moment on screen there is nothing to match, so the generation still refuses a stranger's picture."""
    from src.ui.preview.source_register import SourcePicture

    source = QImage(64, 64, QImage.Format.Format_RGBA8888)
    source.fill(Qt.GlobalColor.blue)
    pane.set_source(SourcePicture(moment=0.0, picture=source, origin="decoder", generation=3))
    assert pane._original is None, "an unnamed pane accepted a source it cannot place"


def test_an_empty_compare_pane_arms_no_pan_and_shows_no_hand(pane):
    pane.set_view_mode("sbs")

    QTest.mousePress(pane, Qt.MouseButton.LeftButton, pos=QPoint(120, 120))
    QTest.mouseRelease(pane, Qt.MouseButton.LeftButton, pos=QPoint(120, 120))

    assert pane._panning is False, "an empty pane armed a pan it cannot perform"
    assert pane.cursor().shape() != Qt.CursorShape.ClosedHandCursor, "the cursor claimed a picture that is not there"


def test_a_lost_release_ends_the_hold_when_the_pointer_leaves(pane):
    """A hold that ends outside the pane gets no `mouseReleaseEvent`: the pointer leaving ends it instead.

    Measured 2026-12-02 (owner: "лог врёт - ничего не переключается"): the pane stayed on the original for ever, the
    transport read the source's duration (0:00.000) and every later press changed nothing visible. If the button is
    no longer down when the pointer leaves, the hold is over.
    """
    pane.set_view_mode("single")
    _picture(pane)
    QTest.mousePress(pane, Qt.MouseButton.LeftButton, pos=QPoint(120, 120))
    assert pane._showing_original is True
    source = QImage(64, 64, QImage.Format.Format_RGBA8888)
    source.fill(Qt.GlobalColor.blue)
    pane.set_original(source)
    assert pane.original_shown_time() is not None or pane._original is not None

    pane._mouse_held = lambda: False          # the release was lost: no button is down any more
    pane.leaveEvent(QEvent(QEvent.Type.Leave))

    assert pane._showing_original is False, "a lost release left the pane on the original for ever"
    assert pane._original is None, "the source half survived a hold whose button is gone"


def test_an_empty_single_pane_does_not_ask_for_an_original(pane):
    pane.set_view_mode("single")
    asked: list[float] = []
    pane.originalRequested.connect(asked.append)

    QTest.mousePress(pane, Qt.MouseButton.LeftButton, pos=QPoint(120, 120))
    QTest.mouseRelease(pane, Qt.MouseButton.LeftButton, pos=QPoint(120, 120))

    assert asked == [], "the pane asked the host to decode a frame for a picture it does not have"
    assert pane._showing_original is False


def test_the_middle_button_does_not_pan_an_empty_pane(pane):
    pane.set_view_mode("sbs")

    QTest.mousePress(pane, Qt.MouseButton.MiddleButton, pos=QPoint(120, 120))
    QTest.mouseRelease(pane, Qt.MouseButton.MiddleButton, pos=QPoint(120, 120))

    assert pane._panning is False


def test_a_picture_keeps_the_gesture(pane):
    pane.set_view_mode("sbs")
    _picture(pane)

    QTest.mousePress(pane, Qt.MouseButton.LeftButton, pos=QPoint(120, 120))

    assert pane._panning is True, "the compare gesture must be unchanged with a picture on screen"
    assert pane.cursor().shape() == Qt.CursorShape.ClosedHandCursor
    QTest.mouseRelease(pane, Qt.MouseButton.LeftButton, pos=QPoint(120, 120))
