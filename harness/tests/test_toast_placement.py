"""The transient toast sits in the middle of the window and reads three points above the body step.

Owner, 2026-12-04: "НУжно тосты переместить в центр экрана по высоте, а также текст сделать крупнее на 3".

Both are the host's own pass over the toolkit's toast: `_ToastManager` re-places the stack after the toolkit has laid
it out (the toolkit anchors a corner and exposes no "centred" anchor), and re-applies the message face after the
toolkit's typography pass. This test pins the two numbers - the block's vertical centre and `label_px(BODY_PT + 3)` -
on a real window, because a toast is geometry and type, not a flag.
"""

from __future__ import annotations

import sys
import types

import pytest

pytest.importorskip("PySide6")

if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")

from pathlib import Path  # noqa: E402

from PySide6.QtWidgets import QApplication, QMainWindow  # noqa: E402


def _toasts():
    """Import the app's module with the REPO ROOT first on the path.

    The suite's conftest puts `backend/` ahead of the root, so a bare `import src...` can resolve to
    `backend/src/constants.py` (which has no `CWD`) when this file is run on its own. Putting the root back in front for
    this one import keeps the module resolvable both in the full suite (where it is already imported) and alone.
    """
    root = str(Path(__file__).resolve().parents[2])
    if not sys.path or sys.path[0] != root:
        sys.path.insert(0, root)
    from src.ui.dialogs import toolkit_dialogs as module

    return module


@pytest.fixture
def window(qapp):
    host = QMainWindow()
    host.resize(640, 480)
    host.show()
    qapp.processEvents()
    yield host
    manager = getattr(host, "_rve_toast_manager", None)
    if manager is not None:
        for toast_id in list(getattr(manager, "_toasts", {})):
            try:
                manager.close_toast(toast_id)
            except Exception:
                pass
    host.close()


def test_the_message_is_three_points_above_the_body_step():
    td = _toasts()
    from src.ui.typography import BODY_PT, label_px

    assert td.TOAST_TEXT_EXTRA_PT == 3
    assert td.toast_text_px() == label_px(BODY_PT + 3)


def test_a_toast_is_centred_in_the_window_on_both_axes(qapp, window):
    td = _toasts()
    overlay = td.NotificationOverlay("Copied the command", parent=window, timeout=5000)
    qapp.processEvents()

    toast = overlay._toast()
    assert toast is not None, "the toast exists as soon as the overlay asks for one"
    toast.show()
    qapp.processEvents()

    manager = getattr(window, "_rve_toast_manager")
    manager._position_toasts()
    qapp.processEvents()

    centre_x = toast.x() + toast.width() / 2
    centre_y = toast.y() + toast.height() / 2
    assert abs(centre_x - window.width() / 2) <= 1.0, "horizontally centred (the 2026-12-02 rule)"
    assert abs(centre_y - window.height() / 2) <= 1.0, "the BLOCK is centred vertically (the 2026-12-04 ask)"
    overlay.close()


def test_two_toasts_centre_the_block_not_each_message(qapp, window):
    td = _toasts()
    first = td.NotificationOverlay("first message", parent=window, timeout=5000)
    second = td.NotificationOverlay("second message", parent=window, timeout=5000)
    qapp.processEvents()

    manager = getattr(window, "_rve_toast_manager")
    toasts = [t for t in manager._toasts.values() if td._toast_alive(t)]
    for toast in toasts:
        toast.show()
    manager._position_toasts()
    qapp.processEvents()

    assert len(toasts) == 2
    top = min(toast.y() for toast in toasts)
    bottom = max(toast.y() + toast.height() for toast in toasts)
    assert abs((top + bottom) / 2 - window.height() / 2) <= 1.0, "the stack's centre, not each toast's own"
    assert toasts[0].y() != toasts[1].y(), "the toolkit's spacing survives the centring"
    first.close()
    second.close()
