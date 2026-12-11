"""The app's transient message (``NotificationOverlay`` -> a toolkit ``ToastManager`` toast) at the window's centre.

Owner (2026-12-02): *"тосты надо в центр сместить, шрифт покрупнее сделать"*. Two properties, both geometric/typographic
rather than stylistic, so both are asserted on the built toast instead of on a stylesheet (this module's rule stands:
the toolkit painter reads its tokens and nothing here writes QSS):

* **the toast is horizontally centred in its host window** - the stock manager places its stack at the anchor's
  top-left + a 10 px spacing, i.e. a corner notice, and it has no "centred" anchor to ask for;
* **the message is set at the app's body step, not the control step** - the toast applies ``apply_ui_font`` with no
  size override, so it inherits ``QApplication.font()``, which RVE pins to ``typography.CONTROL_PX`` (12 design px).
  The assertion is stated against the app's own table (``label_px(BODY_PT)``) so a future change to either step moves
  the test with it instead of leaving a stale literal.

Scale: the size is a DESIGN value - ``UiScale`` multiplies it exactly once at resolve time - so the same assertion is
run at 1.0 (16 px) and 1.5 (24 px), and the centre is re-measured at both.

Runs offscreen only; the fringing/paint of a real window is `LIVE-PROOF WANTED:` in `DONE.md`.
"""

from __future__ import annotations

import sys
import types

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

from PySide6.QtGui import QFontInfo  # noqa: E402

if "resources_rc" not in sys.modules:  # the app's icons are optional for a toast
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")

# The app's optional runtime imports (see the conftest stub; kept local so this file also runs alone).
if "cpuinfo" not in sys.modules:
    _cpuinfo = types.ModuleType("cpuinfo")
    _cpuinfo.get_cpu_info = lambda *a, **k: {"brand_raw": "unknown"}
    sys.modules["cpuinfo"] = _cpuinfo


@pytest.fixture()
def scale():
    """Set the interface factor for one test and restore the live one afterwards."""
    from sli_ui_toolkit.ui.managers.ui_scale import UiScale

    manager = UiScale.get_instance()
    before = manager.factor()

    def _set(factor: float) -> None:
        manager.set_factor(factor)

    try:
        yield _set
    finally:
        manager.set_factor(before)


def _settle(qapp, rounds: int = 6) -> None:
    for _ in range(rounds):
        qapp.processEvents()


def _host(qapp, width: int = 1001, height: int = 700):
    """A shown host window. An ODD width on purpose: a centred toast leaves a half pixel, which the ±1 px budget
    below is the whole point of."""
    from PySide6.QtWidgets import QWidget

    host = QWidget()
    host.resize(width, height)
    host.show()
    _settle(qapp)
    return host


def _overlay(host, message: str, timeout: int = 4000):
    from src.ui.dialogs.toolkit_dialogs import NotificationOverlay

    overlay = NotificationOverlay(message, host, timeout=timeout)
    return overlay


def _dx(toast, host) -> float:
    """Horizontal distance between the toast's centre and the host window's centre (px)."""
    return (toast.x() + toast.width() / 2) - host.width() / 2


# --- 1. the centre -------------------------------------------------------------------------------


@pytest.mark.parametrize("factor", [1.0, 1.5])
def test_a_toast_sits_on_the_window_s_horizontal_centre(qapp, scale, factor):
    """The toast's centre is the window's centre (within 1 px) at interface scale 1.0 and 1.5."""
    scale(factor)
    host = _host(qapp)
    try:
        overlay = _overlay(host, "Video is not loaded!")
        _settle(qapp)
        toast = overlay._toast()
        assert toast is not None, "the overlay must own a live toast"
        assert abs(_dx(toast, host)) <= 1.0, (
            f"toast centre {toast.x() + toast.width() / 2} vs window centre {host.width() / 2} at factor {factor}"
        )
        assert toast.x() >= 0, "a centred toast must not be pushed off the left edge"
        overlay.close()
        _settle(qapp)
    finally:
        host.close()
        host.deleteLater()
        _settle(qapp)


def test_a_second_toast_stacks_below_and_stays_centred(qapp, scale):
    """Two live toasts are both centred horizontally; the toolkit's vertical stack and 10 px spacing are kept."""
    scale(1.0)
    host = _host(qapp)
    try:
        first = _overlay(host, "Video is not loaded!")
        second = _overlay(host, "Please select at least one model!")
        _settle(qapp)
        a, b = first._toast(), second._toast()
        assert a is not None and b is not None
        for toast in (a, b):
            assert abs(_dx(toast, host)) <= 1.0, f"toast {toast.geometry()} is not centred in {host.width()} px"
        assert b.y() > a.y(), "the toolkit stacks a newer toast BELOW the older one"
        manager = first._manager
        assert b.y() == a.y() + a.height() + manager.spacing, "the stack's spacing belongs to the toolkit"
        first.close()
        second.close()
        _settle(qapp)
    finally:
        host.close()
        host.deleteLater()
        _settle(qapp)


def test_a_host_resize_re_centres_a_live_toast(qapp, scale):
    """The toast follows its host window's resize (the manager already repositions on Resize; the x must follow)."""
    scale(1.0)
    host = _host(qapp, width=1001)
    try:
        overlay = _overlay(host, "Video is not loaded!")
        _settle(qapp)
        host.resize(1401, 700)
        _settle(qapp)
        toast = overlay._toast()
        assert toast is not None
        assert abs(_dx(toast, host)) <= 1.0, "the toast was not re-centred after the window changed width"
        overlay.close()
        _settle(qapp)
    finally:
        host.close()
        host.deleteLater()
        _settle(qapp)


# --- 2. the type ----------------------------------------------------------------------------------


@pytest.mark.parametrize("factor", [1.0, 1.5])
def test_the_toast_message_is_set_at_the_app_s_body_step(qapp, scale, factor):
    """The painted message is the BODY step plus three points (``label_px(BODY_PT + 3)`` design px), not the control scale."""
    from sli_ui_toolkit.ui.managers.ui_scale import UiScale

    from src.ui.dialogs.toolkit_dialogs import toast_text_px
    from src.ui.text.typography import BODY_PT, CONTROL_PX, label_px

    scale(factor)
    expected = UiScale.get_instance().scaled_px(toast_text_px())
    # The owner's 2026-12-04 step: three points ABOVE the body ramp, so the pin names the extra, not the body size.
    assert toast_text_px() == label_px(BODY_PT + 3), "the toast's step is the body step plus three points"
    assert toast_text_px() > CONTROL_PX, "the owner asked for LARGER type than the control scale the app font pins"

    host = _host(qapp)
    try:
        overlay = _overlay(host, "Video is not loaded!")
        _settle(qapp)
        label = overlay.label
        assert label is not None
        assert QFontInfo(label.font()).pixelSize() == expected, (
            f"toast message is {QFontInfo(label.font()).pixelSize()} px at factor {factor}, expected {expected}"
        )
        # the larger face is the one that DREW: the toast's own height had to grow with the label's metrics
        toast = overlay._toast()
        assert toast is not None and toast.height() > label.fontMetrics().height()
        overlay.close()
        _settle(qapp)
    finally:
        host.close()
        host.deleteLater()
        _settle(qapp)


def test_the_body_size_survives_an_interface_scale_change(qapp, scale):
    """A live scale change re-applies the toolkit's typography; the manager's pass must land AFTER it."""
    from sli_ui_toolkit.ui.managers.ui_scale import UiScale

    from src.ui.dialogs.toolkit_dialogs import toast_text_px

    scale(1.0)
    host = _host(qapp)
    try:
        overlay = _overlay(host, "Video is not loaded!")
        _settle(qapp)
        scale(1.5)
        _settle(qapp)
        expected = UiScale.get_instance().scaled_px(toast_text_px())
        assert QFontInfo(overlay.label.font()).pixelSize() == expected, (
            "the toolkit's own typography pass reset the toast to the control size"
        )
        toast = overlay._toast()
        assert toast is not None and abs(_dx(toast, host)) <= 1.0
        overlay.close()
        _settle(qapp)
    finally:
        host.close()
        host.deleteLater()
        _settle(qapp)
