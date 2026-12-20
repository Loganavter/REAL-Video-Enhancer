"""The RHI pane names its failure ONCE and stands down instead of repainting without an RHI.

`renderFailed` is emitted per PAINT attempt, so a host with no usable RHI printed the same sentence for a whole
session while `QRhiWidget: No QRhi` alternated with it (measured 2026-12-08). The honest answers are "say it once,
with the remediation" and "stop asking" - which means hiding the widget, the one state in which Qt does not paint it.
"""

from __future__ import annotations

import sys
import types

import pytest

pytest.importorskip("PySide6")

if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")


class _Surface:
    """The two things `configure_rhi_widget` touches: a signal to connect and a hide."""

    def __init__(self):
        self.handlers = []
        self.hidden = False

    class _Signal:
        def __init__(self, owner):
            self._owner = owner

        def connect(self, handler):
            self._owner.handlers.append(handler)

    @property
    def renderFailed(self):  # noqa: N802 - the Qt spelling the module connects to
        return self._Signal(self)

    def setApi(self, _api):  # noqa: N802 - Qt spelling
        pass

    def hide(self):
        self.hidden = True

    def emit(self, times: int) -> None:
        for _ in range(times):
            for handler in list(self.handlers):
                handler()


def test_the_failure_is_named_once_and_the_host_is_asked_to_stand_down(qapp, capsys):
    from src.ui.render import rhi_surface

    surface = _Surface()
    rhi_surface.configure_rhi_widget(surface)
    surface.emit(rhi_surface.RHI_STANDDOWN_FAILURES * 3)

    out = capsys.readouterr().out
    named = [line for line in out.splitlines() if "renderFailed" in line]
    stood = [line for line in out.splitlines() if "may stand the pane down" in line]
    assert len(named) == 1, f"the failure was named {len(named)} times:\n{out}"
    assert rhi_surface.RHI_BACKEND_ENV in named[0], "the one line must carry the remediation"
    assert len(stood) == 1, f"the stand-down request was reported {len(stood)} times:\n{out}"
    assert surface.rhi_standdown_requested(), "after the threshold the surface must ASK to be stood down"
    assert not surface.hidden, "the SURFACE does not hide itself - the host with a fallback decides"


def test_a_pane_below_the_threshold_keeps_trying(qapp, capsys):
    from src.ui.render import rhi_surface

    surface = _Surface()
    rhi_surface.configure_rhi_widget(surface)
    surface.emit(rhi_surface.RHI_STANDDOWN_FAILURES - 1)

    out = capsys.readouterr().out
    assert "may stand the pane down" not in out
    assert not surface.rhi_standdown_requested(), "one or two failures are not enough to ask for a stand-down"
