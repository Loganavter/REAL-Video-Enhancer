"""Which RHI backend the preview pane asks for, and what it does when that API is not there.

The question has an order and a price: an explicit request is PROBED (OpenGL needs a 3.3 core context - the baked
`.qsb` set is GLSL 330 / 300 es), a rejected one falls down the platform's ladder, and a machine with nothing usable
resolves to `null` so the host builds its raster pane instead of painting a dead one. A rejection of Vulkan is final
for the process, so a later widget must not ask for it again.

These are the resolver's own answers; the probes are stubbed, because a test host has no GPU to ask.
"""

from __future__ import annotations

import sys

import pytest

pytest.importorskip("PySide6")

from src.ui import rhi_surface  # noqa: E402


class _Store:
    """A QSettings stand-in: `value`/`setValue`/`sync` are all the resolver touches."""

    def __init__(self) -> None:
        self.values: dict[str, object] = {}
        self.synced = 0

    def value(self, key):
        return self.values.get(key)

    def setValue(self, key, value):  # noqa: N802 - QSettings spelling
        self.values[key] = value

    def sync(self) -> None:
        self.synced += 1


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    """No env, no remembered backend, no process-wide Vulkan rejection leaking between tests."""
    monkeypatch.delenv(rhi_surface.RHI_BACKEND_ENV, raising=False)
    monkeypatch.setattr(rhi_surface, "_vulkan_rejected_for_process", False, raising=False)
    yield


def _probes(monkeypatch, **answers) -> list[str]:
    """Stub every probe; unlisted APIs answer `None` ("nothing to ask"). Returns the names that were asked."""
    asked: list[str] = []

    def make(name):
        def probe():
            asked.append(name)
            return answers.get(name)
        return probe

    for name in ("opengl", "vulkan", "d3d11", "d3d12", "metal"):
        monkeypatch.setattr(rhi_surface, f"probe_{name}_available" if name != "opengl"
                            else "probe_opengl_usable_for_shaders", make(name))
    return asked


def test_default_on_a_linux_host_stays_with_qt_and_probes_nothing(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    asked = _probes(monkeypatch)

    assert rhi_surface.resolve_rhi_backend_with_fallback("default") == ("default", None)
    assert asked == [], "Qt's own choice was second-guessed by a probe that can only contradict it"


def test_an_explicit_backend_that_probes_usable_is_taken_as_is(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    asked = _probes(monkeypatch, vulkan=True)

    assert rhi_surface.resolve_rhi_backend_with_fallback("vulkan") == ("vulkan", None)
    assert asked == ["vulkan"], "a usable Vulkan should stop the ladder before OpenGL is asked"


def test_a_rejected_backend_falls_down_the_ladder_with_a_reason(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    _probes(monkeypatch, vulkan=False, opengl=True)

    effective, reason = rhi_surface.resolve_rhi_backend_with_fallback("vulkan")

    assert effective == "opengl"
    assert reason and "Vulkan unavailable" in reason and "falling back to opengl" in reason, reason
    assert rhi_surface.vulkan_rejected() is True, "a final Vulkan rejection must be remembered for the process"


def test_nothing_usable_resolves_to_null_and_names_what_the_machine_needs(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    _probes(monkeypatch, opengl=False)

    effective, reason = rhi_surface.resolve_rhi_backend_with_fallback("opengl")

    assert effective == "null", "a host with no usable API must say so instead of painting a dead pane"
    assert "No usable QRhi backend" in reason
    assert "OpenGL 3.3+" in reason, f"the notice does not name a requirement this OS can act on: {reason}"


def test_windows_auto_resolves_to_an_explicit_api_not_to_qt(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    _probes(monkeypatch, d3d11=False, opengl=True)

    effective, reason = rhi_surface.resolve_rhi_backend_with_fallback("default")

    assert effective == "opengl", "Qt's Windows auto choice can land on a legacy GL context without GLSL 330"
    assert "Direct3D 11 unavailable" in reason


def test_a_persisted_backend_is_read_back_and_an_unknown_name_is_ignored(monkeypatch):
    store = _Store()

    rhi_surface.persist_rhi_backend("opengl", store)
    assert rhi_surface.read_persisted_backend(store) == "opengl"
    assert store.synced == 1, "a remembered backend must be flushed, or the next launch does not see it"

    rhi_surface.persist_rhi_backend("glide", store)
    assert rhi_surface.read_persisted_backend(store) == "opengl", "an unknown name must not become the remembered one"


def test_the_env_beats_the_remembered_backend(monkeypatch):
    store = _Store()
    rhi_surface.persist_rhi_backend("vulkan", store)
    monkeypatch.setattr(rhi_surface, "read_persisted_backend", lambda _store=None: rhi_surface._settings_store(store)
                        .value(rhi_surface.RHI_SETTINGS_KEY))
    assert rhi_surface.requested_backend() == "vulkan", "with no env, the remembered backend is the request"

    monkeypatch.setenv(rhi_surface.RHI_BACKEND_ENV, "opengl")
    assert rhi_surface.requested_backend() == "opengl", "an explicit experiment must win over the stored value"


def test_startup_resolution_states_the_answer_and_leaves_one_notice(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    _probes(monkeypatch, vulkan=False, opengl=True)
    store = _Store()

    effective, reason = rhi_surface.resolve_at_startup("vulkan", store)

    assert (effective, reason is not None) == ("opengl", True)
    assert rhi_surface.requested_backend() == "opengl", "the rest of the process must read the RESOLVED backend"
    assert store.values.get(rhi_surface.RHI_SETTINGS_KEY) == "opengl", "the launch that fell back remembers it"
    notice = rhi_surface.take_fallback_notice()
    assert notice is not None and (notice.requested, notice.effective, notice.kind) == ("vulkan", "opengl", "fallback")
    assert rhi_surface.take_fallback_notice() is None, "the notice is shown once, not on every read"


def test_configure_refuses_a_backend_this_process_rejected(monkeypatch):
    """After a final Vulkan rejection, a widget asking for Vulkan gets OpenGL - not a second dead pane."""
    class _Surface:
        def __init__(self) -> None:
            self.asked: list = []
            self.handlers: list = []

        class _Signal:
            def __init__(self, owner):
                self._owner = owner

            def connect(self, handler):
                self._owner.handlers.append(handler)

        @property
        def renderFailed(self):  # noqa: N802 - Qt spelling
            return self._Signal(self)

        def setApi(self, api):  # noqa: N802 - Qt spelling
            self.asked.append(api)

    monkeypatch.setattr(sys, "platform", "linux")
    _probes(monkeypatch, vulkan=False, opengl=True)
    rhi_surface.resolve_rhi_backend_with_fallback("vulkan")
    monkeypatch.setenv(rhi_surface.RHI_BACKEND_ENV, "vulkan")

    surface = _Surface()
    rhi_surface.configure_rhi_widget(surface)

    from PySide6.QtWidgets import QRhiWidget

    assert surface.asked == [QRhiWidget.Api.OpenGL], (
        "the widget asked for an API the process already rejected")
