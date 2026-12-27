"""The RHI surface setup: which API the pane asks for, and what happens when it cannot be had.

Ported from the sibling app's `ui/canvas_infra/rhi/rhi_backend.py`, and kept in step with it because the failure modes are
the same ones. Three pieces:

* **`resolve_rhi_backend_with_fallback`** - pick an API for THIS process before any `QRhiWidget` exists: the requested
  one when it probes usable, else the platform's ladder (Windows `d3d11` -> `opengl`, macOS `metal` -> `opengl`,
  Linux `opengl`), else `null` so the host can say "this GPU cannot do it" instead of painting a dead pane. The
  probes are the real questions: OpenGL has to make a 3.3 CORE context (the `.qsb` bake set is GLSL 330 / 300 es -
  a 2.x context fails with "No GLSL shader code found"), Vulkan/D3D/Metal go through `QRhi.probe` where PySide binds
  the init-params type.
* **`install_rhi_primer`** - `QRhiWidget::ensureRhi()` takes its QRhi from the *top-level window's own backingstore*,
  which Qt promotes from `RasterSurface` to an RHI-capable surface lazily, on the first real use by a `QRhiWidget`
  descendant. On a real Wayland session that lazy promotion loses a race against the first widget's own first
  paint/resize: Qt prints **`QRhiWidget: No QRhi`** repeatedly, emits `renderFailed()`, and the widget's content can
  stick at a stale size across resizes (the sibling app measured exactly this; Telegram Desktop's `lib_ui`
  `GL::EnsureWindowRhi` fixes it the same way). The fix is a throwaway **shown** 1x1 `QRhiWidget` child of the
  top-level window, created as early as possible, so the promotion happens once, off the interaction path. It
  self-destructs on its first successful `initialize()`. Shown, not hidden: a hidden widget never gets paint events, so
  `ensureRhi()` would never run there - the earlier `hide()` version was a silent no-op.
* **`configure_rhi_widget`** - state the resolved backend on the widget, refuse an API this process already rejected,
  log `renderFailed` ONCE with the remediation, and hand the host a stand-down request instead of hiding itself.

    RVE_UI_RHI_BACKEND=default|opengl|vulkan|d3d11|d3d12|metal|null
    RVE_UI_RASTER_PREVIEW=1     force the raster pane (A/B)
    RVE_UI_RHI_AVAILABLE=0|1    answer the availability probe by hand

A resolved `null` is not a crash and not an empty pane: `gpu_preview_available()` is false there, and the process page
builds its raster pane instead (see `src/ui/pages/proc_page.py`).
"""

from __future__ import annotations

import contextlib
import logging
import os
import sys

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QRhiWidget, QWidget

logger = logging.getLogger("rve.rhi")

#: Which backend to ask for. `default` leaves Qt's platform choice alone.
RHI_BACKEND_ENV = "RVE_UI_RHI_BACKEND"
#: Where a successful resolution is remembered, so the next launch does not re-probe a broken API.
RHI_SETTINGS_APP = "RVE"
RHI_SETTINGS_ORG = "RVE"
RHI_SETTINGS_KEY = "rhi_backend"

_API_BY_NAME = {
    "default": None,
    "opengl": QRhiWidget.Api.OpenGL,
    "vulkan": QRhiWidget.Api.Vulkan,
    "d3d11": QRhiWidget.Api.Direct3D11,
    "d3d12": QRhiWidget.Api.Direct3D12,
    "metal": QRhiWidget.Api.Metal,
    "null": QRhiWidget.Api.Null,
}

#: Set when a Vulkan rejection is final for this process: later widgets must not `setApi(Vulkan)`.
_vulkan_rejected_for_process = False

#: Soft (requested API failed, another works) and hard (nothing usable) fallback notices.
RHI_NOTICE_FALLBACK = "fallback"
RHI_NOTICE_UNSUPPORTED = "unsupported"


class RhiFallbackNotice:
    """What a startup fallback has to tell the person: what was asked for, what runs, and why."""

    __slots__ = ("requested", "effective", "reason", "kind")

    def __init__(self, requested: str, effective: str, reason: str, kind: str = RHI_NOTICE_FALLBACK) -> None:
        self.requested = (requested or "default").strip().lower()
        self.effective = (effective or "default").strip().lower()
        self.reason = str(reason or "")
        kind = (kind or "").strip().lower()
        if kind not in (RHI_NOTICE_FALLBACK, RHI_NOTICE_UNSUPPORTED):
            kind = RHI_NOTICE_UNSUPPORTED if self.effective == "null" else RHI_NOTICE_FALLBACK
        self.kind = kind

    def __repr__(self) -> str:  # a readable line in a log
        return f"RhiFallbackNotice(requested={self.requested!r}, effective={self.effective!r}, kind={self.kind!r})"


_pending_notice: RhiFallbackNotice | None = None


def record_fallback_notice(requested: str, effective: str, reason: str, kind: str | None = None) -> RhiFallbackNotice:
    """Remember a fallback so the window can say it after it exists (a modal before the window is a black screen)."""
    global _pending_notice
    notice = RhiFallbackNotice(requested, effective, reason, kind or "")
    _pending_notice = notice
    logger.warning("RHI backend %s -> %s: %s", notice.requested, notice.effective, notice.reason)
    return notice


def take_fallback_notice() -> RhiFallbackNotice | None:
    """The pending notice, once (None when nothing fell back)."""
    global _pending_notice
    notice, _pending_notice = _pending_notice, None
    return notice


def requested_backend() -> str:
    """The backend the person asked for: the env var first, then the remembered choice, then `default`.

    The env var is the experiment switch and wins; the stored value is what the last successful resolution wrote, so a
    launch after a fallback starts on the API that worked instead of probing the broken one again.
    """
    name = (os.environ.get(RHI_BACKEND_ENV) or "").strip().lower()
    if name in _API_BY_NAME:
        return name
    stored = (read_persisted_backend() or "").strip().lower()
    if stored in _API_BY_NAME:
        return stored
    return "default"


# -- the capability probes ---------------------------------------------------------------------------


@contextlib.contextmanager
def _quiet_qt_vulkan_messages():
    """Silence Qt's own Vulkan qWarning storm while a probe is running - the probe's answer is the log line."""
    try:
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            yield
    except Exception:
        yield


def probe_opengl_usable_for_shaders() -> bool | None:
    """Whether OpenGL can run the baked `.qsb` shaders: a 3.3 CORE context, not just any context.

    A 2.x/legacy context answers `create()` happily and then fails the first pipeline with "No GLSL shader code
    found" - the bake set is GLSL 330 / 300 es only. `None` means this PySide build has no OpenGL symbols at all.
    """
    try:
        from PySide6.QtGui import QOpenGLContext, QSurfaceFormat
    except ImportError:
        return None
    try:
        fmt = QSurfaceFormat()
        fmt.setVersion(3, 3)
        fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
        fmt.setRenderableType(QSurfaceFormat.RenderableType.OpenGL)
        context = QOpenGLContext()
        context.setFormat(fmt)
        if not context.create():
            return False
        actual = context.format()
        major, minor = int(actual.majorVersion()), int(actual.minorVersion())
        if actual.renderableType() == QSurfaceFormat.RenderableType.OpenGLES:
            return (major, minor) >= (3, 0)
        return (major, minor) >= (3, 3)
    except Exception as error:
        logger.warning("OpenGL probe raised: %s", error)
        return False


def _probe_qrhi_with_init_params(impl, params_name: str) -> bool | None:
    """`QRhi.probe` when PySide binds the matching init-params type; `None` when it does not."""
    try:
        from PySide6 import QtGui
    except ImportError:
        return None
    params_cls = getattr(QtGui, params_name, None)
    if params_cls is None:
        return None
    try:
        from PySide6.QtGui import QRhi

        return bool(QRhi.probe(impl, params_cls()))
    except Exception as error:
        logger.warning("QRhi.probe(%s) failed: %s", impl, error)
        return False


def probe_vulkan_available() -> bool | None:
    """Whether Qt can create the Vulkan instance QRhi needs; `None` when this PySide build cannot say."""
    try:
        from PySide6.QtGui import QRhi
    except ImportError:
        return None
    probed = _probe_qrhi_with_init_params(QRhi.Implementation.Vulkan, "QRhiVulkanInitParams")
    if probed is not None:
        return probed
    try:
        from PySide6.QtGui import QVulkanInstance
    except ImportError:
        return None
    with _quiet_qt_vulkan_messages():
        try:
            instance = QVulkanInstance()
            return bool(instance.create())
        except Exception as error:
            logger.warning("QVulkanInstance.create failed: %s", error)
            return False


def _windows_d3d11_create_device_ok() -> bool:
    """Create a D3D11 device at feature level 11_0 (what QRhi and HLSL 5.0 need)."""
    import ctypes

    try:
        d3d11 = ctypes.WinDLL("d3d11.dll")  # type: ignore[attr-defined]
    except OSError as error:
        logger.warning("d3d11.dll unavailable: %s", error)
        return False
    levels = (ctypes.c_int * 1)(0xB000)  # D3D_FEATURE_LEVEL_11_0
    device, context, out_level = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_int()
    create = d3d11.D3D11CreateDevice
    create.restype = ctypes.c_long
    hr = int(create(None, 1, None, 0, levels, 1, 7,
                    ctypes.byref(device), ctypes.byref(out_level), ctypes.byref(context)))
    if hr < 0 or not device:
        logger.warning("D3D11CreateDevice failed hr=0x%08x (need Feature Level 11_0)", hr & 0xFFFFFFFF)
        return False
    return True


def probe_d3d11_available() -> bool | None:
    """Whether Direct3D 11 (feature level 11_0+) can start. Non-Windows is a plain `False`."""
    if not sys.platform.startswith("win"):
        return False
    try:
        from PySide6.QtGui import QRhi
    except ImportError:
        return None
    probed = _probe_qrhi_with_init_params(QRhi.Implementation.D3D11, "QRhiD3D11InitParams")
    if probed is not None:
        return probed
    try:
        return _windows_d3d11_create_device_ok()
    except Exception as error:
        logger.warning("D3D11 probe raised: %s", error)
        return False


def probe_d3d12_available() -> bool | None:
    """Whether Direct3D 12 looks usable (the DLL loads); non-Windows is `False`."""
    if not sys.platform.startswith("win"):
        return False
    try:
        from PySide6.QtGui import QRhi
    except ImportError:
        return None
    probed = _probe_qrhi_with_init_params(QRhi.Implementation.D3D12, "QRhiD3D12InitParams")
    if probed is not None:
        return probed
    try:
        import ctypes

        ctypes.WinDLL("d3d12.dll")  # type: ignore[attr-defined]
        return True
    except Exception:
        return False


def probe_metal_available() -> bool | None:
    """Whether Metal can start; non-Darwin is `False`, and a Darwin build that cannot say is taken as usable."""
    if sys.platform != "darwin":
        return False
    try:
        from PySide6.QtGui import QRhi
    except ImportError:
        return True
    probed = _probe_qrhi_with_init_params(QRhi.Implementation.Metal, "QRhiMetalInitParams")
    return True if probed is None else probed


def _probe_named_backend(name: str) -> bool | None:
    """Capability probe for one API name; `None` means "nothing to ask"."""
    return {
        "opengl": probe_opengl_usable_for_shaders,
        "vulkan": probe_vulkan_available,
        "d3d11": probe_d3d11_available,
        "d3d12": probe_d3d12_available,
        "metal": probe_metal_available,
    }.get(name, lambda: None)()


# -- the ladder --------------------------------------------------------------------------------------


def _platform_alt_backends() -> tuple[str, ...]:
    """Ordered alternatives once the requested API is rejected."""
    if sys.platform.startswith("win"):
        return ("d3d11", "opengl")
    if sys.platform == "darwin":
        return ("metal", "opengl")
    return ("opengl",)


def platform_rhi_requirement_keys() -> tuple[str, ...]:
    """APIs a person on this OS can realistically enable, for the unsupported-GPU copy."""
    if sys.platform.startswith("win"):
        return ("d3d11", "opengl", "vulkan")
    if sys.platform == "darwin":
        return ("metal", "opengl")
    return ("opengl", "vulkan")


def platform_rhi_requirements_summary() -> str:
    """A short 'what this machine needs' line for the log and the notice."""
    labels = {"d3d11": "D3D11 FL 11_0+", "opengl": "OpenGL 3.3+", "vulkan": "Vulkan", "metal": "Metal",
              "d3d12": "D3D12"}
    return " / ".join(labels.get(key, key) for key in platform_rhi_requirement_keys())


def _resolution_candidates(requested: str) -> list[str]:
    """Ordered APIs to try for `requested`, first = preferred."""
    name = (requested or "default").strip().lower()
    if name not in _API_BY_NAME:
        name = "default"
    if name == "default":
        # Windows cannot be left to Qt: an auto choice can land on a legacy OpenGL context without GLSL 330, and the
        # pane then fails at the first pipeline. Elsewhere Qt's own choice is the right one.
        if sys.platform.startswith("win"):
            return ["d3d11", "opengl"]
        return ["default"]
    out = [name]
    for alternative in _platform_alt_backends():
        if alternative not in out:
            out.append(alternative)
    return out


def _reject_reason(name: str, probe: bool | None) -> str:
    return {
        "opengl": "OpenGL context too old for baked QRhi shaders (need GLSL 330+ / GL 3.3)",
        "d3d11": "Direct3D 11 unavailable (need Feature Level 11_0+)",
        "d3d12": "Direct3D 12 unavailable",
        "metal": "Metal unavailable",
        "vulkan": f"Vulkan unavailable (probe={probe!r})",
    }.get(name, f"{name} unavailable")


def resolve_rhi_backend_with_fallback(requested: str) -> tuple[str, str | None]:
    """`(effective_backend, reason_or_None)` for this process. Must run once a QApplication exists.

    Explicit backends are probed where there is a check; `default` on Linux/macOS stays with Qt; Windows `default`
    resolves to an explicit `d3d11`. When every candidate fails the answer is `null`, not a dead pane.
    """
    global _vulkan_rejected_for_process
    name = (requested or "default").strip().lower()
    if name not in _API_BY_NAME:
        name = "default"
    if name == "default" and not sys.platform.startswith("win"):
        return "default", None
    candidates = _resolution_candidates(name)
    rejected: list[str] = []
    primary = candidates[0]
    for candidate in candidates:
        probe = _probe_named_backend(candidate)
        if candidate == "vulkan":
            if probe is True:
                return "vulkan", None
            if probe is False or sys.platform.startswith("win"):
                _vulkan_rejected_for_process = True
                rejected.append(_reject_reason(candidate, probe))
                continue
            # Inconclusive on Linux/macOS: keep Vulkan, `renderFailed` can still recover.
            return "vulkan", None
        if probe is False:
            rejected.append(_reject_reason(candidate, probe))
            continue
        if candidate == primary and not rejected:
            return candidate, None
        lead = rejected[0] if rejected else f"{primary} unavailable"
        return candidate, f"{lead}; falling back to {candidate}"
    detail = "; ".join(rejected) if rejected else "no candidates"
    return "null", (f"No usable QRhi backend on this system ({detail}). "
                    f"Need {platform_rhi_requirements_summary()}.")


def vulkan_rejected() -> bool:
    """Whether a Vulkan rejection is final for this process."""
    return bool(_vulkan_rejected_for_process)


# -- persistence -------------------------------------------------------------------------------------


def _settings_store(store=None):
    """The QSettings the remembered backend lives in (injectable for tests)."""
    if store is not None:
        return store
    from PySide6.QtCore import QSettings

    return QSettings(RHI_SETTINGS_ORG, RHI_SETTINGS_APP)


def read_persisted_backend(store=None) -> str | None:
    """The backend the last resolution remembered, or `None`."""
    try:
        value = _settings_store(store).value(RHI_SETTINGS_KEY)
    except Exception as error:
        logger.warning("could not read %s: %s", RHI_SETTINGS_KEY, error)
        return None
    return str(value) if value else None


def persist_rhi_backend(name: str, store=None) -> None:
    """Remember `name` so the next launch skips a broken API."""
    if (name or "").strip().lower() not in _API_BY_NAME:
        return
    try:
        settings = _settings_store(store)
        settings.setValue(RHI_SETTINGS_KEY, (name or "").strip().lower())
        settings.sync()
    except Exception as error:
        logger.warning("could not write %s: %s", RHI_SETTINGS_KEY, error)


# -- the startup hook --------------------------------------------------------------------------------


def resolve_at_startup(requested: str | None = None, store=None) -> tuple[str, str | None]:
    """Resolve once per process, state the answer in the env, remember it, and leave a notice when it fell back.

    Runs after `QApplication` exists (the probes need a platform). A fallback is NOT persisted as if the person had
    chosen it: only a different EFFECTIVE backend is remembered, so a machine that cannot do Vulkan stops asking for it
    while an explicit env experiment still wins on the next run.
    """
    asked = requested if requested is not None else requested_backend()
    effective, reason = resolve_rhi_backend_with_fallback(asked)
    if effective == "vulkan" and _vulkan_rejected_for_process:
        effective = "opengl"
        reason = "Vulkan rejected for this process; using OpenGL"
    if effective != "default":
        os.environ[RHI_BACKEND_ENV] = effective
    if reason:
        record_fallback_notice(asked, effective, reason)
        persist_rhi_backend(effective, store)
    return effective, reason


# -- the widget ---------------------------------------------------------------------------------------

#: Failed paints after which the pane STANDS DOWN (hides) instead of retrying forever.
RHI_STANDDOWN_FAILURES = 3


def configure_rhi_widget(widget: QRhiWidget) -> None:
    """State the resolved backend on the widget, name the first failure, and request a stand-down when it keeps failing.

    `renderFailed` is emitted per PAINT attempt, so the old one-line-per-failure handler printed the same sentence on
    every repaint of a pane that has no RHI at all (reported 2026-12-08: `[preview] VideoPreviewSurface renderFailed`
    and `QRhiWidget: No QRhi` alternating for the whole session). The first failure names the cause and the
    remediation; after `RHI_STANDDOWN_FAILURES` the surface asks its host to stand the pane down, because the host is
    the one that owns a raster fallback.
    """
    name = requested_backend()
    if name == "vulkan" and _vulkan_rejected_for_process:
        name = "opengl"
        logger.warning("Refusing Vulkan for %s: this process rejected it; using OpenGL", type(widget).__name__)
    api = _API_BY_NAME.get(name)
    if api is not None:
        try:
            widget.setApi(api)
        except Exception:
            pass
    state = {"failures": 0, "named": False, "stood_down": False}

    def _on_render_failed() -> None:
        state["failures"] += 1
        if not state["named"]:
            state["named"] = True
            print(f"[preview] {type(widget).__name__} renderFailed (requested={name}); "
                  f"set {RHI_BACKEND_ENV}=opengl or vulkan and restart", flush=True)
        if state["stood_down"] or state["failures"] < RHI_STANDDOWN_FAILURES:
            return
        state["stood_down"] = True
        # The SURFACE does not hide itself: it has no fallback to put in its place, and a hidden pane inside a layout
        # that was built around it removes rows the rest of the page navigates through (measured 2026-12-09: four
        # preview-column navigation tests lost every row when the offscreen stand's panes stood down). It reports the
        # request instead - `standdown_requested()` - and the HOST that owns a raster fallback decides.
        print(f"[preview] {type(widget).__name__} has failed {state['failures']} paints without an RHI "
              f"(requested={name}); the host may stand the pane down", flush=True)

    try:
        widget.renderFailed.connect(_on_render_failed)
    except Exception:
        pass
    widget.rhi_standdown_requested = lambda: bool(state["stood_down"])
    widget.rhi_failures = lambda: int(state["failures"])


class _RhiSurfacePrimer(QRhiWidget):
    """A 1x1 throwaway that exists only to promote the top-level's backingstore once."""

    def initialize(self, command_buffer) -> None:  # noqa: N802 - Qt spelling
        """First successful RHI setup means the promotion happened; leave for good."""
        try:
            self.deleteLater()
        except Exception:
            pass


def install_rhi_primer(window: QWidget) -> None:
    """Install the primer on `window` early - before any real QRhiWidget content exists."""
    if window is None or not isinstance(window, QWidget):
        return
    if getattr(window, "_rhi_surface_primer", None) is not None:
        return
    try:
        primer = _RhiSurfacePrimer(window)
        primer.setObjectName("rhi_surface_primer")
        primer.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        configure_rhi_widget(primer)
        primer.setGeometry(0, 0, 1, 1)
        window._rhi_surface_primer = primer
        # Shown immediately: a primer under a hidden top-level is never painted, so it cannot promote anything. The
        # earlier deferred `show()` also ran on a deleted C++ object once the primer had self-destructed.
        primer.show()
        window._rhi_surface_primer = primer
    except Exception as error:  # a primer that cannot be built must not cost the window
        print(f"[preview] rhi primer not installed: {error}", flush=True)


def gpu_preview_available() -> bool:
    """Whether a GPU pane can exist in THIS process at all.

    Overrides: `RVE_UI_RASTER_PREVIEW=1` forces the raster pane (kept for A/B), `RVE_UI_RHI_AVAILABLE=0|1` answers the
    probe by hand. Otherwise the question is the real one: a 3.3 core OpenGL context, i.e. the same probe the resolver
    uses for an explicit `opengl` request.
    """
    if (os.environ.get("RVE_UI_RASTER_PREVIEW", "0") or "0").strip().lower() in ("1", "true", "yes", "on"):
        return False
    override = os.environ.get("RVE_UI_RHI_AVAILABLE")
    if override is not None:
        return str(override).strip().lower() not in ("0", "false", "no", "off")
    # The question is about the backend this process will actually ask for, not about OpenGL alone: a Vulkan-only host
    # is a working GPU pane, and an explicit `RVE_UI_RHI_BACKEND` has already been resolved to an effective name by
    # `resolve_at_startup`. `default` still means "Qt picks", i.e. the platform's GL context - the same question the
    # page asked before the ladder existed.
    effective, _reason = resolve_rhi_backend_with_fallback(requested_backend())
    if effective == "null":
        return False
    if effective != "default":
        return True
    probed = probe_opengl_usable_for_shaders()
    if probed is None:
        # No OpenGL bindings at all: the cheap context question is the last answer available.
        try:
            from PySide6.QtGui import QOpenGLContext

            return bool(QOpenGLContext().create())
        except Exception:
            return False
    return bool(probed)
