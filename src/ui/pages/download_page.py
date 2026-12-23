"""Page `downloadPage` (QWidget), split out of the Designer-generated mainwindow.py.

Hand-maintained since 2026-11-23: the tree is the Designer's, the controls are the toolkit's. The Designer is no longer
a reference in this tree - the fixture, the splitter that emitted these pages and every "matches the Designer" gate
were removed - so this page answers to `tests/test_toolkit_native.py`: the toolkit's controls and type scale,
`layout.addStretch()` instead of a `QSpacerItem`, and no new `name_<N>` object name or wrapper `QWidget` beyond the
counts that gate records.
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass

from PySide6.QtCore import (QCoreApplication, QSize, Qt)
from PySide6.QtGui import (QColor)
from PySide6.QtWidgets import (QGridLayout, QHBoxLayout, QSizePolicy, QSpacerItem,
    QVBoxLayout, QWidget)
import resources_rc  # noqa: F401 - registers the compiled Qt resources
# The page builds the toolkit's own controls: `Text` where the Designer had a `QLabel` and `Button` for a
# `QPushButton`. Nothing here needs a Qt-shaped compatibility adapter.
from sli_ui_toolkit.widgets import Button, OverlayScrollArea, SurfacePanel, Text
from sli_ui_toolkit.managers import scaled_px
from ..text.typography import apply, BODY_PT, DISPLAY_PT
from ..layout.scale_follower import ScaleFollower
from src.ui.pages.handles import DownloadPageHandles
from ..text import i18n
from ..theme.icons import themed_lazy
from ..layout.layout_metrics import scale_layout

#: The icon buttons' design box and glyph, in DESIGN px (measured 2026-11-24): the box grows with the UI factor, the
#: glyph is resolved by the toolkit at paint time (`Button.setIconSize` stores a design value and the style bridge
#: multiplies it exactly once) - so this page must NOT pre-scale the icon, only the box around it.
ICON_BUTTON_MAX_WIDTH_PX = 50
ICON_BUTTON_MAX_HEIGHT_PX = 45
ICON_BUTTON_ICON_PX = 30

#: The content inset every button on this page states. It is design px the toolkit scales at use time, so it is
#: named once here and passed to `Button(content_padding=...)` unscaled.
ICON_BUTTON_CONTENT_PADDING = (10, 5, 10, 5)

#: The settings rows' descriptive labels wrap instead of stating their whole text as a minimum width. At 2.0
#: `label_28` alone asked 1265 px inside a 971 px viewport, so the scroller's content grew to 1421 px and the page
#: got a horizontal scrollbar. `word_wrap=True` makes the floor the widest word; the labels that share a row with
#: icon buttons also state `AlignVCenter` on their layout item, so their box stays at the text height (today's
#: 17 px at 1.0) while still growing to the wrapped height at 2.0. Without that alignment a Preferred-policy label
#: fills the icon button's 36 px row and the 1.0 geometry moves.

@dataclass(frozen=True)
class RuntimeSummary:
    """What the Download page's read-only runtime block shows, driven by the manifest selector.

    The page never hardcodes torch versions: the channel label, size and compatibility verdict come from
    `runtime/manifest.json` + `select_channel` + the live `RuntimeStatus`.
    """

    backend: str
    gpu_vendors: tuple[str, ...]
    compute_capability: tuple[int, int] | None
    driver_version: str | None
    channel_id: str | None
    channel_label: str
    required_bytes: int
    installed: bool
    reason: str


def format_download_size(num_bytes: int) -> str:
    """Human-readable download size (decimal units, one decimal from KB upward)."""
    try:
        value = float(num_bytes)
    except (TypeError, ValueError):
        value = 0.0
    if value <= 0:
        return "0 B"
    units = ("B", "KB", "MB", "GB", "TB")
    index = 0
    while value >= 1000.0 and index < len(units) - 1:
        value /= 1000.0
        index += 1
    if index == 0:
        return f"{int(value)} {units[index]}"
    return f"{value:.1f} {units[index]}"


def summarize_runtime(
    manifest,
    probe,
    status=None,
    *,
    backend: str = "pytorch",
    override_channel_id: str | None = None,
) -> RuntimeSummary:
    """Resolve the selector's channel into the read-only summary the Download page renders."""
    from ...runtime.select import select_channel

    selection = select_channel(
        manifest,
        probe,
        backend,
        override_channel_id=override_channel_id,
    )
    channel = manifest.channel(selection.channel_id) if selection.channel_id else None
    installed = bool(
        channel is not None
        and status is not None
        and status.is_channel_installed(channel.id)
    )
    return RuntimeSummary(
        backend=backend,
        gpu_vendors=tuple(sorted(str(vendor) for vendor in probe.gpu_vendors if vendor)),
        compute_capability=probe.compute_capability,
        driver_version=probe.driver_version,
        channel_id=selection.channel_id,
        channel_label=channel.label if channel is not None else "",
        required_bytes=selection.required_bytes,
        installed=installed,
        reason=selection.reason,
    )


def render_runtime_summary(summary: RuntimeSummary | None) -> str:
    """Render the read-only runtime block in the language currently in force."""
    if summary is None:
        return i18n.tr("Detecting runtime...")
    vendors = [vendor.upper() for vendor in summary.gpu_vendors if vendor and vendor != "cpu"]
    gpu_text = ", ".join(sorted(dict.fromkeys(vendors))) or i18n.tr("none detected")
    if summary.compute_capability is not None:
        try:
            gpu_text += f" (cc {int(summary.compute_capability[0])}.{int(summary.compute_capability[1])})"
        except (TypeError, ValueError, IndexError):
            pass
    lines = [i18n.trf("Detected GPU: {gpu}", gpu=gpu_text)]
    if summary.channel_id:
        lines.append(i18n.trf("Selected runtime: {channel}", channel=summary.channel_label))
        if summary.required_bytes > 0:
            size_line = i18n.trf(
                "Download size: {size}", size=format_download_size(summary.required_bytes)
            )
        else:
            size_line = i18n.tr("Download size: unavailable")
        if summary.installed:
            size_line += f" ({i18n.tr('installed')})"
        lines.append(size_line)
    else:
        lines.append(i18n.tr("Selected runtime: unavailable"))
        lines.append(i18n.trf("Runtime selection refused: {reason}", reason=summary.reason))
    return "\n".join(lines)


def _query_nvml_driver_version() -> str | None:
    """Best-effort NVIDIA driver version from NVML via ctypes (no torch, no subprocess).

    ``nvidia-smi`` is the primary probe. NVML reports the actual NVIDIA driver
    version (e.g. ``620.85.02``); do not substitute ``cuDriverGetVersion`` here,
    which returns the CUDA API version (e.g. ``13050``) rather than the driver.
    """
    try:
        import ctypes
        import sys
    except Exception:
        return None
    library_name = "nvml.dll" if sys.platform == "win32" else "libnvidia-ml.so.1"
    try:
        library = ctypes.CDLL(library_name)
    except Exception:
        return None
    try:
        init = getattr(library, "nvmlInit_v2", None)
        if init is None:
            init = library.nvmlInit
        if init() != 0:
            return None
        buffer = ctypes.create_string_buffer(80)
        get_version = library.nvmlSystemGetDriverVersion
        if get_version(buffer, len(buffer)) != 0:
            return None
        version = buffer.value.decode("utf-8", errors="ignore").strip()
        return version or None
    except Exception:
        return None
    finally:
        try:
            library.nvmlShutdown()
        except Exception:
            pass


def query_driver_version() -> str | None:
    """Best-effort NVIDIA driver version without importing torch or touching the network.

    Prefers ``nvidia-smi`` and falls back to the NVML library through ctypes when
    ``nvidia-smi`` is missing, fails or prints nothing.
    """
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
            timeout=5,
            stderr=subprocess.DEVNULL,
        )
        first = next((line.strip() for line in output.splitlines() if line.strip()), "")
    except Exception:
        first = ""
    if first:
        return first
    return _query_nvml_driver_version()


def build_host_probe(
    *,
    platform: str | None = None,
    arch: str | None = None,
    python_version: str | None = None,
    gpu_vendors=None,
    compute_capability=None,
    driver_version: str | None = None,
    disk_free_bytes: int | None = None,
):
    """Populate the selector's HostProbe from the app's existing host/GPU probes."""
    from ...constants import CPU_ARCH, CWD, PLATFORM, PYTHON_VERSION
    from ...runtime.select import HostProbe

    resolved_platform = PLATFORM if platform is None else platform
    resolved_arch = CPU_ARCH if arch is None else arch
    resolved_python = PYTHON_VERSION if python_version is None else python_version
    if gpu_vendors is None:
        try:
            from ..system.GPUDetect import host_gpu_vendors

            vendors = host_gpu_vendors()
        except Exception:
            vendors = set()
    else:
        vendors = set(gpu_vendors)
    if compute_capability is None and vendors:
        try:
            from ..system.GPUDetect import compute_capability as probe_capability

            compute_capability = probe_capability()
        except Exception:
            compute_capability = None
    if driver_version is None and "nvidia" in {str(v).lower() for v in vendors}:
        driver_version = query_driver_version()
    if disk_free_bytes is None:
        try:
            disk_free_bytes = int(shutil.disk_usage(CWD).free)
        except OSError:
            disk_free_bytes = 0
    return HostProbe(
        platform=str(resolved_platform),
        arch=str(resolved_arch),
        python_version=str(resolved_python),
        gpu_vendors=frozenset(str(v).lower() for v in vendors if str(v).strip()),
        compute_capability=compute_capability,
        driver_version=driver_version,
        disk_free_bytes=int(disk_free_bytes),
    )


# Layer B3 (2026-11-21): the two widget classes this page no longer builds stock. `OverlayScrollArea` is the
# `QScrollArea` counterpart whose surface is transparent - the page's rule is `QScrollArea{background:transparent}`,
# and `SurfaceScrollArea` always paints a token plate (`surface.background` #2c313c or, with `surface_token=None`,
# the palette's #1f232a; measured offscreen). `ImageLabel` is the pixmap counterpart, Qt-shaped already
# (`setPixmap`/`setScaledContents`/`setText`), and paint-identical to `QLabel` at the Designer's default alignment.


class DownloadPagePage:
    """`downloadPage` - placed by its parent with `addWidget`."""

    page_id = "downloadPage"

    def build(self):
        """Build the widget tree and return the page root."""
        # One design box, resolved once at construction: `scaled_px` runs HERE and again on `scale_changed`, never at
        # import (an import-time number would freeze the factor the process happened to start with).
        icon_box = QSize(scaled_px(ICON_BUTTON_MAX_WIDTH_PX), scaled_px(ICON_BUTTON_MAX_HEIGHT_PX))
        icon_size = QSize(ICON_BUTTON_ICON_PX, ICON_BUTTON_ICON_PX)
        sizePolicy = QSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        sizePolicy.setHorizontalStretch(0)
        sizePolicy.setVerticalStretch(0)
        sizePolicy5 = QSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Minimum)
        sizePolicy5.setHorizontalStretch(0)
        sizePolicy5.setVerticalStretch(0)
        # splitter: skipped 'sizePolicy.setHeightForWidth(MainWindow.sizePolicy().hasHeightForWidth())' (['MainWindow'] live outside this page)
        # splitter: skipped 'sizePolicy5.setHeightForWidth(self.processContainer.sizePolicy().hasHeightForWidth())' (['processContainer'] live outside this page)
        # splitter: skipped 'sizePolicy5.setHeightForWidth(self.interpolationMultiplierSpinBox.sizePolicy().hasHeightForWidth())' (['interpolationMultiplierSpinBox'] live outside this page)
        # splitter: skipped 'sizePolicy5.setHeightForWidth(self.upscaleScaleSpinBox.sizePolicy().hasHeightForWidth())' (['upscaleScaleSpinBox'] live outside this page)
        # splitter: skipped 'sizePolicy5.setHeightForWidth(self.addToRenderQueueButton.sizePolicy().hasHeightForWidth())' (['addToRenderQueueButton'] live outside this page)
        # splitter: skipped 'sizePolicy5.setHeightForWidth(self.widget_26.sizePolicy().hasHeightForWidth())' (['widget_26'] live outside this page)
        # splitter: skipped 'sizePolicy.setHeightForWidth(self.renderQueueListWidget.sizePolicy().hasHeightForWidth())' (['renderQueueListWidget'] live outside this page)
        # splitter: skipped 'sizePolicy5.setHeightForWidth(self.OutputFilesListWidget.sizePolicy().hasHeightForWidth())' (['OutputFilesListWidget'] live outside this page)
        # Layer C: the page body is the toolkit's token-painted container. Every rule this page carried styled a widget
        # that is now a toolkit control (QLineEdit/QPushButton/QComboBox ignore QSS) or the background itself, so the
        # whole sheet is gone and the colour comes from `surface.page` (#16191d).
        # The page paints nothing: the shell's one rounded `surface.page` plate under the stack is the shared ground.
        self.downloadPage = SurfacePanel(background_token=None)
        self.downloadPage.setObjectName(u"downloadPage")
        self.gridLayout_5 = QGridLayout(self.downloadPage)
        self.gridLayout_5.setObjectName(u"gridLayout_5")
        self.ApplicationUpdateContainer = QWidget(self.downloadPage)
        self.ApplicationUpdateContainer.setObjectName(u"ApplicationUpdateContainer")
        self.verticalLayout_30 = QVBoxLayout(self.ApplicationUpdateContainer)
        self.verticalLayout_30.setObjectName(u"verticalLayout_30")
        scale_layout(self.verticalLayout_30, margins=(9, 9, 9, 9))
        self.gridLayout_5.addWidget(self.ApplicationUpdateContainer, 0, 0, 1, 1)
        self.backendSelectContainer = QWidget(self.downloadPage)
        self.backendSelectContainer.setObjectName(u"backendSelectContainer")
        self.backendSelectContainer.setStyleSheet(u"")
        self.verticalLayout_11 = QVBoxLayout(self.backendSelectContainer)
        self.verticalLayout_11.setObjectName(u"verticalLayout_11")
        self.widget_31 = QWidget(self.backendSelectContainer)
        self.widget_31.setObjectName(u"widget_31")
        self.horizontalLayout_49 = QHBoxLayout(self.widget_31)
        self.horizontalLayout_49.setObjectName(u"horizontalLayout_49")
        self.uninstallAppBtn = Button(parent=self.widget_31, text="", variant="surface",
            content_align=Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            content_padding=ICON_BUTTON_CONTENT_PADDING, corner_radius=10, size=(0, 0))
        self.uninstallAppBtn.setObjectName(u"uninstallAppBtn")
        sizePolicy5.setHeightForWidth(self.uninstallAppBtn.sizePolicy().hasHeightForWidth())
        self.uninstallAppBtn.setSizePolicy(sizePolicy5)
        self.uninstallAppBtn.setMaximumSize(icon_box)
        self.uninstallAppBtn.setIcon(themed_lazy(u":/icons/icons/trash-2.svg"))
        self.uninstallAppBtn.setIconSize(icon_size)
        self.horizontalLayout_49.addWidget(self.uninstallAppBtn)
        self.label_67 = Text(parent=self.widget_31)
        self.label_67.setObjectName(u"label_67")
        self.horizontalLayout_49.addWidget(self.label_67)
        self.verticalLayout_11.addWidget(self.widget_31)
        self.label_4 = Text(parent=self.backendSelectContainer)
        self.label_4.setObjectName(u"label_4")
        apply(self.label_4, DISPLAY_PT, underline=True)
        self.verticalLayout_11.addWidget(self.label_4)
        self.low_storage_label = Text(parent=self.backendSelectContainer, word_wrap=True)
        self.low_storage_label.setObjectName(u"low_storage_label")
        apply(self.low_storage_label, None, bold=True)
        # The stock label was red through this stylesheet; a toolkit label ignores QSS, so the colour is stated on the
        # widget itself (the stylesheet was silently dead - a regression this migration inherited).
        self.low_storage_label.setTextColor(QColor("red"))
        self.verticalLayout_11.addWidget(self.low_storage_label)
        # Layer B3: the stock area was transparent (`QScrollArea{background:transparent}` in the page rule) and its
        # scrollbar persistent; the overlay counterpart keeps the transparent surface (measured #16191d = the page)
        # and draws a 10 px overlay bar in a reserved gutter instead of the stock 14 px bar (viewport 368 vs 362 wide).
        self.scrollArea_2 = OverlayScrollArea(self.backendSelectContainer, content_inset=1, reserve_scrollbar_space=False)
        self.scrollArea_2.setObjectName(u"scrollArea_2")
        sizePolicy13 = QSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.MinimumExpanding)
        sizePolicy13.setHorizontalStretch(0)
        sizePolicy13.setVerticalStretch(0)
        sizePolicy13.setHeightForWidth(self.scrollArea_2.sizePolicy().hasHeightForWidth())
        self.scrollArea_2.setSizePolicy(sizePolicy13)
        self.scrollArea_2.setMaximumSize(QSize(16777215, 16777215))
        self.scrollArea_2.setWidgetResizable(True)
        self.scrollAreaWidgetContents_2 = QWidget()
        self.scrollAreaWidgetContents_2.setObjectName(u"scrollAreaWidgetContents_2")
        # No `setGeometry`: the Designer emitted its 928x302 preview rect, and `setWidget` on a resizable area sizes
        # this widget to the viewport on the first layout - measured after settle, 1027x580 at 1.0 and 1421x528 at
        # 2.0 with that rect still in the source. The literal never reached the screen, so it is not a length the
        # interface honours at any factor (the `raw-chrome-px` ratchet records that, `harness/scripts/ui_gates.py`).
        self.verticalLayout_13 = QVBoxLayout(self.scrollAreaWidgetContents_2)
        self.verticalLayout_13.setObjectName(u"verticalLayout_13")
        scale_layout(self.verticalLayout_13, margins=(0, 0, 0, 0))
        self.horizontalLayout_46 = QHBoxLayout()
        self.horizontalLayout_46.setObjectName(u"horizontalLayout_46")
        self.gridLayout_9 = QGridLayout()
        self.gridLayout_9.setObjectName(u"gridLayout_9")
        # The retired version/backend pickers are replaced by one read-only summary (vendor/GPU,
        # manifest-selected channel label, download size) filled by `DownloadTab` through the pure
        # selector; no persisted channel setting exists in v1.
        self.runtimeSummaryLabel = Text(parent=self.scrollAreaWidgetContents_2, word_wrap=True)
        self.runtimeSummaryLabel.setObjectName(u"runtimeSummaryLabel")
        self.gridLayout_9.addWidget(self.runtimeSummaryLabel, 1, 0, 3, 3)
        self.pytorchBackendInstallerContainer_5 = QWidget(self.scrollAreaWidgetContents_2)
        self.pytorchBackendInstallerContainer_5.setObjectName(u"pytorchBackendInstallerContainer_5")
        self.horizontalLayout_37 = QHBoxLayout(self.pytorchBackendInstallerContainer_5)
        self.horizontalLayout_37.setObjectName(u"horizontalLayout_37")
        scale_layout(self.horizontalLayout_37, margins=(0, 0, 0, 0))
        self.downloadRecommendedBtn = Button(parent=self.pytorchBackendInstallerContainer_5, text="", variant="surface",
            content_align=Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            content_padding=ICON_BUTTON_CONTENT_PADDING, corner_radius=10, size=(0, 0))
        self.downloadRecommendedBtn.setObjectName(u"downloadRecommendedBtn")
        sizePolicy5.setHeightForWidth(self.downloadRecommendedBtn.sizePolicy().hasHeightForWidth())
        self.downloadRecommendedBtn.setSizePolicy(sizePolicy5)
        self.downloadRecommendedBtn.setMaximumSize(icon_box)
        self.downloadRecommendedBtn.setIcon(themed_lazy(u":/icons/icons/download.svg"))
        self.downloadRecommendedBtn.setIconSize(icon_size)
        self.horizontalLayout_37.addWidget(self.downloadRecommendedBtn)
        self.label_25 = Text(parent=self.pytorchBackendInstallerContainer_5, word_wrap=True)
        self.label_25.setObjectName(u"label_25")
        self.horizontalLayout_37.addWidget(self.label_25, 0, Qt.AlignmentFlag.AlignVCenter)
        self.gridLayout_9.addWidget(self.pytorchBackendInstallerContainer_5, 0, 0, 1, 1)
        self.horizontalLayout_46.addLayout(self.gridLayout_9)
        self.verticalLayout_13.addLayout(self.horizontalLayout_46)
        self.pytorchBackendInstallerContainer_4 = QWidget(self.scrollAreaWidgetContents_2)
        self.pytorchBackendInstallerContainer_4.setObjectName(u"pytorchBackendInstallerContainer_4")
        self.horizontalLayout_9 = QHBoxLayout(self.pytorchBackendInstallerContainer_4)
        self.horizontalLayout_9.setObjectName(u"horizontalLayout_9")
        scale_layout(self.horizontalLayout_9, margins=(0, 0, 0, 0))
        self.downloadNCNNBtn = Button(parent=self.pytorchBackendInstallerContainer_4, text="", variant="surface",
            content_align=Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            content_padding=ICON_BUTTON_CONTENT_PADDING, corner_radius=10, size=(0, 0))
        self.downloadNCNNBtn.setObjectName(u"downloadNCNNBtn")
        sizePolicy5.setHeightForWidth(self.downloadNCNNBtn.sizePolicy().hasHeightForWidth())
        self.downloadNCNNBtn.setSizePolicy(sizePolicy5)
        self.downloadNCNNBtn.setMaximumSize(icon_box)
        self.downloadNCNNBtn.setIcon(themed_lazy(u":/icons/icons/download.svg"))
        self.downloadNCNNBtn.setIconSize(icon_size)
        self.horizontalLayout_9.addWidget(self.downloadNCNNBtn)
        self.uninstallNCNNBtn = Button(parent=self.pytorchBackendInstallerContainer_4, text="", variant="surface",
            content_align=Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            content_padding=ICON_BUTTON_CONTENT_PADDING, corner_radius=10, size=(0, 0))
        self.uninstallNCNNBtn.setObjectName(u"uninstallNCNNBtn")
        sizePolicy5.setHeightForWidth(self.uninstallNCNNBtn.sizePolicy().hasHeightForWidth())
        self.uninstallNCNNBtn.setSizePolicy(sizePolicy5)
        self.uninstallNCNNBtn.setMaximumSize(icon_box)
        self.uninstallNCNNBtn.setIcon(themed_lazy(u":/icons/icons/trash-2.svg"))
        self.uninstallNCNNBtn.setIconSize(icon_size)
        self.horizontalLayout_9.addWidget(self.uninstallNCNNBtn)
        self.label_10 = Text(parent=self.pytorchBackendInstallerContainer_4, word_wrap=True)
        self.label_10.setObjectName(u"label_10")
        self.horizontalLayout_9.addWidget(self.label_10, 0, Qt.AlignmentFlag.AlignVCenter)
        self.verticalLayout_13.addWidget(self.pytorchBackendInstallerContainer_4)
        self.pytorchBackendInstallerContainer = QWidget(self.scrollAreaWidgetContents_2)
        self.pytorchBackendInstallerContainer.setObjectName(u"pytorchBackendInstallerContainer")
        self.horizontalLayout_6 = QHBoxLayout(self.pytorchBackendInstallerContainer)
        self.horizontalLayout_6.setObjectName(u"horizontalLayout_6")
        scale_layout(self.horizontalLayout_6, margins=(0, 0, 0, 0))
        self.downloadTorchBtn = Button(parent=self.pytorchBackendInstallerContainer, text="", variant="surface",
            content_align=Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            content_padding=ICON_BUTTON_CONTENT_PADDING, corner_radius=10, size=(0, 0))
        self.downloadTorchBtn.setObjectName(u"downloadTorchBtn")
        sizePolicy5.setHeightForWidth(self.downloadTorchBtn.sizePolicy().hasHeightForWidth())
        self.downloadTorchBtn.setSizePolicy(sizePolicy5)
        self.downloadTorchBtn.setMaximumSize(icon_box)
        self.downloadTorchBtn.setIcon(themed_lazy(u":/icons/icons/download.svg"))
        self.downloadTorchBtn.setIconSize(icon_size)
        self.horizontalLayout_6.addWidget(self.downloadTorchBtn)
        self.uninstallTorchBtn = Button(parent=self.pytorchBackendInstallerContainer, text="", variant="surface",
            content_align=Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            content_padding=ICON_BUTTON_CONTENT_PADDING, corner_radius=10, size=(0, 0))
        self.uninstallTorchBtn.setObjectName(u"uninstallTorchBtn")
        sizePolicy5.setHeightForWidth(self.uninstallTorchBtn.sizePolicy().hasHeightForWidth())
        self.uninstallTorchBtn.setSizePolicy(sizePolicy5)
        self.uninstallTorchBtn.setMaximumSize(icon_box)
        self.uninstallTorchBtn.setIcon(themed_lazy(u":/icons/icons/trash-2.svg"))
        self.uninstallTorchBtn.setIconSize(icon_size)
        self.horizontalLayout_6.addWidget(self.uninstallTorchBtn)
        self.label_6 = Text(parent=self.pytorchBackendInstallerContainer, word_wrap=True)
        self.label_6.setObjectName(u"label_6")
        sizePolicy.setHeightForWidth(self.label_6.sizePolicy().hasHeightForWidth())
        self.label_6.setSizePolicy(sizePolicy)
        self.horizontalLayout_6.addWidget(self.label_6)
        self.verticalLayout_13.addWidget(self.pytorchBackendInstallerContainer)
        self.pytorchBackendInstallerContainer_2 = QWidget(self.scrollAreaWidgetContents_2)
        self.pytorchBackendInstallerContainer_2.setObjectName(u"pytorchBackendInstallerContainer_2")
        self.horizontalLayout_24 = QHBoxLayout(self.pytorchBackendInstallerContainer_2)
        self.horizontalLayout_24.setObjectName(u"horizontalLayout_24")
        scale_layout(self.horizontalLayout_24, margins=(0, 0, 0, 0))
        self.downloadTensorRTBtn = Button(parent=self.pytorchBackendInstallerContainer_2, text="", variant="surface",
            content_align=Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            content_padding=ICON_BUTTON_CONTENT_PADDING, corner_radius=10, size=(0, 0))
        self.downloadTensorRTBtn.setObjectName(u"downloadTensorRTBtn")
        sizePolicy5.setHeightForWidth(self.downloadTensorRTBtn.sizePolicy().hasHeightForWidth())
        self.downloadTensorRTBtn.setSizePolicy(sizePolicy5)
        self.downloadTensorRTBtn.setMaximumSize(icon_box)
        self.downloadTensorRTBtn.setIcon(themed_lazy(u":/icons/icons/download.svg"))
        self.downloadTensorRTBtn.setIconSize(icon_size)
        self.horizontalLayout_24.addWidget(self.downloadTensorRTBtn)
        self.uninstallTensorRTBtn = Button(parent=self.pytorchBackendInstallerContainer_2, text="", variant="surface",
            content_align=Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            content_padding=ICON_BUTTON_CONTENT_PADDING, corner_radius=10, size=(0, 0))
        self.uninstallTensorRTBtn.setObjectName(u"uninstallTensorRTBtn")
        sizePolicy5.setHeightForWidth(self.uninstallTensorRTBtn.sizePolicy().hasHeightForWidth())
        self.uninstallTensorRTBtn.setSizePolicy(sizePolicy5)
        self.uninstallTensorRTBtn.setMaximumSize(icon_box)
        self.uninstallTensorRTBtn.setIcon(themed_lazy(u":/icons/icons/trash-2.svg"))
        self.uninstallTensorRTBtn.setIconSize(icon_size)
        self.horizontalLayout_24.addWidget(self.uninstallTensorRTBtn)
        self.label_8 = Text(parent=self.pytorchBackendInstallerContainer_2, word_wrap=True)
        self.label_8.setObjectName(u"label_8")
        self.horizontalLayout_24.addWidget(self.label_8, 0, Qt.AlignmentFlag.AlignVCenter)
        self.verticalLayout_13.addWidget(self.pytorchBackendInstallerContainer_2)
        self.directMLBackendInstallerContainer = QWidget(self.scrollAreaWidgetContents_2)
        self.directMLBackendInstallerContainer.setObjectName(u"directMLBackendInstallerContainer")
        self.horizontalLayout_8 = QHBoxLayout(self.directMLBackendInstallerContainer)
        self.horizontalLayout_8.setObjectName(u"horizontalLayout_8")
        scale_layout(self.horizontalLayout_8, margins=(0, 0, 0, 0))
        self.downloadDirectMLBtn = Button(parent=self.directMLBackendInstallerContainer, text="", variant="surface",
            content_align=Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            content_padding=ICON_BUTTON_CONTENT_PADDING, corner_radius=10, size=(0, 0))
        self.downloadDirectMLBtn.setObjectName(u"downloadDirectMLBtn")
        sizePolicy5.setHeightForWidth(self.downloadDirectMLBtn.sizePolicy().hasHeightForWidth())
        self.downloadDirectMLBtn.setSizePolicy(sizePolicy5)
        self.downloadDirectMLBtn.setMaximumSize(icon_box)
        self.downloadDirectMLBtn.setIcon(themed_lazy(u":/icons/icons/download.svg"))
        self.downloadDirectMLBtn.setIconSize(icon_size)
        self.horizontalLayout_8.addWidget(self.downloadDirectMLBtn)
        self.uninstallDirectMLBtn = Button(parent=self.directMLBackendInstallerContainer, text="", variant="surface",
            content_align=Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            content_padding=ICON_BUTTON_CONTENT_PADDING, corner_radius=10, size=(0, 0))
        self.uninstallDirectMLBtn.setObjectName(u"uninstallDirectMLBtn")
        sizePolicy5.setHeightForWidth(self.uninstallDirectMLBtn.sizePolicy().hasHeightForWidth())
        self.uninstallDirectMLBtn.setSizePolicy(sizePolicy5)
        self.uninstallDirectMLBtn.setMaximumSize(icon_box)
        self.uninstallDirectMLBtn.setIcon(themed_lazy(u":/icons/icons/trash-2.svg"))
        self.uninstallDirectMLBtn.setIconSize(icon_size)
        self.horizontalLayout_8.addWidget(self.uninstallDirectMLBtn)
        self.label_28 = Text(parent=self.directMLBackendInstallerContainer, word_wrap=True)
        self.label_28.setObjectName(u"label_28")
        self.horizontalLayout_8.addWidget(self.label_28, 0, Qt.AlignmentFlag.AlignVCenter)
        self.verticalLayout_13.addWidget(self.directMLBackendInstallerContainer)
        # A settings column is a list of ROWS: the layout's leftover height is not theirs to share. Every container here
        # is a plain `QWidget`, whose default Preferred vertical policy grows, so the box layout handed it the slack and
        # a 33 px row became 168 px tall on a 1920x1080 window - the control floated in the middle of a huge band, and
        # the height changed with the window and with every section another control opened (measured 2026-11-22). The
        # filler takes the slack instead: a row is always its own height.
        self._settingsFiller = QSpacerItem(0, 0, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding)
        self.verticalLayout_13.addItem(self._settingsFiller)
        self.scrollArea_2.setWidget(self.scrollAreaWidgetContents_2)
        self.verticalLayout_11.addWidget(self.scrollArea_2)
        self.gridLayout_5.addWidget(self.backendSelectContainer, 1, 0, 1, 1)
        # Body text at the app's body size: these labels were never applied, so they sat at the
        # toolkit Text default (12 design px, the CONTROL size) while every other page's body
        # text is BODY_PT - descriptions a third smaller for no reason (font audit, 2026-12-14).
        for _body_label in (
            self.label_6, self.label_8, self.label_10, self.label_25,
            self.label_28, self.label_67, self.runtimeSummaryLabel,
        ):
            apply(_body_label, BODY_PT)
        self._runtime_summary: RuntimeSummary | None = None
        # The page pass needs a QObject to walk; the relay is that object and forwards
        # `retranslate(lang)` to this builder (`src/ui/text/i18n.py`).
        i18n.bind_page(self, self.downloadPage)
        self.retranslate()
        self._handles = DownloadPageHandles(
            runtimeSummaryLabel=self.runtimeSummaryLabel,
            ApplicationUpdateContainer=self.ApplicationUpdateContainer,
            directMLBackendInstallerContainer=self.directMLBackendInstallerContainer,
            low_storage_label=self.low_storage_label,
            downloadRecommendedBtn=self.downloadRecommendedBtn,
            downloadTorchBtn=self.downloadTorchBtn,
            uninstallTorchBtn=self.uninstallTorchBtn,
            downloadNCNNBtn=self.downloadNCNNBtn,
            uninstallNCNNBtn=self.uninstallNCNNBtn,
            downloadTensorRTBtn=self.downloadTensorRTBtn,
            uninstallTensorRTBtn=self.uninstallTensorRTBtn,
            downloadDirectMLBtn=self.downloadDirectMLBtn,
            uninstallDirectMLBtn=self.uninstallDirectMLBtn,
            uninstallAppBtn=self.uninstallAppBtn,
        )
        # The ten icon buttons are one box: the follower re-states it at the factor in force now (it already ran once
        # in its constructor) and again on every later change, so the box grows with the icon the toolkit paints.
        self._icon_buttons = (
            self.uninstallAppBtn,
            self.downloadRecommendedBtn,
            self.downloadNCNNBtn,
            self.uninstallNCNNBtn,
            self.downloadTorchBtn,
            self.uninstallTorchBtn,
            self.downloadTensorRTBtn,
            self.uninstallTensorRTBtn,
            self.downloadDirectMLBtn,
            self.uninstallDirectMLBtn,
        )
        self._icon_button_scale = ScaleFollower(self.downloadPage, self._apply_icon_button_geometry)
        self.downloadPage.nav_rows = self.nav_rows
        return self.downloadPage

    def _apply_icon_button_geometry(self) -> None:
        """State the icon buttons' box at the factor in force now.

        The BOX is host geometry, so it takes the factor here. The ICON is a toolkit design value: `Button.setIconSize`
        stores it and the style bridge multiplies it once at paint time, so multiplying it here would apply the factor
        twice (measured: 30 design px paints 45 at 1.5 and 60 at 2.0).
        """
        box = QSize(scaled_px(ICON_BUTTON_MAX_WIDTH_PX), scaled_px(ICON_BUTTON_MAX_HEIGHT_PX))
        icon = QSize(ICON_BUTTON_ICON_PX, ICON_BUTTON_ICON_PX)
        for button in self._icon_buttons:
            button.setMaximumSize(box)
            button.setIconSize(icon)

    # -- keyboard navigation: the page's bands as rows ------------------------------------------------

    def nav_rows(self):
        """The page's bands: the containers of its layout that hold a real control (see `bands_with_focus`).

        `home` and `download` were the only pages with no declaration at all, so the navigation graph never registered
        them and every arrow did nothing (measured 2026-12-04: 8/8 and 15/15 focusable controls were dead ends).
        """
        from ..navigation.page_navigation import bands_with_focus

        return bands_with_focus(self.downloadPage)

    def set_runtime_summary(self, summary: RuntimeSummary | None) -> None:
        """Store the manifest selector's answer and render it in the page's language."""
        self._runtime_summary = summary
        self._apply_runtime_summary()

    def _apply_runtime_summary(self) -> None:
        self.runtimeSummaryLabel.setText(render_runtime_summary(self._runtime_summary))

    def retranslate(self, language: str | None = None) -> None:
        # The custom-model import row is the upscale card's now (`src/ui/pages/general_settings.py`), so its three
        # strings moved with it and are no longer this page's to state.
        self.uninstallAppBtn.setText("")
        self.label_67.setText(QCoreApplication.translate("MainWindow", u"Uninstall App", None))
        self.label_4.setText(QCoreApplication.translate("MainWindow", u"Backends", None))
        self.low_storage_label.setText(QCoreApplication.translate("MainWindow", u"Your PC does not have enough storage for PyTorch/TensorRT. Please free up at least 15gb.", None))
        self._apply_runtime_summary()
        # same as label_64: an ImageLabel has no text channel, so the Designer's empty `setText` has no work
        self.downloadRecommendedBtn.setText("")
        self.label_25.setText(QCoreApplication.translate("MainWindow", u"Install Recommended Dependencies", None))
        self.downloadNCNNBtn.setText("")
        self.uninstallNCNNBtn.setText("")
        self.label_10.setText(QCoreApplication.translate("MainWindow", u"NCNN Vulkan (All GPUs, slower inference, small download)", None))
        self.downloadTorchBtn.setText("")
        self.uninstallTorchBtn.setText("")
        self.label_6.setText(QCoreApplication.translate("MainWindow", u"PyTorch (NVIDIA/CUDA, AMD/ROCm (Linux Only), INTEL/xpu, MacOS/MPS)", None))
        self.downloadTensorRTBtn.setText("")
        self.uninstallTensorRTBtn.setText("")
        self.label_8.setText(QCoreApplication.translate("MainWindow", u"TensorRT: NVIDIA RTX 20 series and up, fastest inference, largest download", None))
        self.downloadDirectMLBtn.setText("")
        self.uninstallDirectMLBtn.setText("")
        self.label_28.setText(QCoreApplication.translate("MainWindow", u"DirectML - NOT IMPLEMENTED YET (All DirectX12 capable GPUs, faster inference, small download, Windows only)", None))
        trt_tooltip = i18n.tooltip(
            'TensorRT stacks',
            '- standard TensorRT: full TensorRT engine with the fastest per-frame inference; best for long clips (largest download).',
            '- TensorRT-RTX: fast engine builds with a smaller portable engine; usually a little slower per frame, best for short clips.',
            '- macOS and non-x64 systems: TensorRT is unavailable.',
            '- Windows x64: both stacks are offered conditionally; cp312 wheels are listed for both stacks, but Windows runtime execution is not yet verified.',
        )
        self.label_8.setToolTip(trt_tooltip)
        self.downloadTensorRTBtn.setToolTip(trt_tooltip)
        # The Download coordinator owns the stateful TensorRT availability tooltip (which stacks answer this
        # host) and rewrites it from the host probe; refreshing it here keeps the status text in the language in
        # force instead of the generic document or the language the tab was built in.
        tab = getattr(self, "_download_tab", None)
        refresh = getattr(tab, "retranslate", None)
        if callable(refresh):
            refresh(language)
