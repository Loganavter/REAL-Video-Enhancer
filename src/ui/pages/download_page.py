"""Page `downloadPage` (QWidget), split out of the Designer-generated mainwindow.py.

Hand-maintained since 2026-11-23: the tree is the Designer's, the controls are the toolkit's. The Designer is no longer
a reference in this tree - the fixture, the splitter that emitted these pages and every "matches the Designer" gate
were removed - so this page answers to `tests/test_toolkit_native.py`: the toolkit's controls and type scale,
`layout.addStretch()` instead of a `QSpacerItem`, and no new `name_<N>` object name or wrapper `QWidget` beyond the
counts that gate records.
"""

from __future__ import annotations

from PySide6.QtCore import (QCoreApplication, QSize, Qt)
from PySide6.QtGui import (QColor)
from PySide6.QtWidgets import (QGridLayout, QHBoxLayout, QSizePolicy, QSpacerItem,
    QVBoxLayout, QWidget)
import resources_rc  # noqa: F401 - registers the compiled Qt resources
# The page builds the toolkit's own controls: `Text` where the Designer had a `QLabel`, `Button` for a `QPushButton`
# and `ComboBox` for a `QComboBox`. Nothing here needs a Qt-shaped compatibility adapter.
from sli_ui_toolkit.widgets import Button, ComboBox, OverlayScrollArea, SurfacePanel, Text
from sli_ui_toolkit.managers import scaled_px
from src.ui.widgets.combo_width import cap_combo_to_row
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
        self.label_65 = Text(parent=self.scrollAreaWidgetContents_2)
        self.label_65.setObjectName(u"label_65")
        self.gridLayout_9.addWidget(self.label_65, 1, 0, 1, 1)
        self.label_53 = Text(parent=self.scrollAreaWidgetContents_2)
        self.label_53.setObjectName(u"label_53")
        self.gridLayout_9.addWidget(self.label_53, 3, 0, 1, 1)
        self.pytorch_backend = ComboBox(self.scrollAreaWidgetContents_2)
        self.pytorch_backend.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        cap_combo_to_row(self.pytorch_backend)
        self.pytorch_backend.addItem("")
        self.pytorch_backend.addItem("")
        self.pytorch_backend.addItem("")
        self.pytorch_backend.setObjectName(u"pytorch_backend")
        self.pytorch_backend.setToolTipDuration(0)
        self.pytorch_backend.setToolTip(i18n.tooltip(
            'PyTorch Backend',
            '- CUDA: NVIDIA GPUs 10 series and up',
            '- ROCm: AMD (Linux Only) 7000 series(maybe) and up',
            '- xpu: Intel: idk fam, dunno if this even works lowkey',
            '- MPS: Apple Mac M series SOCs only.'
        ))
        self.gridLayout_9.addWidget(self.pytorch_backend, 3, 2, 1, 1)
        self.pytorch_version = ComboBox(self.scrollAreaWidgetContents_2)
        self.pytorch_version.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        cap_combo_to_row(self.pytorch_version)
        self.pytorch_version.setObjectName(u"pytorch_version")
        self.pytorch_version.setToolTipDuration(0)
        self.pytorch_version.setToolTip(i18n.tooltip(
            'PyTorch Version',
            '- This is the version downloaded',
            '- 2.6: Supports older CUDA enabled GPUs',
            '- 2.8: Supports all RTX cards, faster and recomended.',
            '- 2.9: Experimental.'
        ))
        self.gridLayout_9.addWidget(self.pytorch_version, 1, 2, 1, 1)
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
            self.label_28, self.label_53, self.label_65, self.label_67,
        ):
            apply(_body_label, BODY_PT)
        # The page pass needs a QObject to walk; the relay is that object and forwards
        # `retranslate(lang)` to this builder (`src/ui/text/i18n.py`).
        i18n.bind_page(self, self.downloadPage)
        self.retranslate()
        self._handles = DownloadPageHandles(
            pytorch_version=self.pytorch_version,
            pytorch_backend=self.pytorch_backend,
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

    def retranslate(self, language: str | None = None) -> None:
        # The custom-model import row is the upscale card's now (`src/ui/pages/general_settings.py`), so its three
        # strings moved with it and are no longer this page's to state.
        self.uninstallAppBtn.setText("")
        self.label_67.setText(QCoreApplication.translate("MainWindow", u"Uninstall App", None))
        self.label_4.setText(QCoreApplication.translate("MainWindow", u"Backends", None))
        self.low_storage_label.setText(QCoreApplication.translate("MainWindow", u"Your PC does not have enough storage for PyTorch/TensorRT. Please free up at least 15gb.", None))
        # `setText("")` is gone with the stock label: an `ImageLabel` has no text channel and says so on stderr
        # ("ImageLabel ignores setText(''): a pixmap label has no text"); "no text" is already the default.
        self.label_65.setText(QCoreApplication.translate("MainWindow", u"PyTorch Version", None))
        self.label_53.setText(QCoreApplication.translate("MainWindow", u"PyTorch Backend", None))
        self.pytorch_backend.setItemText(0, u"CUDA")
        self.pytorch_backend.setItemText(1, u"ROCm")
        self.pytorch_backend.setItemText(2, u"xpu")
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
        self.label_8.setText(QCoreApplication.translate("MainWindow", u"TensorRT: standard TensorRT 11.4 and TensorRT-RTX 1.7.1 (Nvidia RTX 20 series and up, fastest inference, largest download)", None))
        self.downloadDirectMLBtn.setText("")
        self.uninstallDirectMLBtn.setText("")
        self.label_28.setText(QCoreApplication.translate("MainWindow", u"DirectML - NOT IMPLEMENTED YET (All DirectX12 capable GPUs, faster inference, small download, Windows only)", None))
        trt_tooltip = i18n.tooltip(
            'TensorRT stacks',
            '- standard TensorRT 11.4: full TensorRT engine with the fastest per-frame inference; best for long clips (largest download).',
            '- TensorRT-RTX 1.7.1: fast engine builds with a smaller portable engine; usually a little slower per frame, best for short clips.',
            '- macOS and non-x64 systems: TensorRT is unavailable.',
            '- Windows x64: both stacks are offered conditionally; cp312 wheels are listed for both stacks, but Windows runtime execution is not yet verified.',
        )
        self.label_8.setToolTip(trt_tooltip)
        self.downloadTensorRTBtn.setToolTip(trt_tooltip)
