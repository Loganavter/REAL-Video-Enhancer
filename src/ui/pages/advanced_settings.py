"""Page `advancedSettings` (QWidget), split out of the Designer-generated mainwindow.py.

Hand-maintained since 2026-11-23: the tree is the Designer's, the controls are the toolkit's. The Designer is no longer
a reference in this tree - the fixture, the splitter that emitted these pages and every "matches the Designer" gate
were removed - so this page answers to `tests/test_toolkit_native.py`: the toolkit's controls and type scale,
`layout.addStretch()` instead of a `QSpacerItem`, and no new `name_<N>` object name or wrapper `QWidget` beyond the
counts that gate records.
"""

from __future__ import annotations

from PySide6.QtCore import (QCoreApplication, QSize, Qt)
from PySide6.QtWidgets import (QHBoxLayout, QSizePolicy, QSpacerItem, QVBoxLayout,
    QWidget)
import resources_rc  # noqa: F401 - registers the compiled Qt resources
# The page builds the toolkit's own controls: `Text` where the Designer had a `QLabel`, `CheckBox` where it had a
# `QCheckBox`, `ComboBox` where it had a `QComboBox`. Nothing here needs a Qt-shaped compatibility adapter.
from sli_ui_toolkit.ui.managers.ui_scale import scaled_px
from sli_ui_toolkit.widgets import CheckBox, ComboBox, SurfacePanel, SurfaceScrollArea, Text
from ..layout.scale_follower import ScaleFollower
from src.ui.widgets.combo_height import apply_combo_height
from src.ui.widgets.combo_width import cap_combo_to_row
from ..text.typography import apply, BODY_PT, GROUP_TITLE_PT
from src.ui.pages.handles import AdvancedSettingsHandles
from ..text import i18n
from ..layout.layout_metrics import scale_layout

#: RVE's window QSS scrollbar (`QScrollBar:vertical{width:8}`). A scroll area that RESERVES a bar must reserve this,
#: not the toolkit's default 10: measured on the settings rows, the 2 px difference narrowed every row. The value used
#: to come from the compatibility layer (`STOCK_SCROLLBAR_WIDTH`), which this page no longer imports.
STOCK_SCROLLBAR_WIDTH = 8

#: The page's gaps in DESIGN px, resolved through `scaled_px()` where the page is built and again on every
#: `UiScale.scale_changed` (`_apply_gaps`) - never at import. Three values cover every gap the Designer stated on this
#: page: the body's own inset against the scroll area, the gap between groups and the inset of a row inside its group,
#: and the gap between a row's label and its control. They are design gaps, not measurements: at 2.0 a 9 px gutter
#: beside a doubled label reads as no gutter at all.
BODY_INSET_PX = 11
GROUP_GAP_PX = 9
ROW_GAP_PX = 6


def _apply_gaps(page) -> None:
    """Re-state this page's design gaps at the factor in force.

    Called when the page is built and again on `UiScale.scale_changed` (through `ScaleFollower`), so the gaps
    follow the same factor as the labels and controls they separate. The layouts are the builder's own attributes
    (`page.verticalLayout_33`, ...), which is why this takes the builder and not the page widget: layout spacings are
    not reachable from the widget tree without guessing which layout is which.
    """
    inset = scaled_px(BODY_INSET_PX)
    group = scaled_px(GROUP_GAP_PX)
    row = scaled_px(ROW_GAP_PX)
    page.verticalLayout_33.setSpacing(group)
    page.verticalLayout_33.setContentsMargins(inset, inset, inset, inset)
    page.verticalLayout_31.setSpacing(row)
    page.horizontalLayout_42.setSpacing(row)
    page.horizontalLayout_42.setContentsMargins(group, group, group, group)
    page.horizontalLayout_16.setSpacing(row)
    page.horizontalLayout_16.setContentsMargins(group, 0, group, group)
    page.horizontalLayout_18.setSpacing(row)
    page.horizontalLayout_18.setContentsMargins(group, 0, group, 0)


def _row_checkbox(parent) -> CheckBox:
    """A toolkit `CheckBox` shaped for an RVE settings row.

    Two statements the row needs and the toolkit control does not carry as constructor arguments:

    * **the row size.** `CheckBox` builds on `Button`'s standalone control size, so an empty box is a fixed 36x36
      square (measured offscreen: `minimumSize() == maximumSize() == 36x36`, hint 24x30). RVE's row box is the
      indicator plus its label - the row's own height decides - so the square is released here.
    * **Qt's signal spelling.** RVE's glue binds `stateChanged(int)` (`src/ui/tabs/ProcessTab.py` writes the tiling switch
      from it). The toolkit declares `stateChanged`, but emits it from `setCheckState` only: a plain two-state click
      or `setChecked` emits `toggled(bool)` alone (measured), so without this line a click would never be persisted.

    Both belong in the toolkit's `CheckBox` (a `size=` for a row shape, `stateChanged` on every state change); until
    it grows them they are stated once here instead of once per widget.
    """
    box = CheckBox(parent=parent)
    box.setMinimumSize(0, 0)
    box.setMaximumSize(16777215, 16777215)
    box.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
    box.toggled.connect(lambda checked: box.stateChanged.emit(2 if checked else 0))
    return box


class AdvancedSettingsPage:
    """`advancedSettings` - placed by its parent with `addTab`."""

    page_id = "advancedSettings"

    def build(self):
        """Build the widget tree and return the page root."""
        sizePolicy2 = QSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        sizePolicy2.setHorizontalStretch(0)
        sizePolicy2.setVerticalStretch(0)
        sizePolicy3 = QSizePolicy(QSizePolicy.Policy.MinimumExpanding, QSizePolicy.Policy.Expanding)
        sizePolicy3.setHorizontalStretch(0)
        sizePolicy3.setVerticalStretch(0)
        # splitter: skipped 'sizePolicy2.setHeightForWidth(self.label.sizePolicy().hasHeightForWidth())' (['label'] live outside this page)
        # splitter: skipped 'sizePolicy3.setHeightForWidth(self.processInfoContainer.sizePolicy().hasHeightForWidth())' (['processInfoContainer'] live outside this page)
        # splitter: skipped 'sizePolicy3.setHeightForWidth(self.processSettingsContainer.sizePolicy().hasHeightForWidth())' (['processSettingsContainer'] live outside this page)
        # splitter: skipped 'sizePolicy3.setHeightForWidth(self.generalSettings.sizePolicy().hasHeightForWidth())' (['generalSettings'] live outside this page)
        # splitter: skipped 'sizePolicy3.setHeightForWidth(self.widget_5.sizePolicy().hasHeightForWidth())' (['widget_5'] live outside this page)
        # splitter: skipped 'sizePolicy2.setHeightForWidth(self.scrollArea_4.sizePolicy().hasHeightForWidth())' (['scrollArea_4'] live outside this page)
        # splitter: skipped 'sizePolicy3.setHeightForWidth(self.inputVideoInfoTextEdit.sizePolicy().hasHeightForWidth())' (['inputVideoInfoTextEdit'] live outside this page)
        # splitter: skipped 'sizePolicy2.setHeightForWidth(self.widget_34.sizePolicy().hasHeightForWidth())' (['widget_34'] live outside this page)
        self.advancedSettings = SurfacePanel(background_token="surface.page")
        self.advancedSettings.setObjectName(u"advancedSettings")
        sizePolicy3.setHeightForWidth(self.advancedSettings.sizePolicy().hasHeightForWidth())
        self.advancedSettings.setSizePolicy(sizePolicy3)
        self.advancedSettings.setMaximumSize(QSize(16777215, 16777215))
        self.verticalLayout_29 = QVBoxLayout(self.advancedSettings)
        self.verticalLayout_29.setObjectName(u"verticalLayout_29")
        # `SurfaceScrollArea(surface_token=None)` is the stock `QScrollArea`'s geometry without a surface of its own:
        # this page's body is painted by `procPage`'s `QWidget{background-color:#16191d}` rule, and `content_inset=1`
        # keeps the stock StyledPanel frame's 1 px inset on each side.
        self.scrollArea_5 = SurfaceScrollArea(self.advancedSettings, surface_token=None, content_inset=1,
            scrollbar_width=STOCK_SCROLLBAR_WIDTH)
        self.scrollArea_5.setObjectName(u"scrollArea_5")
        sizePolicy3.setHeightForWidth(self.scrollArea_5.sizePolicy().hasHeightForWidth())
        self.scrollArea_5.setSizePolicy(sizePolicy3)
        self.scrollArea_5.setWidgetResizable(True)
        self.scrollArea_5.setAlignment(Qt.AlignmentFlag.AlignLeading|Qt.AlignmentFlag.AlignLeft|Qt.AlignmentFlag.AlignTop)
        self.scrollAreaWidgetContents_5 = QWidget()
        self.scrollAreaWidgetContents_5.setObjectName(u"scrollAreaWidgetContents_5")
        # No `setGeometry(QRect(0, 0, 460, 516))`: that was a MEASUREMENT of the content widget, not a design value - the
        # Designer's preview canvas at 1.0. The scroll area is `setWidgetResizable(True)` below, so the area sets this
        # widget's box from its viewport and the layout below gives it its minimum height; a geometry stated here would
        # be overwritten on the first resize and would pin the content at a 460 px width that no longer means anything
        # once the labels and controls follow the factor. The layout's own sizing is the honest owner.
        sizePolicy2.setHeightForWidth(self.scrollAreaWidgetContents_5.sizePolicy().hasHeightForWidth())
        self.scrollAreaWidgetContents_5.setSizePolicy(sizePolicy2)
        self.scrollAreaWidgetContents_5.setMinimumSize(QSize(0, 0))
        self.verticalLayout_33 = QVBoxLayout(self.scrollAreaWidgetContents_5)
        self.verticalLayout_33.setObjectName(u"verticalLayout_33")
        self.generalContainer = QWidget(self.scrollAreaWidgetContents_5)
        self.generalContainer.setObjectName(u"generalContainer")
        sizePolicy2.setHeightForWidth(self.generalContainer.sizePolicy().hasHeightForWidth())
        self.generalContainer.setSizePolicy(sizePolicy2)
        self.verticalLayout_31 = QVBoxLayout(self.generalContainer)
        self.verticalLayout_31.setObjectName(u"verticalLayout_31")
        scale_layout(self.verticalLayout_31, margins=(0, 0, 0, 0))
        self.label_41 = Text(parent=self.generalContainer)
        self.label_41.setObjectName(u"label_41")
        apply(self.label_41, GROUP_TITLE_PT, underline=True)
        self.verticalLayout_31.addWidget(self.label_41)
        self.benchmarkModeContainer = QWidget(self.generalContainer)
        self.benchmarkModeContainer.setObjectName(u"benchmarkModeContainer")
        self.horizontalLayout_42 = QHBoxLayout(self.benchmarkModeContainer)
        self.horizontalLayout_42.setObjectName(u"horizontalLayout_42")
        self.label_18 = Text(parent=self.benchmarkModeContainer)
        self.label_18.setObjectName(u"label_18")
        apply(self.label_18, BODY_PT)
        self.horizontalLayout_42.addWidget(self.label_18)
        self.horizontalSpacer = QSpacerItem(40, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        self.horizontalLayout_42.addItem(self.horizontalSpacer)
        self.benchmarkModeCheckBox = _row_checkbox(self.benchmarkModeContainer)
        self.benchmarkModeCheckBox.setObjectName(u"benchmarkModeCheckBox")
        # The Designer's `setStyleSheet(u"")` states no rule; a toolkit check box paints itself, so it is dropped
        # rather than kept as dead text.
        self.horizontalLayout_42.addWidget(self.benchmarkModeCheckBox)
        self.verticalLayout_31.addWidget(self.benchmarkModeContainer)
        self.gpuYieldContainer = QWidget(self.generalContainer)
        self.gpuYieldContainer.setObjectName(u"gpuYieldContainer")
        self.horizontalLayout_gpuYield = QHBoxLayout(self.gpuYieldContainer)
        self.horizontalLayout_gpuYield.setObjectName(u"horizontalLayout_gpuYield")
        self.label_gpuYield = Text(parent=self.gpuYieldContainer)
        self.label_gpuYield.setObjectName(u"label_gpuYield")
        apply(self.label_gpuYield, BODY_PT)
        self.horizontalLayout_gpuYield.addWidget(self.label_gpuYield)
        self.horizontalLayout_gpuYield.addStretch()
        self.gpuYieldComboBox = ComboBox(self.gpuYieldContainer)
        self.gpuYieldComboBox.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        apply_combo_height(self.gpuYieldComboBox)
        cap_combo_to_row(self.gpuYieldComboBox)
        for _gpu_yield_value in ("0", "5", "10", "20"):
            self.gpuYieldComboBox.addItem("", _gpu_yield_value)
        self.gpuYieldComboBox.setObjectName(u"gpuYieldComboBox")
        self.horizontalLayout_gpuYield.addWidget(self.gpuYieldComboBox)
        self.verticalLayout_31.addWidget(self.gpuYieldContainer)
        self.verticalLayout_33.addWidget(self.generalContainer, 0, Qt.AlignmentFlag.AlignTop)
        self.upscaleContainer = QWidget(self.scrollAreaWidgetContents_5)
        self.upscaleContainer.setObjectName(u"upscaleContainer")
        sizePolicy2.setHeightForWidth(self.upscaleContainer.sizePolicy().hasHeightForWidth())
        self.upscaleContainer.setSizePolicy(sizePolicy2)
        # The section follows its column and its content: no floor. The Designer stated 351x128 px, and a width floor
        # is exactly what a section inside a page-wide scroll area may not state - below it the section is wider than
        # the box it is given (`tests/test_page_overflow.py`). The height had no separate job: the layout's own
        # minimum keeps the section at its content's height.
        self.verticalLayout_16 = QVBoxLayout(self.upscaleContainer)
        scale_layout(self.verticalLayout_16, spacing=0)
        self.verticalLayout_16.setObjectName(u"verticalLayout_16")
        scale_layout(self.verticalLayout_16, margins=(0, 0, 0, 0))
        self.label_40 = Text(parent=self.upscaleContainer)
        self.label_40.setObjectName(u"label_40")
        apply(self.label_40, GROUP_TITLE_PT, underline=True)
        self.verticalLayout_16.addWidget(self.label_40)
        self.tilingContainer = QWidget(self.upscaleContainer)
        self.tilingContainer.setObjectName(u"tilingContainer")
        self.horizontalLayout_16 = QHBoxLayout(self.tilingContainer)
        self.horizontalLayout_16.setObjectName(u"horizontalLayout_16")
        self.label_33 = Text(parent=self.tilingContainer)
        self.label_33.setObjectName(u"label_33")
        apply(self.label_33, BODY_PT)
        self.horizontalLayout_16.addWidget(self.label_33)
        self.horizontalSpacer_8 = QSpacerItem(40, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        self.horizontalLayout_16.addItem(self.horizontalSpacer_8)
        self.tilingCheckBox = _row_checkbox(self.tilingContainer)
        self.tilingCheckBox.setObjectName(u"tilingCheckBox")
        self.horizontalLayout_16.addWidget(self.tilingCheckBox)
        self.verticalLayout_16.addWidget(self.tilingContainer)
        self.tileSizeContainer = QWidget(self.upscaleContainer)
        self.tileSizeContainer.setObjectName(u"tileSizeContainer")
        self.horizontalLayout_18 = QHBoxLayout(self.tileSizeContainer)
        self.horizontalLayout_18.setObjectName(u"horizontalLayout_18")
        self.label_32 = Text(parent=self.tileSizeContainer)
        self.label_32.setObjectName(u"label_32")
        apply(self.label_32, BODY_PT)
        self.horizontalLayout_18.addWidget(self.label_32)
        self.horizontalSpacer_7 = QSpacerItem(40, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        self.horizontalLayout_18.addItem(self.horizontalSpacer_7)
        self.tileSizeComboBox = ComboBox(self.tileSizeContainer)
        self.tileSizeComboBox.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        cap_combo_to_row(self.tileSizeComboBox)
        self.tileSizeComboBox.addItem("")
        self.tileSizeComboBox.addItem("")
        self.tileSizeComboBox.addItem("")
        self.tileSizeComboBox.addItem("")
        self.tileSizeComboBox.addItem("")
        self.tileSizeComboBox.setObjectName(u"tileSizeComboBox")
        self.horizontalLayout_18.addWidget(self.tileSizeComboBox)
        self.verticalLayout_16.addWidget(self.tileSizeContainer)
        # The Designer gives this group a fixed minimum height of 128 px - room for the heading + BOTH rows - so the
        # group does not resize when the tiling row opens. The surplus has to go somewhere, and a vbox hands it to the
        # last item that can grow: that was the `tilingContainer` row itself, which stretched 50 -> 100 px and pushed
        # its label and the switch 25 px down whenever tile size was hidden. Toggling then moved the very control
        # under the cursor (measured 2026-11-22: label y 258 -> 233, checkbox y 254 -> 229 on a single click). The
        # filler takes the surplus instead, so the row keeps its own height in both states and the group stays 128.
        self._tileSizeFiller = QSpacerItem(0, 0, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding)
        self.verticalLayout_16.addItem(self._tileSizeFiller)
        self.verticalLayout_33.addWidget(self.upscaleContainer, 0, Qt.AlignmentFlag.AlignTop)
        self.interpolateContainer_2 = QWidget(self.scrollAreaWidgetContents_5)
        self.interpolateContainer_2.setObjectName(u"interpolateContainer_2")
        sizePolicy2.setHeightForWidth(self.interpolateContainer_2.sizePolicy().hasHeightForWidth())
        self.interpolateContainer_2.setSizePolicy(sizePolicy2)
        self.interpolateContainer = QVBoxLayout(self.interpolateContainer_2)
        scale_layout(self.interpolateContainer, spacing=0)
        self.interpolateContainer.setObjectName(u"interpolateContainer")
        scale_layout(self.interpolateContainer, margins=(0, 0, 0, 0))
        self.label_42 = Text(parent=self.interpolateContainer_2)
        self.label_42.setObjectName(u"label_42")
        apply(self.label_42, GROUP_TITLE_PT, underline=True)
        self.interpolateContainer.addWidget(self.label_42)
        self.sloMoModeContainer_5 = QWidget(self.interpolateContainer_2)
        self.sloMoModeContainer_5.setObjectName(u"sloMoModeContainer_5")
        self.horizontalLayout_53 = QHBoxLayout(self.sloMoModeContainer_5)
        self.horizontalLayout_53.setObjectName(u"horizontalLayout_53")
        self.label_70 = Text(parent=self.sloMoModeContainer_5)
        self.label_70.setObjectName(u"label_70")
        apply(self.label_70, BODY_PT)
        self.horizontalLayout_53.addWidget(self.label_70)
        self.horizontalSpacer_26 = QSpacerItem(226, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        self.horizontalLayout_53.addItem(self.horizontalSpacer_26)
        self.dynamicScaledOpticalFlowCheckBox = _row_checkbox(self.sloMoModeContainer_5)
        self.dynamicScaledOpticalFlowCheckBox.setObjectName(u"dynamicScaledOpticalFlowCheckBox")
        self.horizontalLayout_53.addWidget(self.dynamicScaledOpticalFlowCheckBox)
        self.interpolateContainer.addWidget(self.sloMoModeContainer_5)
        self.sloMoModeContainer_4 = QWidget(self.interpolateContainer_2)
        self.sloMoModeContainer_4.setObjectName(u"sloMoModeContainer_4")
        self.horizontalLayout_52 = QHBoxLayout(self.sloMoModeContainer_4)
        self.horizontalLayout_52.setObjectName(u"horizontalLayout_52")
        self.label_68 = Text(parent=self.sloMoModeContainer_4)
        self.label_68.setObjectName(u"label_68")
        apply(self.label_68, BODY_PT)
        self.horizontalLayout_52.addWidget(self.label_68)
        self.horizontalSpacer_25 = QSpacerItem(226, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        self.horizontalLayout_52.addItem(self.horizontalSpacer_25)
        self.ensembleCheckBox = _row_checkbox(self.sloMoModeContainer_4)
        self.ensembleCheckBox.setObjectName(u"ensembleCheckBox")
        self.horizontalLayout_52.addWidget(self.ensembleCheckBox)
        self.interpolateContainer.addWidget(self.sloMoModeContainer_4)
        self.verticalLayout_33.addWidget(self.interpolateContainer_2, 0, Qt.AlignmentFlag.AlignTop)
        self.widget_19 = QWidget(self.scrollAreaWidgetContents_5)
        self.widget_19.setObjectName(u"widget_19")
        self.horizontalLayout_23 = QHBoxLayout(self.widget_19)
        self.horizontalLayout_23.setObjectName(u"horizontalLayout_23")
        self.verticalLayout_33.addWidget(self.widget_19)
        self.verticalSpacer = QSpacerItem(20, 40, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding)
        self.verticalLayout_33.addItem(self.verticalSpacer)
        self.scrollArea_5.setWidget(self.scrollAreaWidgetContents_5)
        self.verticalLayout_29.addWidget(self.scrollArea_5)
        # The gaps are design px, resolved at the factor in force when the page is built and re-resolved on every UI
        # scale change (see `_apply_gaps`). Stated here, after the last layout exists, instead of at each layout's
        # construction: one owner for the numbers, so a later edit cannot scale eight gaps and leave the ninth.
        _apply_gaps(self)
        self._scale_follower = ScaleFollower(self.advancedSettings, lambda: _apply_gaps(self))
        self._handles = AdvancedSettingsHandles(
            tilingCheckBox=self.tilingCheckBox,
            tileSizeContainer=self.tileSizeContainer,
            interpolateContainer_2=self.interpolateContainer_2,
            advancedSettings=self.advancedSettings,
            tileSizeComboBox=self.tileSizeComboBox,
            benchmarkModeCheckBox=self.benchmarkModeCheckBox,
            gpuYieldComboBox=self.gpuYieldComboBox,
            dynamicScaledOpticalFlowCheckBox=self.dynamicScaledOpticalFlowCheckBox,
            ensembleCheckBox=self.ensembleCheckBox,
            upscaleContainer=self.upscaleContainer,
        )
        # The page pass needs a QObject to walk; the relay is that object and forwards
        # `retranslate(lang)` to this builder (`src/ui/text/i18n.py`).
        i18n.bind_page(self, self.advancedSettings)
        self.retranslate()
        self.advancedSettings.nav_rows = self.nav_rows
        return self.advancedSettings

    # -- keyboard navigation -------------------------------------------------------------------------

    def nav_rows(self):
        """The three groups in visual order; a hidden stage's group drops out of the walk itself."""
        return [self.generalContainer, self.upscaleContainer, self.interpolateContainer_2]

    def retranslate(self, language: str | None = None) -> None:
        self.label_41.setText(QCoreApplication.translate("MainWindow", u"General Settings", None))
        self.label_18.setToolTip("")
        self.label_18.setStatusTip("")
        self.label_18.setText(QCoreApplication.translate("MainWindow", u"Benchmark Mode", None))
        self.label_gpuYield.setText(QCoreApplication.translate("MainWindow", u"GPU yield", None))
        self.gpuYieldComboBox.setItemText(0, QCoreApplication.translate("MainWindow", u"Off", None))
        self.gpuYieldComboBox.setItemText(1, QCoreApplication.translate("MainWindow", u"5 %", None))
        self.gpuYieldComboBox.setItemText(2, QCoreApplication.translate("MainWindow", u"10 %", None))
        self.gpuYieldComboBox.setItemText(3, QCoreApplication.translate("MainWindow", u"20 %", None))
        self.gpuYieldComboBox.setToolTip(i18n.tooltip(
            "Pause after each frame for this share of its processing time, so the desktop keeps the GPU for a "
            "moment between kernels. The render is slower by about the same share. 5 % by default."))
        self.benchmarkModeCheckBox.setText("")
        self.label_40.setText(QCoreApplication.translate("MainWindow", u"Upscale/Restoration Tile Settings", None))
        self.label_33.setText(QCoreApplication.translate("MainWindow", u"Tiling", None))
        self.tilingCheckBox.setText("")
        self.label_32.setText(QCoreApplication.translate("MainWindow", u"Tile Size", None))
        self.tileSizeComboBox.setItemText(0, QCoreApplication.translate("MainWindow", u"512", None))
        self.tileSizeComboBox.setItemText(1, QCoreApplication.translate("MainWindow", u"384", None))
        self.tileSizeComboBox.setItemText(2, QCoreApplication.translate("MainWindow", u"256", None))
        self.tileSizeComboBox.setItemText(3, QCoreApplication.translate("MainWindow", u"128", None))
        self.tileSizeComboBox.setItemText(4, QCoreApplication.translate("MainWindow", u"64", None))
        self.label_42.setText(QCoreApplication.translate("MainWindow", u"Interpolate Settings", None))
        self.label_70.setText(QCoreApplication.translate("MainWindow", u"Dynamic Scaled Flow (Pytorch Only)", None))
        self.dynamicScaledOpticalFlowCheckBox.setText("")
        self.label_68.setText(QCoreApplication.translate("MainWindow", u"Ensemble (Pytorch/TensorRT Only)", None))
        self.ensembleCheckBox.setText("")
        # Tooltips are catalogue documents assembled from parts (`src/ui/text/i18n.py::tooltip`), so they are rebuilt in
        # this pass: a `setToolTip` left in `build()` keeps the language the page was built in.
        self.benchmarkModeCheckBox.setToolTip(i18n.tooltip(
            'Perform processing without outputing new video. This tests the raw performance of the inference.'
        ))
        self.tilingCheckBox.setToolTip(i18n.tooltip(
            'Split up processing upscaled frames into chunks.',
            'Lowers VRAM usage, but also slows down render.',
            'Only use when render failes due to VRAM limits.'
        ))
        self.dynamicScaledOpticalFlowCheckBox.setToolTip(i18n.tooltip(
            'Scales optical flow based on the difference between frames.',
            'Helps with anime interpolation.'
        ))
        self.ensembleCheckBox.setToolTip(i18n.tooltip(
            'Ensembles flow, can produce better results.',
            'Only compadible with older RIFE models and GMFSS'
        ))
