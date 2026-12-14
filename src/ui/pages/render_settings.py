"""Page `render_settings` (QWidget), split out of the Designer-generated mainwindow.py.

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
# The page builds the toolkit's own controls: `Text` where the Designer had a `QLabel`, `ComboBox` for a `QComboBox`,
# `CheckBox` for a `QCheckBox` and `DoubleSpinBox` for a `QSpinBox`. Every stepped value in the app uses the toolkit's
# VERTICAL step gutter (`DoubleSpinBox(show_step_buttons=True)`, the shape Qt's own `QSpinBox` has) - the wide
# two-button `Stepper` is no longer built anywhere (owner, 2026-12-04: one app, two stepper shapes). Nothing here
# needs a Qt-shaped compatibility adapter.
from sli_ui_toolkit.ui.managers.ui_scale import scaled_px
from sli_ui_toolkit.widgets import CheckBox, ComboBox, DoubleSpinBox, SurfacePanel, Text
from src.ui.widgets.combo_width import cap_combo_to_row
from ..text.typography import apply, BODY_PT
from src.ui.pages.handles import RenderSettingsHandles
from ..layout.scale_follower import ScaleFollower
from ..text import i18n

#: Qt's spin-box text alignment (`QAbstractSpinBox().alignment()` is AlignLeft|AlignVCenter); the toolkit field
#: defaults to centre, which would move every value to the middle of its box.
SPIN_ALIGNMENT = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter

#: The render rows' design gap in DESIGN px (the Designer's 10 between every label and its control).
ROW_GAP_PX = 10


def _row_checkbox(parent) -> CheckBox:
    """A toolkit `CheckBox` shaped for an RVE settings row.

    Two statements the row needs and the toolkit control does not carry as constructor arguments:

    * **the row size.** `CheckBox` builds on `Button`'s standalone control size, so an empty box is a fixed 36x36
      square (measured offscreen: `minimumSize() == maximumSize() == 36x36`, hint 24x30). RVE's row box is the
      indicator plus its label - the row's own height decides - so the square is released here.
    * **Qt's signal spelling.** RVE's glue binds `stateChanged(int)` (`src/ui/tabs/SettingsTab.py` writes the setting from
      it). The toolkit declares `stateChanged`, but emits it from `setCheckState` only: a plain two-state click or
      `setChecked` emits `toggled(bool)` alone (measured), so without this line a click would never be persisted.

    Both belong in the toolkit's `CheckBox` (a `size=` for a row shape, `stateChanged` on every state change); until
    it grows them they are stated once here instead of once per widget.
    """
    box = CheckBox(parent=parent)
    box.setMinimumSize(0, 0)
    box.setMaximumSize(16777215, 16777215)
    box.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
    box.toggled.connect(lambda checked: box.stateChanged.emit(2 if checked else 0))
    return box


def _gpu_tooltip(backend: str, count: int) -> str:
    """A GPU-id row's tooltip document for one device count.

    The title is a catalogue part; the reason line is state the page reports (0 devices, exactly one, or a choice),
    so the count decides it. Both the build-time pass and `apply_gpu_counts` go through here, which is why a language
    switch keeps whatever reason the row is showing instead of falling back to the "choose an id" text.
    """
    title = f"{backend} GPU ID -"
    if count == 0:
        return i18n.tooltip(
            title,
            f"This backend reports no GPU: {backend} was not detected, so there is no id to choose.",
        )
    if count == 1:
        return i18n.tooltip(
            title,
            f"This backend reports one GPU (id 0): there is nothing to choose.",
        )
    return i18n.tooltip(title, f"Sets what GPU is used for {backend}")


class RenderSettingsPage:
    """`render_settings` - placed by its parent with `addTab`."""

    page_id = "renderSettings"

    def build(self):
        """Build the widget tree and return the page root."""
        self.renderSettings = SurfacePanel(background_token="surface.page")
        self.renderSettings.setObjectName(u"renderSettings")
        self.verticalLayout_22 = QVBoxLayout(self.renderSettings)
        self.verticalLayout_22.setObjectName(u"verticalLayout_22")
        self.renderSettingsContainer = QWidget(self.renderSettings)
        self.renderSettingsContainer.setObjectName(u"renderSettingsContainer")
        self.verticalLayout_12 = QVBoxLayout(self.renderSettingsContainer)
        self.verticalLayout_12.setObjectName(u"verticalLayout_12")
        self.precisionSettingsContainer = QHBoxLayout()
        self.precisionSettingsContainer.setObjectName(u"precisionSettingsContainer")
        self.label_3 = Text(parent=self.renderSettingsContainer)
        self.label_3.setObjectName(u"label_3")
        apply(self.label_3, BODY_PT)
        self.precisionSettingsContainer.addWidget(self.label_3)
        self.precision = ComboBox(self.renderSettingsContainer)
        self.precision.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        cap_combo_to_row(self.precision)
        self.precision.addItem("")
        self.precision.addItem("")
        self.precision.addItem("")
        self.precision.setObjectName(u"precision")
        self.precisionSettingsContainer.addWidget(self.precision)
        self.verticalLayout_12.addLayout(self.precisionSettingsContainer)
        self.tensorRTOptLevelSettingsContainer = QHBoxLayout()
        self.tensorRTOptLevelSettingsContainer.setObjectName(u"tensorRTOptLevelSettingsContainer")
        self.label_15 = Text(parent=self.renderSettingsContainer)
        self.label_15.setObjectName(u"label_15")
        apply(self.label_15, BODY_PT)
        self.tensorRTOptLevelSettingsContainer.addWidget(self.label_15)
        self.tensorrt_optimization_level = ComboBox(self.renderSettingsContainer)
        self.tensorrt_optimization_level.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        cap_combo_to_row(self.tensorrt_optimization_level)
        self.tensorrt_optimization_level.addItem("")
        self.tensorrt_optimization_level.addItem("")
        self.tensorrt_optimization_level.addItem("")
        self.tensorrt_optimization_level.addItem("")
        self.tensorrt_optimization_level.addItem("")
        self.tensorrt_optimization_level.addItem("")
        self.tensorrt_optimization_level.setObjectName(u"tensorrt_optimization_level")
        self.tensorRTOptLevelSettingsContainer.addWidget(self.tensorrt_optimization_level)
        self.verticalLayout_12.addLayout(self.tensorRTOptLevelSettingsContainer)
        self.horizontalLayout_67 = QHBoxLayout()
        self.horizontalLayout_67.setObjectName(u"horizontalLayout_67")
        self.label_88 = Text(parent=self.renderSettingsContainer)
        self.label_88.setObjectName(u"label_88")
        apply(self.label_88, BODY_PT)
        self.horizontalLayout_67.addWidget(self.label_88)
        self.horizontalSpacer_34 = QSpacerItem(488, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        self.horizontalLayout_67.addItem(self.horizontalSpacer_34)
        self.auto_hdr_mode = _row_checkbox(self.renderSettingsContainer)
        self.auto_hdr_mode.setObjectName(u"auto_hdr_mode")
        sizePolicy12 = QSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
        sizePolicy12.setHorizontalStretch(0)
        sizePolicy12.setVerticalStretch(0)
        sizePolicy12.setHeightForWidth(self.auto_hdr_mode.sizePolicy().hasHeightForWidth())
        self.auto_hdr_mode.setSizePolicy(sizePolicy12)
        self.horizontalLayout_67.addWidget(self.auto_hdr_mode)
        self.verticalLayout_12.addLayout(self.horizontalLayout_67)
        self.tensorRTOptLevelSettingsContainer_3 = QHBoxLayout()
        self.tensorRTOptLevelSettingsContainer_3.setObjectName(u"tensorRTOptLevelSettingsContainer_3")
        self.label_84 = Text(parent=self.renderSettingsContainer)
        self.label_84.setObjectName(u"label_84")
        apply(self.label_84, BODY_PT)
        self.tensorRTOptLevelSettingsContainer_3.addWidget(self.label_84)
        self.horizontalSpacer_31 = QSpacerItem(40, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        self.tensorRTOptLevelSettingsContainer_3.addItem(self.horizontalSpacer_31)
        self.dynamic_tensorrt_engine = _row_checkbox(self.renderSettingsContainer)
        self.dynamic_tensorrt_engine.setObjectName(u"dynamic_tensorrt_engine")
        sizePolicy12.setHeightForWidth(self.dynamic_tensorrt_engine.sizePolicy().hasHeightForWidth())
        self.dynamic_tensorrt_engine.setSizePolicy(sizePolicy12)
        self.tensorRTOptLevelSettingsContainer_3.addWidget(self.dynamic_tensorrt_engine)
        self.verticalLayout_12.addLayout(self.tensorRTOptLevelSettingsContainer_3)
        self.precisionSettingsContainer_2 = QHBoxLayout()
        self.precisionSettingsContainer_2.setObjectName(u"precisionSettingsContainer_2")
        self.label_22 = Text(parent=self.renderSettingsContainer)
        self.label_22.setObjectName(u"label_22")
        apply(self.label_22, BODY_PT)
        self.precisionSettingsContainer_2.addWidget(self.label_22)
        self.horizontalSpacer_15 = QSpacerItem(40, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        self.precisionSettingsContainer_2.addItem(self.horizontalSpacer_15)
        self.uhd_mode = _row_checkbox(self.renderSettingsContainer)
        self.uhd_mode.setObjectName(u"uhd_mode")
        self.precisionSettingsContainer_2.addWidget(self.uhd_mode)
        self.verticalLayout_12.addLayout(self.precisionSettingsContainer_2)
        self.precisionSettingsContainer_4 = QHBoxLayout()
        self.precisionSettingsContainer_4.setObjectName(u"precisionSettingsContainer_4")
        self.label_45 = Text(parent=self.renderSettingsContainer)
        self.label_45.setObjectName(u"label_45")
        apply(self.label_45, BODY_PT)
        self.precisionSettingsContainer_4.addWidget(self.label_45)
        # `alignment=` is Qt's spin-box alignment (`QAbstractSpinBox` is left-aligned); the toolkit field defaults to
        # centre and would move the value into the middle of its box. The field is the SAME control the pipeline deck
        # rows build (`DoubleSpinBox(show_step_buttons=True)`): one narrow vertical gutter. `single_step=1` with
        # `decimals=0` keeps the integer id range/clamp and the text the settings glue stores (`textChanged` ->
        # `text()`), and the toolkit steps PageUp/PageDown and one wheel notch by `single_step`, like the `Stepper`
        # this replaced.
        self.ncnn_gpu_id = DoubleSpinBox(self.renderSettingsContainer, single_step=1, decimals=0,
            show_step_buttons=True, alignment=SPIN_ALIGNMENT)
        self.ncnn_gpu_id.setObjectName(u"ncnn_gpu_id")
        self.ncnn_gpu_id.setMinimumSize(QSize(0, 0))
        self.precisionSettingsContainer_4.addWidget(self.ncnn_gpu_id)
        self.verticalLayout_12.addLayout(self.precisionSettingsContainer_4)
        self.precisionSettingsContainer_3 = QHBoxLayout()
        self.precisionSettingsContainer_3.setObjectName(u"precisionSettingsContainer_3")
        self.label_43 = Text(parent=self.renderSettingsContainer)
        self.label_43.setObjectName(u"label_43")
        apply(self.label_43, BODY_PT)
        self.precisionSettingsContainer_3.addWidget(self.label_43)
        self.pytorch_gpu_id = DoubleSpinBox(self.renderSettingsContainer, single_step=1, decimals=0,
            show_step_buttons=True, alignment=SPIN_ALIGNMENT)
        self.pytorch_gpu_id.setObjectName(u"pytorch_gpu_id")
        self.pytorch_gpu_id.setMinimumSize(QSize(0, 0))
        self.precisionSettingsContainer_3.addWidget(self.pytorch_gpu_id)
        self.verticalLayout_12.addLayout(self.precisionSettingsContainer_3)
        # Rows are HORIZONTAL sub-layouts here, and the page is stretched to the tab pane: without a filler the box
        # layout shares that height among the rows themselves, so at 1920x1080 six rows were 132 px apart with their
        # controls floating in the middle of each band (measured 2026-11-22). The filler takes the slack.
        self._settingsFiller = QSpacerItem(0, 0, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding)
        self.verticalLayout_12.addItem(self._settingsFiller)
        self.verticalLayout_22.addWidget(self.renderSettingsContainer)
        self.tensorrt_optimization_level.setCurrentIndex(2)
        self._handles = RenderSettingsHandles(
            precision=self.precision,
            tensorrt_optimization_level=self.tensorrt_optimization_level,
            auto_hdr_mode=self.auto_hdr_mode,
            dynamic_tensorrt_engine=self.dynamic_tensorrt_engine,
            uhd_mode=self.uhd_mode,
            ncnn_gpu_id=self.ncnn_gpu_id,
            pytorch_gpu_id=self.pytorch_gpu_id,
        )
        # The page pass needs a QObject to walk; the relay is that object and forwards
        # `retranslate(lang)` to this builder (`src/ui/text/i18n.py`).
        i18n.bind_page(self, self.renderSettings)
        self.retranslate()
        # Construction is the first run of the page's one size statement; the follower re-runs it on a factor change.
        self._scale = ScaleFollower(self.renderSettings, self._apply_scale)
        return self.renderSettings

    def apply_gpu_counts(self, *, ncnn_gpu_count: int, pytorch_gpu_count: int) -> None:
        """State each GPU-id row's honest control from the backend's device COUNT.

        The report carries counts (see `src/ui/use_cases/startup.py`), and this page owns what a count means for its
        own rows - the glue passes numbers, never widgets:

        * ``0`` devices -> the whole row (label and stepper) is disabled, and the tooltip names the backend. An
          enabled arrow over the old empty range is exactly the "dead stepper" the owner reported, and a live field
          would invite an id the backend cannot use.
        * ``1`` device -> the id is fixed at ``0``: the stepper is disabled but still shows the value, so it reads
          as "the only GPU", not as an arrow that cannot move.
        * ``2+`` -> the stepper is live over ``0 .. count - 1``, which is what the field actually is (a MAXIMUM id).

        Called again after a settings reset keeps the same statement; `setValue` clamps to the range, so a stale
        stored id cannot survive on a machine with fewer devices. The counts are remembered so a language switch
        rebuilds each row's tooltip with the same reason it showed before the switch.
        """
        self._gpu_counts = (ncnn_gpu_count, pytorch_gpu_count)
        self._apply_gpu_row(self.label_45, self.ncnn_gpu_id, "NCNN", ncnn_gpu_count)
        self._apply_gpu_row(self.label_43, self.pytorch_gpu_id, "PyTorch", pytorch_gpu_count)

    @staticmethod
    def _apply_gpu_row(label, stepper, backend: str, count: int) -> None:
        """One row's answer for one backend: the control state and its range."""
        count = max(0, int(count))
        label.setEnabled(count > 0)
        stepper.setEnabled(count > 1)
        stepper.setMaximum(max(0, count - 1))
        tooltip = _gpu_tooltip(backend, count)
        label.setToolTip(tooltip)
        stepper.setToolTip(tooltip)

    def _apply_scale(self) -> None:
        """Resolve this page's design gap at the factor in force now (never at import)."""
        gap = scaled_px(ROW_GAP_PX)
        for layout in (self.precisionSettingsContainer, self.tensorRTOptLevelSettingsContainer,
                       self.horizontalLayout_67, self.tensorRTOptLevelSettingsContainer_3,
                       self.precisionSettingsContainer_2, self.precisionSettingsContainer_4,
                       self.precisionSettingsContainer_3):
            layout.setSpacing(gap)

    def retranslate(self, language: str | None = None) -> None:
        self.label_3.setText(QCoreApplication.translate("MainWindow", u"Precision", None))
        self.precision.setItemText(0, u"auto")
        self.precision.setItemText(1, u"float16")
        self.precision.setItemText(2, u"float32")
        self.label_15.setText(QCoreApplication.translate("MainWindow", u"TensorRT Optimization Level", None))
        self.tensorrt_optimization_level.setItemText(0, u"auto")
        self.tensorrt_optimization_level.setItemText(1, QCoreApplication.translate("MainWindow", u"1", None))
        self.tensorrt_optimization_level.setItemText(2, QCoreApplication.translate("MainWindow", u"2", None))
        self.tensorrt_optimization_level.setItemText(3, QCoreApplication.translate("MainWindow", u"3", None))
        self.tensorrt_optimization_level.setItemText(4, QCoreApplication.translate("MainWindow", u"4", None))
        self.tensorrt_optimization_level.setItemText(5, QCoreApplication.translate("MainWindow", u"5", None))
        self.label_88.setText(QCoreApplication.translate("MainWindow", u"Auto HDR Mode", None))
        self.auto_hdr_mode.setText("")
        self.label_84.setText(QCoreApplication.translate("MainWindow", u"TensorRT Dynamic Engine", None))
        self.dynamic_tensorrt_engine.setText("")
        self.label_22.setText(QCoreApplication.translate("MainWindow", u"Interpolation UHD Mode", None))
        self.uhd_mode.setText("")
        self.label_45.setText(QCoreApplication.translate("MainWindow", u"NCNN GPU ID", None))
        self.label_43.setText(QCoreApplication.translate("MainWindow", u"PyTorch GPU ID", None))
        # Tooltips are catalogue documents assembled from parts (`src/ui/text/i18n.py::tooltip`), so they are rebuilt with
        # the labels: a `setToolTip` left in `build()` keeps the language the page was built in. The two GPU rows use
        # the counts the glue last reported, so the switch re-words the reason rather than replacing it.
        self.precision.setToolTip(i18n.tooltip(
            'Precision:',
            '- Auto: Defaults to float16 if the GPU is supported (RTX 20 series and up)',
            '- Float16: Faster inference and less VRAM usage.',
            '- Float32: Slower inference and more VRAM usage, supported on more GPUS.'
        ))
        self.tensorrt_optimization_level.setToolTip(i18n.tooltip(
            'TensorRT Optimization Level:',
            '- Lower means less optimization, but faster engine generation time.',
            '- Higher means more optimization, but slower engine generation time.'
        ))
        self.auto_hdr_mode.setToolTip(i18n.tooltip(
            'Auto HDR Mode',
            '- Auto enables HDR mode if RVE detects that the video that is being rendered is HDR. This will cause slower rendering if the video is HDR.',
            '- HDR is only color tested on x264 and x265 encoders.',
            '- The preview colors may be distorted as the preview itself is not HDR.'
        ))
        self.dynamic_tensorrt_engine.setToolTip(i18n.tooltip(
            'TensorRT Dynamic Engine:',
            '- Enables TensorRT to build for many different resolutions in one engine.'
        ))
        self.uhd_mode.setToolTip(i18n.tooltip(
            'Saves VRAM and speeds up inference at resolutions above 1080p by calculating flow at a lower resolution. (GMFSS/GIMM)'
        ))
        ncnn_count, pytorch_count = getattr(self, "_gpu_counts", None) or (2, 2)
        self.ncnn_gpu_id.setToolTip(_gpu_tooltip("NCNN", ncnn_count))
        self.pytorch_gpu_id.setToolTip(_gpu_tooltip("PyTorch", pytorch_count))
        # The labels carry the same tooltip only once the glue has reported device counts (`apply_gpu_counts` sets
        # both); restating them here is what keeps that row's explanation in the new language too.
        if getattr(self, "_gpu_counts", None) is not None:
            self.label_45.setToolTip(_gpu_tooltip("NCNN", ncnn_count))
            self.label_43.setToolTip(_gpu_tooltip("PyTorch", pytorch_count))
