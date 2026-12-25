"""Page `rve_settings` (QWidget), split out of the Designer-generated mainwindow.py.

Hand-maintained since 2026-11-23: the tree is the Designer's, the controls are the toolkit's. The Designer is no longer
a reference in this tree - the fixture, the splitter that emitted these pages and every "matches the Designer" gate
were removed - so this page answers to `tests/test_toolkit_native.py`: the toolkit's controls and type scale,
`layout.addStretch()` instead of a `QSpacerItem`, and no new `name_<N>` object name or wrapper `QWidget` beyond the
counts that gate records.
"""

from __future__ import annotations

from PySide6.QtCore import (QCoreApplication, Qt)
from PySide6.QtWidgets import (QHBoxLayout, QSizePolicy, QSpacerItem, QVBoxLayout,
    QWidget)
import resources_rc  # noqa: F401 - registers the compiled Qt resources
# The page builds the toolkit's own controls: `Text` where the Designer had a `QLabel`, `CheckBox` where it had a
# `QCheckBox`, `Button` where it had a `QPushButton`. Nothing here needs a Qt-shaped compatibility adapter.
from sli_ui_toolkit.widgets import Button, CheckBox, ComboBox, Slider, SurfacePanel, Text
from ..text.typography import apply, available_families, BODY_PT
from src.ui.pages.handles import AppSettingsHandles
from sli_ui_toolkit.managers import MAX_FACTOR, MIN_FACTOR
from ..text import i18n
from ..layout.layout_metrics import scale_layout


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


class RveSettingsPage:
    """`rve_settings` - placed by its parent with `addTab`."""

    page_id = "rveSettings"

    def build(self):
        """Build the widget tree and return the page root."""
        self.rveSettings = SurfacePanel(background_token="surface.page")
        self.rveSettings.setObjectName(u"rveSettings")
        self.verticalLayout_23 = QVBoxLayout(self.rveSettings)
        self.verticalLayout_23.setObjectName(u"verticalLayout_23")
        self.GUIOptionsContainer = QWidget(self.rveSettings)
        self.GUIOptionsContainer.setObjectName(u"GUIOptionsContainer")
        self.verticalLayout_20 = QVBoxLayout(self.GUIOptionsContainer)
        self.verticalLayout_20.setObjectName(u"verticalLayout_20")
        self.verticalLayout_20.setContentsMargins(0, -1, -1, -1)
        self.previewEnabledContainer = QWidget(self.GUIOptionsContainer)
        self.previewEnabledContainer.setObjectName(u"previewEnabledContainer")
        self.horizontalLayout_21 = QHBoxLayout(self.previewEnabledContainer)
        scale_layout(self.horizontalLayout_21, spacing=0)
        self.horizontalLayout_21.setObjectName(u"horizontalLayout_21")
        scale_layout(self.horizontalLayout_21, margins=(0, 0, 0, 0))
        self.label_19 = Text(parent=self.previewEnabledContainer)
        self.label_19.setObjectName(u"label_19")
        apply(self.label_19, BODY_PT)
        self.horizontalLayout_21.addWidget(self.label_19)
        self.horizontalSpacer_2 = QSpacerItem(40, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        self.horizontalLayout_21.addItem(self.horizontalSpacer_2)
        self.preview_enabled = _row_checkbox(self.previewEnabledContainer)
        self.preview_enabled.setObjectName(u"preview_enabled")
        self.horizontalLayout_21.addWidget(self.preview_enabled)
        self.verticalLayout_20.addWidget(self.previewEnabledContainer)
        self.discordRPCSettingsContainer = QWidget(self.GUIOptionsContainer)
        self.discordRPCSettingsContainer.setObjectName(u"discordRPCSettingsContainer")
        self.horizontalLayout_12 = QHBoxLayout(self.discordRPCSettingsContainer)
        scale_layout(self.horizontalLayout_12, spacing=10)
        self.horizontalLayout_12.setObjectName(u"horizontalLayout_12")
        scale_layout(self.horizontalLayout_12, margins=(0, 0, 0, 0))
        self.label_23 = Text(parent=self.discordRPCSettingsContainer)
        self.label_23.setObjectName(u"label_23")
        apply(self.label_23, BODY_PT)
        self.horizontalLayout_12.addWidget(self.label_23)
        self.horizontalSpacer_5 = QSpacerItem(40, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        self.horizontalLayout_12.addItem(self.horizontalSpacer_5)
        self.discord_rich_presence = _row_checkbox(self.discordRPCSettingsContainer)
        self.discord_rich_presence.setObjectName(u"discord_rich_presence")
        self.horizontalLayout_12.addWidget(self.discord_rich_presence)
        self.verticalLayout_20.addWidget(self.discordRPCSettingsContainer)
        # The pixel-format depth warning's switch. A layout, not a wrapper QWidget (the same
        # row shape as the language row below: bare wrappers are counted on purpose).
        self.pixelFormatDepthWarningLayout = QHBoxLayout()
        scale_layout(self.pixelFormatDepthWarningLayout, spacing=10)
        scale_layout(self.pixelFormatDepthWarningLayout, margins=(0, 0, 0, 0))
        self.pixelFormatDepthWarningLabel = Text(parent=self.GUIOptionsContainer)
        self.pixelFormatDepthWarningLabel.setObjectName(u"pixelFormatDepthWarningLabel")
        apply(self.pixelFormatDepthWarningLabel, BODY_PT)
        self.pixelFormatDepthWarningLayout.addWidget(self.pixelFormatDepthWarningLabel)
        self.pixelFormatDepthWarningLayout.addStretch(1)
        self.pixel_format_depth_warning = _row_checkbox(self.GUIOptionsContainer)
        self.pixel_format_depth_warning.setObjectName(u"pixel_format_depth_warning")
        self.pixelFormatDepthWarningLayout.addWidget(self.pixel_format_depth_warning)
        self.verticalLayout_20.addLayout(self.pixelFormatDepthWarningLayout)
        # Show/hide the temporal reuse mode selector on the upscale card. A layout, not a wrapper
        # QWidget, matching the pixel-format row above (the page's bare-wrapper count is pinned).
        self.showReuseSelectorLayout = QHBoxLayout()
        scale_layout(self.showReuseSelectorLayout, spacing=10)
        scale_layout(self.showReuseSelectorLayout, margins=(0, 0, 0, 0))
        self.showReuseSelectorLabel = Text(parent=self.GUIOptionsContainer)
        self.showReuseSelectorLabel.setObjectName(u"showReuseSelectorLabel")
        apply(self.showReuseSelectorLabel, BODY_PT)
        self.showReuseSelectorLayout.addWidget(self.showReuseSelectorLabel)
        self.showReuseSelectorLayout.addStretch(1)
        self.show_reuse_selector = _row_checkbox(self.GUIOptionsContainer)
        self.show_reuse_selector.setObjectName(u"show_reuse_selector")
        self.showReuseSelectorLayout.addWidget(self.show_reuse_selector)
        self.verticalLayout_20.addLayout(self.showReuseSelectorLayout)
        # The interface language. A layout, not a wrapper QWidget: the row is a line of content, and the page already
        # has the column that stacks it (`test_toolkit_native.py` counts bare wrappers on purpose).
        self.languageLayout = QHBoxLayout()
        scale_layout(self.languageLayout, spacing=10)
        scale_layout(self.languageLayout, margins=(0, 0, 0, 0))
        # The combo carries the language code as item data and the endonym as its text, so a user hunting for Russian
        # reads "Русский" whatever language the app is in. Applying it is `SettingsTab.applyLanguageSetting` (the
        # page builds the control, the glue owns the setting): the switch is a toolkit fan-out, not a restart.
        self.languageLabel = Text()
        self.languageLabel.setObjectName(u"languageLabel")
        apply(self.languageLabel, BODY_PT)
        self.languageLayout.addWidget(self.languageLabel)
        self.languageLayout.addStretch(1)
        self.language = ComboBox()
        self.language.setObjectName(u"language")
        # QComboBox's own policy: as wide as its longest item, exactly as tall as its hint (the toolkit combo would
        # otherwise take the row's spare width).
        self.language.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        for _code in i18n.LANGUAGES:
            self.language.addItem(i18n.language_name(_code), _code)
        self.language.setCurrentIndex(max(0, self.language.findData(i18n.current_language())))
        self.languageLayout.addWidget(self.language)
        self.verticalLayout_20.addLayout(self.languageLayout)
        # The interface font family, the language row's sibling. The combo lists what this machine can actually
        # render, the bundled face first (`src/ui/text/typography.py::available_families`); the item data and the text are
        # the same family name, because unlike a language code a family has no separate endonym. Applying and
        # persisting it is the shell's one builder (`src/ui/shell/window.py`), which also restores it at startup: the
        # page builds the control, the user of the setting applies it through `UiFont`.
        self.fontFamilyLayout = QHBoxLayout()
        scale_layout(self.fontFamilyLayout, spacing=10)
        scale_layout(self.fontFamilyLayout, margins=(0, 0, 0, 0))
        self.fontFamilyLabel = Text()
        self.fontFamilyLabel.setObjectName(u"fontFamilyLabel")
        apply(self.fontFamilyLabel, BODY_PT)
        self.fontFamilyLayout.addWidget(self.fontFamilyLabel)
        self.fontFamilyLayout.addStretch(1)
        self.font_family = ComboBox()
        self.font_family.setObjectName(u"font_family")
        # QComboBox's own policy: as wide as its longest item, exactly as tall as its hint - the same statement as
        # the language row, so the two neighbouring controls cannot drift apart.
        self.font_family.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        # Default is the bundled Fira Mono Medium face (the "link" to the one shipped face); System clears the
        # override so UiFont follows the application face. The bundled family is not repeated as a third spelling;
        # the remaining entries are the families this machine reports.
        from ..text import bundled_fonts
        from ..settings.settings_store import SYSTEM_FONT_FAMILY

        self.font_family.addItem(QCoreApplication.translate("MainWindow", u"Default", None), "")
        self.font_family.addItem(QCoreApplication.translate("MainWindow", u"System", None), SYSTEM_FONT_FAMILY)
        for _family in available_families():
            if _family == bundled_fonts.FAMILY:
                continue
            self.font_family.addItem(_family, _family)
        self.fontFamilyLayout.addWidget(self.font_family)
        self.verticalLayout_20.addLayout(self.fontFamilyLayout)
        # The interface SCALE, the two rows above's sibling (measured 2026-12-04).
        # the sibling app's control is a FREE slider over the factor, not a preset list: range 50..250 in hundredths (the
        # same 0.5..2.5 `UiScale.set_factor` clamps to), any step available, and a persistent readout of the actual
        # factor on the right. Copied rather than invented, so the two apps answer the same gesture the same way.
        # Applying and persisting is the shell's one path (`src/ui/shell/window.py`), which also restores it before any
        # page is built.
        self.uiScaleContainer = QWidget(self.GUIOptionsContainer)
        self.uiScaleContainer.setObjectName(u"uiScaleContainer")
        self.uiScaleLayout = QHBoxLayout(self.uiScaleContainer)
        scale_layout(self.uiScaleLayout, spacing=10)
        scale_layout(self.uiScaleLayout, margins=(0, 0, 0, 0))
        self.uiScaleLabel = Text()
        self.uiScaleLabel.setObjectName(u"uiScaleLabel")
        apply(self.uiScaleLabel, BODY_PT)
        self.uiScaleLayout.addWidget(self.uiScaleLabel)
        self.ui_scale = Slider(parent=self.uiScaleContainer)
        self.ui_scale.setObjectName(u"ui_scale")
        self.ui_scale.setOrientation(Qt.Orientation.Horizontal)
        self.ui_scale.setRange(int(round(MIN_FACTOR * 100)), int(round(MAX_FACTOR * 100)))
        # One notch is five hundredths, a page is ten: fine enough to land on 1.25, coarse enough that a keyboard user
        # does not need twenty presses.
        self.ui_scale.setSingleStep(5)
        self.ui_scale.setPageStep(10)
        self.ui_scale.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.uiScaleLayout.addWidget(self.ui_scale, 1)
        # The readout the sibling app keeps beside the track: the slider's VALUE is 50..250, which says nothing to a user;
        # the factor does. A minimum width keeps the track's geometry stable as the text changes 1.00 -> 1.25.
        self.uiScaleValue = Text()
        self.uiScaleValue.setObjectName(u"uiScaleValue")
        apply(self.uiScaleValue, BODY_PT)
        self.uiScaleValue.setMinimumWidth(44)
        self.uiScaleLayout.addWidget(self.uiScaleValue)
        self.verticalLayout_20.addWidget(self.uiScaleContainer)
        # The LOOK, the same row shape as the two above. Two entries, one per palette the app registers
        # (`src/ui/theme/toolkit_theme.py`); the item data is the theme name the settings file stores.
        self.themeLayout = QHBoxLayout()
        self.themeLayout.setSpacing(10)
        self.themeLayout.setContentsMargins(0, 0, 0, 0)
        self.themeLabel = Text()
        self.themeLabel.setObjectName(u"themeLabel")
        apply(self.themeLabel, BODY_PT)
        self.themeLayout.addWidget(self.themeLabel)
        self.themeLayout.addStretch(1)
        self.theme = ComboBox()
        self.theme.setObjectName(u"theme")
        self.theme.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        for _name in ("dark", "light"):
            self.theme.addItem(_name.capitalize(), _name)
        self.themeLayout.addWidget(self.theme)
        self.verticalLayout_20.addLayout(self.themeLayout)
        self.widget_29 = QWidget(self.GUIOptionsContainer)
        self.widget_29.setObjectName(u"widget_29")
        self.verticalLayout_35 = QVBoxLayout(self.widget_29)
        self.verticalLayout_35.setObjectName(u"verticalLayout_35")
        scale_layout(self.verticalLayout_35, margins=(0, 0, 0, 0))
        self.openRVEFolderBtn = Button(parent=self.widget_29, text="", variant="surface",
            content_align=Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            content_padding=(10, 5, 10, 5), corner_radius=10, size=(0, 0))
        self.openRVEFolderBtn.setObjectName(u"openRVEFolderBtn")
        # QPushButton's own policy (as wide as it needs, exactly as tall as its hint): the toolkit button is happy to
        # fill the cell, which turns a row button into a slab when the page is taller than its contents. `size=(0, 0)`
        # above drops the standalone 36x36 control size; this states the row's share.
        self.openRVEFolderBtn.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
        self.openRVEFolderBtn.setContextMenuPolicy(Qt.ContextMenuPolicy.NoContextMenu)
        self.verticalLayout_35.addWidget(self.openRVEFolderBtn)
        self.verticalLayout_20.addWidget(self.widget_29)
        # Rows, not a stack: the tab page is stretched to the pane, and without a filler the box layout shares that
        # height among the rows - at 1920x1080 the three rows sat 275 px apart with the switch floating in the middle of
        # each band (measured 2026-11-22). The filler takes the slack; a row keeps its own height.
        self._settingsFiller = QSpacerItem(0, 0, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding)
        self.verticalLayout_20.addItem(self._settingsFiller)
        self.verticalLayout_23.addWidget(self.GUIOptionsContainer)
        self._handles = AppSettingsHandles(
            preview_enabled=self.preview_enabled,
            show_reuse_selector=self.show_reuse_selector,
            discord_rich_presence=self.discord_rich_presence,
            pixel_format_depth_warning=self.pixel_format_depth_warning,
            language=self.language,
            openRVEFolderBtn=self.openRVEFolderBtn,
        )
        # The page pass needs a QObject to walk; the relay is that object and forwards
        # `retranslate(lang)` to this builder (`src/ui/text/i18n.py`).
        i18n.bind_page(self, self.rveSettings)
        self.retranslate()
        return self.rveSettings

    def retranslate(self, language: str | None = None) -> None:
        self.label_19.setText(QCoreApplication.translate("MainWindow", u"Preview Enabled", None))
        self.preview_enabled.setText("")
        self.label_23.setText(QCoreApplication.translate("MainWindow", u"Discord Rich Presence", None))
        self.discord_rich_presence.setText("")
        self.pixelFormatDepthWarningLabel.setText(QCoreApplication.translate(
            "MainWindow", u"Warn If Pixel Depth Is Below Source", None))
        self.pixel_format_depth_warning.setText("")
        self.showReuseSelectorLabel.setText(QCoreApplication.translate(
            "MainWindow", u"Show Frame Reuse Mode Selector", None))
        self.show_reuse_selector.setText("")
        self.languageLabel.setText(QCoreApplication.translate("MainWindow", u"Language", None))
        self.fontFamilyLabel.setText(QCoreApplication.translate("MainWindow", u"Font Family", None))
        self.uiScaleLabel.setText(QCoreApplication.translate("MainWindow", u"Interface Scale", None))
        self.themeLabel.setText(QCoreApplication.translate("MainWindow", u"Appearance", None))
        self.theme.setItemText(0, QCoreApplication.translate("MainWindow", u"Dark", None))
        self.theme.setItemText(1, QCoreApplication.translate("MainWindow", u"Light", None))
        self.font_family.setItemText(0, QCoreApplication.translate("MainWindow", u"Default", None))
        self.font_family.setItemText(1, QCoreApplication.translate("MainWindow", u"System", None))
        self.openRVEFolderBtn.setText(QCoreApplication.translate("MainWindow", u"Open RVE Folder", None))
        # A tooltip is a catalogue document assembled from parts (`src/ui/text/i18n.py::tooltip`): it is rebuilt here with
        # the labels, not left at the language the page was built in.
        self.discord_rich_presence.setToolTip(i18n.tooltip(
            'Show REAL Video Enhancer in discord.'
        ))
        self.pixel_format_depth_warning.setToolTip(i18n.tooltip(
            'Pixel Format Depth Warning:',
            '- When the chosen format is shallower than the source video, the Video Pixel Format '
            'field gets a red border and the format matching the source is highlighted in its list.',
            '- Turn this off if you deliberately encode at a lower bit depth.'
        ))
