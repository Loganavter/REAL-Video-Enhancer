"""Page `settingsPage` (QWidget), split out of the Designer-generated mainwindow.py.

Hand-maintained since 2026-11-23: the tree is the Designer's, the controls are the toolkit's. The Designer is no longer
a reference in this tree - the fixture, the splitter that emitted these pages and every "matches the Designer" gate
were removed - so this page answers to `tests/contracts/test_toolkit_native.py`: the toolkit's controls and type scale,
`layout.addStretch()` instead of a `QSpacerItem`, and no new `name_<N>` object name or wrapper `QWidget` beyond the
counts that gate records.
"""

from __future__ import annotations

from PySide6.QtCore import (QEvent, QObject, QSize, Qt)
from PySide6.QtGui import QResizeEvent
from PySide6.QtWidgets import (QApplication, QHBoxLayout, QSizePolicy, QSpacerItem, QVBoxLayout,
    QWidget)
import resources_rc  # noqa: F401 - registers the compiled Qt resources
# The page body is a toolkit scroll area and its tab strip the toolkit's tab host: a stock `QScrollArea`/`QTabWidget`
# paints through the widget style (so the page QSS styled them) while these paint themselves and read theme tokens.
# `Button` is the toolkit's `QPushButton`; the page imports no compatibility adapter.
from sli_ui_toolkit.widgets import Button, SurfacePanel, SurfaceScrollArea, TopTabHost
from ..widgets.tab_strip import TAB_HEIGHT, TabStripHost, overflow_style, tab_style
from src.ui.pages.handles import SettingsPageHandles
from ..text import i18n
from src.ui.pages.advanced_settings import AdvancedSettingsPage
from src.ui.pages.output_settings import OutputSettingsPage
from src.ui.pages.render_settings import RenderSettingsPage
from src.ui.pages.rve_settings import RveSettingsPage

#: RVE's window QSS scrollbar (`QScrollBar:vertical{width:8}`). A scroll area that RESERVES a bar must reserve this, not
#: the toolkit's default 10: measured on the settings rows, the 2 px difference narrowed every row.
STOCK_SCROLLBAR_WIDTH = 8


class _HiddenTabResizeSettle(QObject):
    """Re-deliver a hidden tab page's scroll-area resize after the tab host resized the page.

    `TopTabHost._fit_pages` resizes EVERY page (shown or hidden) so a later switch cannot paint at a stale size,
    but the page's scroll area only re-lays its viewport when it receives its own Resize event. For a hidden page
    that event is delivered a turn later, which is one frame of the viewport at Qt's 90x20 placeholder when the
    page is first shown (measured on this page's strip: `test_page_fit_box` caught the viewport moving from
    90x20 to 979x697 one turn after the switch). Sending the resize synchronously keeps the move out of the frame.
    """

    def __init__(self, host, page) -> None:
        super().__init__(host)
        self._host = host
        self._page = page

    def eventFilter(self, watched, event):  # noqa: N802 - Qt API
        if (watched is self._host.pages_stack or watched is self._page) and event.type() in (
                QEvent.Type.Resize, QEvent.Type.Show):
            # Run the host's own fit FIRST: it is the pass that gives every page the stack's new size. Then
            # re-deliver each page's scroll-area resize against the size that pass just applied (the host's
            # settle idiom reads `page.scroll_area`, which the alias in `build()` supplies).
            fit = getattr(self._host, "_fit_pages", None)
            if callable(fit):
                fit()
            from sli_ui_toolkit.managers import settle_layout
            for index in range(self._host.count()):
                page = self._host.widget(index)
                if page is None:
                    continue
                # A hidden page's layout is not activated by the host's settle pass, so its scroll area can still be
                # the placeholder size here. Settle the page deeply, then re-deliver the scroll area's own resize -
                # that is the event QAbstractScrollArea uses to lay out its viewport, and for a hidden page Qt has not
                # delivered it yet. The overlay bars ride the same event; positioning them here keeps their first
                # frame out of the stale-width geometry too.
                area = getattr(page, "scroll_area", None)
                settle_layout(page, area, deep=True)
                if area is not None and area.size().isValid() and not area.size().isEmpty():
                    QApplication.sendEvent(area, QResizeEvent(area.size(), area.size()))
                    position = getattr(area, "_position_scrollbars", None)
                    if callable(position):
                        position()
        return False


class SettingsPagePage:
    """`settingsPage` - placed by its parent with `addWidget`."""

    page_id = "settingsPage"

    def build(self):
        """Build the widget tree and return the page root."""
        # Layer C: no stylesheet. The page body is the toolkit's token-painted container; every rule this sheet carried
        # (the page colour, QLineEdit/QSpinBox and its arrow buttons/QTextEdit/QPushButton/QScrollArea, and the QTabBar
        # block) styled a widget that is now a toolkit control painting from tokens, or the background itself.
        # The page paints nothing: the shell's one rounded `surface.page` plate under the stack is the shared ground.
        self.settingsPage = SurfacePanel(background_token=None)
        self.settingsPage.setObjectName(u"settingsPage")
        self.verticalLayout_14 = QVBoxLayout(self.settingsPage)
        self.verticalLayout_14.setObjectName(u"verticalLayout_14")
        self.scrollArea = SurfaceScrollArea(self.settingsPage, surface_token=None, content_inset=1,
            scrollbar_width=STOCK_SCROLLBAR_WIDTH)
        self.scrollArea.setObjectName(u"scrollArea")
        # "No maximum" as the sentinel Qt defines for it, not the Designer's 112312. Both dimensions were already
        # unbounded in intent; 16777215 (`QWIDGETSIZE_MAX`) is the number that says so, and it is exempt in
        # `harness/scripts/ui_gates.py`. Measured: 16777215x112312 at 1.0 and at 2.0, and the scroll area's layout
        # width/height is the viewport either way, so the geometry does not move.
        self.scrollArea.setMaximumSize(QSize(16777215, 16777215))
        self.scrollArea.setWidgetResizable(True)
        self.scrollAreaWidgetContents = QWidget()
        self.scrollAreaWidgetContents.setObjectName(u"scrollAreaWidgetContents")
        # No `setGeometry`: the Designer's 1026x652 preview rect is overwritten by the resizable area on the first
        # layout (measured after settle: 1045x852 at 1.0, 989x842 at 2.0 - viewport both axes, the tab host decides
        # the height). A pinned rect is dead text, not a design length (`raw-chrome-px` in
        # `harness/scripts/ui_gates.py`).
        self.verticalLayout_18 = QVBoxLayout(self.scrollAreaWidgetContents)
        self.verticalLayout_18.setObjectName(u"verticalLayout_18")
        # RVE's `QTabBar::tab` rule, stated as the host's own constants instead of QSS the painter would ignore: the
        # Designer's tab is `padding: 6px` around a 12 pt line, i.e. 29 px tall, and its pane is a square transparent
        # box (`QTabWidget::pane { background: transparent }`, no radius), so `pane_radius=0` instead of the toolkit's
        # rounded 10 px pane (which would also inset the content by 10 px a side).
        # The same painted strip as the process page: one style lives in `src/ui/widgets/tab_strip.py`, so the two
        # cannot drift into two looks again. The overflow row's policy and the strip's host half live there too
        # (`overflow_style`, `TabStripHost`) for the same reason - one answer for both.
        strip_style = overflow_style(tab_style())
        self.tabWidget = TopTabHost(self.scrollAreaWidgetContents, tab_height=TAB_HEIGHT, pane_radius=0,
                                   pane_inset=(10, 5, 10, 5), chrome_inset=0, tab_radius=8,
                                   pane_fill_token=None, painted_tabs=True, tab_style=strip_style)
        self.tabWidget.setObjectName(u"tabWidget")
        # Strip order (measured 2026-12-04): RVE Settings, Output Settings, Render Settings, Advanced. The Advanced page
        # moved here from the process page's strip; it keeps its builder, widget and object names, so every control and
        # the window's `advanced` handles keep resolving by name.
        #
        # The pages are still CONSTRUCTED in the old order (Output, Render, RVE, Advanced), then RVE is inserted at the
        # front: the first page added is the one the host lays out while the settings page itself is still hidden, and
        # building a different page first left the old first tab (and its overlay scrollbars) at Qt's placeholder
        # geometry until the first show (measured: `test_page_fit_box`). Order on screen comes from `insertTab`, not
        # from construction.
        self.output_settings_page = OutputSettingsPage()
        self.outputSettings = self.output_settings_page.build()
        # `TopTabHost._fit_pages` settles each page with `page.scroll_area`; these Designer-named pages carry
        # `scrollArea_3`/`scrollArea_5`, so a HIDDEN tab's viewport stayed at Qt's 90x20 placeholder until the next
        # event-loop turn (measured on this page's switch: `test_page_fit_box`). The alias is the name the host's
        # settle idiom reads, so every tab lands on its final geometry in the same turn, shown or hidden.
        self.outputSettings.scroll_area = self.output_settings_page.scrollArea_3
        self.tabWidget.addTab(self.outputSettings, "")
        self.render_settings_page = RenderSettingsPage()
        self.renderSettings = self.render_settings_page.build()
        self.tabWidget.addTab(self.renderSettings, "")
        self.rve_settings_page = RveSettingsPage()
        self.rveSettings = self.rve_settings_page.build()
        self.advancedSettings_page = AdvancedSettingsPage()
        self.advancedSettings = self.advancedSettings_page.build()
        self.advancedSettings.scroll_area = self.advancedSettings_page.scrollArea_5
        self.tabWidget.addTab(self.advancedSettings, "")
        # RVE Settings is the FIRST tab. `insertTab` keeps the constructed order intact (the current page shifts to the
        # old first tab) and only the strip's order changes; the explicit selection below opens on RVE Settings.
        self.tabWidget.insertTab(0, self.rveSettings, "")
        self.tabWidget.setCurrentIndex(0)
        self._hidden_tab_settle = _HiddenTabResizeSettle(self.tabWidget, self.settingsPage)
        self.tabWidget.pages_stack.installEventFilter(self._hidden_tab_settle)
        self.settingsPage.installEventFilter(self._hidden_tab_settle)
        self.verticalLayout_18.addWidget(self.tabWidget)
        self.widget_4 = QWidget(self.scrollAreaWidgetContents)
        self.widget_4.setObjectName(u"widget_4")
        self.horizontalLayout_20 = QHBoxLayout(self.widget_4)
        self.horizontalLayout_20.setObjectName(u"horizontalLayout_20")
        self.horizontalSpacer_4 = QSpacerItem(40, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        self.horizontalLayout_20.addItem(self.horizontalSpacer_4)
        # Apply sits beside Reset and is the ONLY way a pending row reaches `settings.txt`. It starts disabled: the
        # widgets match the store until the user changes a control, and the tab's harvest comparison keeps this
        # state honest (`SettingsTab._refresh_apply_state`).
        self.applySettingsBtn = Button(parent=self.widget_4, text="", variant="surface",
            content_align=Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            content_padding=(10, 5, 10, 5), corner_radius=10, size=(0, 0))
        self.applySettingsBtn.setObjectName(u"applySettingsBtn")
        self.applySettingsBtn.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
        self.applySettingsBtn.setEnabled(False)
        self.horizontalLayout_20.addWidget(self.applySettingsBtn)
        self.resetSettingsBtn = Button(parent=self.widget_4, text="", variant="surface",
            content_align=Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            content_padding=(10, 5, 10, 5), corner_radius=10, size=(0, 0))
        self.resetSettingsBtn.setObjectName(u"resetSettingsBtn")
        # QPushButton's own policy: as wide as it needs, exactly as tall as its hint - the toolkit button would
        # otherwise take the whole cell next to the spacer.
        self.resetSettingsBtn.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
        self.horizontalLayout_20.addWidget(self.resetSettingsBtn)
        self.verticalLayout_18.addWidget(self.widget_4)
        self.scrollArea.setWidget(self.scrollAreaWidgetContents)
        self.verticalLayout_14.addWidget(self.scrollArea)
        self.tabWidget.setCurrentIndex(0)
        self._tab_strip = TabStripHost(self.tabWidget, strip_style)
        self._handles = SettingsPageHandles(
            resetSettingsBtn=self.resetSettingsBtn,
            applySettingsBtn=self.applySettingsBtn,
        )
        # The page pass needs a QObject to walk; the relay is that object and forwards
        # `retranslate(lang)` to this builder (`src/ui/text/i18n.py`).
        i18n.bind_page(self, self.settingsPage)
        self.retranslate()
        # Canonical declaration: strip, active tab's rows, reset row; the providers re-read the active tab live.
        self.settingsPage.navigation_regions = self.navigation_regions
        def _on_tab_changed(_index: int) -> None:
            from PySide6.QtCore import QTimer

            from ..navigation.page_navigation import refresh_page_surface

            refresh_page_surface(self.settingsPage)
            QTimer.singleShot(0, self.settingsPage,
                              lambda: refresh_page_surface(self.settingsPage))

        self.tabWidget.currentChanged.connect(_on_tab_changed)
        return self.settingsPage

    # -- keyboard navigation: one section, rows from the tab strip down to Reset -------------------------------

    def _tab_rows(self, index: int):
        # Bound to the WIDGET at the index, not to a positional table: the strip order changed on 2026-12-04 and a
        # second reorder must not silently give a tab another tab's rows. Strip order today: RVE Settings, Output
        # Settings, Render Settings, Advanced.
        page = self.tabWidget.widget(index) if 0 <= index < self.tabWidget.count() else None
        if page is self.rveSettings:
            return [
                self.rve_settings_page.previewEnabledContainer,
                self.rve_settings_page.discordRPCSettingsContainer,
                self.rve_settings_page.pixel_format_depth_warning,
                self.rve_settings_page.show_reuse_selector,
                self.rve_settings_page.language,
                self.rve_settings_page.font_family,
                self.rve_settings_page.uiScaleContainer,
                self.rve_settings_page.theme,
                self.rve_settings_page.widget_29,
            ]
        if page is self.outputSettings:
            return [
                self.output_settings_page.sceneChangeDetectionSettingContainer,
                self.output_settings_page.widget_12,
                self.output_settings_page.widget_7,
                self.output_settings_page.widget_9,
            ]
        if page is self.renderSettings:
            return [
                self.render_settings_page.precision,
                self.render_settings_page.auto_hdr_mode,
                self.render_settings_page.dynamic_tensorrt_engine,
                self.render_settings_page.uhd_mode,
                self.render_settings_page.ncnn_gpu_id,
                self.render_settings_page.pytorch_gpu_id,
            ]
        if page is self.advancedSettings:
            return list(self.advancedSettings_page.navigation_containers())
        return []

    def _active_tab_containers(self):
        return [row for row in self._tab_rows(self.tabWidget.currentIndex()) if row is not None]

    def navigation_regions(self, *, up_edge: str = "consume", down_edge: str = "consume"):
        """Strip, active tab body and reset button as canonical regions with explicit entry proxies."""
        from ..navigation.page_navigation import (
            container_rows_provider, first_row, last_row, region,
        )

        strip_rows = container_rows_provider(lambda: [self.tabWidget.tab_bar])
        body_rows = container_rows_provider(self._active_tab_containers)
        reset_rows = container_rows_provider(lambda: [self.widget_4])

        def body_controls():
            return body_rows()

        strip_region = region("settings-strip", strip_rows, edges={
            "down": "settings-body-top-entry", "up": up_edge,
            "left": "rail-target", "right": "consume",
        })
        body_region = region("settings-body", body_rows, edges={
            "up": "settings-strip", "down": "settings-reset",
            "left": "rail-target", "right": "consume",
        })
        reset_region = region("settings-reset", reset_rows, edges={
            "up": "settings-body-bottom-entry", "down": down_edge,
            "left": "rail-target", "right": "consume",
        })
        top_entry = region("settings-body-top-entry", lambda: first_row(body_controls()))
        bottom_entry = region("settings-body-bottom-entry", lambda: last_row(body_controls()))
        return [strip_region, body_region, reset_region, top_entry, bottom_entry]

    def retranslate(self, language: str | None = None) -> None:
        self.tabWidget.setTabText(self.tabWidget.indexOf(self.rveSettings), i18n.tr("ui.shell.settings_page.tab_rve"))
        self.tabWidget.setTabText(self.tabWidget.indexOf(self.outputSettings), i18n.tr("ui.shell.settings_page.tab_output"))
        self.tabWidget.setTabText(self.tabWidget.indexOf(self.renderSettings), i18n.tr("ui.shell.settings_page.tab_render"))
        self.tabWidget.setTabText(self.tabWidget.indexOf(self.advancedSettings), i18n.tr("ui.shell.settings_page.tab_advanced"))
        # The strip measures the real labels, not the placeholders it was built with.
        self._tab_strip.refresh()
        self.applySettingsBtn.setText(i18n.tr("ui.shell.settings_page.button_apply"))
        self.resetSettingsBtn.setText(i18n.tr("ui.shell.settings_page.button_reset"))
