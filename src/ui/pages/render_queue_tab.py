"""Page `renderQueueTab` (QWidget), split out of the Designer-generated mainwindow.py.

Hand-maintained since 2026-11-23: the tree is the Designer's, the controls are the toolkit's. The Designer is no longer
a reference in this tree - the fixture, the splitter that emitted these pages and every "matches the Designer" gate
were removed - so this page answers to `tests/test_toolkit_native.py`: the toolkit's controls and type scale,
`layout.addStretch()` instead of a `QSpacerItem`, and no new `name_<N>` object name or wrapper `QWidget` beyond the
counts that gate records.
"""

from __future__ import annotations

from PySide6.QtCore import (QSize)
from PySide6.QtWidgets import (QHBoxLayout, QSizePolicy, QVBoxLayout,
    QWidget)
import resources_rc  # noqa: F401 - registers the compiled Qt resources

from sli_ui_toolkit.widgets import SurfacePanel

# The page builds ONE app widget for the queue. `RenderQueueTable` is the same class the video-info pane's compact card
# uses (owner, 2026-12-02: *"Это что за выполнение двойной работы?"* - the tab painted text rows while the card drew
# Buttons). It keeps the old list's call surface (`count`, `selectedRows`, `currentRowChanged`, ...), so the model, the
# queue menu and the capture channel stay on the same names.
from src.ui.pages.handles import RenderQueueHandles
from ..queue.queue_rows import render_queue
from ..text import i18n
from ..layout.layout_metrics import scale_layout


class RenderQueueTabPage:
    """`renderQueueTab` - placed by its parent with `addTab`."""

    page_id = "renderQueueTab"

    def build(self, settings=None):
        """Build the widget tree and return the page root.

        ``settings`` is the settings owner the window handed the process page (`ProcPagePage.build(settings=...)`).
        Passing it to the table is what restores the two saved column shares at build and writes them once on a drag's
        release. A page built bare (a test, the capture walker) passes nothing: the table then finds the same owner on
        its window at first show, so the app's tab behaves the same without a new argument threaded through the page
        builder. The video-info card builds the same table with no settings on purpose (see `DONE.md`).
        """
        sizePolicy = QSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        sizePolicy.setHorizontalStretch(0)
        sizePolicy.setVerticalStretch(0)
        sizePolicy1 = QSizePolicy(QSizePolicy.Policy.MinimumExpanding, QSizePolicy.Policy.MinimumExpanding)
        sizePolicy1.setHorizontalStretch(0)
        sizePolicy1.setVerticalStretch(0)
        sizePolicy5 = QSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Minimum)
        sizePolicy5.setHorizontalStretch(0)
        sizePolicy5.setVerticalStretch(0)
        # splitter: skipped 'sizePolicy.setHeightForWidth(MainWindow.sizePolicy().hasHeightForWidth())' (['MainWindow'] live outside this page)
        # splitter: skipped 'sizePolicy1.setHeightForWidth(self.mainWindowContainer.sizePolicy().hasHeightForWidth())' (['mainWindowContainer'] live outside this page)
        # splitter: skipped 'sizePolicy1.setHeightForWidth(self.VideoPreview.sizePolicy().hasHeightForWidth())' (['VideoPreview'] live outside this page)
        # splitter: skipped 'sizePolicy5.setHeightForWidth(self.processContainer.sizePolicy().hasHeightForWidth())' (['processContainer'] live outside this page)
        # splitter: skipped 'sizePolicy5.setHeightForWidth(self.interpolationMultiplierSpinBox.sizePolicy().hasHeightForWidth())' (['interpolationMultiplierSpinBox'] live outside this page)
        # splitter: skipped 'sizePolicy5.setHeightForWidth(self.upscaleScaleSpinBox.sizePolicy().hasHeightForWidth())' (['upscaleScaleSpinBox'] live outside this page)
        # splitter: skipped 'sizePolicy5.setHeightForWidth(self.addToRenderQueueButton.sizePolicy().hasHeightForWidth())' (['addToRenderQueueButton'] live outside this page)
        # splitter: skipped 'sizePolicy5.setHeightForWidth(self.widget_26.sizePolicy().hasHeightForWidth())' (['widget_26'] live outside this page)
        # splitter: skipped 'sizePolicy5.setHeightForWidth(self.uninstallAppBtn.sizePolicy().hasHeightForWidth())' (['uninstallAppBtn'] live outside this page)
        # splitter: skipped 'sizePolicy5.setHeightForWidth(self.downloadRecommendedBtn.sizePolicy().hasHeightForWidth())' (['downloadRecommendedBtn'] live outside this page)
        # splitter: skipped 'sizePolicy5.setHeightForWidth(self.downloadNCNNBtn.sizePolicy().hasHeightForWidth())' (['downloadNCNNBtn'] live outside this page)
        # splitter: skipped 'sizePolicy5.setHeightForWidth(self.uninstallNCNNBtn.sizePolicy().hasHeightForWidth())' (['uninstallNCNNBtn'] live outside this page)
        # splitter: skipped 'sizePolicy5.setHeightForWidth(self.downloadTorchBtn.sizePolicy().hasHeightForWidth())' (['downloadTorchBtn'] live outside this page)
        # splitter: skipped 'sizePolicy5.setHeightForWidth(self.uninstallTorchBtn.sizePolicy().hasHeightForWidth())' (['uninstallTorchBtn'] live outside this page)
        # splitter: skipped 'sizePolicy.setHeightForWidth(self.label_6.sizePolicy().hasHeightForWidth())' (['label_6'] live outside this page)
        # splitter: skipped 'sizePolicy5.setHeightForWidth(self.downloadTensorRTBtn.sizePolicy().hasHeightForWidth())' (['downloadTensorRTBtn'] live outside this page)
        # splitter: skipped 'sizePolicy5.setHeightForWidth(self.uninstallTensorRTBtn.sizePolicy().hasHeightForWidth())' (['uninstallTensorRTBtn'] live outside this page)
        # splitter: skipped 'sizePolicy5.setHeightForWidth(self.downloadDirectMLBtn.sizePolicy().hasHeightForWidth())' (['downloadDirectMLBtn'] live outside this page)
        # splitter: skipped 'sizePolicy5.setHeightForWidth(self.uninstallDirectMLBtn.sizePolicy().hasHeightForWidth())' (['uninstallDirectMLBtn'] live outside this page)
        self.renderQueueTab = SurfacePanel(background_token="surface.page")
        self.renderQueueTab.setObjectName(u"renderQueueTab")
        sizePolicy1.setHeightForWidth(self.renderQueueTab.sizePolicy().hasHeightForWidth())
        self.renderQueueTab.setSizePolicy(sizePolicy1)
        self.renderQueueTab.setMaximumSize(QSize(16777215, 16777215))
        self.verticalLayout_27 = QVBoxLayout(self.renderQueueTab)
        self.verticalLayout_27.setObjectName(u"verticalLayout_27")
        # ONE inset for both page roots (see `logs.PAGE_INSET_PX`): the plate starts at the page's own content edge in
        # the Render Queue tab and the Logs tab, so a tab switch does not move the frame (measured 2026-12-09).
        scale_layout(self.verticalLayout_27, margins=(0, 0, 0, 0))
        self.widget_22 = QWidget(self.renderQueueTab)
        self.widget_22.setObjectName(u"widget_22")
        self.horizontalLayout_38 = QHBoxLayout(self.widget_22)
        self.horizontalLayout_38.setObjectName(u"horizontalLayout_38")
        scale_layout(self.horizontalLayout_38, margins=(0, 0, 0, 0))
        # ONE table for the queue, the same widget class the video-info card builds. The captions band, the scrolling
        # row area and the rows are the table's own parts; this page only gives it the page's geometry. Rows are
        # toolkit Buttons (thumbnail, title block, properties, status, badge, "...") at every width - the narrow case
        # is defined in `queue_row_columns()`, the wide case is what happens when the page has room left over.
        self.renderQueueListWidget = render_queue(rows=None, parent=self.widget_22, settings=settings)
        self.renderQueueListWidget.setObjectName(u"renderQueueListWidget")
        sizePolicy.setHeightForWidth(self.renderQueueListWidget.sizePolicy().hasHeightForWidth())
        self.renderQueueListWidget.setSizePolicy(sizePolicy)
        self.renderQueueListWidget.setMinimumSize(QSize(0, 0))
        # The three action buttons that used to sit in a column beside the queue are gone (owner, 2026-11-22): the
        # actions live in the right-click menu now, and the rows are picked like files - click, Ctrl, Shift, or a
        # rubber band dragged across them. With the column gone the list takes the full row instead of 335 px of it.
        self.renderQueueListWidget.setMaximumSize(QSize(16777215, 16777215))
        self.horizontalLayout_38.addWidget(self.renderQueueListWidget)
        self.verticalLayout_27.addWidget(self.widget_22, 1)
        # The bottom "Finished Output Files" list is gone (owner, 2026-11-22): a finished job stays in the queue with its
        # final state, so the page is ONE list and it takes the whole height instead of sharing it with a second pane.
        # The page pass needs a QObject to walk; the relay is that object and forwards
        # `retranslate(lang)` to this builder (`src/ui/text/i18n.py`).
        i18n.bind_page(self, self.renderQueueTab)
        self.retranslate()
        self._handles = RenderQueueHandles(renderQueueListWidget=self.renderQueueListWidget)
        self.renderQueueTab.nav_rows = self.nav_rows
        self.renderQueueTab.decorate_navigation = self.decorate_navigation
        return self.renderQueueTab

    # -- keyboard navigation -------------------------------------------------------------------------

    def nav_rows(self):
        """The page's one region: the table's container (the table itself is a nested island)."""
        return [self.widget_22]

    def nav_nested(self):
        """The queue table keeps its own 2-D walk and yields at its first/last row."""
        return ((self.widget_22, self.renderQueueListWidget),)

    def decorate_navigation(self, section) -> None:
        """Shell seam: the table is the one slot's nested island, never a second registered section."""
        from ..navigation.page_navigation import decorate_nested

        decorate_nested(section, self.nav_nested, tag="render-queue")

    def retranslate(self, language: str | None = None) -> None:
        """Hand the catalogue to the table: its band's three names are WORDS, and only the page has the language.

        Measured 2026-12-02 (offscreen, the real page with one queued row) - this is what "the Render Queue tab has no
        column names" actually was: the band was SHOWN (28 px tall, `captions_visible` True, the three labels already
        on the rows' own columns at 77/623/751 px) and all three texts were `""`. `QueueHeaderStrip` starts with empty
        labels because `set_language` is the only writer of their text, and this page had no `retranslate` body, so the
        table was never told a language - while the video-info card's page hands it one on every pass
        (`GeneralSettingsPage.retranslate` -> `infoQueueRows.set_language`). A 28 px strip of nothing reads exactly
        like a missing column band; the band itself was never the break, so there is one header class and one place it
        gets its words. `None` (the construction call) resolves the catalogue's current language.
        """
        self.renderQueueListWidget.set_language(language)
