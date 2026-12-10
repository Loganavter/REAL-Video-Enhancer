"""Page `tab_5` (QWidget), split out of the Designer-generated mainwindow.py.

Hand-maintained since 2026-11-23: the tree is the Designer's, the controls are the toolkit's. The Designer is no longer
a reference in this tree - the fixture, the splitter that emitted these pages and every "matches the Designer" gate
were removed - so this page answers to `harness/tests/test_toolkit_native.py`: the toolkit's controls and type scale,
`layout.addStretch()` instead of a `QSpacerItem`, and no new `name_<N>` object name or wrapper `QWidget` beyond the
counts that gate records.
"""

from __future__ import annotations

from PySide6.QtCore import QCoreApplication
from PySide6.QtWidgets import (QHBoxLayout, QSizePolicy, QVBoxLayout)
import resources_rc

from sli_ui_toolkit.widgets import SurfacePanel, ConsoleView
from src.ui.widgets.in_window_menus import InWindowConsoleView
from src.ui.layout_metrics import CONTENT_PLATE_RADIUS_PX, scale_layout
import resources_rc
from src.ui.typography import apply, SMALL_PT
from sli_ui_toolkit.ui.managers.ui_scale import scaled_px  # noqa: E402
from src.ui.pages.handles import LogsHandles
from src.ui import i18n

# The log pane's own scroll keys are owned by the islands cell (`src/ui/pages/home_page.py`); guard the import so this
# page can be built in a cell that has not merged that module yet.
try:
    from src.ui.pages.home_page import ReadOnlyScrollKeys
except ImportError:  # pragma: no cover - the merged tree provides it
    ReadOnlyScrollKeys = None


#: The console's content inset inside its frame, design px - the same pad the queue's table keeps from its plate, so the
#: two tabs of one page hold their content the same distance from the same corner.
CONSOLE_INSET_PX = 10


class Tab5Page:
    """`tab_5` - placed by its parent with `addTab`."""

    page_id = "tab_5"

    def build(self):
        """Build the widget tree and return the page root."""
        self.tab_5 = SurfacePanel(background_token="surface.page")
        self.tab_5.setObjectName(u"tab_5")
        self.horizontalLayout_10 = QHBoxLayout(self.tab_5)
        self.horizontalLayout_10.setObjectName(u"horizontalLayout_10")
        # The page root already carries the page's inset: a layout margin ON TOP put the console 9 px further in than
        # the Render Queue tab's table (measured 2026-12-09: 18,18 against 9,9), so the frame moved when the user
        # switched tabs. ONE inset for both pages.
        scale_layout(self.horizontalLayout_10, margins=(0, 0, 0, 0))
        # Layer B: a log pane is the toolkit's painted console. ConsoleView carries the three QTextEdit calls the glue
        # makes - setPlainText, setHtml (its plain text) and verticalScrollBar().setValue(maximum()) - which is why this
        # widget could finally leave stock (src/ui/ProcessTab.py:481-485).
        # SAME PLATE AS THE RENDER QUEUE TAB (owner, 2026-12-09: the two tabs are one page and read as two
        # surfaces when empty). The console used to fill with `surface.background` at its own radius while the
        # queue's table fills `dialog.background` at the page's card radius, so an empty tab showed the
        # difference plainly.
        # ...and the same CORNER as the queue's table: the console's own default is the toolkit's 6, the page family's
        # cards are 10, so a Logs tab beside a Render Queue tab read as two different frames (owner, 2026-12-09: the body
        # was not clipped to the plate). `corner_radius` makes the plate and its clip follow the family value.
        # THE PLATE IS THE PANEL; THE CONSOLE GETS A CONTENT INSET. The console paints its own rounded plate and lays its
        # text out from (0,0), so the first characters sat in the corner arc and were cut by it - the "everything is
        # square" the owner kept seeing was a plate whose corners had text in them (2026-12-09). The queue's table does
        # this the right way round: a plate, and content inset from it by the same pad everywhere. So: a SurfacePanel
        # owns the frame, the console paints nothing and sits inside the pad. One pad constant for both tabs.
        self.console_frame = SurfacePanel(self.tab_5, background_token="dialog.background",
                                          radius=scaled_px(CONTENT_PLATE_RADIUS_PX))
        self.console_frame.setObjectName(u"consoleFrame")
        self.console_layout = QVBoxLayout(self.console_frame)
        scale_layout(self.console_layout, margins=(CONSOLE_INSET_PX,) * 4)
        # The console keeps its own plate token: with `None` it falls back to the widget palette's Base and paints a
        # colour that is not the frame's (measured: #2c313c inside a #1f232a frame). Same token here means the frame and
        # the console are one surface, and the pad is what keeps the text off the corners.
        self.renderOutput = InWindowConsoleView(self.console_frame, surface_token="dialog.background",
                                                corner_radius=scaled_px(CONTENT_PLATE_RADIUS_PX), border=False)
        self.renderOutput.setObjectName(u"renderOutput")
        # The bar fades out when nothing scrolls (measured 2026-12-09): a log is read, not scrubbed, so a permanent strip
        # down the right edge is chrome the pane does not need. One number, the toolkit's own idle window.
        self.renderOutput.set_scrollbar_auto_hide(1.2)
        self.console_layout.addWidget(self.renderOutput)
        # An empty document at build time (never in `retranslate`, which used to wipe the user's log on a switch).
        self.renderOutput.setHtml("")
        # The console keeps PageUp/PageDown/Home/End for itself and leaves Up/Down/Tab to navigation. The helper is
        # parented to the pane, so it survives after this plain page builder is discarded.
        if ReadOnlyScrollKeys is not None:
            self._render_output_keys = ReadOnlyScrollKeys(self.renderOutput, self.tab_5)

        sizePolicy10 = QSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding)
        sizePolicy10.setHorizontalStretch(0)
        sizePolicy10.setVerticalStretch(0)
        sizePolicy10.setHeightForWidth(self.renderOutput.sizePolicy().hasHeightForWidth())
        self.renderOutput.setSizePolicy(sizePolicy10)
        apply(self.renderOutput, SMALL_PT)
        # Content that continues past the pane's edge fades instead of being cut by a hard line, and the log keeps
        # itself pinned to the bottom while the user has not scrolled away (owner, 2026-11-22). Both live in the console:
        # the fade is one painted gradient, the follow is the console's own scroll state.
        self.renderOutput.set_edge_fade_enabled(True)
        # The same number the page's model keeps (`ProcessTab.LOG_LINES_KEPT`): a console that trims below the
        # model would answer a scroll into rows the model still holds, and a console above it would hold rows the
        # model already dropped. 10 000 lines is hours of a render (measured 2026-12-08).
        self.renderOutput.set_max_lines(10_000)
        self.horizontalLayout_10.addWidget(self.console_frame)
        self._handles = LogsHandles(renderOutput=self.renderOutput)
        # The page pass needs a QObject to walk; the relay is that object and forwards
        # `retranslate(lang)` to this builder (`src/ui/i18n.py`).
        i18n.bind_page(self, self.tab_5)
        self.retranslate()
        self.tab_5.nav_rows = self.nav_rows
        return self.tab_5

    # -- keyboard navigation -------------------------------------------------------------------------

    def nav_rows(self):
        """The console is a leaf: one row, with its own PageUp/PageDown/Home/End and Tab to leave."""
        return [self.renderOutput]

    def retranslate(self, language: str | None = None) -> None:
        # The pane holds RUNTIME text (the render log), not a label: it has nothing to translate, and the empty
        # document this method used to set through the catalogue wiped the user's log on every language switch.
        pass

