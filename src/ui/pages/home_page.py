"""Page `homePage` (QWidget), split out of the Designer-generated mainwindow.py.

Hand-maintained since 2026-11-23: the tree is the Designer's, the controls are the toolkit's. The Designer is no longer
a reference in this tree - the fixture, the splitter that emitted these pages and every "matches the Designer" gate
were removed - so this page answers to `harness/tests/test_toolkit_native.py`: the toolkit's controls and type scale,
`layout.addStretch()` instead of a `QSpacerItem`, and no new `name_<N>` object name or wrapper `QWidget` beyond the
counts that gate records.
"""

from __future__ import annotations

from PySide6.QtCore import (QCoreApplication, QEvent, QObject, QSize, Qt)
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (QGridLayout, QHBoxLayout, QSizePolicy, QSpacerItem,
    QWidget)
import resources_rc
import resources_rc
from src.ui.typography import apply, BODY_PT, DISPLAY_PT, GROUP_TITLE_PT, label_px

# Layer B3 (2026-11-21): the logo is the page's only stock pixmap label, and `ImageLabel` is its toolkit counterpart
# (Qt-shaped already: `setPixmap`/`setScaledContents`/`setText`). The Designer's `QLabel` paints a pixmap-only label at
# `AlignLeft|AlignVCenter`; `ImageLabel` defaults to centre, so the alignment is stated to keep the logo where it is
# (measured offscreen: identical pixels at this alignment, mean 0.00 against the stock label).
#
# The page builds the toolkit's own controls: `Text` where the Designer had a `QLabel`, `Button` where it had a
# `QPushButton`. Nothing here needs a Qt-shaped compatibility adapter.
from sli_ui_toolkit.widgets import Button, ImageLabel, RichTextView, SurfacePanel, Text
from sli_ui_toolkit.theme import ThemeManager
from sli_ui_toolkit.ui.managers.ui_scale import scaled_px

from src.ui.scale_follower import ScaleFollower
from src.ui.pages.handles import HomePageHandles
from src.ui import i18n
from src.ui.icons import themed_lazy

#: The two icon buttons' design box: the width the text beside them leaves, and the glyph the toolkit paints. Same
#: split as the download page - the box is host geometry and takes the factor here; the glyph is a design value the
#: toolkit scales once at paint time.
HOME_ICON_MAX_WIDTH_PX = 55
HOME_ICON_PX = 35

#: The buttons' content inset: design px the toolkit scales at use time, named once instead of repeated per button.
HOME_ICON_CONTENT_PADDING = (10, 5, 10, 5)

#: The wordmark's native box: `logo-v2.svg` declares a 208.41 x 208.27 viewBox, which is the pixmap the stock label
#: held. Keeping that box when the glyph is resolved through a handle leaves the page's layout where it was.
WORDMARK_NATIVE_PX = 208


class ThemedWordmark(ImageLabel):
    """The Home wordmark, resolved through the app's themed-icon path instead of a frozen QPixmap.

    `ImageLabel` already repaints on `theme_changed`, but a QPixmap holds pixels: the bundled wordmark is drawn in
    white (`icons/logo-v2.svg:114`), so the pixmap built for the dark look vanished on paper. This label keeps the
    same paint-time handle the two support buttons use and re-derives its pixmap from it whenever the palette moves;
    the ink is read at resolve time, so both sides of a live switch are right with no separate re-tint pass.

    `set_source` lets a host (and a test, where `resources_rc` is stubbed and the qrc path does not resolve) point the
    glyph at a real file without changing the page's widget type or geometry.
    """

    def __init__(self, parent=None, *, source: str = u":/icons/icons/logo-v2.svg",
                 size: QSize | None = None,
                 alignment: Qt.AlignmentFlag = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter) -> None:
        super().__init__(parent, alignment=alignment)
        self._source = str(source)
        self._size = QSize(size) if size is not None else QSize()
        self._handle = themed_lazy(self._source)
        self._manager = ThemeManager.get_instance()
        try:
            self._manager.theme_changed.connect(self.re_ink)
        except Exception:  # pragma: no cover - the manager is a QObject
            pass
        self.re_ink()

    def set_source(self, source: str, *, size: QSize | None = None) -> None:
        """Rebind the glyph (and optionally its render box) and re-resolve it against the live palette."""
        self._source = str(source)
        if size is not None:
            self._size = QSize(size)
        self._handle = themed_lazy(self._source)
        self.re_ink()

    def resolved_icon(self) -> QIcon:
        """The handle's icon resolved NOW - the same value the painter sees on the current theme."""
        return self._handle()

    def re_ink(self, *_args) -> None:
        """Rebuild the label's pixmap from the handle; `ImageLabel` paints it with its usual alignment."""
        icon = self.resolved_icon()
        size = QSize(self._size)
        if size.isEmpty():
            size = QSize(WORDMARK_NATIVE_PX, WORDMARK_NATIVE_PX)
        self.setPixmap(icon.pixmap(size))


class ReadOnlyScrollKeys(QObject):
    """App-side key handler for read-only scroll panes (the home documents AND the log console).

    The toolkit is another checkout, so this lives here rather than in `RichTextView`/`ConsoleView`. The one duck-typed
    requirement is `verticalScrollBar()`: Home/End clamp inside the document, PageUp/PageDown scroll by a page, and
    Up/Down are left unaccepted - a read-only canvas must not be a vertical arrow sink. Tab is Qt's own focus exit.
    Every pane that gets one is therefore focusable and has a documented way out.

    `pane._read_only_keys` is the marker a host/test reads to answer "is this canvas wired?"; the filter keeps a
    reference to the pane for its whole lifetime (the pane owns the filter through `installEventFilter`).
    """

    def __init__(self, pane, parent=None) -> None:
        super().__init__(parent)
        self.pane = pane
        pane.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        pane.setAccessibleDescription(
            "Read-only document. Home/End jump to the start/end; PageUp/PageDown scroll; "
            "Up/Down leave the pane; Tab moves focus on.")
        pane.installEventFilter(self)
        pane._read_only_keys = self  # noqa: SLF001 - the marker is this helper's own contract

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 - Qt spelling
        if watched is not self.pane or event.type() != QEvent.Type.KeyPress:
            return False
        bar = self.pane.verticalScrollBar()
        if bar is None:
            return False
        key = event.key()
        # A real QScrollBar has pageStep(); the console's duck-typed scrollbar deliberately implements only the
        # value/minimum/maximum/setValue subset. A page is then half the visible pane - the same distance a page
        # key means in the document canvases, without asking the toolkit for an API it does not expose.
        page_step = getattr(bar, "pageStep", None)
        step = max(1, int(page_step())) if callable(page_step) else max(1, int(self.pane.height()) // 2)
        if key == Qt.Key.Key_Home:
            value = bar.minimum()
        elif key == Qt.Key.Key_End:
            value = bar.maximum()
        elif key == Qt.Key.Key_PageUp:
            value = max(bar.minimum(), int(bar.value()) - step)
        elif key == Qt.Key.Key_PageDown:
            value = min(bar.maximum(), int(bar.value()) + step)
        else:
            return False        # arrows and Tab are not ours: the navigation section / Qt answers them
        bar.setValue(value)
        event.accept()
        return True


class HomePagePage:
    """`homePage` - placed by its parent with `addWidget`."""

    page_id = "homePage"

    def build(self):
        """Build the widget tree and return the page root."""
        # The two icon buttons' box: width only (the height side is `QWIDGETSIZE_MAX` because the row decides it).
        home_icon_box = QSize(scaled_px(HOME_ICON_MAX_WIDTH_PX), 16777215)
        home_icon_size = QSize(HOME_ICON_PX, HOME_ICON_PX)
        self.homePage = SurfacePanel(background_token="surface.page")
        self.homePage.setObjectName(u"homePage")
        # Layer C: the page body paints itself; its buttons are toolkit plates. The two read-only panes are the
        # toolkit's `RichTextView` (token plate, 10 px radius, padding 10/5) - the colour and padding the deleted
        # `QTextEdit` rule carried.
        self.gridLayout_2 = QGridLayout(self.homePage)
        self.gridLayout_2.setObjectName(u"gridLayout_2")
        self.horizontalLayout_28 = QHBoxLayout()
        self.horizontalLayout_28.setObjectName(u"horizontalLayout_28")
        self.widget_11 = QWidget(self.homePage)
        self.widget_11.setObjectName(u"widget_11")
        self.horizontalLayout_29 = QHBoxLayout(self.widget_11)
        self.horizontalLayout_29.setObjectName(u"horizontalLayout_29")
        self.horizontalSpacer_14 = QSpacerItem(466, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        self.horizontalLayout_29.addItem(self.horizontalSpacer_14)
        self.label_13 = Text(parent=self.widget_11)
        self.label_13.setObjectName(u"label_13")
        self.horizontalLayout_29.addWidget(self.label_13)
        self.kofiBtn = Button(parent=self.widget_11, text="", variant="surface",
            content_align=Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            content_padding=HOME_ICON_CONTENT_PADDING, corner_radius=10, size=(0, 0))
        self.kofiBtn.setObjectName(u"kofiBtn")
        # QPushButton's own policy (as wide as it needs, exactly as tall as its hint): the toolkit button is happy to
        # fill the cell, which turns an icon button into a slab when the row is taller than its contents. `size=(0, 0)`
        # above drops the standalone 36x36 control size; this states the row's share.
        self.kofiBtn.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
        self.kofiBtn.setMaximumSize(home_icon_box)
        # The bundled artwork is WHITE (drawn for the dark theme). A raw `QIcon` painted it white-on-white in the light
        # theme - the two "Support Me!" buttons were empty plates (owner, 2026-12-05). `themed_lazy` hands the toolkit a
        # paint-time handle: the Button repaints on `theme_changed` and the content layer re-resolves the glyph, so the
        # ink follows the palette with no re-tint pass of its own.
        self.kofiBtn.setIcon(themed_lazy(u":/icons/icons/coffee.svg"))
        self.kofiBtn.setIconSize(home_icon_size)
        # `setCheckable(False)` states the button's own default, and `Button` has no such setter (toggle mode is the
        # constructor's `toggle=`), so the Designer's line is a no-op here.
        self.horizontalLayout_29.addWidget(self.kofiBtn)
        self.label_16 = Text(parent=self.widget_11)
        self.label_16.setObjectName(u"label_16")
        self.horizontalLayout_29.addWidget(self.label_16)
        self.githubBtn = Button(parent=self.widget_11, text="", variant="surface",
            content_align=Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            content_padding=HOME_ICON_CONTENT_PADDING, corner_radius=10, size=(0, 0))
        self.githubBtn.setObjectName(u"githubBtn")
        self.githubBtn.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
        self.githubBtn.setMaximumSize(home_icon_box)
        self.githubBtn.setIcon(themed_lazy(u":/icons/icons/github.svg"))
        self.githubBtn.setIconSize(home_icon_size)
        self.horizontalLayout_29.addWidget(self.githubBtn)
        self.horizontalLayout_28.addWidget(self.widget_11)
        self.gridLayout_2.addLayout(self.horizontalLayout_28, 4, 0, 1, 1)
        self.widget_8 = QWidget(self.homePage)
        self.widget_8.setObjectName(u"widget_8")
        self.gridLayout_7 = QGridLayout(self.widget_8)
        self.gridLayout_7.setObjectName(u"gridLayout_7")
        # The wordmark was a QPixmap of the white SVG, resolved once at build: on paper it painted white-on-white and
        # no switch could change it. `ThemedWordmark` is the same `ImageLabel` surface with a paint-time ink handle,
        # so this glyph follows the palette like the two support buttons a few rows above it.
        self.label_2 = ThemedWordmark(self.widget_8,
            alignment=Qt.AlignmentFlag.AlignLeft|Qt.AlignmentFlag.AlignVCenter)
        self.label_2.setObjectName(u"label_2")
        self.label_2.setScaledContents(False)
        self.gridLayout_7.addWidget(self.label_2, 0, 0, 1, 1)
        self.label = Text(parent=self.widget_8)
        self.label.setObjectName(u"label")
        sizePolicy2 = QSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        sizePolicy2.setHorizontalStretch(0)
        sizePolicy2.setVerticalStretch(0)
        sizePolicy2.setHeightForWidth(self.label.sizePolicy().hasHeightForWidth())
        apply(self.label, DISPLAY_PT, family="Fira Mono")
        # `Text` re-derives its own size policy on every style pass (Fixed vertically unless it word-wraps), so the
        # Designer's Preferred/Expanding is stated after `apply`, the pass that would otherwise drop it.
        self.label.setSizePolicy(sizePolicy2)
        self.gridLayout_7.addWidget(self.label, 0, 1, 1, 1)
        self.gridLayout_2.addWidget(self.widget_8, 1, 0, 1, 1)
        self.horizontalLayout_30 = QHBoxLayout()
        self.horizontalLayout_30.setObjectName(u"horizontalLayout_30")
        self.changeLogText = RichTextView(self.homePage, link_token="link")
        self.changeLogText.setObjectName(u"changeLogText")
        # The body's face comes from the toolkit's metrics bus (family + interface scale); only the SIZE is the host's
        # to state, and BOTH panes state the SAME one. Owner, 2026-11-28: the left pane did not follow the app's
        # typography at all and the right one was a different size - `apply()` pins a toolkit `Text`'s own size and
        # never reaches a `RichTextView`'s body, which is sized through `setTextPixelSize` (see `rich_text_view.py`).
        self.changeLogText.setTextPixelSize(label_px(BODY_PT))
        # The document's own font must exist before the notes arrive (the pane scales with it), and it is set ONCE: the
        # same call used to live in `retranslate()`, where every language switch replaced the user's notes with a blank
        # page - and the blank document travelled through the catalogue as an untranslatable key (measured 2026-11-24).
        self.changeLogText.setHtml("")
        self.changeLogText.setReadOnly(True)
        # The two document panes are NOT keyboard islands: one app-side wrapper gives both the same keys and the
        # same exits (the log console in tab_5 uses the same class; see its wave's wiring).
        self._changelog_keys = ReadOnlyScrollKeys(self.changeLogText, self.homePage)
        self.horizontalLayout_30.addWidget(self.changeLogText)
        self.systemInfoText = RichTextView(self.homePage, link_token="link")
        self.systemInfoText.setObjectName(u"systemInfoText")
        # Running text, not a heading: the same body size as the pane beside it (`GROUP_TITLE_PT` here was why the two
        # panes disagreed - and `apply` never reached the body anyway).
        self.systemInfoText.setTextPixelSize(label_px(BODY_PT))
        self.systemInfoText.setReadOnly(True)
        self._system_info_keys = ReadOnlyScrollKeys(self.systemInfoText, self.homePage)
        self.horizontalLayout_30.addWidget(self.systemInfoText)
        self.gridLayout_2.addLayout(self.horizontalLayout_30, 2, 0, 1, 1)
        # The glue's typed edge over this page; every field is required, so a widget that stops being built fails here
        # (TypeError) instead of surfacing as an AttributeError or a silent `getattr(..., None)` at fetch time.
        self._handles = HomePageHandles(
            changeLogText=self.changeLogText,
            systemInfoText=self.systemInfoText,
            githubBtn=self.githubBtn,
            kofiBtn=self.kofiBtn,
        )
        # The page pass needs a QObject to walk; the relay is that object and forwards
        # `retranslate(lang)` to this builder (`src/ui/i18n.py`).
        i18n.bind_page(self, self.homePage)
        self.retranslate()
        # The two icon boxes are one design width: re-stated at the factor in force now and on every later change, so
        # a live `scale:<factor>` moves them with the glyph the toolkit paints.
        self._icon_button_scale = ScaleFollower(self.homePage, self._apply_icon_button_geometry)
        self.homePage.nav_rows = self.nav_rows
        return self.homePage

    def _apply_icon_button_geometry(self) -> None:
        """State the two icon buttons' max width at the factor in force now.

        Width only: the row owns the height, and `QWIDGETSIZE_MAX` is Qt's "unbounded". The icon itself stays a design
        value - the toolkit multiplies it once when it paints (see `HOME_ICON_PX`).
        """
        box = QSize(scaled_px(HOME_ICON_MAX_WIDTH_PX), 16777215)
        icon = QSize(HOME_ICON_PX, HOME_ICON_PX)
        for button in (self.kofiBtn, self.githubBtn):
            button.setMaximumSize(box)
            button.setIconSize(icon)

    # -- keyboard navigation: the page's bands as rows ------------------------------------------------

    def nav_rows(self):
        """The page's bands: the containers of its layout that hold a real control (see `bands_with_focus`).

        `home` and `download` were the only pages with no declaration at all, so the navigation graph never registered
        them and every arrow did nothing (measured 2026-12-04: 8/8 and 15/15 focusable controls were dead ends).
        """
        from src.core.page_navigation import bands_with_focus

        return bands_with_focus(self.homePage)

    def retranslate(self, language: str | None = None) -> None:
        self.label_13.setText(QCoreApplication.translate("MainWindow", u"Support Me!", None))
        self.kofiBtn.setToolTip(QCoreApplication.translate("MainWindow", u"Support Me!", None))
        self.kofiBtn.setStatusTip(QCoreApplication.translate("MainWindow", u"\"Support Me!\"", None))
        self.kofiBtn.setText("")
        self.label_16.setText(QCoreApplication.translate("MainWindow", u"GitHub Page", None))
        self.githubBtn.setText("")
        # `setText("")` is gone with the stock label: an ImageLabel has no text channel ("no text" is its default)
        # The product name, not a label to translate.
        self.label.setText("REAL Video Enhancer")

