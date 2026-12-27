"""The window shell: pages built by their own modules, chrome built here.

Hand-maintained since 2026-11-23: the tree started as the Designer's compiled `mainwindow.py`, and the splitter plus its
fixture were removed together with the parity gates. What remains is this file's own: the central widget, the nav rail,
the window metrics and the page stack the five `src/ui/pages/` pages land in. The Designer is not a reference here any
more - the toolkit and `tests/test_toolkit_native.py` are.

No stylesheet lives here any more. The window-wide QSS block (`QMainWindow`, `#centralwidget`, the nav rail's plate,
`QPushButton` and its `:checked`/`:hover`/`:disabled` rules, the tab bar and the scrollbars) was the Designer's way of
naming colours, and every one of those selectors now has an owner that paints instead: the nav rail is a
`SurfacePanel` on `surface.page`, its four buttons are toolkit `Button`s whose plate, hover, checked and disabled
colours are `button.dialog.default.*` tokens, and the pages bring their own surfaces. A QSS rule left behind would be a
no-op on those widgets - the painter owns their pixels - which is exactly what `qss-on-adapter` in
`harness/scripts/ui_gates.py` now catches in this directory too.

The window copies no page widget onto itself any more. RVE's glue used to reach every page widget as an attribute of
the window (`self.output_folder_location`, `self.label_20`, ...), which a recursive page-attribute copy produced by
putting a page's (and its descendants') attributes on the window. That is gone (2026-11-23): the names were never
declared anywhere, so a widget that stopped being built failed at first click, and 16 of the 459 copied names were
reachable only through `getattr(..., None)` and failed silently. The window now composes `page_handles`
(`src/ui/pages/handles.py`) once and copies nothing; its own glue and the page glue read
`self.page_handles.<group>.<name>`, a required dataclass field that the owning page builds.
"""

from __future__ import annotations

from PySide6.QtCore import QMetaObject, QObject, QRect, QSize, Qt
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import (QApplication, QGridLayout, QHBoxLayout, QSpacerItem,
    QSizePolicy, QStackedWidget, QVBoxLayout, QWidget)
import resources_rc  # noqa: F401 - registers the compiled Qt resources

from sli_ui_toolkit.managers import scaled_px
from sli_ui_toolkit.widgets import Button, SurfacePanel
from ..scrollbar_policy import RVE_SCROLLBAR_POLICY

from ..theme import toolkit_theme
from ..text import i18n
from ..layout.scale_follower import ScaleFollower
from ..settings.settings_store import window_rect, window_was_maximized
from src.ui.pages.home_page import HomePagePage
from src.ui.pages.more_page import MorePagePage
from src.ui.pages.proc_page import ProcPagePage
from src.ui.pages.settings_page import SettingsPagePage
from src.ui.pages.download_page import DownloadPagePage
from src.ui.pages.handles import MenuHandles, PAGE_NAMES, PageSelector, WindowHandles

#: The page gutter the deleted window stylesheet applied (`QStackedWidget{padding:5px 10px}`). It was the only
#: geometry in that sheet; deleting the sheet without moving the number moved every page 10 px left, 5 px up and made
#: it 20 px wider (measured against a capture of the same tree before the sheet went).
PAGE_INSET_H = 13
PAGE_INSET_V = 8

#: The window's default size in DESIGN px - 1163x700 is what the Designer's window opened at and what every layout gate
#: measures at 1.0. It is a design value like any other: `window_default_size()` resolves it through `scaled_px()` where
#: the window is built and again on every `UiScale.scale_changed`, never at import (an import-time number would freeze
#: the factor the process happened to start with).
WINDOW_DEFAULT_PX = (1163, 700)

#: The window's minimum in DESIGN px: 1050x700 at 1.0, exactly as the Designer stated it.
WINDOW_MIN_PX = (1050, 700)


#: The nav rail's width in DESIGN px - the four buttons' shared maximum, because the rail is as wide as its buttons -
#: and their icon box. The rail width is resolved through `scaled_px()` (55 -> 82 -> 110): it is a geometry the shell
#: owns, so it scales here. The icon box is passed to `Button.setIconSize` in DESIGN px instead, because the toolkit's
#: own `sizeHint()` and painter multiply that field (`scaled_px(self._icon_size_px)`, and the region spec reaches
#: `content.py`'s `scaled_px(ctx.region_icon_size_px)`) - scaling it here as well would paint a 140 px glyph at 2.0.
NAV_RAIL_PX = 55
NAV_ICON_PX = 35

#: `homeBtn`'s own floor (the Designer's `setMinimumSize(31, 0)`), design px.
NAV_BUTTON_MIN_PX = 31

#: `QWIDGETSIZE_MAX`: "this axis has no maximum", for the axis a `setMaximumSize` does not constrain.
UNBOUNDED_PX = 16777215

#: The rail's plate token (measured 2026-12-09). It used to be `surface.page`, which is also the page and the window
#: backdrop, so the plate was invisible and the four buttons read as lying on the page. It is the SAME token the page's
#: own column plate wears (`surface.column`): the rail and the area right of it are the same kind of
#: surface - but not the SAME one: the original 2.4.2 look puts the rail on the page itself (`#leftMenuSubContainer`
#: #16191d) and the settings column on the second accent (`#bottomMenuSubContainer` #2c313c), so a rail wearing the
#: column's token reads as the workspace and the column as nothing in particular. One step apart, measured 2026-12-09.
NAV_RAIL_PLATE_TOKEN = "surface.rail"

#: The shell's ONE page plate (measured 2026-12-09): a single rounded `SurfacePanel` UNDER the page stack, so the four
#: nav pages share one source instead of each painting its own `surface.page`. The window body behind it is
#: `dialog.background`, which shows through the four rounded corners; the plate itself is `surface.page`.
PAGE_PLATE_TOKEN = "surface.page"

#: The page plate's inset from the stack's rect and its corner radius, in DESIGN px. Both resolve through `scaled_px()`
#: where the plate is created and placed, never at import (an import-time number would freeze the startup factor).
PAGE_PLATE_MARGIN_PX = 0

#: The window's own margin around the whole content (the plate's outer edge).
WINDOW_INSET_PX = 8

#: A page's own padding inside the plate. The original's stack carries `padding: 10px 5px` and its pages add 2,
#: which is exactly the 12 px horizontal / 7 px vertical dark band measured around the content on its capture.
PAGE_PADDING_PX = 2
PAGE_PLATE_RADIUS_PX = 27

#: The rail's plate (the column with the four nav buttons) is a step rounder than the page plate, which is how
#: the two read side by side in the original's own sheet (`border-radius:30px` on the rail).
NAV_RAIL_RADIUS_PX = 32


def window_default_size() -> QSize:
    """The window's default size: the design size, NOT multiplied by the UI scale.

    Measured against the sibling app on 2026-11-24 (its `src/ui/layout_geometry.py:16` + `shared_toolkit/ui/layout_sizing.py:445`):
    a scaled window default is how an app ends up opening a 2326x1400 window on a 2000x1400 screen. the sibling app keeps its
    window size design-space and lets the CONTENT scale inside it; overflow is carried by scroll areas and an expanding
    canvas, so the failure mode at 2.0 is cramped content, not an unreachable window. RVE now does the same: the type,
    the rail, the column and every page's boxes scale, the window does not.
    """
    return QSize(*WINDOW_DEFAULT_PX)


def window_minimum_size() -> QSize:
    """The window's minimum: the design size, in DESIGN space, never multiplied by the UI scale.

    A scaled floor is a trap and the sibling app's contract test names it (`tests/contracts/test_window_minimum_size_design_space.py`):
    a 700 px floor at 1.5 states 1050 px, which can exceed the height a user's screen lets them use - and a minimum
    larger than the screen is a window they cannot shrink. The pages scroll (the process page since wave 2, settings
    since before), so the minimum is a usability floor, not a content floor.
    """
    return QSize(*WINDOW_MIN_PX)


def _available_window_rect(window):
    """The available rect of the window's screen (or the primary one), or ``None`` when there is no screen.

    Read at the moment of use: the window may be unplaced at build time, and on a multi-monitor desktop `screen()` can
    answer with a small panel. `None` (offscreen/headless) leaves the size alone rather than inventing a bound.
    """
    try:
        from PySide6.QtWidgets import QApplication

        screen = window.screen() if window is not None else None
        if screen is None and QApplication.instance() is not None:
            screen = QApplication.primaryScreen()
        return None if screen is None else screen.availableGeometry()
    except Exception:
        return None


def fit_size(size: QSize, available) -> QSize:
    """``size`` clamped into ``available`` (a ``QRect`` or ``None``); never larger than the screen.

    Pure on purpose: the caller passes the available rect it read at that moment, so a test can prove the clamp with a
    fake screen instead of depending on the machine. ``None`` means "no screen information" and returns ``size``
    unchanged - a headless or offscreen run must not be silently shrunk by a made-up number.
    """
    if available is None:
        return QSize(size)
    return QSize(min(size.width(), available.width()), min(size.height(), available.height()))


def fit_window_rect(rect: QRect, available, minimum: QSize | None = None) -> QRect:
    """``rect`` clamped INTO ``available``: its size through `fit_size`, its position back on the screen.

    The size half is `fit_size()` itself - one clamp, not a second copy of it. The position half is what it cannot
    state: a rect saved on a monitor that is now gone must land ON a remaining screen instead of off its edge
    (the sibling app's `fit_into`, `src/utils/geometry.py`). ``available=None`` keeps the position and applies only the
    minimum, the same "no screen information" convention as `fit_size()`.

    `minimum` is `window_minimum_size()` by default and is applied AFTER the fit, because a usability floor outranks
    a screen bound. When the screen is smaller than that floor the window cannot fit at all: it is then pinned to the
    available rect's top-left corner rather than moved further off it.
    """
    if minimum is None:
        minimum = window_minimum_size()
    size = fit_size(rect.size(), available)
    width = max(size.width(), minimum.width())
    height = max(size.height(), minimum.height())
    x, y = rect.x(), rect.y()
    if available is not None:
        x = max(available.left(), min(x, available.left() + available.width() - width))
        y = max(available.top(), min(y, available.top() + available.height() - height))
    return QRect(x, y, width, height)


def restore_window_geometry(window, settings=None, available=None) -> bool:
    """Apply the saved size/position/state to `window`; return whether the last close was maximized.

    `settings` defaults to `window.settings` (the app sets it before `MainWindowShell.build`), `available` to the
    window's screen rect. Nothing saved means EXACTLY the pre-persistence behaviour - the design size resolved through
    `window_default_size()`, clamped by `fit_size()` and left for the window manager to place - which is also the path
    every test that builds the shell without a store takes. A saved rect is applied with `setGeometry` so the POSITION
    survives, after `fit_window_rect` has clamped it on screen and raised it to `window_minimum_size()`.

    The maximized state is set ON the window here, never by showing it: the caller shows the window once, after the
    warm pass. Qt keeps the geometry set before the state as `normalGeometry()`, so unmaximizing returns to the saved
    rect rather than to the maximized one.
    """
    if available is None:
        available = _available_window_rect(window)
    if settings is None:
        settings = getattr(window, "settings", None)
    values = getattr(settings, "settings", None) if settings is not None else None
    stored = window_rect(values) if isinstance(values, dict) else None
    if stored is None:
        window.resize(fit_size(window_default_size(), available))
    else:
        window.setGeometry(fit_window_rect(QRect(*stored), available))
    maximized = isinstance(values, dict) and window_was_maximized(values)
    if maximized:
        window.setWindowState(window.windowState() | Qt.WindowState.WindowMaximized)
    return maximized


def save_window_geometry(window, settings=None) -> None:
    """Persist the window's NORMAL rect and maximized state to the settings owner, at close time.

    Read from the LIVE window, never from a copy taken at build: the user may have resized or maximized it. Closed
    maximized/fullscreen, only the flag is written and the saved normal rect stays untouched - writing the
    screen-sized geometry as "normal" is exactly how an app forgets the size the user chose. `window.geometry()` is
    the space `restore_window_geometry` writes back.
    """
    if settings is None:
        settings = getattr(window, "settings", None)
    if settings is None:
        return
    maximized = window.isMaximized() or window.isFullScreen()
    rect = None if maximized else window.geometry().getRect()
    settings.writeWindowGeometry(rect, maximized)


# The page-attribute copy lived here until 2026-11-23: it copied every public attribute of each page onto the window,
# recursively. The typed handles in `src/ui/pages/handles.py` replace it and no shim re-creates the old surface - a
# name that comes back through a compatibility copy is a name nobody declares again.


def _scale_text(factor: float) -> str:
    """The factor as the readout and `settings.txt` state it: two decimals, the way the sibling app's hint formats it."""
    return f"{float(factor):.2f}"


def _themed_icon(path: str):
    """The rail's glyph as a paint-time handle - one shared resolver, `src.ui.theme.icons.themed_lazy`.

    A lazy handle instead of a QIcon built once: the toolkit's `Button` repaints on `theme_changed` and resolves the
    handle on every paint, so the glyph follows the palette with no re-tint pass (the bar and the queue use the same
    resolver). The vector engine lives in `src/ui/theme/icons.py` so the rail, the preview bar and the queue rows cannot
    drift into three implementations.
    """
    from ..theme.icons import themed_lazy

    return themed_lazy(str(path))


def _restate_shell_surfaces(window, gutter, plate) -> bool:
    """State the CURRENT theme's surfaces on the window backdrop, the page-stack gutter and the page plate.

    These are the three surfaces the shell resolves for itself, and it cannot leave the first two to the application
    palette: a widget-level `setPalette()` wins over the palette `ThemeManager` writes, so a copy taken at build framed
    every page in the PREVIOUS theme after a live switch (report rank 1). One writer for all three call sites -
    `build()` and the `theme_changed` relay - so the first frame and every switch cannot disagree.
    `window._backdrop_colour` is the value `MainWindow.paintEvent` fills with. The plate is a `SurfacePanel` that
    resolves its own token at paint; restating it here keeps the shell's surfaces under one writer.

    The colour is the WINDOW BODY (`dialog.background`), not the page: the original puts `#centralwidget` at #1f232a
    around a page of #16191d, so the rearmost surface is one step LIGHTER than the pages it frames (measured on the
    user's 2.4.x screenshot: the 9 px band left of the rail is #1f232a while the rail and the column are #16191d).
    Painting `surface.page` here made the window edge and the page the same colour, which is a look the original never
    has (measured 2026-12-09).

    Returns `False` when the palette has neither token; the build path treats that as a broken startup order.
    """
    # A shell surface can be a PySide wrapper whose C++ object is already gone: `build()` is re-entered by tests that
    # create and drop windows in one process, and `setPalette` on a dead wrapper is a segfault inside Qt
    # (`QWidgetPrivate::setPalette_helper`), not an exception (measured 2026-12-07: the full suite died in
    # test_splitter_live_preview at this line). A dead surface has nothing to restate.
    try:
        import shiboken6
    except Exception:                      # pragma: no cover - a host without shiboken
        shiboken6 = None
    if shiboken6 is not None and not shiboken6.isValid(window):
        return False
    colour = toolkit_theme.token_color("dialog.background") or toolkit_theme.token_color("surface.page")
    if colour is None:
        return False
    window._backdrop_colour = QColor(colour)
    window_palette = window.palette()
    window_palette.setColor(QPalette.ColorRole.Window, colour)
    # After the Window role, never before: `setColor(role, colour)` writes every colour group, the Disabled one too.
    toolkit_theme.apply_disabled_roles(window_palette)
    window.setPalette(window_palette)
    if gutter is not None and shiboken6 is not None and not shiboken6.isValid(gutter):
        gutter = None                      # same rule: a deleted gutter has no palette to write
    if gutter is not None:
        # The gutter is a palette fill (`setAutoFillBackground`), because a plain `QStackedWidget` has no toolkit
        # counterpart to paint a token; its palette is a second copy that goes stale exactly like the window's.
        #
        # The gutter keeps the BODY colour on purpose: the plate is stretched over the whole stack (margin 0) and
        # paints `surface.page` with its own radius, so the gutter is never visible - and a dark RECTANGULAR gutter
        # here would square off the plate's corners (measured 2026-12-10: painting it `surface.page` did exactly that).
        gutter_colour = colour
        gutter.setAutoFillBackground(True)
        gutter_palette = gutter.palette()
        gutter_palette.setColor(QPalette.ColorRole.Window, gutter_colour)
        toolkit_theme.apply_disabled_roles(gutter_palette)
        gutter.setPalette(gutter_palette)
        gutter.update()
    if plate is not None and shiboken6 is not None and not shiboken6.isValid(plate):
        plate = None                       # same rule: a deleted plate has nothing to restate
    if plate is not None:
        plate.set_background_token(PAGE_PLATE_TOKEN)
    return True


class _ShellThemeRelay(QObject):
    """The shell's answer to `theme_changed`: restate what the shell resolved for itself.

    Parented to the window (the same shape as the settings page's `_ThemeRepaintRelay`), so the connection dies with
    the C++ object instead of holding a dead window alive. Only colours are restated: the theme fan-out runs with the
    top-level's updates suspended, and geometry written inside it is a frame that is never repainted (report §2 item 5).
    """

    def __init__(self, window, gutter, plate):
        super().__init__(window)
        self._window = window
        self._gutter = gutter
        self._plate = plate

    def retarget(self, gutter, plate) -> None:
        """Point the relay at a rebuilt shell's gutter and plate; the window and the subscription stay."""
        self._gutter = gutter
        self._plate = plate

    def restate(self, *_args) -> None:
        if not _restate_shell_surfaces(self._window, self._gutter, self._plate):
            return
        # The Disabled group is an application-palette fact, not a surface: `ThemeManager` rewrote it with the enabled
        # ink (`setColor(role, colour)` sets every group), so the host states it again after every apply (rank 9).
        app = QApplication.instance()
        if app is not None:
            app_palette = app.palette()
            toolkit_theme.apply_disabled_roles(app_palette)
            app.setPalette(app_palette)
        self._window.update()


class MainWindowShell:
    """Builds the main window's chrome and the five nav pages into a `QMainWindow`."""

    def _place_page_plate(self) -> None:
        """Keep the shell's page plate on the stack's rect, inset by `PAGE_PLATE_MARGIN_PX` on every side.

        The plate is an UNMANAGED child of the `QStackedWidget` (it is not in the stacked layout, so it is never laid
        out with the pages): its one input is the stack's own rect, which changes on a window resize and a scale
        change. It is re-placed from those events in the same turn, without touching a single page's geometry.
        """
        plate = getattr(self, "page_plate", None)
        if plate is None:
            return
        margin = scaled_px(PAGE_PLATE_MARGIN_PX)
        stack = self.stackedWidget
        rect = stack.rect().adjusted(margin, margin, -margin, -margin)
        if rect.width() <= 0 or rect.height() <= 0:
            return
        if plate.geometry() != rect:
            plate.setGeometry(rect)
        plate.lower()

    def build(self, window, available=None):
        """Build the chrome and pages into `window`; `available` overrides the screen rect (tests)."""
        # The interface language is configured HERE, by the window's owner, not only in `main()`: three entry points
        # build this window (the app's `main`, the live harness, the tests) and they used to differ - a live instance
        # ran in English whatever `settings.txt` said, and the first switch answered "i18n root not configured"
        # (measured on a lease, 2026-11-24). `main()` still gets there first; this is the guarantee for the rest.
        try:
            from ..text import i18n

            i18n.ensure_configured()
        except Exception as _i18n_exc:  # a language is a preference, not a precondition
            print(f"[window] interface language failed: {type(_i18n_exc).__name__}: {_i18n_exc}", flush=True)
        # The toolkit's project-wide scrollbar policy: every stock `QAbstractScrollArea` gets `MinimalistScrollBar`
        # instead of the native bar, and an overlay area has its own native bars re-asserted `AlwaysOff` so no second
        # bar appears beside the custom one. Wired HERE rather than in the launcher because three entry points build
        # this window (the app's `main`, the live harness, the tests): a harness instance must look like the app, and
        # until now it did not - it ran plain Fusion with native bars (measured 2026-12-09). Idempotent and never
        # fatal: a bar is a preference, not a precondition.
        try:
            from sli_ui_toolkit.widgets import install_scrollbar_policy, set_scrollbar_policy

            # Local code-level policy object: `src/ui/scrollbar_policy.py` composes the triggers, holds, fade
            # timeout and optional predicate; per-axis/per-bar overrides remain available on the toolkit widgets.
            set_scrollbar_policy(RVE_SCROLLBAR_POLICY)
            install_scrollbar_policy()
        except Exception as _policy_exc:
            print(f"[window] scrollbar policy failed: {type(_policy_exc).__name__}: {_policy_exc}", flush=True)
        # The saved interface face, applied before a single page exists: every widget resolves its font through
        # `UiFont`, so this is the restart half of the switch (the live half is the RVE Settings row wired further
        # down). It is also the ONE apply path - `typography.apply_font_family` validates against this machine's
        # families and refuses an unreadable value by name instead of asking Qt for a face nobody has.
        font_family = self._apply_saved_font_family(window)
        # The saved interface SCALE, applied here for the same reason and at the same moment as the face: `scaled_px()`
        # is read while the pages are BUILT, so a factor applied after them would build every layout at 1.0 and correct
        # it only where a `ScaleFollower` re-applies (the deck, the gaps) - the rest would keep the old boxes.
        self._apply_saved_ui_scale(window)
        sizePolicy12 = QSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
        sizePolicy12.setHorizontalStretch(0)
        sizePolicy12.setVerticalStretch(0)
        # the rail's icons are paint-time handles (`_themed_icon` -> `themed_lazy`): the Button repaints on
        # `theme_changed` and re-resolves them, so a live switch needs no retint pass here
        # splitter: skipped 'sizePolicy12.setHeightForWidth(self.auto_hdr_mode.sizePolicy().hasHeightForWidth())' (['auto_hdr_mode'] live outside this page)
        # splitter: skipped 'sizePolicy12.setHeightForWidth(self.dynamic_tensorrt_engine.sizePolicy().hasHeightForWidth())' (['dynamic_tensorrt_engine'] live outside this page)
        if not window.objectName():
            window.setObjectName(u"MainWindow")
        # The size/position the user left the window in, when one was saved; otherwise exactly the design size clamped
        # to the screen, which is what every launch did before persistence (see `restore_window_geometry`).
        restore_window_geometry(window, available=available)
        sizePolicy = QSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        sizePolicy.setHorizontalStretch(0)
        sizePolicy.setVerticalStretch(0)
        sizePolicy.setHeightForWidth(window.sizePolicy().hasHeightForWidth())
        window.setSizePolicy(sizePolicy)
        window.setMinimumSize(window_minimum_size())
        window.setMaximumSize(QSize(16777215, 16777215))
        window.setSizeIncrement(QSize(1, 1))
        window.setToolTipDuration(0)
        self.centralwidget = QWidget(window)
        self.centralwidget.setObjectName(u"centralwidget")
        self.gridLayout = QGridLayout(self.centralwidget)
        self.gridLayout.setObjectName(u"gridLayout")
        # The outermost margin around the whole content. Qt's default is 9 and it is what the page plate's outer
        # edge sits on: stated here so the plate's size is a number this file owns (2026-12-10: 8, one design px
        # wider on every side than the default, with `PAGE_INSET_*` raised by the same pixel so the content inside
        # does not move).
        self.gridLayout.setContentsMargins(
            scaled_px(WINDOW_INSET_PX), scaled_px(WINDOW_INSET_PX),
            scaled_px(WINDOW_INSET_PX), scaled_px(WINDOW_INSET_PX),
        )
        self.centralWidget = QWidget(self.centralwidget)
        self.centralWidget.setObjectName(u"centralWidget")
        self.centralWidget.setMinimumSize(QSize(0, 0))
        self.verticalLayout_2 = QVBoxLayout(self.centralWidget)
        self.verticalLayout_2.setSpacing(0)
        self.verticalLayout_2.setObjectName(u"verticalLayout_2")
        self.verticalLayout_2.setContentsMargins(0, 0, 0, 0)
        self.mainWindowContainer = QWidget(self.centralWidget)
        self.mainWindowContainer.setObjectName(u"mainWindowContainer")
        sizePolicy1 = QSizePolicy(QSizePolicy.Policy.MinimumExpanding, QSizePolicy.Policy.MinimumExpanding)
        sizePolicy1.setHorizontalStretch(0)
        sizePolicy1.setVerticalStretch(0)
        sizePolicy1.setHeightForWidth(self.mainWindowContainer.sizePolicy().hasHeightForWidth())
        self.mainWindowContainer.setSizePolicy(sizePolicy1)
        self.mainWindowContainer.setMinimumSize(QSize(0, 0))
        self.horizontalLayout_3 = QHBoxLayout(self.mainWindowContainer)
        self.horizontalLayout_3.setSpacing(0)
        self.horizontalLayout_3.setObjectName(u"horizontalLayout_3")
        self.horizontalLayout_3.setContentsMargins(0, 0, 0, 0)
        self.stackedWidget = QStackedWidget(self.mainWindowContainer)
        self.stackedWidget.setObjectName(u"stackedWidget")
        # The gutter around every page used to come from the window stylesheet (`QStackedWidget{padding:5px 10px}`),
        # which styled COLOUR and INSET in one place; deleting the sheet without moving this moved every page 10 px
        # left and made it 20 px wider (measured against a capture of the same tree before the sheet went). The inset
        # belongs to the container, so it is stated here and nowhere else - in design px, re-resolved on `scale_changed`
        # below with the rest of the window's own geometry.
        self.stackedWidget.setContentsMargins(
            scaled_px(PAGE_INSET_H), scaled_px(PAGE_INSET_V),
            scaled_px(PAGE_INSET_H), scaled_px(PAGE_INSET_V),
        )
        # The gutter has to be the page colour, or it reads as a 10 px lighter frame: the deleted sheet also painted the
        # stack (`QStackedWidget{background-color:#16191d}`), and without it the palette's Window role shows through
        # (measured: a 10x670 and a 1044x5 band, 2.9 % of the page, all of it that frame). The COLOUR is stated by
        # `_restate_shell_surfaces` with the window backdrop below - one writer, so the live switch cannot leave this
        # copy on the previous look (a palette taken only here is exactly report rank 1).
        self.homePage_page = HomePagePage()
        self.homePage = self.homePage_page.build()
        self.stackedWidget.addWidget(self.homePage)
        self.morePage_page = MorePagePage()
        self.morePage = self.morePage_page.build()
        self.stackedWidget.addWidget(self.morePage)
        self.procPage_page = ProcPagePage()
        # The settings owner the app puts on the window before building (`self.settings = Settings()` in
        # `REAL-Video-Enhancer.py`): the process page reads and writes the preview splitter's two saved splits through
        # it. A window built bare (the tests, the capture harness) passes nothing, and the page keeps the design split.
        self.procPage = self.procPage_page.build(settings=getattr(window, "settings", None))
        self.stackedWidget.addWidget(self.procPage)
        self.settingsPage_page = SettingsPagePage()
        self.settingsPage = self.settingsPage_page.build()
        self.stackedWidget.addWidget(self.settingsPage)
        self.downloadPage_page = DownloadPagePage()
        self.downloadPage = self.downloadPage_page.build()
        self.stackedWidget.addWidget(self.downloadPage)
        # The shell's ONE page plate. It is an unmanaged child of the stack, NOT a page: the stack paints
        # `dialog.background` behind it, the four pages paint nothing, and this rounded `surface.page` surface
        # is the single source they all show. `lower()` keeps it behind the pages; transparent to the mouse so
        # the inset cannot swallow a press on the page underneath.
        self.page_plate = SurfacePanel(self.stackedWidget, background_token=PAGE_PLATE_TOKEN,
                                       radius=scaled_px(PAGE_PLATE_RADIUS_PX))
        self.page_plate.setObjectName(u"pagePlate")
        self.page_plate.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.page_plate.lower()
        self._place_page_plate()
        # A page states only the padding INSIDE the plate: the stack carries the outer inset
        # (`PAGE_INSET_*`), and Qt's default 9 px layout margin added a second, invisible one -
        # measured 2026-12-10 against the original 2.4.x, whose stack carries `padding: 10px 5px`
        # and whose pages add 2: ours showed 19 px of dark around the content where the original
        # shows 12. Two design px reproduces that 12/7 and leaves the content where it was.
        page_padding = scaled_px(PAGE_PADDING_PX)
        for index in range(self.stackedWidget.count()):
            page = self.stackedWidget.widget(index)
            if page is not None and page.layout() is not None:
                page.layout().setContentsMargins(
                    page_padding, page_padding, page_padding, page_padding
                )
        self.horizontalLayout_3.addWidget(self.stackedWidget)
        self.verticalLayout_2.addWidget(self.mainWindowContainer)
        self.gridLayout.addWidget(self.centralWidget, 0, 1, 1, 1)
        self.leftMenuContainer = QWidget(self.centralwidget)
        self.leftMenuContainer.setObjectName(u"leftMenuContainer")
        self.verticalLayout = QVBoxLayout(self.leftMenuContainer)
        self.verticalLayout.setObjectName(u"verticalLayout")
        self.verticalLayout.setContentsMargins(0, 0, 0, 0)
        # The rail's plate. `#leftMenuSubContainer{background-color:#16191d; border-radius:30px}` was the only rule that
        # gave the nav its darker body, and a stock QWidget cannot paint a token - `SurfacePanel` can. `surface.page`
        # painted the plate in the page's own colour (and the window backdrop's), so it was invisible; the rail now
        # wears `NAV_RAIL_PLATE_TOKEN`, the theme's recessed track surface, so it reads as one column behind the four
        # buttons in both themes.
        self.leftMenuSubContainer = SurfacePanel(self.leftMenuContainer, background_token=NAV_RAIL_PLATE_TOKEN,
                                                 radius=scaled_px(NAV_RAIL_RADIUS_PX))
        self.leftMenuSubContainer.setObjectName(u"leftMenuSubContainer")
        self.verticalLayout_3 = QVBoxLayout(self.leftMenuSubContainer)
        self.verticalLayout_3.setObjectName(u"verticalLayout_3")
        self.verticalLayout_3.setContentsMargins(0, 0, 0, 0)
        self.verticalWidget_2 = QWidget(self.leftMenuSubContainer)
        self.verticalWidget_2.setObjectName(u"verticalWidget_2")
        self.verticalLayout_6 = QVBoxLayout(self.verticalWidget_2)
        self.verticalLayout_6.setSpacing(9)
        self.verticalLayout_6.setObjectName(u"verticalLayout_6")
        self.verticalLayout_6.setContentsMargins(9, 9, 9, 9)
        # The four nav buttons are toolkit `Button`s with the toggle state machine built in (`toggle=True` - the
        # toolkit's toggle mode is constructor-only). The look they carry is the deleted QSS's `QPushButton` rule
        # expressed as widget properties: the `surface` variant's plate reads `button.dialog.default.background`
        # (#2c313c), hover `...background.hover` (#343b47) and disabled `...background.disabled` (#676e7b). The surface
        # family has no `checked` token, so the painter falls back to `button.dialog.default.background.pressed`, which
        # RVE maps to #676e7b - the QSS's `:checked` colour; radius 10, `padding:5px 10px` and left-aligned content are
        # the toolkit button's own defaults. `size=(0, 0)` drops the standalone 36x36 control size, and
        # Minimum/Fixed is QPushButton's own policy (as wide as it needs, exactly as tall as its hint) - the toolkit
        # button would otherwise split the rail's spare height between the two top buttons. The Designer's
        # `setCheckable(True)` is the constructor's `toggle=True`, since `Button` has no such setter.
        #
        # Keyboard: a `QPushButton` gave the rail Tab focus and Space/Return for free, and a bare custom `QWidget`
        # would not have - the toolkit `Button` sets StrongFocus and its own `keyPressEvent` activates on
        # Space/Return/Enter, so changing the class did not cost the rail its keyboard path. Measured offscreen over
        # the four built buttons (2026-11-23): toolkit `Button` (not a `QPushButton`), focusPolicy StrongFocus, one
        # `clicked` per Space, objectNames `homeBtn`/`processBtn`/`settingsBtn`/`downloadBtn` intact.
        self.homeBtn = Button(parent=self.verticalWidget_2, text="", variant="surface", toggle=True,
            content_align=Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            content_padding=(10, 5, 10, 5), corner_radius=10, size=(0, 0))
        self.homeBtn.setObjectName(u"homeBtn")
        self.homeBtn.setMinimumSize(QSize(scaled_px(NAV_BUTTON_MIN_PX), 0))
        self.homeBtn.setMaximumSize(QSize(scaled_px(NAV_RAIL_PX), UNBOUNDED_PX))
        self.homeBtn.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
        self.homeBtn.setIcon(_themed_icon(u":/icons/icons/home.svg"))
        self.homeBtn.setIconSize(QSize(NAV_ICON_PX, NAV_ICON_PX))
        self.homeBtn.setChecked(True)
        self.verticalLayout_6.addWidget(self.homeBtn)
        self.processBtn = Button(parent=self.verticalWidget_2, text="", variant="surface", toggle=True,
            content_align=Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            content_padding=(10, 5, 10, 5), corner_radius=10, size=(0, 0))
        self.processBtn.setObjectName(u"processBtn")
        self.processBtn.setMaximumSize(QSize(scaled_px(NAV_RAIL_PX), UNBOUNDED_PX))
        self.processBtn.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
        self.processBtn.setIcon(_themed_icon(u":/icons/icons/cpu.svg"))
        self.processBtn.setIconSize(QSize(NAV_ICON_PX, NAV_ICON_PX))
        self.verticalLayout_6.addWidget(self.processBtn)
        self.verticalLayout_3.addWidget(self.verticalWidget_2)
        self.verticalWidget = QWidget(self.leftMenuSubContainer)
        self.verticalWidget.setObjectName(u"verticalWidget")
        self.verticalLayout_4 = QVBoxLayout(self.verticalWidget)
        self.verticalLayout_4.setSpacing(9)
        self.verticalLayout_4.setObjectName(u"verticalLayout_4")
        self.verticalLayout_4.setContentsMargins(-1, -1, 9, -1)
        self.verticalSpacer_5 = QSpacerItem(20, 40, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding)
        self.verticalLayout_4.addItem(self.verticalSpacer_5)
        self.settingsBtn = Button(parent=self.verticalWidget, text="", variant="surface", toggle=True,
            content_align=Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            content_padding=(10, 5, 10, 5), corner_radius=10, size=(0, 0))
        self.settingsBtn.setObjectName(u"settingsBtn")
        sizePolicy12.setHeightForWidth(self.settingsBtn.sizePolicy().hasHeightForWidth())
        self.settingsBtn.setSizePolicy(sizePolicy12)
        self.settingsBtn.setMaximumSize(QSize(scaled_px(NAV_RAIL_PX), UNBOUNDED_PX))
        self.settingsBtn.setContextMenuPolicy(Qt.ContextMenuPolicy.NoContextMenu)
        self.settingsBtn.setIcon(_themed_icon(u":/icons/icons/settings.svg"))
        self.settingsBtn.setIconSize(QSize(NAV_ICON_PX, NAV_ICON_PX))
        self.verticalLayout_4.addWidget(self.settingsBtn)
        self.downloadBtn = Button(parent=self.verticalWidget, text="", variant="surface", toggle=True,
            content_align=Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            content_padding=(10, 5, 10, 5), corner_radius=10, size=(0, 0))
        self.downloadBtn.setObjectName(u"downloadBtn")
        self.downloadBtn.setMaximumSize(QSize(scaled_px(NAV_RAIL_PX), UNBOUNDED_PX))
        self.downloadBtn.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
        self.downloadBtn.setIcon(_themed_icon(u":/icons/icons/download.svg"))
        self.downloadBtn.setIconSize(QSize(NAV_ICON_PX, NAV_ICON_PX))
        self.verticalLayout_4.addWidget(self.downloadBtn)
        self.verticalLayout_3.addWidget(self.verticalWidget)
        self.verticalLayout.addWidget(self.leftMenuSubContainer)
        self.gridLayout.addWidget(self.leftMenuContainer, 0, 0, 1, 1)
        window.setCentralWidget(self.centralwidget)
        # The glue's typed edge over the pages and the nav stack. Each page built its own group in `build()`; this
        # composes them once, on the WINDOW, so glue reads `window.page_handles.<group>.<name>` and a missing widget is a
        # `TypeError` at page build. Nothing is copied onto the window beside this object (the deleted page-attribute
        # copy did). The selector keeps the stack's index contract behind a page NAME.
        self.page_handles = WindowHandles(
            general=self.procPage_page.generalSettings_page._handles,
            proc=self.procPage_page._handles,
            queue=self.procPage_page.renderQueueTab_page._handles,
            settings=self.settingsPage_page._handles,
            home=self.homePage_page._handles,
            output=self.settingsPage_page.output_settings_page._handles,
            render_settings=self.settingsPage_page.render_settings_page._handles,
            app_settings=self.settingsPage_page.rve_settings_page._handles,
            encoder=self.procPage_page.encoder_options_page._handles,
            logs=self.procPage_page.logs_page._handles,
            advanced=self.settingsPage_page.advancedSettings_page._handles,
            download=self.downloadPage_page._handles,
            menu=MenuHandles(
                stackedWidget=self.stackedWidget,
                pages=PageSelector(stack=self.stackedWidget, names=PAGE_NAMES),
                homeBtn=self.homeBtn,
                processBtn=self.processBtn,
                settingsBtn=self.settingsBtn,
                downloadBtn=self.downloadBtn,
            ),
        )
        self.page_handles.menu.pages.show("proc")
        window.page_handles = self.page_handles
        # The RVE Settings row shows the face actually in force, and a live pick goes through the SAME apply path the
        # startup restore used. The index is set BEFORE the connection: restoring a saved value must not look like a
        # user choice (and must not rewrite `settings.txt` while the window opens).
        self._install_font_family_row(window, font_family)
        self._install_ui_scale_row(window)
        self._install_theme_row(window)
        # GUTTERS, captured at the size the app was designed at. Every layout under the window records the spacing and
        # margins it answers NOW (its own, or the style's default where it states none); from here a scale change
        # re-applies them through the factor (`src/ui/layout/layout_metrics.py`). Scoped to this app's tree on purpose: a
        # style-wide proxy also rescaled the INSIDE of toolkit controls and pushed the rail buttons past the boxes the
        # window contract pins (measured 2026-12-04).
        from ..layout import layout_metrics

        layout_metrics.install()
        # The PAGE STACK, not the window: the shell's chrome (the rail, the header) is stated in design space with
        # `scaled_px()` in the window contract, so scaling its inner margins as well counts the factor twice and pushes
        # the rail past `NAV_RAIL_WIDTH` (measured 2026-12-04: 82 px where the contract says 72).
        layout_metrics.capture_layout_scale(self.page_handles.menu.pages.stack)
        QMetaObject.connectSlotsByName(window)
        # The window paints the page colour itself. Every surface inside is token-painted, and a surface that fails to
        # paint (a missing token, a widget built before the theme) then shows the DESKTOP through a compositing WM -
        # observed 2026-11-22 on the user's screen as a ghost window. An opaque backdrop makes that impossible.
        if not _restate_shell_surfaces(window, self.stackedWidget, self.page_plate):
            # Loud, not silent: with no backdrop the window is only opaque where its children happen to paint, and a
            # compositing WM shows whatever is behind through every surface that does not (a "ghost window" on the
            # user's screen, 2026-11-22). The theme is mandatory before the window is built, so a missing token here
            # means the startup order broke - fail with the reason instead of shipping a see-through window.
            raise RuntimeError(
                "window backdrop: the theme has no `surface.page` token, so the window would have no opaque "
                "background and a compositing window manager would show the desktop through it. Install the toolkit "
                "theme before MainWindowShell.build().")
        # Paint the backdrop ourselves - the reference host's `OpaqueFillHost` pattern: an explicit `paintEvent` fill
        # with `WA_TranslucentBackground` off and `autoFillBackground` off, and NO `WA_OpaquePaintEvent` (that flag is
        # for leaf widgets that fill their own rect; on a container whose children skip painting it leaves their areas
        # unrepainted, which is the stale-fragment bug this comment used to prescribe). The see-through the user saw
        # through the preview pane turned out to be environment-level - it reproduces in the sibling app and in Telegram
        # Desktop on the same mutter/NVIDIA session and never in a screenshot (session note §20) - so it must not be
        # bought with a flag that breaks repainting.
        window.setAutoFillBackground(False)
        # `RVE_UI_FORCE_COMPOSITE=1` withholds the opaque DECLARATION only: the window still paints its own backdrop, so
        # the picture is identical, but the compositor has to blend it instead of trusting the opaque region. That is the
        # scanout test - and it must not touch the decorations. (Marking the window translucent did force compositing,
        # but Qt gives a translucent window NO frame, so the title bar - the only place to grab the window - vanished;
        # (measured 2026-11-22).)
        import os as _os

        if _os.environ.get("RVE_UI_NO_BACKDROP_PAINT"):
            # The paintEvent-based fill and the opacity declaration go together: with one gone the other would leave the
            # window unpainted. Both are switched off for the bisect of the window's own properties.
            window.setAutoFillBackground(True)
        elif _os.environ.get("RVE_UI_OPAQUE_SURFACE"):
            # Opt-in only, and not the default: `WA_OpaquePaintEvent` on a window whose children are all translucent is
            # the anti-pattern the reference host spells out - "that flag plus a skipped/disabled update punches
            # see-through holes through the window chrome" (the sibling app `ui/widgets/shelf/widget.py`, OpaqueFillHost).
            # Here it cost stale pixels: a sub-tab switch or a render start left fragments of the previous page because
            # nothing repainted the area the new content did not cover (measured 2026-11-22).
            # The canopy below is the reference host's pattern instead: the widget paints its own rect, the flag that
            # tells Qt "I paint everything, do not repaint for me" is NOT set.
            window.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)
        # The shell resolved `surface.page` for itself, and a widget-level `setPalette()` beats the application palette
        # `ThemeManager` writes: without this hook the two surfaces above (and the colour `MainWindow.paintEvent` fills
        # with) keep the previous theme until restart. This is the one `theme_changed` subscriber the shell owns.
        self._install_theme_relay(window)

        # The nav stack needs the same guarantee `TopTabHost` gives its sub-tabs: `QStackedLayout` in StackOne mode lays
        # out only the page it shows, so `procPage`/`settingsPage`/`downloadPage` sat at Qt's 640x480 while hidden and
        # the audit caught exactly that (2026-11-22). Showing one then clips its content at the old width until a window
        # resize - the user's "the right 15 % never repaints".
        from PySide6.QtCore import QEvent, QObject

        # Bisect switches: the "fit every page + settle" pass is the newest geometry work in the shell and a Resize ->
        # layout -> resize feedback loop would look exactly like the user's staircase after a resize. Each switch
        # removes one half so the loop can be attributed instead of guessed.
        import os as _fit_env

        _FIT_DISABLED = bool(_fit_env.environ.get("RVE_UI_NO_FIT_PAGES"))
        _SETTLE_DISABLED = bool(_fit_env.environ.get("RVE_UI_NO_SETTLE"))
        _stack = self.stackedWidget

        class _PageStackFit(QObject):
            def __init__(self, window, shell):
                super().__init__(window)
                self._shell = shell

            def eventFilter(self, watched, event):
                # The filter watches the stack for Resize/Show AND the window for Show. Qt can deliver Show to the
                # stack while the parent window is still hidden (or skip it entirely on re-show), so a settle driven
                # only by the stack's Show can run against hidden children whose scroll-area viewport is still sized
                # for a hidden scale change; the viewport then corrects one event-loop turn later (measured 2026-12-27:
                # encoder_options.scrollArea_6 viewport 66x73 -> 66x48 only after a page switch). The window's own Show
                # arrives after Qt's show/layout pass, so re-settling there lands the hidden sub-layouts by next turn.
                # Resize is still handled only for the stack, with no deep settle (the PR #120 gain).
                if watched is window:
                    if event.type() == QEvent.Type.Show and window.isVisible():
                        self.fit(force_settle=True)
                        self._shell._place_page_plate()
                elif event.type() in (QEvent.Type.Resize, QEvent.Type.Show):
                    self.fit(force_settle=event.type() == QEvent.Type.Show)
                    self._shell._place_page_plate()
                return False

            def fit(self, only=None, force_settle=False) -> None:
                """Give every page the box it gets and settle only the page that needs it, synchronously.

                ``only`` is the page a switch just showed: its geometry may already be the final box, but the
                LayoutRequest pass that would lay its children out for that box is still queued - one frame with
                children sized for the box the page had *before* the switch. Measured on the settings page before this
                hook: its top tab host sat at 1000x766 for one turn and became 1008x777 only on the next event-loop
                pass. The settle is ``deep`` because the scroll area's content widget was already the final size, so
                nothing resized it and its own layout never re-ran (2026-11-23).

                A resize of the visible stack has already activated the current page's layout through Qt's own
                window-layout pass (its geometry is the box before this filter runs), so re-settling it on every
                resize was a redundant deep walk that only queued another LayoutRequest storm (measured 2026-12-27:
                24 resizes, 24 extra deep settles, 3273 -> 257 LayoutRequest events and ~23 -> ~12 ms per resize when
                skipped). This pass therefore settles the current page only when it had to give that page its
                geometry itself, on Show (Qt's first presentation still needs the page's hidden sub-layouts activated
                for its layout floors) or when `force_settle=True` is passed by a layout-metric change, and it always
                settles the page a switch shows, and the window's own Show re-settles the current page once Qt's
                show/layout pass has run (for pages changed while hidden). All pages always end at the stack contents
                rect.
                """
                if _FIT_DISABLED:
                    return
                stack = _stack
                # The page's box is the stack MINUS its page inset (`setContentsMargins(PAGE_INSET_H, PAGE_INSET_V, ...)`),
                # not the stack's outer rect: the outer size is 2*PAGE_INSET_H wider and 2*PAGE_INSET_V taller than the
                # box `QStackedLayout` actually gives a page. Laying every page out for the outer size (and leaving it
                # where it was) meant the first painted frame of a page carried content laid out for a box 20 px wider
                # and 10 px taller than the page it sits in, and Qt's own layout pass then corrected it - the user's
                # "content of every new page jumps up 5-10 px to the right place as soon as I touch it" (2026-11-23).
                # `contentsRect()` is exactly the rect the stacked layout will apply, so the settle pass below lays the
                # page out for its final box and the first frame is already right.
                box = stack.contentsRect()
                if box.isEmpty():
                    return
                current = stack.currentWidget()
                current_moved = False
                for index in range(stack.count()):
                    page = stack.widget(index)
                    if page is None or page.geometry() == box:
                        continue
                    page.setGeometry(box)
                    if page is current:
                        current_moved = True
                if only is not None:
                    target = only
                    settle = target is not None
                else:
                    target = current
                    settle = current_moved or force_settle
                if _SETTLE_DISABLED or not settle or target is None:
                    return
                try:
                    from sli_ui_toolkit.managers import settle_layout
                except Exception:
                    return
                try:
                    settle_layout(target, deep=True)
                except Exception:
                    pass

        _page_fit = _PageStackFit(window, self)
        _page_fit.fit(force_settle=True)
        self._place_page_plate()
        _stack.installEventFilter(_page_fit)
        window.installEventFilter(_page_fit)
        # A page switch is not a Resize/Show of the stack, so the filter above never sees it: the newly current page
        # would keep its children laid out for the box it had while hidden until the queued layout request ran. Settle
        # the page that was just shown, in the same turn the switch happens.
        _stack.currentChanged.connect(
            lambda index: _page_fit.fit(only=_stack.widget(index))
        )

        window._page_stack_fit = _page_fit

        # --- the window's own geometry, stated once --------------------------------------------------------------
        # Everything below is a design value from this module's constants. `scaled_px` runs HERE - at build, and again
        # on every `UiScale.scale_changed` through the follower installed after this - never at import, where it would
        # freeze whatever factor the process started with. The icon box is the one deliberate exception: it stays in
        # design px because the toolkit's `Button` multiplies that field itself (see `NAV_ICON_PX`), and a scaled value
        # here would be scaled a second time inside `sizeHint`/the painter.
        #
        # A scale change re-applies the DEFAULT size, so a window the user had resized is re-stated at the new factor
        # rather than kept at a px box that means a different thing at 1.5 or 2.0. Changing the UI scale is a global
        # geometry change; the alternative (keep the box, leave the chrome cramped or huge) is what the migration fixed.
        def _apply_window_geometry() -> None:
            # The minimum is design-space and therefore constant across factors; a sealed change of it is still the
            # right order (a resize below a minimum in force is silently clamped away).
            window.setMinimumSize(window_minimum_size())
            # NO `resize()` here: the window does not follow the factor (see `window_default_size`), and resizing on a
            # scale change would undo a size the user chose by hand. the sibling app's main-window policy returns before
            # `resize()` for exactly this reason (`shared_toolkit/ui/layout_sizing.py:445`, `resize_when_hidden=False`).
            inset_h = scaled_px(PAGE_INSET_H)
            inset_v = scaled_px(PAGE_INSET_V)
            self.stackedWidget.setContentsMargins(inset_h, inset_v, inset_h, inset_v)
            for button in (self.homeBtn, self.processBtn, self.settingsBtn, self.downloadBtn):
                button.setMaximumSize(QSize(scaled_px(NAV_RAIL_PX), UNBOUNDED_PX))
                button.setIconSize(QSize(NAV_ICON_PX, NAV_ICON_PX))
            self.homeBtn.setMinimumSize(QSize(scaled_px(NAV_BUTTON_MIN_PX), 0))
            # A page's box is the stack MINUS its inset, and the pages were laid out for the old one. Re-fit them in the
            # same turn instead of leaving every page's children at the previous gutter until the next window resize.
            # The invisible build pass is already covered by build's own `_page_fit.fit()`; settling here while hidden
            # ran before the page was shown and changed the 2.0 stacked splitter's layout floor (measured 2026-12-27).
            fit = getattr(window, "_page_stack_fit", None)
            if fit is not None and window.isVisible():
                fit.fit(force_settle=True)
            self._place_page_plate()

        # The follower calls the statement once now and again on `UiScale.scale_changed`; parented to the window, so Qt
        # drops the connection when the window goes away (a process-wide signal would fire into deleted widgets).
        window._ui_scale_follower = ScaleFollower(window, _apply_window_geometry)
        # One place for the control type size: a page's 12 pt container font would otherwise cascade 16 px into every
        # toolkit control (the deleted adapter stated 12 px per control; this states it per window).
        from ..text.typography import apply_control_fonts

        apply_control_fonts(window)
        # And one place for the wheel: a value control answers it only when it already has focus, so a wheel over a
        # combo scrolls the page instead of stepping the value under the cursor (owner: "tons of misclicks").
        from ..layout.wheel_policy import apply_wheel_requires_focus

        apply_wheel_requires_focus(window)
        # The clipped-edge fade: content that continues past a scroll area's edge fades out by alpha instead of being cut
        # by a hard line (user's ongoing requirement). It was switched off while the render-time freeze was being
        # diagnosed; the freeze turned out to be the render log re-wrapping itself (§24), and the fade is a cheap painted
        # overlay again (24 px fill per edge, no QGraphicsEffect - an effect renders the whole widget per paint). So it is
        # ON by default; `RVE_UI_EDGE_FADE=0` turns it off for an A/B.
        import os as _os

        if _os.environ.get("RVE_UI_EDGE_FADE", "1").strip().lower() not in ("0", "false", "no", "off"):
            from ..layout.scroll_fade import apply_edge_fades

            apply_edge_fades(window)

        # The language pass, once for the whole window: every page bound a relay under its own root in `build()`
        # (`i18n.bind_page`), and this one install is what makes the toolkit's `language_changed` reach them - current
        # pages and any widget added later (the toolkit installs a `ChildAdded` watcher). The shell's own title is the
        # last relay, so a switch repaints it too instead of leaving the one string that was dead code (the method had
        # no caller before this).
        self._window = window
        i18n.bind_page(self, window)
        i18n.install(window)

    def _apply_saved_font_family(self, window) -> str:
        """Apply the stored interface family (or the app's default face) and return what is in force.

        The value lives in the settings owner the app puts on `window` before building; a bare `QMainWindow` (the
        tests, the live harness) has none and opens in the default. Validation is against the families this machine
        reports, because a `settings.txt` can come from another host: an unknown face is refused and named in the log
        by `typography.apply_font_family`, never handed to Qt and never a reason for the window not to open.
        """
        settings = getattr(window, "settings", None)
        values = getattr(settings, "settings", None)
        stored = values.get("font_family") if isinstance(values, dict) else None
        from ..text.typography import apply_font_family, available_families

        return apply_font_family(stored, available_families())

    def _install_font_family_row(self, window, family: str) -> None:
        """Point the RVE Settings combo at the face in force; the choice itself is pending until Apply.

        Reached through the page object rather than `page_handles`, the same way the render-settings page is reached:
        `page_handles` names controls the glue reads, and this row's reader is the shell itself. No change signal is
        wired here: the settings tab holds the pending value and calls `_font_family_chosen` from its Apply harvest,
        which is where `UiFont.set_family` repaints the built tree - no page is rebuilt.
        """
        combo = self.settingsPage_page.rve_settings_page.font_family
        combo.setCurrentIndex(max(0, combo.findData(family)))

    def _font_family_chosen(self, window) -> None:
        """Apply the family the row shows - the Apply effect, not a row handler (it writes nothing).

        The first entry's data is ``""`` (the app's own face), which is a real choice and is applied exactly like a
        named family - only a missing item (``None``) is a no-op.
        """
        combo = self.settingsPage_page.rve_settings_page.font_family
        family = combo.itemData(combo.currentIndex())
        if family is None:
            return
        from ..text.typography import apply_font_family, available_families

        apply_font_family(family, available_families())

    def _install_theme_relay(self, window) -> None:
        """Subscribe the shell's own surfaces to `theme_changed` - the hook report rank 1 found missing.

        `ThemeManager.set_theme` swaps the application palette and emits `theme_changed`; it does not restate a
        widget-level palette, so the two palettes `build()` states (the page gutter and the window backdrop) stayed the
        previous look and a dark band framed a paper page until restart. A shell rebuilt on the same window REUSES its
        relay (only the gutter moves), so the singleton's signal carries one subscriber per window, not one per build.
        """
        from sli_ui_toolkit.theme import ThemeManager

        manager = ThemeManager.get_instance()
        relay = getattr(window, "_shell_theme_relay", None)
        if relay is None:
            relay = _ShellThemeRelay(window, self.stackedWidget, getattr(self, "page_plate", None))
            window._shell_theme_relay = relay
            manager.theme_changed.connect(relay.restate)
        else:
            # A shell rebuilt on the same window keeps ONE subscriber per window: only the gutter and plate moved.
            relay.retarget(self.stackedWidget, getattr(self, "page_plate", None))

    def _install_theme_row(self, window) -> None:
        """Point the Appearance row at the look in force; the choice itself is pending until Apply."""
        from ..settings.settings_store import validate_theme
        from sli_ui_toolkit.theme import ThemeManager

        combo = self.settingsPage_page.rve_settings_page.theme
        stored = validate_theme(getattr(getattr(window, "settings", None), "settings", {}).get("theme"))
        current = getattr(ThemeManager.get_instance(), "current_theme", None) or stored
        name = current if current in ("dark", "light") else stored
        combo.setCurrentIndex(max(0, combo.findData(name)))

    def _theme_chosen(self, window) -> None:
        """Apply the look the row shows - the Apply effect (it writes nothing).

        `ThemeManager.set_theme` re-polishes the whole tree from the palette. No re-tint pass: the rail's glyphs are
        lazy handles and the toolkit repaints every Button on `theme_changed`.
        """
        from PySide6.QtWidgets import QApplication
        from sli_ui_toolkit.theme import ThemeManager

        from ..settings.settings_store import validate_theme

        combo = self.settingsPage_page.rve_settings_page.theme
        chosen = validate_theme(combo.itemData(combo.currentIndex()))
        manager = ThemeManager.get_instance()
        if getattr(manager, "current_theme", None) != chosen:
            manager.set_theme(chosen, QApplication.instance(), await_ripples=False)

    def _apply_saved_ui_scale(self, window) -> float:
        """Put the stored interface factor in force and return it.

        The value lives in the settings owner the app puts on `window` before building; a bare `QMainWindow` (the
        tests, the live harness) has none and opens at the design size. `validate_ui_scale` is the reader: a number from
        another build - or a hand edit - falls back to 1.0 instead of building a window nothing fits in.
        """
        from ..settings.settings_store import DEFAULT_UI_SCALE, validate_ui_scale
        from sli_ui_toolkit.managers import UiScale

        settings = getattr(window, "settings", None)
        values = getattr(settings, "settings", None)
        if not isinstance(values, dict):
            # No settings owner (a bare stand, the live harness, a test that set a factor on purpose): the factor is
            # somebody else's decision. Applying the default here would STOMP it - measured 2026-12-04: four window-scale
            # tests build a shell at 1.5/2.0 and every one of them came back at 1.0.
            return UiScale.get_instance().factor()
        factor = float(validate_ui_scale(values.get("ui_scale") or DEFAULT_UI_SCALE))
        UiScale.get_instance().set_factor(factor)
        return factor

    def _install_ui_scale_row(self, window) -> None:
        """Point the RVE Settings slider at the factor in force and wire the one apply path.

        The value and the readout are set BEFORE the connection, exactly like the font row: restoring a saved value
        must not look like a user choice and must not rewrite `settings.txt` while the window opens.
        """
        from sli_ui_toolkit.managers import UiScale

        tab = self.settingsPage_page.rve_settings_page
        slider = tab.ui_scale
        slider.setValue(int(round(UiScale.get_instance().factor() * 100)))
        self._ui_scale_readout(window)
        # The row is PENDING: moving the thumb only moves the readout until the settings tab's Apply harvest calls
        # `_ui_scale_changed`. One relayout per step under the pointer would also stutter (the sibling app reaches the
        # same place by applying at OK).
        slider.valueChanged.connect(lambda _value: self._ui_scale_readout(window))

    def reset_ui_scale(self, window) -> None:
        """Put the row back to the STORED factor and apply it - the RESET path.

        "Reset Settings" restores the controls it knows about with signals BLOCKED; the scale row is reached through the
        page object (not `page_handles`), so the reset has to state it here. Two things follow: the slider is set from
        the dict the reset just wrote (with signals blocked, so it is not a user pick), and the factor is re-applied -
        without that the window stayed scaled until the next restart (measured 2026-12-04).
        """
        from ..settings.settings_store import DEFAULT_UI_SCALE, validate_ui_scale

        settings = getattr(window, "settings", None)
        values = getattr(settings, "settings", None)
        stored = values.get("ui_scale") if isinstance(values, dict) else None
        factor = float(validate_ui_scale(stored or DEFAULT_UI_SCALE))
        slider = self.settingsPage_page.rve_settings_page.ui_scale
        blocked = slider.blockSignals(True)
        try:
            slider.setValue(int(round(factor * 100)))
        finally:
            slider.blockSignals(blocked)
        self._ui_scale_changed(window)

    def _ui_scale_readout(self, window) -> None:
        """State the factor beside the track: the slider's own value is 50..250 and says nothing to a user."""
        tab = self.settingsPage_page.rve_settings_page
        tab.uiScaleValue.setText(_scale_text(tab.ui_scale.value() / 100.0))

    def _ui_scale_changed(self, window) -> None:
        """Apply the factor the slider stands at - the Apply effect (and the Reset path); it writes nothing."""
        from ..settings.settings_store import validate_ui_scale
        from sli_ui_toolkit.managers import UiScale

        tab = self.settingsPage_page.rve_settings_page
        slider = tab.ui_scale
        self._ui_scale_readout(window)
        if slider.isSliderDown():
            return
        factor = float(validate_ui_scale(str(slider.value() / 100.0)))
        UiScale.get_instance().set_factor(factor)

    def retranslate(self, language: str | None = None) -> None:
        # The product name, not the Qt context: the field used to read "MainWindow" in the title bar of BOTH languages
        # (the source string doubled as the context). A product name is not translated, so no catalogue key is added.
        self._window.setWindowTitle("REAL Video Enhancer")
        # (measured 2026-12-04) ("нужно добавить этим 4м кнопкам тултипы"): each rail button names its page on hover. The
        # strings go through the catalogue like every tab title; the four words are not in `TRANSLATIONS` yet, so a
        # Russian UI shows the English word until the catalogue carries them (falling back to the source is the
        # table's stated rule - a second translation table here would be the drift this seam exists to prevent).
        self.homeBtn.setToolTip(i18n.translate("Home", language))
        self.processBtn.setToolTip(i18n.translate("Process", language))
        self.settingsBtn.setToolTip(i18n.translate("Settings", language))
        self.downloadBtn.setToolTip(i18n.translate("Download", language))
