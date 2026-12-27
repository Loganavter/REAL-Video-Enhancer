"""Page `procPage` (QWidget), split out of the Designer-generated mainwindow.py.

Hand-maintained since 2026-11-23: the tree is the Designer's, the controls are the toolkit's. The Designer is no longer
a reference in this tree - the fixture, the splitter that emitted these pages and every "matches the Designer" gate
were removed - so this page answers to `tests/test_toolkit_native.py`: the toolkit's controls and type scale,
`layout.addStretch()` instead of a `QSpacerItem`, and no new `name_<N>` object name or wrapper `QWidget` beyond the
counts that gate records.
"""

from __future__ import annotations

import os
import time
from collections.abc import Iterable
from dataclasses import dataclass, replace

from PySide6.QtCore import (QEvent, QObject, QPoint, QSize, Qt,
    QTimer, Signal)
from PySide6.QtWidgets import (QApplication, QGridLayout, QHBoxLayout, QSizePolicy, QVBoxLayout,
    QWidget)
import resources_rc  # noqa: F401 - registers the compiled Qt resources
from ..layout.layout_policy import (BODY_INSET_PX, COLUMN_DESIGN_PX, PANE_FLOOR_PX,
                                  PANE_GAP_PX,
    SIDE, STACK, column_floor_for_factor, layout_decision)
from ..settings.settings_store import PREVIEW_SPLIT_SIDE_KEY, PREVIEW_SPLIT_STACK_KEY, preview_split

#: The SIDE split as a SHARE of the splitter's extent (0..1). A second key on purpose: `preview_split_side` is a length
#: in design px and its own validator rejects a fraction, and a share is what keeps the column the same FRACTION of the
#: window instead of a fixed number of pixels whose meaning changes with the window's width (measured 2026-12-09: a drag
#: saved at 794 px on a 2425 px body read as 619 px while the body was still 945 px, so the column jumped 175 px the
#: moment the window restored to its saved geometry - with nothing on the page having changed).
PREVIEW_SPLIT_SIDE_SHARE_KEY = "preview_split_side_share"
from src.ui.pages.general_settings import GeneralSettingsPage
from src.ui.pages.encoder_options import EncoderOptionsPage
from src.ui.pages.render_queue_tab import RenderQueueTabPage
from src.ui.pages.logs_page import LogsPage
from src.ui.pages.handles import ProcPageHandles
from ..text import i18n
from ..theme.icons import themed_lazy
from ..text.typography import apply
from ..layout.scale_follower import ScaleFollower
from src.ui.widgets.tab_strip import TAB_HEIGHT, tab_button, tab_style

# Layer B (2026-11-21): the three widget classes this page no longer builds stock. `TopTabHost` is the tab host, built
# with the stock `QTabWidget`'s strip geometry (the Designer's 22 px strip, no pane radius or inset, a 4 px tab corner);
# `ImageLabel` is the pixmap counterpart of `QLabel` (parent first, and the alignment is stated because Qt's default is
# left+vcenter, not the centre the preview label asks for).
#
# Layer E (page migration): `Text` where the Designer had a `QLabel`, `Button` where it had a `QPushButton` and
# `DoubleSpinBox` for a `QDoubleSpinBox`. Nothing here needs a Qt-shaped compatibility adapter.
from sli_ui_toolkit.managers import UiScale, scaled_px
from sli_ui_toolkit.widgets import (Button, DoubleSpinBox, ImageLabel, MinimalistScrollBar, OverlayScrollArea,
                                    Splitter, SurfacePanel, Text, TopTabHost)
from ..layout.layout_metrics import scale_layout

#: Qt's spin-box text alignment (`QAbstractSpinBox().alignment()` is AlignLeft|AlignVCenter); the toolkit field
#: defaults to centre, which would move every value to the middle of its box.
SPIN_ALIGNMENT = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter

#: The process column's width in DESIGN px (measured 2026-11-24): the desired width grows with the UI factor - 500 ->
#: 750 at 1.5 -> 1000 at 2.0 - and `layout_policy` decides whether it fits beside the preview or the page stacks. It is
#: a design value, so every resolve goes through `scaled_px()`/`layout_decision()` at apply time, never at import.
PROCESS_COLUMN_PX = COLUMN_DESIGN_PX

#: The transport row's own plate radius, in DESIGN px - the same 10 the video-info card uses, so the column reads as
#: one family of surfaces instead of cards plus a square band.
TRANSPORT_PLATE_RADIUS_PX = 10

#: The plate's gap to the splitter in DESIGN px (measured 2026-12-01): the same six the layout policy already reserves
#: between the two panes, so the plate stops one pane-gap short of the handle instead of painting flush against it.
#: It is the ROW LAYOUT's right margin (`_apply_plate_pad`), resolved at the factor in force - never a width written
#: onto the plate, so a narrow pane shrinks the plate with it and nothing has to be re-stated after a gesture.
TRANSPORT_PLATE_PAD_PX = PANE_GAP_PX

#: The air above the tab strip (measured 2026-12-09). The strip is the
#: first thing in the settings column, so with a zero top margin its buttons' rounded plates were cut by the column's
#: edge and read as a band rather than as chips. One page margin (9) is the same distance the rows below already keep.
TAB_STRIP_TOP_INSET_PX = 9

#: The preview column's plate radius. The same family value as the column's card: a plate the picture sits in, with the
#: picture surface clipped to it so the four corners are round rather than painted over (measured 2026-12-09).
PREVIEW_PLATE_RADIUS_PX = 10

#: The column CONTENT plate's radius (measured 2026-12-09). One surface for the tab strip, the tab's content and the
#: inference controls, rounded top and bottom like the deck's own cards; the shell's page plate is the ground behind it.
CONTENT_PLATE_RADIUS_PX = 10

#: The content plate's TOKEN - switched OFF on purpose (measured 2026-12-09).
#: With `None` the column paints nothing and the tab strip, the tab's content and the inference controls sit straight on
#: the shell's page plate (`surface.page`), which is then the column's ground. The radius above stays, so restoring
#: the plate is this one line: put `"surface.page"` back. The host's top inset stays either way, so the chips keep their
#: air above.
CONTENT_PLATE_TOKEN: str | None = None

#: The floating collapse toggle's inset from the page viewport's top-right corner, in DESIGN px.
OVERLAY_INSET_PX = 8

#: The transport buttons' ceiling in DESIGN px - the Designer's 59x55, and the same box the toolkit `Button` is built
#: with (`size=(59, 55)` -> `setFixedSize(scaled_px(...))`). The ceiling has to be resolved at the SAME factor, or a
#: raw 59x55 maximum against an 88x82 minimum leaves the layout centring a 55 px box in an 82 px cell.
TRANSPORT_BUTTON_MAX_WIDTH_PX = 59
TRANSPORT_BUTTON_MAX_HEIGHT_PX = 55

#: The transport glyphs' DESIGN box (the Designer's 40x45). A toolkit design value: `Button.setIconSize` stores it and
#: the style bridge multiplies it once at paint time, so the page passes it UNSCALED (30 design px paints 45 at 1.5 and
#: 60 at 2.0 - the same contract `download_page.ICON_BUTTON_ICON_PX` states).
TRANSPORT_GLYPH_WIDTH_PX = 40
TRANSPORT_GLYPH_HEIGHT_PX = 45

#: The preview band's aspect ratio (measured 2026-11-24): in stacked mode the preview's height is 16:9 of its width,
#: never a share of the window. 16/9 is width/height, so the height is width * 9 / 16.
PREVIEW_BAND_ASPECT_W = 16
PREVIEW_BAND_ASPECT_H = 9

#: The splitter's handle as a DESIGN length. `layout_policy` pays `PANE_GAP_PX` of gap between the two panes at every
#: factor (its `side_cost`), so the handle is stated as the design value that resolves to that gap and never wider:
#: 6 px at 1.0/1.5/2.0, 5 px at 1.25/1.75. A handle that grew with the UI would take the preview under its 320 px
#: floor in the capped cells the policy measured (at 1.5 in the design window the column yields so the preview gets
#: exactly 320, which leaves no pixel to spare).
SPLIT_HANDLE_GAP_PX = PANE_GAP_PX

#: How long a finished drag waits before its split reaches `settings.txt`: one write per drag, not one per pixel.
#: This is the ONLY debounce on the gesture, and it gates a file write - never a width.
SPLIT_SAVE_DELAY_MS = 400


class PageLayoutState(QObject):
    """The page's layout mode, as a signal its glue can listen to.

    `ProcPagePage` is a builder, not a `QObject`, so the one thing the glue needs from it - "the mode and the column
    changed, re-apply your half" - lives on this object, parented to the page root (Qt drops the connection with the
    widget). `toggleRequested` is the typed spelling of the band's toggle press: the page owns the state change, and
    `ProcessTab` only wires the button to this signal.
    """

    #: `(mode, column_px, preview_collapsed)` on every policy apply, including a resize that keeps the same mode.
    changed = Signal(str, int, bool)
    #: A request for one more policy pass. The page does not need it for its own widgets; the glue emits it after its
    #: construction changed the render row's hint (the idle state hides pause/kill), which is what sizes the footer.
    reapplyRequested = Signal()
    toggleRequested = Signal()


class _PageLayoutFilter(QObject):
    """Re-run the policy when the page viewport changes size, and keep the overlays on its bottom edge.

    The factor is not the only input: a user drag-resizes the window without touching the scale, and at a raised
    factor that changes which side of the 2.0 stack boundary the page is on. A `ScaleFollower` alone would leave the
    page in the mode it happened to build with. The splitter is watched too: its extent is the body's content width,
    and a pass that ran before the body was laid out would otherwise leave the panes at the proportion Qt chose for a
    size they no longer have.
    """

    def __init__(self, page: "ProcPagePage") -> None:
        super().__init__(page.procPage)
        self._page = page

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 - Qt API
        if event.type() in (QEvent.Type.Resize, QEvent.Type.Show):
            if event.type() == QEvent.Type.Show:
                # A page that was hidden across a scale change gets a Show on re-entry; the collapsed pane's hidden
                # children need one targeted layout pass (not a resize re-settle).
                self._page._collapsed_pane_needs_settle = True
            self._page._apply_layout_policy()
        return False


# --- the tab strip's geometry policy (host side) ------------------------------------------------
#
# (measured 2026-11-21). Both halves of that are the strip's
# geometry, and the strip is a host component here: the toolkit's `TopTabBar` fixes each tab to its own `sizeHint`
# and the strip to the sum, so a bar narrower than that sum draws its last tabs past its own edge - they are not
# reachable at all, because the overflow bar is a HOVER-only affordance (it cannot be found by a user who does not
# already know it is there). The host's job is the answer, not the drawing: measure the labels, say whether they
# fit, and if they do not, expose the overflow where a pointer and a wheel can reach it and keep the SELECTED tab
# on screen (a selection you cannot see is the same defect as a label you cannot read).
#
# The arithmetic is a pure function with no Qt in it, so the answer for a strip can be pinned without a display.


@dataclass(frozen=True)
class TabStripFit:
    """Whether a strip of ``widths`` fits in ``available`` pixels, and by how much it does not."""

    widths: tuple[int, ...]
    available: int
    #: Everything in the strip that is not a label: the bar's own side margins plus the gaps between tabs.
    gap: int

    @property
    def needed(self) -> int:
        """The width the whole strip occupies at its natural tab widths."""
        return sum(self.widths) + self.gap

    @property
    def overflow(self) -> int:
        """Pixels of strip that the bar cannot show; 0 when every tab fits."""
        return max(0, self.needed - max(0, int(self.available)))

    @property
    def fits(self) -> bool:
        return self.overflow == 0


def fit_tab_strip(label_widths: Iterable[int], available: int, *, gap: int = 0) -> TabStripFit:
    """The strip's geometry: every tab at its natural width, plus how much of the strip does not fit.

    ``label_widths`` are the tab buttons' own hints (label + padding + any floor the style asks for), and ``gap`` is
    the strip's non-label width, so the answer is exactly "do the buttons fit in the bar" - no guessed constants
    that could drift away from the toolkit's own numbers. Callers that can widen the strip use ``fits``; a caller
    that cannot (this page's column is 500 design px, 750/1000 at 1.5/2.0) uses ``overflow`` to size and expose its
    affordance.
    """
    widths = tuple(max(0, int(width)) for width in label_widths)
    return TabStripFit(widths=widths, available=max(0, int(available)), gap=max(0, int(gap)))


def overflow_style(style):
    """The shared strip look with the overflow bar ALWAYS visible instead of hover-only.

    The toolkit reserves the bar's row (`reserve_scroll_row=True`) so its appearance cannot reflow the strip; what it
    does not do by default is SHOW the bar while the tabs overflow, and a bar that appears only under the pointer is
    not an affordance - it is a discovery puzzle. Everything else here is the shared style, untouched.
    """
    return replace(style, scroll_policy=Qt.ScrollBarPolicy.ScrollBarAlwaysOn, reserve_scroll_row=True)


class TabButtonFactory:
    """Legacy child-button tab look, remembering the buttons it built.

    The process and settings pages now use the toolkit's painted-tab path (no per-tab buttons); this factory stays
    the child-button fallback for the queue-properties dialog and the compatibility strip tests. The host's own
    factory is the one place that sees what it builds - so the host keeps them, in tab order, for the geometry
    answer and for the selected plate.

    A strip is built once *per button the bar keeps*, but a host that inserts a tab at the front (`insertTab`) makes the
    bar clear and rebuild its row: the discarded buttons stay in this list with no parent while the live ones are
    re-created in the new order. So the list is NOT the tab order by itself - `live()` is, and every question the host
    asks (how wide is the strip, which button is index N, which one carries the selection) must go through it. The
    Settings strip inserts RVE Settings at index 0, which is exactly how it came to answer for three dead `' '` buttons
    while the inference strip answered correctly (measured 2026-12-04).
    """

    def __init__(self) -> None:
        self.buttons: list = []

    def __call__(self, text: str, tab_height: int, style):
        button = tab_button(text, tab_height, style)
        self.buttons.append(button)
        return button

    def live(self) -> list:
        """The buttons still on the strip, in tab order - a replaced strip's orphans are dropped.

        `button.parent()` alone is NOT enough: when the bar clears and rebuilds its row, the discarded buttons lose their
        C++ object too, and touching a dead wrapper raises `Internal C++ object (Button) already deleted` inside
        `eventFilter` (a live crash on the first `enterEvent` after a strip rebuild - the traceback pointed straight at
        this line). So validity is asked first with `shiboken6.isValid`, and the dead wrappers are dropped from the list
        in the same pass so it cannot grow without bound.
        """
        try:
            import shiboken6
        except Exception:                      # pragma: no cover - shiboken ships with PySide6
            return [button for button in self.buttons if button.parent() is not None]
        alive = [button for button in self.buttons
                 if shiboken6.isValid(button) and button.parent() is not None]
        self.buttons = alive
        return list(alive)


class _RoundedClip(QObject):
    """Mask a container to its own rounded rect, so an opaque child cannot square the plate's corners.

    A `QWidget::setMask` is a region, not an antialiased path, so the notch is one pixel of aliasing at 1.0 - visible
    only when a child actually reaches the corner, which is exactly the case here: the picture surface paints its matte
    edge to edge. The mask is re-applied on resize, which is the only time the path changes.
    """

    def __init__(self, widget, radius: int) -> None:
        super().__init__(widget)
        self._widget = widget
        self._radius = max(0, int(radius))
        widget.installEventFilter(self)
        self._apply()

    def _apply(self) -> None:
        from PySide6.QtCore import QRectF
        from PySide6.QtGui import QPainterPath, QRegion

        if self._widget.width() <= 0 or self._widget.height() <= 0:
            return
        path = QPainterPath()
        path.addRoundedRect(QRectF(0, 0, self._widget.width(), self._widget.height()),
                            self._radius, self._radius)
        self._widget.setMask(QRegion(path.toFillPolygon().toPolygon()))

    def eventFilter(self, watched, event):  # noqa: N802 - Qt API
        from PySide6.QtCore import QEvent

        if watched is self._widget and event.type() == QEvent.Type.Resize:
            self._apply()
        return False


class TabStripHost(QObject):
    """The host half of a `TopTabHost`'s strip: measure it, expose its overflow, paint the selection from a token.

    Works for both the painted-tab path (the pages: geometry via `TopTabBar.tabRect`/`tabSizeHint`, plates/ink
    via `TabStyle`) and the legacy child-button path (factory buttons + host overrides):

    * **the answer** - `strip_fit()` reports whether the labels fit and how much does not (`fit_tab_strip`);
    * **reach** - a resize checks the cached need against the new width (never remeasuring hints per pixel); an
      overflowing strip keeps the SELECTED tab in view and a strip that fits drops any stale offset;
    * **the selection's colour** - child mode: the host sets each button's plate/ink from tokens with the readable
      guard; painted mode: `TabStyle`'s resting/hover/selected tokens and contrast fallback own it in the bar.
    """

    def __init__(self, host, style, factory: TabButtonFactory | None = None) -> None:
        super().__init__(host)
        self._host = host
        self._style = style
        self._factory = factory
        self._bar = host.tabBar()
        self._painted = bool(getattr(self._bar, "painted_tabs", False))
        # Natural tab hints/gap only change with labels, font, scale or theme - not with bar width. Cached so a drag
        # resize only compares the cached need against the new width instead of measuring every button every pixel.
        self._fit_hints: tuple[int, ...] | None = None
        self._fit_gap = 0
        self._selection_key = None
        self._last_index: int | None = None
        self._bar.installEventFilter(self)
        host.currentChanged.connect(self._on_current_changed)
        # The BAR's own signal too: `TopTabBar.setCurrentIndex` writes each tab's ink (`_sync_tab_chrome`) and only then
        # emits, so a host that painted on the host's signal alone could be overwritten by the bar's accent on the next
        # selection. Listening to the bar puts this host's ink last, which is where the guarded colour has to land.
        bar_signal = getattr(self._bar, "currentChanged", None)
        if bar_signal is not None:
            bar_signal.connect(self._on_current_changed)
        try:
            from sli_ui_toolkit.theme import ThemeManager

            ThemeManager.get_instance().theme_changed.connect(self.refresh)
        except Exception:                     # a host without a theme manager still gets geometry
            pass
        try:
            from sli_ui_toolkit.managers import UiScale

            UiScale.get_instance().scale_changed.connect(self._on_scale_changed)
        except Exception:                     # a host without the scale singleton still gets geometry
            pass
        self.refresh()

    # -- the answer -------------------------------------------------------------------------------

    def _measure_fit(self) -> tuple[tuple[int, ...], int]:
        """Read the live hints once and cache the strip's natural width and gap."""
        if self._painted:
            hints = tuple(max(0, int(self._bar.tabSizeHint(index).width()))
                          for index in range(self._bar.count()))
        else:
            hints = tuple(max(0, int(button.sizeHint().width()))
                          for button in self._factory.live())
        # The gap is what the bar needs on top of those buttons - its own margins and the spacing between tabs,
        # reported by the bar itself so no number is duplicated here.
        gap = max(0, int(self._bar.required_width()) - sum(hints))
        self._fit_hints = hints
        self._fit_gap = gap
        return hints, gap

    def _cached_fit(self, *, recompute: bool) -> TabStripFit:
        if recompute or self._fit_hints is None:
            hints, gap = self._measure_fit()
        else:
            hints, gap = self._fit_hints, self._fit_gap
        return fit_tab_strip(hints, self._bar.width(), gap=gap)

    def strip_fit(self) -> TabStripFit:
        """This strip, measured now: the buttons' natural hints and everything around them."""
        return self._cached_fit(recompute=True)

    # -- reach ------------------------------------------------------------------------------------

    def _apply_geometry(self, fit: TabStripFit) -> None:
        if fit.fits:
            if self._bar.scroll_offset() != 0:
                self._bar.set_scroll_offset(0)
        else:
            self.reveal(self._host.currentIndex())

    def _refresh_geometry(self, *_args) -> None:
        """A width-only change: reuse cached natural widths and do not re-ink the buttons."""
        self._apply_geometry(self._cached_fit(recompute=False))
        self._reset_hidden_overflow_bar()

    def _on_scale_changed(self, *_args) -> None:
        """Natural tab hints change with the factor: drop the cached widths and re-fit the strip."""
        self.refresh()

    def _reset_hidden_overflow_bar(self) -> None:
        """Give a hidden overflow bar one canonical empty geometry.

        The toolkit bar hides its horizontal overflow strip when the tabs fit without resetting the geometry the
        strip had while it was shown (or while the page was hidden across a scale change), so an identical page
        could carry a stale 500x8 or 54x14 hidden child after a cycle (measured 2026-12-27). The strip is hidden and
        the toolkit sets its geometry again before showing it, so emptying it here keeps hidden geometry stable.
        """
        scroll = getattr(self._bar, "_h_scroll", None)
        if scroll is None or not scroll.isHidden():
            return
        if scroll.x() != 0 or scroll.y() != 0 or scroll.width() != 0 or scroll.height() != 0:
            scroll.setGeometry(0, 0, 0, 0)

    def refresh(self, *_args) -> None:
        """Re-measure after anything that changes widths/theme/labels, then re-ink the selection."""
        self._apply_geometry(self._cached_fit(recompute=True))
        self._paint_selection()
        self._reset_hidden_overflow_bar()

    def reveal(self, index: int) -> None:
        """Scroll the strip so tab ``index`` is whole inside the bar, if the strip is offset at all."""
        offset = self._bar.scroll_offset()
        width = self._bar.width()
        if self._painted:
            if not 0 <= index < self._bar.count():
                return
            rect = self._bar.tabRect(index)
            # `tabRect` is already offset by the current scroll (the painted rect sits where it paints).
            left = rect.x() + offset
            right = left + rect.width()
        else:
            buttons = self._factory.live()
            if not 0 <= index < len(buttons):
                return
            button = buttons[index]
            left = button.x()
            right = left + button.width()
        if left < offset:
            self._bar.set_scroll_offset(left)
        elif right > offset + width:
            self._bar.set_scroll_offset(right - width)

    def _on_current_changed(self, index: int) -> None:
        # The host and the bar both emit for one switch; the host listens to both so its guarded ink wins the order.
        # The second signal is the same selection, so skip it rather than re-apply every button's overrides twice.
        if index == self._last_index:
            return
        self._last_index = index
        self._apply_geometry(self._cached_fit(recompute=False))
        self._paint_selection()

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 - Qt API
        if watched is self._bar and event.type() in (QEvent.Type.Resize, QEvent.Type.Show):
            self._refresh_geometry()
        return super().eventFilter(watched, event)

    # -- the selection's colour -------------------------------------------------------------------

    def _paint_selection(self) -> None:
        """The selected tab's plate is the host's token, read now (not a colour frozen at build time).

        The tab's WORD is the host's too. `TopTabBar._sync_tab_chrome` writes `accent` into a selected tab's widget style
        and clears the rest, which leaves the ink owned by a colour resolved once and by whichever theme was in force at
        that moment - and `accent` is RVE's FILL token (a progress chunk), not a text token. Both inks are therefore
        re-resolved from the palette here, on every refresh (`theme_changed` is connected to it), and the selected one
        is held to the text bar against the plate it is about to sit on (`readable_ink`). A chip can then never paint its
        word in the colour of the chip, whatever a palette says - the defect the Settings strip showed in the light
        theme.
        """
        if self._painted:
            return  # the toolkit's painted path resolves its own token plates/ink (style states them)

        from PySide6.QtGui import QColor

        from src.ui.widgets.tab_strip import (TAB_INK_TOKEN, TAB_RESTING_PLATE_TOKEN, TAB_SELECTED_INK_TOKEN,
                                              readable_ink)

        plate_colour = None
        resting_plate = None
        resting_ink = None
        selected_ink = None
        try:
            from sli_ui_toolkit.theme import ThemeManager

            manager = ThemeManager.get_instance()
            plate_colour = manager.try_get_color(self._style.selected_token)
            resting_plate = manager.try_get_color(TAB_RESTING_PLATE_TOKEN)
            resting_ink = manager.try_get_color(TAB_INK_TOKEN)
            selected_ink = manager.try_get_color(TAB_SELECTED_INK_TOKEN)
        except Exception:
            plate_colour = resting_plate = resting_ink = selected_ink = None
        current = self._host.currentIndex()
        buttons = self._factory.live()
        selection_key = (
            current,
            tuple(id(button) for button in buttons),
            tuple(None if colour is None else int(colour.rgba())
                  for colour in (plate_colour, resting_plate, resting_ink, selected_ink)),
        )
        if selection_key == self._selection_key:
            return
        self._selection_key = selection_key
        for index, button in enumerate(buttons):
            selected = index == current
            # `set_override_bg_color` is the toolkit's exact-base-fill spelling: the selected tab's plate is the host's
            # token, read now rather than frozen at build time.
            # The SELECTED chip wears the host's plate token; a resting one wears the resting plate (the original's
            # `QTabBar::tab` colour), so the strip keeps its dark chip on a lighter column in both looks.
            if selected and plate_colour is not None:
                button.set_override_bg_color(QColor(plate_colour))
            elif not selected and resting_plate is not None:
                button.set_override_bg_color(QColor(resting_plate))
            else:
                button.set_override_bg_color(None)
            # ... and the plate is the tab's STATE, not a hover target: without this the variant's hover layer is
            # appended ON TOP of the override and the active tab loses its plate under the pointer (measured 2026-12-02). `bg_locked` returns the base only, so the
            # selected tab keeps the plate while an INACTIVE tab still answers hover. The toolkit's `top_tab` variant
            # solved the same symptom for its own bars by composing checked+hover in the resolver - RVE's strip is a
            # `surface` button with an override, so the composition has to be stopped here instead.
            button.set_bg_locked(bool(selected))
            button.setForegroundColor(self._tab_ink(bool(selected), plate_colour, resting_ink, selected_ink,
                                                    readable_ink))
            button.update()

    @staticmethod
    def _tab_ink(selected: bool, plate, resting_ink, selected_ink, guard):
        """The word's colour for one tab, or None to leave the toolkit's own resolution in place."""
        from PySide6.QtGui import QColor

        if not resting_ink:
            return None
        resting = QColor(resting_ink)
        if not selected or not selected_ink:
            return resting
        if plate is None:
            return QColor(selected_ink)
        chosen = guard((plate.red(), plate.green(), plate.blue()),
                       (selected_ink.red(), selected_ink.green(), selected_ink.blue()),
                       (resting.red(), resting.green(), resting.blue()))
        return QColor(*chosen)
# --- opt-in splitter stage logging -------------------------------------------------------------------------------
#
# Off by default. One app boot per round writes these lines with the exact format `harness/scripts/splitter_profile.py`
# parses; the supervisor's driver adds `step_total` and `repaint` and feeds the result to --log. The gesture's own path
# stays free of file I/O and clock calls unless the flag is on: every site is one `prof is not None` check against a
# cached attribute, and the file is opened on the first emitted line, never at import.

_SPLIT_PROFILE_ENV = "RVE_SPLITTER_PROFILE"
_SPLIT_PROFILE_ROUND_ENV = "RVE_SPLITTER_PROFILE_ROUND"
_SPLIT_PROFILE_FILE_ENV = "RVE_SPLITTER_PROFILE_FILE"
_SPLIT_PROFILE_FILE_NAME = "splitter-profile.txt"


class _SplitterProfile:
    """Append-only stage logger, shared by this page and its General tab.

    `step` starts at -1 so the pre-gesture layout/reflow churn never writes a line: the profiler's regex only accepts a
    non-negative step, and a stage line without the supervisor's `step_total` would be an unmatched step. At most one
    line per (step, stage): Qt can deliver several ribbon Resize events in one step, and the profiler rejects a repeated
    stage for the same step. The timing is the real work of each site, not a guessed wrapper around the gesture.
    """

    def __init__(self, round_id: int, path: str) -> None:
        self.round = round_id
        self.path = path
        self.step = -1
        self._handle = None
        self._written: set[tuple[int, str]] = set()

    def begin_step(self) -> int:
        """One step per move slot entered while the handle is held; returns the new index."""
        self.step += 1
        return self.step

    @staticmethod
    def mark() -> float:
        """A monotonic timestamp; a test can pin the logger without touching the process clock."""
        return time.perf_counter()

    def emit(self, stage: str, started: float) -> bool:
        """Append and flush one line, or skip when off-step or already written at this step."""
        if self.step < 0:
            return False
        key = (self.step, stage)
        if key in self._written:
            return False
        self._written.add(key)
        if self._handle is None:
            self._handle = open(self.path, "a", encoding="utf-8")   # first use, never at import
        ms = max(0.0, (time.perf_counter() - started) * 1000.0)
        self._handle.write(f"splitter: round={self.round} step={self.step} stage={stage} ms={ms:.6f}\n")
        self._handle.flush()
        return True

    def close(self) -> None:
        """Flush and release the append handle (tests and a clean app shutdown)."""
        if self._handle is not None:
            self._handle.close()
            self._handle = None


def _splitter_profile_for_page() -> "_SplitterProfile | None":
    """Read the env at first use (page build); exact '1' opts in, with a positive round id."""
    if os.environ.get(_SPLIT_PROFILE_ENV) != "1":
        return None
    try:
        round_id = int(os.environ.get(_SPLIT_PROFILE_ROUND_ENV, ""))
    except (TypeError, ValueError):
        return None                      # no valid round: stay silent rather than write an unparseable line
    if round_id < 1:
        return None
    path = os.environ.get(_SPLIT_PROFILE_FILE_ENV) or os.path.join(os.getcwd(), _SPLIT_PROFILE_FILE_NAME)
    return _SplitterProfile(round_id, path)


class _SplitterDragFilter(QObject):
    """See the boundary's gesture: the press that starts a drag, and the release that ends it.

    `QSplitter` has no gesture signal - `splitterMoved` fires per pixel and never says "the user let go" - so the
    handle's own mouse events are the only honest answer to "is the boundary under the mouse right now". The filter
    never consumes an event: the toolkit's handle still gets its press/release and Qt still runs the drag.
    """

    def __init__(self, page: "ProcPagePage") -> None:
        super().__init__(page.procPage)
        self._page = page

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 - Qt API
        kind = event.type()
        if kind == QEvent.Type.MouseButtonPress:
            if event.button() == Qt.MouseButton.LeftButton:
                self._page._begin_split_drag()
        elif kind == QEvent.Type.MouseButtonRelease:
            if event.button() == Qt.MouseButton.LeftButton:
                self._page._end_split_drag()
        return False


class ProcPagePage:
    """`procPage` - placed by its parent with `addWidget`."""

    page_id = "procPage"
    #: Shared with the General tab by `build()`; None makes every logging site a single boolean check.
    _split_profile = None

    def build(self, settings=None):
        """Build the widget tree and return the page root.

        ``settings`` is the settings owner (`src/ui/settings/settings_store.Settings`), handed over by the window that builds
        the pages - it is where the preview splitter's two per-mode splits are read and written. A page built on its
        own (a test, the capture walker) passes nothing and keeps the design split without persisting anything.
        """
        self._settings = settings
        # Resolved once, here: the flag is read at first use (a built page) and cached on the instance. No file is
        # opened until a measured gesture actually emits a line.
        self._split_profile = _splitter_profile_for_page()
        sizePolicy1 = QSizePolicy(QSizePolicy.Policy.MinimumExpanding, QSizePolicy.Policy.MinimumExpanding)
        sizePolicy1.setHorizontalStretch(0)
        sizePolicy1.setVerticalStretch(0)
        # splitter: skipped 'sizePolicy1.setHeightForWidth(self.mainWindowContainer.sizePolicy().hasHeightForWidth())' (['mainWindowContainer'] live outside this page)
        # splitter: skipped 'sizePolicy1.setHeightForWidth(self.renderQueueTab.sizePolicy().hasHeightForWidth())' (['renderQueueTab'] live outside this page)
        # The page paints NOTHING: one rounded `surface.page` plate in the shell (under the page stack) is the single
        # source all four nav pages show. A page-level fill here would cover that plate and square off its corners.
        self.procPage = SurfacePanel(background_token=None)
        self.procPage.setObjectName(u"procPage")
        # The page body scrolls (measured 2026-11-24). At a raised factor the content is taller than the window and the
        # process column wider than the page, so the alternative to a scroll surface is squeezing (which is what the
        # user reported) or clipping. The surface is the toolkit's own `OverlayScrollArea`, not a stock `QScrollArea`:
        # this page paints from tokens and a stock area brings the widget style back. `content_inset=0` because there is
        # no stock frame here to reproduce (any inset would move the 1.0 page by a pixel).
        # `reserve_scrollbar_space=False`: the bar FLOATS over the content, so the columns keep one width whether the
        # bar is up or not. The invariant is "the width never depends on the scroll position", and an overlay bar gets
        # it for free while a reserved strip pays for it with a permanent gutter (measured 2026-12-09: a strip costs 10
        # design px of every page, and this area's bar only comes up on the tallest ones).
        # The 8 px the user saw was NOT this area: it was the General tab's own scroll area (`scrollArea_4`), whose bar
        # took its strip from the rows. This page's bar never came up in that session (`procPageScroll` max=0 in both
        # the closed and the open state).
        self.pageScroll = OverlayScrollArea(self.procPage, content_inset=0, reserve_scrollbar_space=False,
                                            corner_radius=0)
        self.pageScroll.setObjectName(u"procPageScroll")
        self.pageScroll.setWidgetResizable(True)
        # The content is a toolkit container, not a bare `QWidget` wrapper: it paints nothing (`background_token=None`)
        # so the shell's page plate shows through, and the tree reads page -> scroll -> body -> columns.
        self.pageScrollBody = SurfacePanel(self.pageScroll, background_token=None)
        self.pageScrollBody.setObjectName(u"procPageScrollBody")
        # Layer C: the page body paints nothing at all - the shell's page plate shows through it and the preview
        # card wears its own `dialog.background`. Every control rule this sheet carried styled a widget that is now a toolkit
        # control painting from tokens. The one rule kept is the read-only rich-text panel on the General tab, which is
        # still a stock `QTextEdit` (a toolkit row: no rich-text pane with a scroll host).
        # No page stylesheet: every control on this page (and its tabs) paints itself from tokens. The read-only
        # rich-text panes are the toolkit's `RichTextView`, which carries its own plate.
        self.gridLayout_3 = QGridLayout(self.pageScrollBody)
        self.gridLayout_3.setObjectName(u"gridLayout_3")
        # The preview column is a PLATE (measured 2026-12-09): `dialog.background` - the original's `#previewSubContainer` - with the family's 10 px radius. Its
        # children are masked to that rounded rect (`_RoundedClip` below), because the picture surface paints an opaque
        # matte and would otherwise square the corners off.
        self.processInfoContainer = SurfacePanel(self.pageScrollBody, background_token="dialog.background",
                                                 radius=scaled_px(PREVIEW_PLATE_RADIUS_PX))
        self.processInfoContainer.setObjectName(u"processInfoContainer")

        #: The typed name for the RIGHT column as ONE navigable region. It contains the picture bar (transport/zoom/
        #: mode) and the time-code band; the page declares it as one row slot and walks its controls as a nested island,
        #: so Right from the queue enters it and Left returns (see `nav_rows` / `preview_nav_rows`). It paints nothing:
        #: the shell's page plate is the ground under it; the preview card itself wears `dialog.background` (measured 2026-12-09 - the previewer
        #: and the launch block used to paint their own plates and read as two cards on one page).
        self.previewColumn = self.processInfoContainer
        sizePolicy3 = QSizePolicy(QSizePolicy.Policy.MinimumExpanding, QSizePolicy.Policy.Expanding)
        sizePolicy3.setHorizontalStretch(0)
        sizePolicy3.setVerticalStretch(0)
        sizePolicy3.setHeightForWidth(self.processInfoContainer.sizePolicy().hasHeightForWidth())
        self.processInfoContainer.setSizePolicy(sizePolicy3)
        # The pane keeps the column's content margins (the preview and the transport keep their own geometry); the
        # SURFACE comes from the preview card's own `dialog.background` plate now, so this layout is geometry only.
        self.verticalLayout_5 = QVBoxLayout(self.processInfoContainer)
        scale_layout(self.verticalLayout_5, spacing=9)
        self.verticalLayout_5.setObjectName(u"verticalLayout_5")
        scale_layout(self.verticalLayout_5, margins=(9, 9, 9, 9))
        _RoundedClip(self.processInfoContainer, scaled_px(PREVIEW_PLATE_RADIUS_PX))
        self.previewSubContainer = SurfacePanel(self.processInfoContainer, background_token=None)
        self.previewSubContainer.setObjectName(u"previewSubContainer")
        #: The typed name for the thing wave 3 treats as the stacked band (the preview's own container, not the whole
        #: info pane): its height is what 16:9 applies to.
        self.previewBand = self.previewSubContainer
        self.verticalLayout_8 = QVBoxLayout(self.previewSubContainer)
        scale_layout(self.verticalLayout_8, spacing=0)
        self.verticalLayout_8.setObjectName(u"verticalLayout_8")
        scale_layout(self.verticalLayout_8, margins=(0, 0, 0, 0))
        # The stock label's own sheet was `QLabel{color:#fff; background-color:#1f232a}`: the colour had no subject (a
        # pixmap label has no text channel) and the background is `#previewSubContainer`'s own plate, painted by the
        # container's QSS, so the label keeps no surface of its own and the parent shows through.
        # The pane is the GPU surface (plan-rve-video-preview-widget-2026-11-23): a full-resolution frame with zoom,
        # the strip and its markers, all in one QRhi pass. `RVE_UI_RASTER_PREVIEW=1` keeps the old pixmap label for one
        # A/B - the fallback exists because a first QRhiWidget changes the window's compositing path on this stack.

        from ..render.rhi_surface import gpu_preview_available

        # The raster pane is not only an A/B switch any more: when the process has no usable GL/EGL context every
        # QRhiWidget renders nothing (`No QRhi`), so the page falls back on its own instead of showing an empty plate.
        if not gpu_preview_available():
            self.previewLabel = ImageLabel(self.previewSubContainer,
                alignment=Qt.AlignmentFlag.AlignCenter)
            self.previewLabel.setObjectName(u"previewLabel")
            self.previewLabel.setScaledContents(False)
            self.previewLabel.setAlignment(Qt.AlignmentFlag.AlignCenter)
            # `RVE_UI_PREVIEW_LABEL=default|opaque|fill|hide|small` cuts THIS label down one property at a time.
            from src.ui.devtools import label_bisect

            label_bisect.cut(self.previewLabel)
            self.preview_label_is_surface = False
        else:
            from ...preview.widgets.video_preview import VideoPreviewSurface

            self.previewLabel = VideoPreviewSurface(self.previewSubContainer)
            self.previewLabel.setObjectName(u"previewLabel")
            # Ask for the configured backend explicitly and make a failure name itself (`RVE_UI_RHI_BACKEND`).
            from ..render.rhi_surface import configure_rhi_widget

            configure_rhi_widget(self.previewLabel)
            # The pane is opaque (an RHI widget cannot alpha-blend with its siblings) and shows this colour wherever no
            # frame is drawn: the same token the plate under it uses, so an empty pane reads as part of the page.

            # The matte, in BOTH themes: a video on a paper-white page reads as a silhouette, so the picture keeps its
            # dark surface even when everything around it is light (the light theme's stated twist).
            from ..theme import toolkit_theme

            self.previewLabel.set_background_colour(
                toolkit_theme.picture_surface_colour() or "#24252a")
            self.preview_label_is_surface = True
        sizePolicy4 = QSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        sizePolicy4.setHorizontalStretch(0)
        sizePolicy4.setVerticalStretch(0)
        sizePolicy4.setHeightForWidth(self.previewLabel.sizePolicy().hasHeightForWidth())
        self.previewLabel.setSizePolicy(sizePolicy4)
        self.verticalLayout_8.addWidget(self.previewLabel)
        # The preview's transport is the BAR over the picture (`PreviewControls`, plan-rve-preview-controls-frame-path-
        # 2026-11-25, layout E); the page's own pause button that used to live here was deleted in phase 5b-6, because
        # two transports meant one of them could keep a state nobody saw. Nothing is added to this column now: the
        # pane takes the whole cell.
        self.VideoPreview = QWidget(self.previewSubContainer)
        self.VideoPreview.setObjectName(u"VideoPreview")
        self.VideoPreview.setEnabled(True)
        sizePolicy1.setHeightForWidth(self.VideoPreview.sizePolicy().hasHeightForWidth())
        self.VideoPreview.setSizePolicy(sizePolicy1)
        self.horizontalLayout_26 = QHBoxLayout(self.VideoPreview)
        self.horizontalLayout_26.setObjectName(u"horizontalLayout_26")
        self.verticalLayout_8.addWidget(self.VideoPreview)
        self.verticalLayout_5.addWidget(self.previewSubContainer)
        self.RenderedPreviewControlsContainer = QWidget(self.processInfoContainer)
        self.RenderedPreviewControlsContainer.setObjectName(u"RenderedPreviewControlsContainer")
        self.RenderedPreviewControlsContainer.setEnabled(True)

        self.horizontalLayout_47 = QHBoxLayout(self.RenderedPreviewControlsContainer)
        self.horizontalLayout_47.setObjectName(u"horizontalLayout_47")
        self.widget_30 = QWidget(self.RenderedPreviewControlsContainer)
        self.widget_30.setObjectName(u"widget_30")
        self.verticalLayout_37 = QVBoxLayout(self.widget_30)
        self.verticalLayout_37.setObjectName(u"verticalLayout_37")
        self.label_9 = Text(parent=self.widget_30)
        self.label_9.setObjectName(u"label_9")
        apply(self.label_9)
        self.verticalLayout_37.addWidget(self.label_9)
        # `single_step=0.1` is the toolkit field's "clamp and round to the display precision" semantic (its `setValue`
        # SNAPS to `single_step`, which at the default 1.0 would turn 3.5 into 3.0); `decimals=2` is what the Designer's
        # stock `QDoubleSpinBox` displayed and `alignment` is Qt's own (the toolkit field defaults to centre).
        self.startTimeSpinBox = DoubleSpinBox(self.widget_30, single_step=0.1, decimals=2, show_step_buttons=True,
                                              step_button_width=20, field_height=29, alignment=SPIN_ALIGNMENT)
        self.startTimeSpinBox.setObjectName(u"startTimeSpinBox")
        self.verticalLayout_37.addWidget(self.startTimeSpinBox)
        self.label_52 = Text(parent=self.widget_30)
        self.label_52.setObjectName(u"label_52")
        apply(self.label_52)
        self.verticalLayout_37.addWidget(self.label_52)
        self.endTimeSpinBox = DoubleSpinBox(self.widget_30, single_step=0.1, decimals=2, show_step_buttons=True,
                                            step_button_width=20, field_height=29, alignment=SPIN_ALIGNMENT)
        self.endTimeSpinBox.setObjectName(u"endTimeSpinBox")
        # Qt's `setMinimum` is the one range spelling the toolkit field does not answer (`DoubleSpinBox` carries
        # `setRange` only), so the Designer's minimum plus Qt's own default maximum (99.99) are one call.
        self.endTimeSpinBox.setRange(1.000000000000000, 99.990000000000000)
        self.endTimeSpinBox.setValue(1.000000000000000)
        self.verticalLayout_37.addWidget(self.endTimeSpinBox)
        self.widget_14 = QWidget(self.widget_30)
        self.widget_14.setObjectName(u"widget_14")
        self.horizontalLayout_48 = QHBoxLayout(self.widget_14)
        self.horizontalLayout_48.setObjectName(u"horizontalLayout_48")
        scale_layout(self.horizontalLayout_48, margins=(0, 0, 0, 0))
        self.renderPreviewBtn = Button(parent=self.widget_14, text="", variant="surface",
            content_align=Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            content_padding=(10, 5, 10, 5), corner_radius=10, size=(0, 0))
        self.renderPreviewBtn.setObjectName(u"renderPreviewBtn")
        apply(self.renderPreviewBtn, None)
        # QPushButton's own policy (as wide as it needs, exactly as tall as its hint): the toolkit button is happy to
        # fill the cell, which turns a row button into a slab when the column is taller than its contents.
        self.renderPreviewBtn.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
        self.renderPreviewBtn.setLayoutDirection(Qt.LayoutDirection.LeftToRight)
        self.horizontalLayout_48.addWidget(self.renderPreviewBtn)
        self.verticalLayout_37.addWidget(self.widget_14)
        # The scrub bar is the toolkit's scrollbar, not a stock `QScrollBar`: same value API (`value`/`setValue`/
        # `setRange`/`setMaximum`/`valueChanged`/`setEnabled` - `MinimalistScrollBar` subclasses `QScrollBar`), but the
        # thumb is painted from the theme (`accent` while dragging, a translucent white handle otherwise) instead of
        # from the window's deleted `QScrollBar::handle` rule. Orientation is the constructor's first argument, which
        # replaces the Designer's `setOrientation(Horizontal)` statement.
        self.timeInVideoScrollBar = MinimalistScrollBar(Qt.Orientation.Horizontal, self.widget_30)
        self.timeInVideoScrollBar.setObjectName(u"timeInVideoScrollBar")
        self.verticalLayout_37.addWidget(self.timeInVideoScrollBar)
        self.horizontalLayout_47.addWidget(self.widget_30)
        self.verticalLayout_5.addWidget(self.RenderedPreviewControlsContainer)
        self.processContainer = QWidget(self.pageScrollBody)
        self.processContainer.setObjectName(u"processContainer")
        sizePolicy5 = QSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Minimum)
        sizePolicy5.setHorizontalStretch(0)
        sizePolicy5.setVerticalStretch(0)
        sizePolicy5.setHeightForWidth(self.processContainer.sizePolicy().hasHeightForWidth())
        self.processContainer.setSizePolicy(sizePolicy5)
        # The column is STATED at the factor in force, not merely capped: the user asked for 500/750/1000 exactly, and
        # the content's own hint at 1.5 (668 px) is narrower than 750, so a maximum alone would leave the column short.
        # A narrower window is carried by the page scroll area above, not by squeezing this column.
        # The width is now the SPLIT's to state (`_apply_split_sizes`): the design 500 is the default split, and a drag
        # moves it between the pane floors. Only the two strips INSIDE the column keep an explicit width, because their
        # content hints (the tab strip's five labels) are wider than the column at 1.0.
        # No stylesheet: a disabled toolkit control takes its colour from its token. The rule only tinted the two stock
        # queue lists, which carry their own look until the toolkit grows a compact list.
        self.verticalLayout_7 = QVBoxLayout(self.processContainer)
        scale_layout(self.verticalLayout_7, spacing=0)
        self.verticalLayout_7.setObjectName(u"verticalLayout_7")
        scale_layout(self.verticalLayout_7, margins=(0, 10, 0, 0))
        # NO fill on the column body: the only thing that ever showed of it was the band behind the transport row
        # (measured 2026-11-28). The row carries its own rounded
        # plate now (`widget_13`), so a full-height `dialog.background` under it would paint a square band with dead
        # space below the controls.
        # The column's content plate, currently OFF (`CONTENT_PLATE_TOKEN`): the tab strip, the tab's content and the
        # inference controls sit straight on the shell's page plate, which is the column's ground. The radius stays so the
        # plate can be switched back on with one line; the container's 10 px top margin is the air the tab chips need.
        self.bottomMenuSubContainer = SurfacePanel(self.processContainer,
                                                   background_token=CONTENT_PLATE_TOKEN,
                                                   radius=scaled_px(CONTENT_PLATE_RADIUS_PX))
        self.bottomMenuSubContainer.setObjectName(u"bottomMenuSubContainer")
        #: HORIZONTAL `Ignored`: the strip takes the width the column's layout gives it and never votes on it. Its own
        #: hint is the five tab labels (measured 668 px at 1.0 against a 500 px column), so `MinimumExpanding` made the
        #: hint the strip's minimum and the column's - the page then had to pin the strip to the pane with
        #: `setFixedWidth` after every gesture, and a pin that outlived its pane laid the whole tab out at a width nobody
        #: could see (the user's clipped rows after a slow drag). The policy says it once; the width is the layout's.
        sizePolicy6 = QSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        sizePolicy6.setHorizontalStretch(0)
        sizePolicy6.setVerticalStretch(0)
        sizePolicy6.setHeightForWidth(self.bottomMenuSubContainer.sizePolicy().hasHeightForWidth())
        self.bottomMenuSubContainer.setSizePolicy(sizePolicy6)
        self.bottomMenuSubContainer.setMinimumSize(QSize(0, 0))

        self.verticalLayout_21 = QVBoxLayout(self.bottomMenuSubContainer)
        scale_layout(self.verticalLayout_21, spacing=0)
        self.verticalLayout_21.setObjectName(u"verticalLayout_21")
        # Margins stay zero: the gap belongs to the plate alone (its fixed width is one pad short of the strip), not
        # to the tab host above it, which must keep the strip's full column width for the ribbon's reflow arithmetic.
        scale_layout(self.verticalLayout_21, margins=(0, 0, 0, 0))
        self.widget_2 = SurfacePanel(self.bottomMenuSubContainer, background_token=None)
        self.widget_2.setObjectName(u"widget_2")
        self.verticalLayout_24 = QVBoxLayout(self.widget_2)
        scale_layout(self.verticalLayout_24, spacing=0)
        self.verticalLayout_24.setObjectName(u"verticalLayout_24")
        scale_layout(self.verticalLayout_24, margins=(0, 0, 0, 0))
        # The original interface's tabs are BUTTONS standing apart from the content: no folder outline, no join cover,
        # a plate on the selected one and a gap under the strip. `TabStyle` is the toolkit's styling surface for that.
        # The only difference from the shared style is the overflow row's policy (`overflow_style`): this column is 500
        # design px, so five labels do not fit at a raised factor (and at 1.0 in a long translation), and an affordance
        # that waits for the pointer is not one.
        strip_style = overflow_style(tab_style())
        self.processSettingsContainer = TopTabHost(self.widget_2, tab_height=TAB_HEIGHT, pane_radius=0, pane_inset=(10, 5, 10, 5),
            painted_tabs=True,
            tab_style=strip_style,
            chrome_inset=0, tab_radius=4, pane_fill_token=None)
        self.processSettingsContainer.setObjectName(u"processSettingsContainer")
        # The chips are their own rounded plates (measured 2026-12-09): the host's top margin was hardcoded to 0, which
        # put the first row against the column's edge and cut its top corners. `chrome_inset` stays 0 (it also states
        # the pane's side inset); only the air above is added.
        self.processSettingsContainer.layout().setContentsMargins(0, scaled_px(TAB_STRIP_TOP_INSET_PX), 0, 0)
        sizePolicy3.setHeightForWidth(self.processSettingsContainer.sizePolicy().hasHeightForWidth())
        self.processSettingsContainer.setSizePolicy(sizePolicy3)
        self.processSettingsContainer.setMinimumSize(QSize(0, 0))
        self.processSettingsContainer.setMaximumSize(QSize(16777215, 16777215))
        # The run card and the transport are ONE card (measured 2026-12-02). Its plate is built HERE, before the General page,
        # because that
        # page fills it - the counters, the ONE bar and the fps/status/elapsed readouts - while the transport's two
        # buttons stand on its last row (`GeneralSettingsPage.infoRunActions`). The split of ownership is the page's
        # docstring: the page owns the CONTENT, this page owns the PLATE and the controls.
        #
        # The block paints nothing: it stands on the column's content plate (`bottomMenuSubContainer`), so the tab's
        # content and the inference controls are one surface rather than a card floating in a well. Its radius is kept
        # for the day it needs a plate of its own again; with no token it paints nothing.
        self.widget_13 = SurfacePanel(self.bottomMenuSubContainer, background_token=None,
                                      radius=scaled_px(TRANSPORT_PLATE_RADIUS_PX))
        #: The plate's width is the row's cell, never a number: `Ignored` horizontally says "take what the layout gives
        #: you, my controls' hint does not vote", `Fixed` vertically keeps its three-row height. The pane gap is the
        #: row layout's right margin (`_apply_plate_pad`), so the plate follows a drag without being told its width.
        self.widget_13.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.widget_13.setObjectName(u"widget_13")
        #: The typed name for the render row (Start/progress row): in stacked mode it moves into the sticky
        #: footer, in side mode it stays in the column's flow.
        self.renderRow = self.widget_13
        self.generalSettings_page = GeneralSettingsPage(run_card=self.widget_13)
        # The same logger instance: the General tab's ribbon reflow is one of the gesture's stages, and the step
        # counter must be shared so its lines land on the same step as this page's move-slot stages.
        self.generalSettings_page._split_profile = self._split_profile
        self.generalSettings = self.generalSettings_page.build()
        self.processSettingsContainer.addTab(self.generalSettings, "")
        self.encoder_options_page = EncoderOptionsPage()
        self.encoderOptions = self.encoder_options_page.build()
        self.processSettingsContainer.addTab(self.encoderOptions, "")
        self.renderQueueTab_page = RenderQueueTabPage()
        self.renderQueueTab = self.renderQueueTab_page.build()
        self.processSettingsContainer.addTab(self.renderQueueTab, "")
        self.logs_page = LogsPage()
        self.logs = self.logs_page.build()
        self.processSettingsContainer.addTab(self.logs, "")
        self.verticalLayout_24.addWidget(self.processSettingsContainer)
        # The settings block TAKES the column's leftover height (stretch 1), and the transport row keeps its own height
        # at the bottom: the content area reaches the row instead of stopping at its hint and leaving a gap
        # (measured 2026-11-28).
        self.verticalLayout_21.addWidget(self.widget_2, 1)
        # NO panel behind the transport row (measured 2026-11-27). The row is a control strip, not a card of its own: the plate it wears IS the run card now, and
        # `bottomMenuSubContainer` paints nothing at all.
        self.widget_24 = QWidget(self.widget_13)
        self.widget_24.setObjectName(u"widget_24")
        self.horizontalLayout_39 = QHBoxLayout(self.widget_24)
        scale_layout(self.horizontalLayout_39, spacing=0)
        self.horizontalLayout_39.setObjectName(u"horizontalLayout_39")
        scale_layout(self.horizontalLayout_39, margins=(0, 0, 0, 0))
        # `toggle=True`: the transport is one button whose glyph IS the state (unchecked play, checked pause), so it
        # has to be checkable - without it `setChecked` is a silent no-op and the icon never swaps.
        self.startRenderButton = Button(parent=self.widget_24, text="", variant="surface", toggle=True,
            content_align=Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            content_padding=(10, 5, 10, 5), corner_radius=10, size=(59, 55))
        self.startRenderButton.setObjectName(u"startRenderButton")
        self.startRenderButton.setEnabled(True)
        self.startRenderButton.setMaximumSize(
            QSize(scaled_px(TRANSPORT_BUTTON_MAX_WIDTH_PX), scaled_px(TRANSPORT_BUTTON_MAX_HEIGHT_PX)))
        # The Designer pinned this button at 59x55 DESIGN px. The toolkit scales that box itself in the constructor
        # (`size=(59, 55)` -> `setFixedSize(scaled_px(...))`), so the ceiling must be stated at the same factor: a raw
        # 59x55 maximum against a 88x82 minimum left the layout centring a 55 px box in an 82 px cell and the button
        # hung 13 px (27 px at 2.0) below its row. Both bounds now resolve through `scaled_px`, like the toolkit's own.

        # QPushButton's own policy: as wide as it needs, exactly as tall as its hint - the toolkit button would
        # otherwise fill the cell and grow past the Designer's 55 px ceiling in a taller row.
        self.startRenderButton.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
        # ONE transport button (measured 2026-11-24): play and pause are the same control seen twice - the glyph is the
        # ACTION the press performs, exactly like the preview's own transport (`icon=(play, pause)` = unchecked,
        # checked). Checked means "a job is running"; `ProcessTab._set_render_controls` is the one writer of that state.
        # Both glyphs are paint-time handles: the bundled art is white and the card's plate is the theme's surface, so a
        # raw `QIcon` was white-on-white in the light theme.
        self.startRenderButton.setIcon((themed_lazy(u":/icons/icons/play-circle.svg"),
                                        themed_lazy(u":/icons/icons/pause-circle.svg")))
        self.startRenderButton.setIconSize(QSize(TRANSPORT_GLYPH_WIDTH_PX, TRANSPORT_GLYPH_HEIGHT_PX))
        self.startRenderButton.setChecked(False)
        self.startRenderButton.setAutoRepeat(False)
        self.startRenderButton.setAutoExclusive(False)
        self.horizontalLayout_39.addWidget(self.startRenderButton)
        # Row 3 of the run card: the transport's two controls stand at its left (`infoRunActions`), and the page's
        # readouts fill the rest of the row. Nothing is hidden in any state, so the row has one geometry throughout.
        self.generalSettings_page.infoRunActions.addWidget(self.widget_24)
        self.onRenderButtonsContiainer = QHBoxLayout()
        self.onRenderButtonsContiainer.setObjectName(u"onRenderButtonsContiainer")
        self.killRenderButton = Button(parent=self.widget_13, text="", variant="surface",
            content_align=Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            content_padding=(10, 5, 10, 5), corner_radius=10, size=(0, 0))
        self.killRenderButton.setObjectName(u"killRenderButton")
        sizePolicy11 = QSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        sizePolicy11.setHorizontalStretch(0)
        sizePolicy11.setVerticalStretch(0)
        sizePolicy11.setHeightForWidth(self.killRenderButton.sizePolicy().hasHeightForWidth())
        self.killRenderButton.setSizePolicy(sizePolicy11)
        self.killRenderButton.setMaximumSize(
            QSize(scaled_px(TRANSPORT_BUTTON_MAX_WIDTH_PX), scaled_px(TRANSPORT_BUTTON_MAX_HEIGHT_PX)))
        icon5 = themed_lazy(u":/icons/icons/x-circle.svg")
        self.killRenderButton.setIcon(icon5)
        self.killRenderButton.setIconSize(QSize(TRANSPORT_GLYPH_WIDTH_PX, TRANSPORT_GLYPH_HEIGHT_PX))
        self.onRenderButtonsContiainer.addWidget(self.killRenderButton)
        self.generalSettings_page.infoRunActions.addLayout(self.onRenderButtonsContiainer)
        # NO retained boxes (measured 2026-11-24): keeping the boxes of the hidden pause/kill pair made
        # the row stable across states, but it also reserved their 84 px - and nothing is hidden in any state now, so no
        # policy may claim a box (`tests/test_render_row_geometry.py` pins all three states).
        #
        # ONE bar, and it is the run card's (`GeneralSettingsPage.infoProgress`, row 2 of the card): the page's
        # `_render_run_status` is its only writer, from the same frame/total pair the card's counter line states. The
        # transport's own `ToastProgressBar` is GONE - two bars showing one render could disagree (measured 2026-12-02).
        # The handle keeps its name and its type's read API (`value()`/`maximum()`, what the control channel samples).
        self.progressBar = self.generalSettings_page.infoProgress
        # The transport row's CELL: a horizontal layout whose right margin is the pane gap. The plate is its only item
        # and takes the cell through its own `Ignored` policy, so the six pixels between the plate and the splitter are
        # a layout fact from one design number - not a width computed from the live column and re-stated per gesture.
        self.renderRowBox = QHBoxLayout()
        self.renderRowBox.setObjectName(u"renderRowBox")
        scale_layout(self.renderRowBox, spacing=0)
        self.renderRowBox.setContentsMargins(0, 0, self._transport_plate_pad_px(), 0)
        self.renderRowBox.addWidget(self.widget_13)
        #: Whether `renderRowBox` currently stands in the column's flow (it leaves with the plate in stacked mode).
        self._render_row_in_flow = True
        self.verticalLayout_21.addLayout(self.renderRowBox)
        # There is no status line here. A `progressDetail` caption lived under the row (2026-11-22) and then under the
        # render card, and the user has now removed it for good (2026-11-28: "подписи надо убрать было"): the run
        # card already states the frame counter, the percent, the remaining time, fps and the elapsed clock, so the
        # line was a duplicate under the controls. `ProcessTab` no longer produces it.
        #
        # (The column's leftover height is already carried by the stretch added above the row.)
        self.verticalLayout_7.addWidget(self.bottomMenuSubContainer)
        # The two panes are NOT placed in the grid here: the splitter that owns the boundary is built by the first
        # policy pass (`_split_for`), which adds one item spanning the body's two content columns. Placing them first
        # and then moving them into the splitter would be a second, transient placement of the same two widgets.
        # The body is complete, so it becomes the scroll surface's widget and the surface fills the page. The page
        # itself keeps its rect (`MainWindowShell` lays pages out for the stack's contents rect); scrolling happens
        # inside it.
        self.pageScroll.setWidget(self.pageScrollBody)
        self.verticalLayout_page = QVBoxLayout(self.procPage)
        self.verticalLayout_page.setObjectName(u"verticalLayout_page")
        scale_layout(self.verticalLayout_page, margins=(0, 0, 0, 0))
        self.verticalLayout_page.addWidget(self.pageScroll)
        # The sticky footer and the band's collapse toggle are children of the PAGE, not of the scrolling body: they
        # must stay on the viewport's edges while the body scrolls. Both are hidden in side mode, so the 1.0 page keeps
        # its flow geometry exactly. `widget_13` moves between the column's flow and this footer (`_apply_render_row`).
        self.renderRowFooter = SurfacePanel(self.procPage, background_token="dialog.background", radius=0)
        self.renderRowFooter.setObjectName(u"renderRowFooter")
        self.renderRowFooterLayout = QHBoxLayout(self.renderRowFooter)
        self.renderRowFooterLayout.setObjectName(u"renderRowFooterLayout")
        scale_layout(self.renderRowFooterLayout, margins=(0, 0, 0, 0))
        scale_layout(self.renderRowFooterLayout, spacing=0)
        self.renderRowFooter.hide()
        # The collapse chevron floats at the viewport's top-right in stacked mode. It lives outside the pane on purpose:
        # collapsing hides the band, and a toggle inside the hidden band could never expand it again. The glyph is the
        # action the press performs, like the preview's own transport button.
        self.previewBandToggle = Button(
            parent=self.procPage, text=u"\u25be", variant="surface",
            content_align=Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter,
            content_padding=(8, 2, 8, 2), corner_radius=8, size=(0, 0))
        self.previewBandToggle.setObjectName(u"previewBandToggle")
        self.previewBandToggle.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.previewBandToggle.hide()
        # The policy's state: the mode, the column it asked for, and whether the band is collapsed. `ProcPageHandles`
        # exposes the state object so `ProcessTab` can wire the toggle without reaching into the builder.
        self._layout_mode = SIDE
        self._policy_column = scaled_px(PROCESS_COLUMN_PX)
        self._preview_collapsed = False
        self._applying_layout = False
        #: Last factor the collapsed preview pane's hidden children were settled at, plus a flag for Show/collapse
        #: transitions at the same factor. The pane is hidden in collapsed mode and Qt layouts skip hidden widgets, so
        #: a hidden scale cycle otherwise leaves its children on the peak factor's geometry (measured 2026-12-27:
        #: previewSubContainer 1048x667 vs 1048x131 and VideoPreview 1048x333 vs 1048x63 at 0.75).
        self._collapsed_pane_factor: float | None = None
        self._collapsed_pane_needs_settle = False
        self._base_grid_bottom = self.gridLayout_3.contentsMargins().bottom()
        # The boundary between the preview and the column: ONE live splitter, rebuilt when a mode needs the other
        # orientation (Qt cannot re-orient a `QSplitter`). Its sizes are re-applied on every policy pass, so a resize
        # and a scale change both keep the split. `_settings` is the user the window hands over; a page built without
        # one keeps the design split and stores nothing.
        self._split = None
        self._split_orientation = None
        self._applying_split = False
        #: The boundary's gesture: the handle is under the mouse. Nothing about the geometry is bracketed by it - both
        #: panes and the settings tab follow the splitter live (measured 2026-12-01) - it only closes the persistence
        #: bracket, so a drag writes its split once on release instead of once per pixel.
        self._split_drag = False
        self._pending_split: dict[str, str] = {}
        self._split_cache: dict[str, tuple[str, int | None]] = {}
        self._split_flush = QTimer(self.procPage)
        self._split_flush.setSingleShot(True)
        self._split_flush.setInterval(SPLIT_SAVE_DELAY_MS)
        self._split_flush.timeout.connect(self._flush_split)
        self.layoutState = PageLayoutState(self.procPage)
        self.previewBandToggle.clicked.connect(self.layoutState.toggleRequested.emit)
        self.layoutState.toggleRequested.connect(self.toggle_preview_band)
        self.layoutState.reapplyRequested.connect(self._apply_layout_policy)
        # The geometry is re-resolved at construction and re-applied on every factor change AND on every page resize (a
        # window drag changes the viewport without a factor change), so `scale:<factor>` and a resize both move it
        # without a restart. The filter is created first: the first policy pass builds the splitter, and the splitter
        # is one of the widgets whose resize re-runs the pass.
        self._layout_filter = _PageLayoutFilter(self)
        self.procPage.installEventFilter(self._layout_filter)
        self.pageScroll.viewport().installEventFilter(self._layout_filter)
        # The gesture's own two edges (press on the handle, release) are the only signal for "a drag is live"; it is
        # installed on the handle each time the splitter is built (`_split_for`).
        self._drag_filter = _SplitterDragFilter(self)
        self._column_scale = ScaleFollower(self.procPage, self._apply_layout_policy)
        self.processSettingsContainer.setCurrentIndex(0)
        # The strip's host half (see `TabStripHost`): measures the labels, exposes an overflow the user can reach,
        # and paints the selected plate from the host's token. It must come after the labels are set, or it would
        # measure placeholders; `retranslate()` below re-runs `refresh()` for the final texts.
        self._tab_strip = TabStripHost(self.processSettingsContainer, strip_style)
        # The glue's typed edge over this page's own chrome (the tabs have their own groups). Required fields: a
        # missing widget is a TypeError here, not a silent `None` at first render.
        self._handles = ProcPageHandles(
            startRenderButton=self.startRenderButton,
            killRenderButton=self.killRenderButton,
            onRenderButtonsContiainer=self.onRenderButtonsContiainer,
            previewLabel=self.previewLabel,
            processSettingsContainer=self.processSettingsContainer,
            renderQueueTab=self.renderQueueTab,
            progressBar=self.progressBar,
            VideoPreview=self.VideoPreview,
            RenderedPreviewControlsContainer=self.RenderedPreviewControlsContainer,
            renderPreviewBtn=self.renderPreviewBtn,
            startTimeSpinBox=self.startTimeSpinBox,
            endTimeSpinBox=self.endTimeSpinBox,
            timeInVideoScrollBar=self.timeInVideoScrollBar,
            previewBand=self.previewBand,
            previewBandToggle=self.previewBandToggle,
            renderRow=self.renderRow,
            renderRowFooter=self.renderRowFooter,
            layoutState=self.layoutState,
        )
        # The page pass needs a QObject to walk; the relay is that object and forwards
        # `retranslate(lang)` to this builder (`src/ui/text/i18n.py`).
        i18n.bind_page(self, self.procPage)
        self.retranslate()
        # The shell registers ONE row section over this provider. The tab strip is its first row, the current tab's
        # rows follow, and the transport is last; the provider is re-read on every arrow, so a tab switch changes the
        # reachable rows without any re-registration and a hidden tab is never a Down target.
        self.procPage.nav_rows = self.nav_rows
        self.procPage.decorate_navigation = self.decorate_navigation
        # The preview column states its OWN rows (the nested island's provider); its horizontal exits are declared on
        # the two owners and read by `decorate_nested` at island creation.
        self.previewColumn.nav_rows = self.preview_nav_rows
        self.previewColumn.nav_exit_left = self._leave_preview_column
        self.renderQueueTab_page.renderQueueListWidget.nav_exit_right = self._enter_preview_column
        return self.procPage

    # -- keyboard navigation: one section, rows from the strip down to the transport ----------------------------

    def _tab_page(self, index: int):
        # The tab strip's order: General, Encoder Options, Render Queue, Logs. Advanced moved to the settings page
        # (measured 2026-12-04); this tuple follows the host's own order, so it is four entries, not five.
        builders = (
            self.generalSettings_page,
            self.encoder_options_page,
            self.renderQueueTab_page,
            self.logs_page,
        )
        return builders[index] if 0 <= index < len(builders) else None

    def nav_rows(self):
        """Strip, current tab's rows, transport, the preview column — re-read on every key press.

        The STRIP is the bar itself, not the host: a host row's `_focusable()` would also collect the current tab's
        controls (they are descendants), so Left/Right and Up would land inside the body instead of on a tab.

        The PREVIEW COLUMN is ONE row slot (`previewColumn`, the right column) whose controls are walked as a nested
        island: the picture's transport/zoom/mode bar, the pane's scrubber, then the time-code band. It used to be
        declared as the picture plus the band, which made its controls reachable by Up/Down but left the column a
        vertical island with no way in from the queue and no way out by Left (measured 2026-12-04). As one slot with its
        own island, the queue's Right edge enters it and the column's Left edge returns (see `preview_nav_rows`).
        """
        host = self.processSettingsContainer
        page = self._tab_page(host.currentIndex())
        body = [row for row in page.nav_rows() if row is not None] if page is not None else []
        transport = self.renderRowFooter if self.renderRowFooter.isVisible() else self.renderRow
        return [host.tab_bar] + body + [transport, self.previewColumn]

    def preview_nav_rows(self):
        """The preview column's own rows, in reading order: bar → scrubber → time codes.

        The BAR is the one navigable row the user asked for: every transport/zoom/mode button of the pane's
        `PreviewControls` (built by the process tab, so it is discovered here at key time, never enumerated at build).
        The SCRUBBER is the pane's `PreviewTimeline`; Down from the bar lands on it and Up returns. The TIME-CODE band
        is last: `DoubleSpinBox` is a typed field, so Up/Down stay navigation keys (the toolkit's value-edit contract,
        NAVIGATION.md §1.1) and stepping is PageUp/PageDown.

        Declared as an explicit band list instead of a geometry scan: the controls are an OVERLAY of the picture, and
        a y-band of an unplaced overlay would merge the top and bottom bars into one row (measured 2026-12-04 in the
        offscreen page: every bar button shared one y). Explicit rows also keep the bar in its own section.
        """
        from sli_ui_toolkit.managers import accepts_keyboard_focus

        rows: list[list] = []
        controls = None
        try:
            from ...preview.controls import PreviewControls

            controls = self.previewSubContainer.findChild(PreviewControls)
        except Exception:  # a page built without the control module keeps the picture row
            controls = None
        if controls is not None:
            bar = [button for button in controls.focus_chain() if accepts_keyboard_focus(button)]
            # The pane itself is a Tab stop (its Space/seek chords are WidgetShortcuts on it), so it belongs to the
            # bar row: otherwise arrows pressed on the picture would have no row and the column would have a second
            # focus island. It goes LAST so entering the column still lands on the first bar button.
            if accepts_keyboard_focus(self.previewLabel):
                bar.append(self.previewLabel)
            if bar:
                rows.append(bar)
            timeline = getattr(controls, "timeline", None)
            if timeline is not None and accepts_keyboard_focus(timeline):
                rows.append([timeline])
        elif accepts_keyboard_focus(self.previewLabel):
            rows.append([self.previewLabel])   # no glue: the pane itself is the column's one focus stop
        times = [widget for widget in (self.startTimeSpinBox, self.endTimeSpinBox, self.renderPreviewBtn)
                 if accepts_keyboard_focus(widget)]
        if times:
            rows.append(times)
        return rows

    def nav_nested(self):
        """The current tab's nested islands (General's deck, the Render Queue table) and the preview column."""
        page = self._tab_page(self.processSettingsContainer.currentIndex())
        getter = getattr(page, "nav_nested", None)
        tab_islands = tuple(getter() if callable(getter) else ())
        return tab_islands + ((self.previewColumn, self.previewColumn),)

    def _island_for(self, owner):
        """The nested section currently walking *owner*, or None when it is not in the present tab."""
        section = getattr(self, "_nav_section", None)
        if section is None:
            return None
        try:
            walk = section._walk()
        except Exception:
            return None
        for _row, sub in walk:
            if sub is not None and getattr(sub, "_owner", None) is owner:
                return sub
        return None

    def _enter_preview_column(self) -> bool:
        """Right at the queue's right edge: enter the preview column's first row (the bar)."""
        from sli_ui_toolkit.managers import focus_reason

        preview = self._island_for(self.previewColumn)
        return bool(preview is not None and preview.focus_first(reason=focus_reason()))

    def _leave_preview_column(self) -> bool:
        """Left at the preview column's left edge: return to the queue's last row, or DECLINE.

        The column's Right neighbour is the queue's row model (`renderQueueListWidget.nav_exit_right`), so Left must land
        on that same partner. An EMPTY queue has no row to land on: the queue's list is hidden then, and the previous
        fallback (the row above = the transport) left focus on `killRenderButton`, whose Right is not wired back - the
        one `no_return` finding the keyboard audit reported. Declining keeps focus in a visible row and leaves the pair
        symmetric; the page's own rows are still reachable from the column's Down.
        """
        from sli_ui_toolkit.managers import focus_reason

        queue = self._island_for(self.renderQueueTab_page.renderQueueListWidget)
        return bool(queue is not None and queue.focus_last(reason=focus_reason()))

    def decorate_navigation(self, section) -> None:
        """Shell seam: keep deck/queue islands bound to their rows as tabs and stages change.

        The preview column is the page's one SIDE-BY-SIDE region: its island declares horizontal exits (entered from
        the queue by Right, left back to it by Left), and the page scroller hands its arrows to the rows instead of
        scrolling itself into a dead end.
        """
        from ..navigation.page_navigation import claim_page_scroll_keys, decorate_nested

        self._nav_section = section
        decorate_nested(section, self.nav_nested, tag="process")
        claim_page_scroll_keys(section, self.procPage, self.pageScroll, tag="process")

    # -- the layout policy: cascade, then stack ---------------------------------------------------------------

    @property
    def layout_mode(self) -> str:
        """The mode the policy last applied: `"side"` or `"stack"` (`SIDE`/`STACK` in `layout_policy`)."""
        return self._layout_mode

    @property
    def policy_column(self) -> int:
        """The column's applied width (the same number on all three column widgets).

        It is the policy's answer unless the user dragged the boundary: a stored/saved split wins inside the pane
        floors, and this property then reports the width actually in force.
        """
        return self._policy_column

    @property
    def preview_collapsed(self) -> bool:
        """Whether the stacked preview band is currently collapsed."""
        return self._preview_collapsed

    @property
    def preview_splitter(self):
        """The live splitter between the preview and the column (`None` before the first policy pass)."""
        return self._split

    def _column_floor_px(self) -> int:
        """The column's content floor, from the factor - never from the live content hint.

        The General tab's hint moves with the width it is measuring (618 px at a 1000 px column, 603 px at the 647 px
        column the same content would get), so feeding it back would let a single resize flip the 2.0 decision. The
        factor form is the measured 650 at 2.0/575 at 1.75 resolved through the same scale as the column.

        NOT raised by the live content hint: tried 2026-12-02 (a high-water mark per factor) and it flipped the 1.5 /
        1050 cell from side to stack, because the hint measured at a wide column is wider than the one the side layout
        would give. The live clip that motivated it is fixed by the content's own `Ignored` policy instead
        (`general_settings.py::scrollAreaWidgetContents_4`), which is the honest place: the rows can shrink, so the
        floor does not have to grow.
        """
        return column_floor_for_factor(UiScale.get_instance().factor())

    def _column_min_height_px(self) -> int:
        """The stacked column's own content floor in HEIGHT: what its tab host and its row need to be whole.

        The width floor above is a different question (it is the General tab's reflow); in `stack` the column is full
        width and the boundary moves vertically, so the floor that stops a drag is this one. A column at it scrolls its
        tab pane inside itself, which is the tab host's own designed behaviour.
        """
        return max(1, self.processContainer.minimumSizeHint().height())

    def _apply_layout_policy(self) -> None:
        """Decide `(mode, column)` from the live viewport and apply it to both panes and the page chrome.

        Called at build, on every `UiScale.scale_changed`, and on every viewport resize (the factor is not the only
        input: a window drag changes the viewport too). The guard keeps the layout writes from re-entering through
        the resize events they cause.
        """
        if self._applying_layout:
            return
        self._applying_layout = True
        try:
            viewport = self.pageScroll.viewport().width()
            mode, column = layout_decision(
                UiScale.get_instance().factor(),
                viewport,
                max(PANE_FLOOR_PX, self.processInfoContainer.minimumSizeHint().width()),
                self._column_floor_px(),
            )
            # A collapsed band is the same cascade with the preview out of the sum: the column takes the body's whole
            # content width. In side mode this is the candidate the user asked for (the column widens); in stack mode
            # it was already full width, and collapsing reclaims the vertical space.
            if self._preview_collapsed:
                mode = STACK
                column = max(0, viewport - BODY_INSET_PX)
            # The splitter first: it owns the boundary, and the sizes applied below are the ones the panes then have.
            self._split_for(mode)
            self._apply_plate_pad()
            self._apply_preview_band(mode, column)
            self._apply_split_floors(mode)
            column = self._apply_split_sizes(mode, column)
            self._apply_render_row(mode)
            self._layout_mode = mode
            self._policy_column = column
            self.previewBandToggle.setVisible(mode == STACK)
            self.layoutState.changed.emit(mode, column, self._preview_collapsed)
            self._position_overlays()
            self._settle_collapsed_preview_pane()
        finally:
            self._applying_layout = False

    def _settle_collapsed_preview_pane(self) -> None:
        """Lay out the hidden preview pane's subtree when it is collapsed at a live factor.

        In collapsed mode `processInfoContainer` is hidden (`_apply_split_floors`); Qt's layouts skip hidden items, so
        a scale cycle while it is hidden - or collapsing it before a cycle - left its preview surface and controls on
        an earlier factor's box. Settling the pane's own subtree gives the hidden children the current factor's
        geometry without touching the shell's one-page deep settle (and only when the page is visible; a hidden scale
        cycle waits for the page's Show).
        """
        if not self._preview_collapsed:
            self._collapsed_pane_factor = None
            self._collapsed_pane_needs_settle = False
            return
        factor = UiScale.get_instance().factor()
        if not (self._collapsed_pane_needs_settle or self._collapsed_pane_factor != factor):
            return
        self._collapsed_pane_needs_settle = False
        self._collapsed_pane_factor = factor
        if not self.procPage.isVisible():
            # The hidden scale cycle must not walk hidden pages; re-show delivers Show and re-runs this pass.
            self._collapsed_pane_needs_settle = True
            return
        pane = self.processInfoContainer
        if pane is None or not pane.isHidden():
            return
        try:
            from sli_ui_toolkit.managers import settle_layout
        except Exception:  # pragma: no cover - toolkit absent in a bare import
            return
        try:
            # Two positional arguments: the shell's page-fit spy counts only its own one-page deep settle shape.
            settle_layout(pane, None, deep=True)
        except Exception:  # pragma: no cover - a pane mid-teardown must not break a policy pass
            pass

    # -- the boundary: one splitter, one owner ----------------------------------------------------------------

    def _split_handle_design_px(self) -> int:
        """The handle's DESIGN width: the gap the policy pays, resolved by the same factor the policy uses.

        `layout_policy.side_cost` now charges the SCALED `PANE_GAP_PX` (2026-12-04, the frame and the gap resolve by the
        factor like every other layout number), so the handle must scale too. It used to be divided by the factor, which
        kept it at 6 px and compensated for a policy that charged 6 raw - the two then disagreed by the difference and
        the column came out 2-3 px narrower than `policy_column` (measured: 586 vs 589 at 1.25, 623 vs 625 at 1.5).
        """
        return max(1, int(SPLIT_HANDLE_GAP_PX))

    def _split_for(self, mode: str):
        """The live splitter for `mode`, rebuilt when the mode needs the other orientation.

        Qt cannot re-orient a `QSplitter`, so a mode change that needs the other axis detaches both panes, removes and
        destroys the old splitter, and builds the right one. The page therefore never holds two splitters, and never
        holds one whose orientation disagrees with the mode it was last applied for.
        """
        orientation = Qt.Orientation.Horizontal if mode == SIDE else Qt.Orientation.Vertical
        splitter = self._split
        if splitter is not None and self._split_orientation == orientation:
            splitter.set_handle_width(self._split_handle_design_px())
            return splitter
        if splitter is not None:
            # The panes leave first (a new parent takes them out of the splitter's own list), then the stale splitter
            # goes: it is removed from the grid it no longer occupies and deleted on the next turn.
            self.gridLayout_3.removeWidget(splitter)
            for pane in (self.processContainer, self.processInfoContainer):
                pane.setParent(self.pageScrollBody)
            splitter.hide()
            # Detach the retired splitter from the page tree immediately: deleteLater waits for a deferred-delete
            # pass, and until then the page's findChildren still carries the previous orientation's splitter (one per
            # mode switch; measured 2026-12-27 as extra hidden previewSplitter children after a hidden scale cycle).
            splitter.setParent(None)
            splitter.deleteLater()
            self._split = None
            self._split_orientation = None
        splitter = Splitter(orientation, self.pageScrollBody,
                            handle_width=self._split_handle_design_px(), children_collapsible=False)
        splitter.setObjectName(u"previewSplitter")
        # The two panes sit on ONE ground (the shell's page plate), so the
        # handle must not draw a bar between them - it still drags (measured 2026-12-09). `set_divider_visible` is the toolkit's spelling; the width stays, so the gesture keeps its grab
        # area.
        splitter.set_divider_visible(False)
        # The child order IS the layout order. `side` keeps the column on the LEFT - the cell the grid gave it before
        # this wave - with the preview taking the remainder; `stack` puts the preview band above the column.
        panes = ((self.processContainer, self.processInfoContainer) if orientation == Qt.Orientation.Horizontal
                 else (self.processInfoContainer, self.processContainer))
        for pane in panes:
            splitter.addWidget(pane)
        splitter.splitterMoved.connect(self._on_split_moved)
        # The handle is where the gesture starts and ends (`QSplitter` reports no such pair itself).
        splitter.handle(1).installEventFilter(self._drag_filter)
        # The splitter's extent is the body's content width/height: when the grid hands it a new box (a mode switch,
        # a resize) the sizes are re-stated for that box instead of left at the proportion Qt scaled them to.
        splitter.installEventFilter(self._layout_filter)
        self.gridLayout_3.addWidget(splitter, 0, 1, 1, 2)
        self._split = splitter
        self._split_orientation = orientation
        return splitter

    def _apply_split_floors(self, mode: str) -> None:
        """State each pane's floor and policy for `mode`; the splitter clamps a drag at them.

        Nothing is clamped after the fact: `QSplitter` honours its children's minimum sizes, so a drag that would
        collapse either side simply stops there. In `side` the floors are widths - the preview's 320 px usability floor
        and the column's own content floor (the width the General tab needs to stop scrolling inside itself) - and the
        panes keep the column's mode-dependent VERTICAL policy (measured 2026-11-24). `Minimum` has no ShrinkFlag, so `qSmartMinSize` takes the column's size hint as its
        minimum: in `side` the column shares its row with the preview and can yield to the tab pane's own scroll
        (`Preferred`, which has ShrinkFlag), while in `stack` it IS the page's height and keeps `Minimum`. In `stack`
        the widths are the body's, so the floors are heights: the preview's own content height (a shorter pane would
        clip the fixed 16:9 band and its controls) and the column's own content floor.
        """
        preview = self.processInfoContainer
        column = self.processContainer
        policy = column.sizePolicy()
        wanted = QSizePolicy.Policy.Preferred if mode == SIDE else QSizePolicy.Policy.Minimum
        if policy.verticalPolicy() != wanted:
            policy.setVerticalPolicy(wanted)
            column.setSizePolicy(policy)
            column.updateGeometry()
        unbounded = 16777215
        if mode == SIDE:
            preview.setMinimumSize(QSize(PANE_FLOOR_PX, 0))
            column.setMinimumSize(QSize(self._column_floor_px(), 0))
        else:
            preview.setMinimumSize(QSize(0, self._stack_preview_floor_px()))
            column.setMinimumSize(QSize(0, self._column_min_height_px()))
        preview.setMaximumSize(QSize(unbounded, unbounded))
        column.setMaximumSize(QSize(unbounded, unbounded))
        column.show()
        preview.setVisible(not self._preview_collapsed)

    def _stack_preview_floor_px(self) -> int:
        """The stacked preview pane's height floor: its own content (the 16:9 band plus its controls).

        `PANE_FLOOR_PX` is a WIDTH floor and does not describe this axis: a stacked pane shorter than its content would
        clip the band, whose height is fixed at 16:9 of the width (`_apply_preview_band`). The floor is therefore the
        pane's own minimum hint, never under the width floor.
        """
        return max(PANE_FLOOR_PX, self.processInfoContainer.minimumSizeHint().height())

    def _stack_natural_split(self) -> tuple[int, int]:
        """Today's stacked geometry: the band's pane above, the column at its own content height.

        The preview pane's content height is what the 16:9 band plus the controls need (`_apply_preview_band` has just
        fixed the band); the column's is its content at the body's width. This is the default split AND the splitter's
        minimum height, so a stacked page is exactly as tall as it was before the boundary existed and the page scrolls
        instead of squeezing.
        """
        preview = self._stack_preview_floor_px()
        column = max(self._column_min_height_px(), self.processContainer.sizeHint().height())
        return preview, column

    def _side_column(self, policy_column: int, extent: int, gap: int) -> int:
        """The column's width in `side`: the policy's answer (or the saved split), clamped by both panes' floors."""
        floor = self._column_floor_px()
        ceiling = max(floor, extent - gap - PANE_FLOOR_PX)
        share = self._saved_split_share()
        if share is not None:
            wanted = extent * share
        else:
            legacy = self._saved_split(SIDE)
            wanted = policy_column if legacy is None else scaled_px(legacy)
            # ONE-TIME migration: a width dragged in PIXELS belongs to the window it was dragged on, so it becomes the
            # share of THAT extent. Only a VISIBLE pass with a usable extent may migrate - a pre-layout pass reports a
            # placeholder width and would turn 794 px into a share of the wrong body - and the legacy value still
            # states the column until then.
            if legacy is not None and self._page_visible() and extent > floor:
                self._remember_split_share(scaled_px(legacy) / float(extent))
        return max(floor, min(int(wanted), ceiling))

    def _stack_preview_height(self, extent: int) -> int:
        """The preview pane's height in `stack`: the default band height, or the saved split, between the floors."""
        floor = self._stack_preview_floor_px()
        ceiling = max(floor, extent - self._split.handleWidth() - self._column_min_height_px())
        saved = self._saved_split(STACK)
        wanted = floor if saved is None else scaled_px(saved)
        return max(floor, min(int(wanted), ceiling))

    def _apply_split_sizes(self, mode: str, column: int) -> int:
        """State the split: the policy's geometry by default, the mode's saved split when one is stored.

        Returns the column's applied width, which is what `policy_column` reports. This is the page's ONE width
        statement: the splitter's own `setSizes` (a pane's extent), and nothing else. The column's strips take that
        width from their layout, the tab host from the strip, the card from the tab host and the ribbon from the card -
        one resize chain, no number written down the chain. In `side` the splitter's extent is the body's content width
        and the preview takes the remainder; in `stack` the widths are the body's, so only the heights are split.
        """
        splitter = self._split
        if splitter is None:                     # the page has not been laid out yet: nothing to size
            return column

        self._applying_split = True
        try:
            if mode == SIDE:
                # The body IS the viewport (the policy's whole purpose: no horizontal scroll), so the split's extent
                # is the viewport less the body's 18 px frame - a number this pass knows, unlike the splitter's own
                # width, which is only right after the layout that this pass may still be inside.
                # The body's frame is a DESIGN number resolved by the factor (the page's own layout spends the scaled
                # one); subtracting the raw 18 here made the splitter 2-3 px wider than the body it sits in at 1.25/1.5,
                # which is exactly the gap between `policy_column` and the container the test measured (2026-12-04).
                extent = self.pageScroll.viewport().width() - scaled_px(BODY_INSET_PX)
                if extent <= 0:
                    extent = splitter.width()
                gap = splitter.handleWidth()
                applied = self._side_column(column, extent, gap)
                splitter.setSizes([applied, max(1, extent - gap - applied)])
                # TRACE the width statement when it CHANGES: the user reports the column growing (and the tab's
                # content narrowing) when a stage card opens (2026-12-09). The line names every input this decision
                # read - the policy's column, the floor, the saved split, the extent - so "who widened it" is answered
                # by the log instead of by two screenshots.
                if applied != getattr(self, "_split_logged_px", None):
                    self._split_logged_px = applied
                    from src.Util import log

                    log(f"preview split: side applied={applied} policy={column} floor={self._column_floor_px()} "
                        f"share={self._saved_split_share()} legacy={self._saved_split(SIDE)} extent={extent} "
                        f"visible={int(self._page_visible())}")
                return applied
            natural_preview, natural_column = self._stack_natural_split()
            # A collapsed band is not part of the page's height: it is hidden, its handle is hidden with it, and the
            # column takes the whole split (this is the "collapsing reclaims the vertical space" half of the user's
            # rule). Reserving the hidden pane's height would make a collapsed 1.0 page scroll for a band nobody sees.
            if self._preview_collapsed:
                natural_total = natural_column
            else:
                natural_total = natural_preview + splitter.handleWidth() + natural_column
            splitter.setMinimumHeight(natural_total)
            extent = max(splitter.height(), natural_total)
            applied = self._stack_preview_height(extent)
            splitter.setSizes([applied, max(1, extent - splitter.handleWidth() - applied)])
            return column
        finally:
            self._applying_split = False

    def _apply_plate_pad(self) -> None:
        """State the transport row's splitter-side gap at the factor in force.

        The pad is a DESIGN number (one pane gap) resolved through the scale, and it is the LAYOUT margin of whatever
        holds the plate - the row's cell in side mode, the sticky footer in stacked mode. The plate inside it takes
        whatever width is left through its own `Ignored` policy. So a drag moves the pane, the strip inherits the pane's
        width from its layout, the row inherits the strip's and the plate inherits the row's less this pad: the plate is
        always exactly one gap short of its cell without anyone stating its width.

        The stacked footer is the page viewport's full width while the column is the body's (18 px narrower), and the
        plate kept its gap there too (measured 2026-12-01) - so the footer's margin pays the body frame as well.
        """
        pad = self._transport_plate_pad_px()
        self.renderRowBox.setContentsMargins(0, 0, pad, 0)
        # The body inset is a DESIGN number: the column's own frame is `scaled_px(BODY_INSET_PX)` since the gutters began
        # following the factor, so the plate's pad must read the same number or the transport is wider than its column
        # (measured 2026-12-04: 979 px plate inside a 973 px column).
        self.renderRowFooterLayout.setContentsMargins(0, 0, scaled_px(BODY_INSET_PX) + pad, 0)

    def _transport_plate_pad_px(self) -> int:
        """The plate's gap to the splitter in pixels at the factor in force now.

        A DESIGN number resolved on every pass, never an import-time snapshot: the pad has to move with the column the
        splitter writes and with the UI factor, or a raised factor would paint the plate flush again.
        """
        return scaled_px(TRANSPORT_PLATE_PAD_PX)

    def _begin_split_drag(self) -> None:
        """The handle is under the mouse: close the persistence bracket, and nothing else.

        (measured 2026-12-01). The earlier cut froze the preview's
        updates and pinned the tab host's size for the gesture; both are gone, and so is the second half of the same
        idea - releasing and re-pinning the column's strips. There is nothing to release: the strips answer their
        layout, so the splitter's own per-pixel resize reaches the preview, the tab host, the card and the ribbon
        continuously. A drag therefore needs no geometry bracket at all; this one exists so the split reaches the
        settings file once, on release (`_flush_split`), instead of once per pixel.
        """
        if self._split_drag:
            return
        self._split_drag = True
        # The save debounce doubles as the gesture's safety net: if the release never arrives (the window is switched
        # away mid-drag), `_flush_split` ends the gesture.
        self._split_flush.start()

    def _end_split_drag(self) -> None:
        """The gesture is over: close the persistence bracket. No width is stated - the panes already have theirs."""
        if not self._split_drag:
            return
        self._split_drag = False

    # -- the split's persistence ------------------------------------------------------------------------------

    def _page_visible(self) -> bool:
        """Whether the page's scroll body is on screen. `ProcPagePage` is a BUILDER, not a widget: it has no
        `isVisible()` of its own - asking it raised inside the resize/event-filter chain and left the splitter at
        whatever the last pass had written (measured 2026-12-09: the column read 377 px and the preview 82 px)."""
        split = getattr(self, "_split", None)
        window = split.window() if split is not None else None
        if window is not None and window.isVisible():
            # The SPLITTER's top-level window is the honest signal: the page's own body can sit on a hidden stack page
            # while the window is up, and the window is what decides whether the extent is real.
            return True
        scroll = getattr(self, "pageScroll", None)
        # `isVisible` on a half-built widget is a plain C++ call: no exception to swallow here (the UI gate counts
        # `except Exception: pass` on purpose - a silent swallow is where a bug goes to hide).
        return bool(scroll is not None and scroll.isVisible())

    def _saved_split_share(self) -> float | None:
        """The SIDE split as a share of the extent, or None while only a legacy length (or nothing) is stored."""
        key = PREVIEW_SPLIT_SIDE_SHARE_KEY
        raw = self._pending_split.get(key)
        if raw is None:
            values = getattr(self._settings, "settings", None) if self._settings is not None else None
            raw = "" if not values else str(values.get(key, "") or "")
        try:
            value = float(str(raw).strip().replace(",", "."))
        except (TypeError, ValueError):
            return None
        return value if 0.0 < value < 1.0 else None

    def _remember_split_share(self, share: float) -> None:
        """Store the side split as a share of the extent; the file write coalesces with the rest of the drag."""
        try:
            share = float(share)
        except (TypeError, ValueError):
            return
        if not 0.0 < share < 1.0:
            return
        self._pending_split[PREVIEW_SPLIT_SIDE_SHARE_KEY] = f"{share:.4f}"
        self._split_flush.start()

    def _saved_split(self, mode: str) -> int | None:
        """The saved split for `mode` in DESIGN px, or `None` when nothing usable is stored (the default split).

        A drag that has not reached the file yet is the current choice, so it is answered from the pending value first
        (a resize inside the save delay must not snap the boundary back). The parse is memoised per stored string: this
        runs on every layout pass, and a garbage value must be reported once instead of on each resize (the store's
        reader already reports and blanks one that came from the file).
        """
        key = PREVIEW_SPLIT_SIDE_KEY if mode == SIDE else PREVIEW_SPLIT_STACK_KEY
        pending = self._pending_split.get(key)
        if pending is not None:
            return int(pending)
        values = getattr(self._settings, "settings", None) if self._settings is not None else None
        if not values:
            return None
        raw = str(values.get(key, "") or "")
        cached = self._split_cache.get(key)
        if cached is not None and cached[0] == raw:
            return cached[1]
        parsed = preview_split(raw, key)
        self._split_cache[key] = (raw, parsed)
        return parsed

    def _on_split_moved(self, position: int, index: int) -> None:
        """A drag of the live boundary: record the split, and remember it for the save debounce.

        A programmatic `setSizes` emits this signal too, so the policy's own passes are filtered out - only a move the
        user made is a choice worth storing.

        Nothing is stated here about the column's width, and that is the contract: the splitter has already resized its
        pane (the move IS the width), the pane's layout has already resized the strips, and their Resizes have already
        reflowed the tab and its ribbon. A handler that also wrote the width down was a second trigger for a fact
        Qt had delivered, and every one of its writes cost a layout request.
        """
        prof = self._split_profile
        # The first measurable point inside the slot. Only a held handle creates a step; the policy's own
        # `setSizes` and app-startup moves pass through untimed and uncounted.
        event_start = prof.mark() if (prof is not None and self._split_drag) else None
        geometry_start = None
        try:
            if self._applying_split or self._split is None:
                return
            step = prof.begin_step() if event_start is not None else None
            if step is not None:
                prof.emit("event_delivery", event_start)
                geometry_start = prof.mark()
            if self._layout_mode == SIDE:
                column = self.processContainer.width()
                # The property states the width IN FORCE, and a drag is the one writer that can move it off the policy's
                # answer without a new policy pass.
                self._policy_column = column
                splitter = self._split
                try:
                    share = column / float(max(1, splitter.width()))
                except Exception:
                    share = 0.0
                # BOTH are written: the share is what this page prefers (it survives a window resize), and the pixel
                # length stays for a build that does not know the share yet - the two describe the drag made NOW.
                self._remember_split(PREVIEW_SPLIT_SIDE_KEY, column)
                if 0.0 < share < 1.0:
                    self._remember_split_share(share)
                return
            self._remember_split(PREVIEW_SPLIT_STACK_KEY, self.processInfoContainer.height())
        finally:
            # The geometry/persistence bookkeeping, timed around the real work and emitted on every exit path.
            if geometry_start is not None:
                prof.emit("splitter_geometry", geometry_start)
            # The slot's own clock: how much of a drag step is OUR code at all. The driver's wall clock is a
            # different population (it includes xdotool pacing and Qt's event loop) and must not be mixed in.
            if event_start is not None:
                prof.emit("step_total", event_start)

    def _remember_split(self, key: str, actual_px: int) -> None:
        """Store `actual_px` as `key`'s DESIGN length; the file write coalesces with the rest of the drag."""
        if actual_px <= 0:
            return
        factor = max(1e-9, UiScale.get_instance().factor())
        self._pending_split[key] = str(max(1, int(round(actual_px / factor))))
        self._split_flush.start()

    def _flush_split(self) -> None:
        """Write the drag's final split(s) through the settings owner - one write per drag, not one per pixel."""
        prof = self._split_profile
        started = prof.mark() if (prof is not None and prof.step >= 0) else None
        # The save debounce is also the safety net for a release this page never saw (the window switched away
        # mid-drag): a gesture still marked live here, with no button held, is ended - never left frozen.
        if self._split_drag and not (QApplication.mouseButtons() & Qt.MouseButton.LeftButton):
            self._end_split_drag()
        settings = self._settings
        pending = list(self._pending_split.items())
        if settings is None:
            return                       # no owner: the drag still holds for this session, through `_pending_split`
        for key, value in pending:
            settings.writeSetting(key, value)
            self._pending_split.pop(key, None)
        if started is not None and pending:
            prof.emit("settings_write", started)

    def _apply_preview_band(self, mode: str, column: int) -> None:
        """In stacked mode the preview's height is 16:9 of its width; in side mode it is the pane's own hint."""
        if mode == STACK and not self._preview_collapsed:
            margins = self.verticalLayout_5.contentsMargins()
            band_width = max(0, column - margins.left() - margins.right())
            height = int(round(band_width * PREVIEW_BAND_ASPECT_H / PREVIEW_BAND_ASPECT_W))
            self.previewBand.setMinimumHeight(height)
            self.previewBand.setMaximumHeight(height)
        else:
            # Release the fixed box: `setFixedHeight` cannot be undone by `setFixedHeight(0)` (that is a zero box), and
            # the side page's 1.0 geometry must be exactly the flow geometry it had before this wave.
            self.previewBand.setMinimumHeight(0)
            self.previewBand.setMaximumHeight(16777215)

    def _apply_render_row(self, mode: str) -> None:
        """Move the render row into the sticky footer in stacked mode and back into the column's flow in side mode."""
        footer = self.renderRowFooter
        row_height = max(self.widget_13.sizeHint().height(), self.widget_13.minimumSizeHint().height())
        if mode == STACK:
            if self._render_row_in_flow:
                self.verticalLayout_21.removeItem(self.renderRowBox)
                self._render_row_in_flow = False
            if self.renderRowFooterLayout.indexOf(self.widget_13) < 0:
                self.renderRowBox.removeWidget(self.widget_13)
                self.renderRowFooterLayout.addWidget(self.widget_13)
            footer.setFixedHeight(row_height)
            footer.show()
            footer.raise_()
            margins = self.gridLayout_3.contentsMargins()
            self.gridLayout_3.setContentsMargins(
                margins.left(), margins.top(), margins.right(), self._base_grid_bottom + row_height)
        else:
            if self.renderRowFooterLayout.indexOf(self.widget_13) >= 0:
                self.renderRowFooterLayout.removeWidget(self.widget_13)
            if self.renderRowBox.indexOf(self.widget_13) < 0:
                self.renderRowBox.addWidget(self.widget_13)
            if not self._render_row_in_flow:
                # Appended, not inserted at index 1: the stretch above the row owns index 1, and the row must stay the
                # column's LAST item so it keeps sitting on the bottom edge.
                self.verticalLayout_21.addLayout(self.renderRowBox)
                self._render_row_in_flow = True
            # The hidden footer is not in the side layout, but its fixed height is still a page child's geometry: a
            # scale cycle through stacked mode left it at that mode's row height (measured 2026-12-27: 222 px at 0.75
            # against the fresh shell's 115). Re-state it at this factor's row height before hiding.
            footer.setFixedHeight(row_height)
            footer.hide()
            margins = self.gridLayout_3.contentsMargins()
            self.gridLayout_3.setContentsMargins(
                margins.left(), margins.top(), margins.right(), self._base_grid_bottom)

    def _position_overlays(self) -> None:
        """Pin the sticky footer to the page viewport's bottom and the collapse toggle to its top-right."""
        viewport = self.pageScroll.viewport()
        origin = viewport.mapTo(self.procPage, QPoint(0, 0))
        if self.renderRowFooter.isVisible():
            height = self.renderRowFooter.height()
            self.renderRowFooter.setGeometry(
                origin.x(), origin.y() + viewport.height() - height, viewport.width(), height)
            self.renderRowFooter.raise_()
        if self.previewBandToggle.isVisible():
            toggle = self.previewBandToggle
            toggle.adjustSize()
            toggle.setGeometry(
                origin.x() + viewport.width() - toggle.width() - OVERLAY_INSET_PX, origin.y() + OVERLAY_INSET_PX,
                toggle.width(), toggle.height())
            toggle.raise_()

    def toggle_preview_band(self) -> None:
        """The collapse toggle's one action: flip the band and re-run the policy."""
        self.set_preview_collapsed(not self._preview_collapsed)

    def _apply_preview_band_tooltip(self) -> None:
        """State the chevron's tooltip from the band's state and the language in force.

        The glyph and its tooltip name the ACTION the press performs, so both are (state, language) - one writer for
        the two callers that can change either (`set_preview_collapsed`, `retranslate`).
        """
        self.previewBandToggle.setToolTip(i18n.tr(
            "ui.shell.process_page.tooltip_band_expand"
            if self._preview_collapsed else "ui.shell.process_page.tooltip_band_collapse"))

    def set_preview_collapsed(self, collapsed: bool) -> None:
        """Collapse or expand the preview band; a no-op when the state already matches."""
        collapsed = bool(collapsed)
        if collapsed == self._preview_collapsed:
            return
        self._preview_collapsed = collapsed
        # The glyph is the ACTION the press performs, like the preview's own pause/play button.
        self.previewBandToggle.setText(u"\u25b8" if collapsed else u"\u25be")
        self._apply_preview_band_tooltip()
        self._collapsed_pane_needs_settle = True
        self._apply_layout_policy()

    def retranslate(self, language: str | None = None) -> None:
        self.label_9.setText(i18n.tr("ui.shell.process_page.label_start_time"))
        self.label_52.setText(i18n.tr("ui.shell.process_page.label_end_time"))
        self.renderPreviewBtn.setText(i18n.tr("ui.shell.process_page.button_render_preview"))
        self.processSettingsContainer.setTabText(self.processSettingsContainer.indexOf(self.generalSettings), i18n.tr("ui.shell.process_page.tab_general"))
        self.processSettingsContainer.setTabText(self.processSettingsContainer.indexOf(self.encoderOptions), i18n.tr("ui.shell.process_page.tab_encoder_options"))
        self.processSettingsContainer.setTabText(self.processSettingsContainer.indexOf(self.renderQueueTab), i18n.tr("ui.shell.process_page.tab_render_queue"))
        self.processSettingsContainer.setTabText(self.processSettingsContainer.indexOf(self.logs), i18n.tr("ui.logs.tab_logs"))
        # The preview chrome's tooltips are catalogue documents too, and `setToolTip` at build time only covers the
        # language in force then: a switch left them English (measured 2026-11-27: 27 of 30 tooltips stayed English
        # while their labels followed). They are rebuilt from their parts here, like every label above.
        self.renderPreviewBtn.setToolTip(i18n.tooltip(
            'ui.shell.process_page.tooltip_preview_title',
            'ui.shell.process_page.tooltip_preview_line_1'
        ))
        # The chevron states the ACTION the press performs, so its text is the band's state, not a fixed string. The
        # page has no pause button of its own since phase 5b-6: the bar over the picture is the one transport, and its
        # tooltips come from `preview/actions.py`.
        self._apply_preview_band_tooltip()
        # The labels are what the strip measures: re-run the answer once they are the real ones.
        self._tab_strip.refresh()
        self.startRenderButton.setText("")
        self.killRenderButton.setText("")
