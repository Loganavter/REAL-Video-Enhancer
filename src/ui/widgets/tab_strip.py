"""RVE's tab strips: one style, shared by every page that has tabs.

The process/settings pages and the queue-properties dialog paint their strips with the toolkit's painted-tab path
(`painted_tabs=True`, no per-tab child Button widgets); `TabStyle` states their plates, inks and geometry.
`tab_button`/`TabButtonFactory` remain the child-button compatibility path for legacy strip tests, with plates owned by
a registered `top_tab`-like variant resolver (selected/hover composition from the style's tokens, never a manual
override plus `bg_locked` pair). The strip's geometry answer (`fit_tab_strip`), overflow policy (`overflow_style`) and
host (`TabStripHost`) live here too, so no page owns a private copy.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtWidgets import QSizePolicy

from sli_ui_toolkit.widgets import Button, TabStyle

from ..theme.weak_signals import connect_weak_slot

#: Height of a strip's row. The button is `TAB_INSET` shorter, which is the air under the plate.
TAB_HEIGHT = 34
TAB_INSET = 4


def tab_style() -> TabStyle:
    """The one strip style: flat buttons, a plate on the selected tab, a gap under the strip.

    The pages paint this strip in the toolkit's painted-tab path (no child tab Buttons); the style states both
    plates (resting/selected/hover) and the readable selected-ink guard so that path matches the child-button look.
    """
    return TabStyle(
        flat=True,
        border=False,
        gap=8,
        # The old host-built Button never applied a minimum width; keep painted natural widths identical.
        min_width=1,
        padding=12,
        spacing=4,
        radius=8,
        scroll_policy=Qt.ScrollBarPolicy.ScrollBarAsNeeded,
        reserve_scroll_row=True,
        selected_token="button.dialog.default.background.pressed",
        resting_token=TAB_RESTING_PLATE_TOKEN,
        hover_token="button.dialog.default.background.hover",
        selected_text_token=TAB_SELECTED_INK_TOKEN,
        selected_text_fallback_token=TAB_INK_TOKEN,
        selected_text_contrast=TAB_TEXT_BAR,
        tab_inset=TAB_INSET,
        painted_width_extra=0,
        # The RVE light look's control hairline (the app's `_SurfaceBorderFilter` gave every surface Button it).
        outline_token="button.dialog.default.border",
        outline_theme="light",
    )


def tab_button(text: str, tab_height: int, style) -> Button:
    """A tab as a plain toolkit button: rounded plate, its own checked state, its own height.

    The plate and its state composition come from the registered tab variant (`_tab_plate_variant`), so the button
    needs no knowledge of which tab is selected and no manual hover lock.
    """
    tab = Button(
        text=text or " ",
        toggle=True,
        variant=_tab_plate_variant(style),
        size=(0, max(1, tab_height - TAB_INSET)),
        corner_radius=8,
        content_padding=(12, 4, 12, 4),
    )
    tab.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
    return tab


# --- the strip's INK ---------------------------------------------------------------------------------------------
#
# A tab paints its WORD, and the word is a colour the strip owes the theme - the plate is the host's (`selected_token`)
# and the text is the widget style's `foreground_color`, which the toolkit's bar writes from `accent` for the SELECTED
# tab and leaves unset for the rest. One colour, two owners - and a chip whose word is the colour of the chip under it is
# a label nobody can read, which is the class of defect the user reported on the Settings strip (2026-12-04).
#
# So the host states BOTH inks from tokens (`TabStripHost._paint_selection`), on every refresh - which is connected to
# the theme change - and the selected one is guarded: `accent` is RVE's FILL token (a progress chunk, white in the dark
# theme), so the selected chip's word is `accent` only while it still reads against the chip, and the theme's text ink
# otherwise. No colour literal lives here; both are token names.

#: A resting tab's PLATE. The original 2.4.2 look states `QTabBar::tab { background: #1f232a }` on a column of
#: `#2c313c`, i.e. an unselected chip is DARKER than the column it sits on; the toolkit's `surface` button would paint
#: `button.dialog.default.background` (#2c313c), which makes the chip the same colour as the column and the strip read
#: inverted against the original (measured 2026-12-09). In the light look the token is the paper white - the same plate
#: the chips already had there.
TAB_RESTING_PLATE_TOKEN = "dialog.background"
#: A resting tab's word - the theme's own text ink.
TAB_INK_TOKEN = "dialog.text"
#: A selected tab's word - the design's accent, kept only when it clears the bar against the selected plate.
TAB_SELECTED_INK_TOKEN = "accent"
#: WCAG AA for body text: the bar a tab's word is held to (a 12 pt label, not a decoration).
TAB_TEXT_BAR = 4.5

#: The style token table -> registered variant name. One variant per distinct token triple, idempotent per process.
_TAB_PLATE_VARIANTS: dict[tuple[str, str, str], str] = {}


def _tab_plate_tokens(style) -> tuple[str, str, str]:
    """The selected/resting/hover token names of a strip style, with the shared RVE defaults."""
    return (
        getattr(style, "selected_token", None) or "button.dialog.default.background.pressed",
        getattr(style, "resting_token", None) or TAB_RESTING_PLATE_TOKEN,
        getattr(style, "hover_token", None) or "button.dialog.default.background.hover",
    )


def _tab_plate_variant(style) -> str:
    """Register (or reuse) the checked+hover-aware variant that paints this style's tab plates.

    The toolkit's state layers append a hover wash on top of a button override, which is why the legacy child-button
    strip used to pair `set_override_bg_color` with `set_bg_locked(selected)`. A variant resolver is called with the
    full state set: CHECKED returns the selected token (including CHECKED|HOVERED, so the selected plate is not a hover
    target), otherwise HOVERED/PRESSED use the hover token and the resting state uses the resting token. Tokens are
    read from the live theme manager on every paint, so a theme switch needs no button bookkeeping.
    """
    tokens = _tab_plate_tokens(style)
    existing = _TAB_PLATE_VARIANTS.get(tokens)
    if existing is not None:
        return existing
    from sli_ui_toolkit.widgets import ButtonState, VariantSpec, register_variant

    selected_token, resting_token, hover_token = tokens
    name = f"rve_tab_plate_{len(_TAB_PLATE_VARIANTS)}"

    def resolve_bg(states, theme_manager):
        if ButtonState.CHECKED in states:
            token = selected_token
        elif ButtonState.HOVERED in states or ButtonState.PRESSED in states:
            token = hover_token
        else:
            token = resting_token
        colour = theme_manager.try_get_color(token)
        if colour is None:
            colour = theme_manager.try_get_color(resting_token)
        return colour

    register_variant(VariantSpec(name, "button.dialog.default", resolve_bg=resolve_bg))
    _TAB_PLATE_VARIANTS[tokens] = name
    try:
        # Keep the light look's control hairline on legacy tabs: the theme's border filter only sweeps variants it
        # knows, and this one paints through the same `button.dialog.default` family.
        from ..theme.toolkit_theme import BORDERED_VARIANTS

        BORDERED_VARIANTS.setdefault(name, "button.dialog.default.border")
    except Exception:                     # pragma: no cover - a theme facade without the filter still paints plates
        pass
    return name


def _luminance(rgb) -> float:
    """Relative luminance of an (r, g, b) triple, WCAG 2.x (0..1)."""

    def channel(value) -> float:
        c = max(0.0, min(1.0, float(value) / 255.0))
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    red, green, blue = (channel(value) for value in rgb[:3])
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def contrast_ratio(first, second) -> float:
    """WCAG contrast between two (r, g, b) triples."""
    one, other = _luminance(first), _luminance(second)
    lighter, darker = max(one, other), min(one, other)
    return (lighter + 0.05) / (darker + 0.05)


def readable_ink(plate, preferred, fallback, *, bar: float = TAB_TEXT_BAR):
    """``preferred`` when it clears ``bar`` against ``plate``, else ``fallback``.

    Pure on purpose (three tuples in, one out, no Qt): the guard that keeps a tab's word off its own plate is the part
    a palette move cannot verify, so it is stated as a function and pinned without a display.
    """
    if contrast_ratio(plate, preferred) >= bar:
        return preferred
    return fallback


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


class TabStripHost(QObject):
    """The host half of a `TopTabHost`'s strip: measure it, expose its overflow, paint the selection from a token.

    Works for both the painted-tab path (the pages: geometry via `TopTabBar.tabRect`/`tabSizeHint`, plates/ink
    via `TabStyle`) and the legacy child-button path (factory buttons + host overrides):

    * **the answer** - `strip_fit()` reports whether the labels fit and how much does not (`fit_tab_strip`);
    * **reach** - a resize checks the cached need against the new width (never remeasuring hints per pixel); an
      overflowing strip keeps the SELECTED tab in view and a strip that fits drops any stale offset;
    * **the selection's colour** - child mode: the registered tab variant paints each button's resting/hover/selected
      plate from the style's tokens and the host writes the guarded ink; painted mode: `TabStyle` owns both plates
      and ink in the bar.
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

            connect_weak_slot(ThemeManager.get_instance().theme_changed, self, "refresh")
        except Exception:                     # a host without a theme manager still gets geometry
            pass
        try:
            from sli_ui_toolkit.managers import UiScale

            connect_weak_slot(UiScale.get_instance().scale_changed, self, "_on_scale_changed")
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
        """Re-ink the legacy child-button strip's words; the plates are the variant resolver's.

        The tab's WORD is the host's. `TopTabBar._sync_tab_chrome` writes `accent` into a selected tab's widget style
        and clears the rest, which leaves the ink owned by a colour resolved once and by whichever theme was in force at
        that moment - and `accent` is RVE's FILL token (a progress chunk), not a text token. Both inks are therefore
        re-resolved from the palette here, on every refresh (`theme_changed` is connected to it), and the selected one
        is held to the text bar against the plate it is about to sit on (`readable_ink`). A chip can then never paint its
        word in the colour of the chip, whatever a palette says - the defect the Settings strip showed in the light
        theme.

        The plate - resting, hover, selected and the selected+hover composition - belongs to the button's registered
        tab variant (`_tab_plate_variant`); this path never writes an override colour or a hover lock.
        """
        if self._painted:
            return  # the toolkit's painted path resolves its own token plates/ink (style states them)

        from PySide6.QtGui import QColor

        plate_colour = None
        resting_ink = None
        selected_ink = None
        try:
            from sli_ui_toolkit.theme import ThemeManager

            manager = ThemeManager.get_instance()
            plate_colour = manager.try_get_color(self._style.selected_token)
            resting_ink = manager.try_get_color(TAB_INK_TOKEN)
            selected_ink = manager.try_get_color(TAB_SELECTED_INK_TOKEN)
        except Exception:
            plate_colour = resting_ink = selected_ink = None
        current = self._host.currentIndex()
        buttons = self._factory.live()
        selection_key = (
            current,
            tuple(id(button) for button in buttons),
            tuple(None if colour is None else int(colour.rgba())
                  for colour in (plate_colour, resting_ink, selected_ink)),
        )
        if selection_key == self._selection_key:
            return
        self._selection_key = selection_key
        for index, button in enumerate(buttons):
            selected = index == current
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
