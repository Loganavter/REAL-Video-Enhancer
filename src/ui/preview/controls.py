"""The two preview bars: floating tools over the picture, the transport in the letterbox.

Layout E (owner-approved mockup, 2026-11-25; produced pill removed 2026-11-26):

* **top** - no common backing bar. The three view modes and the zoom row (`-` Fit `1:1` `+`) are each a CAPSULE (one
  SurfacePanel behind the group's ghost Buttons), and fullscreen is a standalone Button. The three mode buttons wear
  the SAME rounded outline (one recipe for the group, owner 2026-11-28), while the zoom row keeps the nested one: its
  first/last buttons round their outer corners by the plate's radius minus its inset, so the capsule's corners share
  one shape. The checked view mode also wears an accent ring, so the current mode reads as a ring, not only as a fill.
  The compare is NOT a button: holding LMB on the picture is the gesture.
* **bottom** - video transport only: play/pause, step, content time `m:ss.mmm / m:ss.mmm`, and the scrubber. The
  run's own numbers (frame, percent, ETA, fps, status, elapsed) are the video-info pane's run card, not a repeat here.

Both bars are normal child widgets of the pane (the toolkit's time readout precedent: children of a `QRhiWidget`
composite above it). They sit in the pane's top/bottom inset and never in the middle. The overlay spans the pane but is
MASKED to the two bars, so the buttons take their presses and the picture's middle stays the pane's compare/pan.

`set_state(state)` is the ONE paint pass: it walks the catalog, applies `visible`/`enabled`/`checked` with signals
blocked (a state write must never look like a click), updates the time readout and hands the timeline its numbers.
"""

from __future__ import annotations

from PySide6.QtCore import QEvent, QRect, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QIconEngine, QKeySequence, QPainter, QPen, QPixmap, QRegion, QShortcut
from PySide6.QtWidgets import QHBoxLayout, QWidget

from sli_ui_toolkit.ui.managers.ui_scale import scaled_px
from sli_ui_toolkit.ui.widgets.atomic.surface_panel import SurfacePanel
from sli_ui_toolkit.ui.widgets.buttons.layers._base import outline_width
from sli_ui_toolkit.ui.widgets.buttons.layers.background import rounded_rect_path
from sli_ui_toolkit.ui.widgets.buttons.state import ButtonState
from sli_ui_toolkit.widgets import Button, ButtonFamily, Layer, Text

from .actions import ACTIONS, ActionSpec, actions_for, build_button, checked_for, enabled_for, visible_for
from .state import PreviewCommand, PreviewState
from .timeline import PreviewTimeline, format_content_time, output_missing, position_unprocessed
from src.ui.layout_metrics import scale_layout

#: Design px: the bars' inset from the pane edge, their gap, and their heights.
BAR_MARGIN = 12
BAR_GAP = 8
#: The top bar holds the group capsules, and a plate needs room for its pad above and below its buttons. It is one
#: design point taller than the 32 it was, on each side, so both backings grow by that point (owner, 2026-11-28:
#: "сделать обе подложки ... на 1 пункт больше по размеру").
TOP_HEIGHT = 40
BOTTOM_HEIGHT = 42
#: Design px: a group capsule's plate radius, the gutter between its buttons, and the pad it keeps around them.
#: `GROUP_INSET` is the gutter *and* the base of the radius nesting: a nested button's outer corner is the difference
#: `GROUP_RADIUS - GROUP_INSET`, so its arc shares the plate's centre and the corner stays even. `CAPSULE_PAD` is the
#: plate's own padding - one design point more than the gutter, so each plate is `2 * scaled_px(1)` wider and taller
#: than with the old pad while the buttons keep their size (owner, 2026-11-28).
GROUP_RADIUS = 10
GROUP_INSET = 2
#: The plate's padding around its buttons. It is NOT the gutter: `GROUP_INSET` keeps the buttons apart, `CAPSULE_PAD`
#: is the reserve between the buttons and the plate's edge. Owner, 2026-11-28: "сама подложка по размерам лишь идеально
#: вмещает кнопки, а не сохраняет резервное место (нужно немного увеличить подложку)" - 3 design px read as "exactly
#: fitting" (a 30 px button left 1 px inside a 34 px bar), so the reserve is 5 and `TOP_HEIGHT` grew with it.
CAPSULE_PAD = 5
NESTED_RADIUS = GROUP_RADIUS - GROUP_INSET

#: How a capsule's buttons are rounded inside their plate. The recipe belongs to the GROUP and is chosen once when the
#: capsule is built - never per index in the loop that adds the buttons.
#: `NESTED` - only the first and last buttons round their OUTER corners, the inner edges stay flat, so the row reads as
#: one capsule with a single outline.
#: `UNIFORM` - every button carries the SAME four radii, so each member reads as an identical pill inside the plate
#: (owner, 2026-11-28: "у выбора сравнения кнопок 3х сделать идентичные скругленную обводку, а не каждую по
#: отдельности настраивать").
CORNER_NESTED = "nested"
CORNER_UNIFORM = "uniform"


def group_corner_radii(count: int, recipe: str = CORNER_NESTED) -> list[tuple[int, int, int, int] | None]:
    """One capsule's corner recipe for every button: design px, tl/tr/br/bl, computed once for the whole group.

    `_add_group` builds its buttons from this list, so a member's shape is a property of its capsule, not of its index.
    A lone button gets `None` - the toolkit's own radius - because there is no neighbour to nest against.
    """
    if count <= 1:
        return [None]
    if recipe == CORNER_UNIFORM:
        return [(NESTED_RADIUS, NESTED_RADIUS, NESTED_RADIUS, NESTED_RADIUS)] * count
    if recipe != CORNER_NESTED:
        raise ValueError(f"unknown corner recipe: {recipe!r}")
    radii: list[tuple[int, int, int, int] | None] = [(0, 0, 0, 0)] * count
    radii[0] = (NESTED_RADIUS, 0, 0, NESTED_RADIUS)
    radii[-1] = (0, NESTED_RADIUS, NESTED_RADIUS, 0)
    return radii


#: The time readout keeps a stable width, so a changing number cannot reflow the row.
TIME_MIN_WIDTH = 148

#: What the pane states at a moment the upscaler has not produced yet (owner, 2026-12-04: *"на любой позиции должно
#: писаться что мол 'видео ещё не обработано'"*). A plain literal, not a catalogue key: this string is not part of the
#: i18n slice this change touches, and an uncatalogued key would fail `check_translations` as a NEW missing key.
UNPROCESSED_NOTE = "Video is not processed yet"


class _TintedGlyphEngine(QIconEngine):
    """An SVG-backed `QIcon` painted in ONE ink colour, rendered per request.

    The app's SVG set is the dark theme's look: every file strokes `white`. On the light theme's control plates (a
    white capsule over the picture matte) that glyph is literally invisible - the owner's "white icon glyphs on a white
    plate", measured 1.02:1. The plate is a token (`button.dialog.default.background`), so the glyph has to follow the
    theme too, and it must stay a VECTOR: a `QIcon` built from one rasterized pixmap answers every request with that
    size, which blurs the glyph at 1.5/2.0 (the same trap `src/ui/shell/window.py::_themed_icon` documents for the
    rail). This engine asks the SOURCE for the size the painter wants and recolours the result.
    """

    def __init__(self, source: QIcon, colour: QColor) -> None:
        super().__init__()
        self._source = source
        self._colour = QColor(colour)

    def clone(self) -> "_TintedGlyphEngine":  # noqa: D401 - Qt requires the English name
        return _TintedGlyphEngine(self._source, self._colour)

    def pixmap(self, size: QSize, mode, state) -> QPixmap:  # noqa: N802 - Qt API
        pixmap = self._source.pixmap(size, mode, state)
        if pixmap.isNull():
            return pixmap
        tinted = pixmap.copy()
        painter = QPainter(tinted)
        try:
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
            painter.fillRect(tinted.rect(), self._colour)
        finally:
            painter.end()
        return tinted

    def paint(self, painter: QPainter, rect, mode, state) -> None:  # noqa: N802 - Qt API
        painter.drawPixmap(rect, self.pixmap(rect.size(), mode, state))


def glyph_ink(spec_id: str, parent: QWidget | None = None) -> QColor:
    """The ink a bar glyph is painted in, chosen against the plate it actually sits on.

    Three plates live in these bars, and the glyph colour is one decision per plate:

    * a **capsule** (`SurfacePanel`, the mode and zoom groups) paints
      `button.dialog.default.background` - white in the light theme, #3c3c3c in the dark one;
    * a **standalone transport button** (step back/forward) is a ghost over the PICTURE MATTE, so its glyph must read
      on the matte, not on the theme's page;
    * **play** is `set_background_color(accent)`, which the toolkit paints as an 18 % TINT over the matte (measured
      #3d3f42 in dark, #1b2733 in light) - near the matte in both themes, not the accent itself.

    The old copy used one colour for every bar glyph (`dialog.text`), which is white in dark and dark in light: the
    light theme's step arrows became dark-on-matte (1.0:1) - the owner's "white glyphs on a white plate" read from the
    other side of the same mistake.
    """
    from sli_ui_toolkit.theme import ThemeManager
    from sli_ui_toolkit.ui.widgets.atomic.surface_panel import SurfacePanel

    from src.ui.toolkit_theme import PICTURE_MATTE

    manager = ThemeManager.get_instance()
    matte = QColor(PICTURE_MATTE)
    if spec_id == "play":
        accent = QColor(manager.get_color("accent"))
        # The toolkit's `_derive_tint` normal alpha; the plate the glyph sits on is this composite.
        plate = QColor(
            round(0.18 * accent.red() + 0.82 * matte.red()),
            round(0.18 * accent.green() + 0.82 * matte.green()),
            round(0.18 * accent.blue() + 0.82 * matte.blue()),
        )
    elif isinstance(parent, SurfacePanel):
        plate = QColor(manager.get_color("button.dialog.default.background"))
    else:
        plate = matte
    return QColor("#1b1d21") if plate.lightness() > 140 else QColor("#ffffff")


def themed_glyph(source: QIcon, ink: QColor) -> QIcon:
    """The action glyph as a vector icon painted in `ink` (see `_TintedGlyphEngine`)."""
    if source.isNull():
        return source
    return QIcon(_TintedGlyphEngine(source, ink))


class CheckedOutlineLayer(Layer):
    """The checked toggle's accent ring, painted through the toolkit's own layer pipeline.

    `Button` paints its states through layers (`BackgroundLayer`, `BorderLayer`, ...); the toolkit's border layer is a
    *static* override, while a mode row needs the ring to follow the check. This layer is that stroke gated on
    `ButtonState.CHECKED` - the state `Button.setChecked` already writes - so hover/press keep the variant's fills and
    only the current group member is ringed. The colour is the theme accent; the width honours the toolkit's
    `borderWidth` property, exactly as `BorderLayer` reads it.
    """

    scope = "widget"

    def applies(self, ctx) -> bool:
        # A checked ring on a control that has nothing to act on is a promise: an empty pane has no mode, no zoom, so the
        # ring is suppressed while `outlineAllowed` is false (owner, 2026-11-26: "убирать обводку на выбранной кнопки когда
        # и показывать в превью ещё нечего").
        widget = getattr(ctx, "widget", None)
        if widget is not None and widget.property("outlineAllowed") is False:
            return False
        return ButtonState.CHECKED in ctx.states

    def draw(self, ctx, tm) -> None:
        painter = ctx.painter
        if not isinstance(painter, QPainter):
            return
        width = outline_width(ctx.widget)
        inset = width / 2.0
        painter.save()
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.setPen(QPen(tm.get_color("accent"), width))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(
                rounded_rect_path(QRectF(ctx.rect).adjusted(inset, inset, -inset, -inset), ctx.corner_radii))
        finally:
            painter.restore()


class PreviewControls(QWidget):
    """Both bars, built from the catalog and driven by `set_state`."""

    commandRequested = Signal(object, object)      # PreviewCommand, value

    def __init__(self, parent: QWidget, *, pane: QWidget | None = None) -> None:
        super().__init__(parent)
        self._pane = pane if pane is not None else parent
        # The overlay spans the pane but only its two BARS may take the mouse: a widget mask (set in `_place`) is the
        # clip that keeps the picture's middle clickable. `WA_TransparentForMouseEvents` would make the bars and every
        # button in them dead (measured live 2026-11-25: the top tools and the transport ignored the pointer).
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self._state = PreviewState()
        self._buttons: dict[str, Button] = {}
        #: The focusable bar buttons in VISUAL order (top row then transport row). One ring row: Left/Right and
        #: Home/End walk this list, Enter/Space activate. Hidden (overflowed) buttons are filtered out at walk time.
        self._nav_buttons: list[Button] = []
        self._specs: dict[str, ActionSpec] = {spec.id: spec for spec in ACTIONS}
        self._hidden_top: list[ActionSpec] = []
        self._groups: dict[str, ButtonFamily] = {}
        #: The buttons that wear the checked ring; `set_state` gates it on `state.has_picture()`.
        self._outline_buttons: list[Button] = []
        #: The visual capsules: one SurfacePanel per group, with the specs it holds (hidden together when it empties).
        self._group_panels: dict[str, SurfacePanel] = {}
        self._group_specs: dict[str, tuple[str, ...]] = {}
        #: The region the bars were last shaped to. The mask and the bars' geometry are written ONLY when they change:
        #: a state pass happens 10x/second (and once per seek during a drag), and reshaping the overlay under the
        #: pointer on every pass is a window-system change in the middle of the gesture - the one thing a drag must
        #: not see. `_place` is still the only writer; it just says nothing when the answer is the same one.
        self._mask = QRegion()

        self.top_bar = self._make_bar()
        self.bottom_bar = self._make_bar()
        self.top_bar.setObjectName("preview_top_bar")
        self.bottom_bar.setObjectName("preview_bottom_bar")
        self._build_top()
        self._build_bottom()
        #: The pane's empty state for an unproduced moment (`position_unprocessed`): a plate over the picture that says
        #: so at any position, and leaves when the frames arrive. Parented to this overlay (the pane itself belongs to
        #: another lane); its rect joins the widget mask only while it is shown, so the picture's middle stays the
        #: pane's compare/pan everywhere else.
        self._unprocessed_shown = False
        self.unprocessed_note = self._make_unprocessed_note()
        self._build_shortcuts()

        # The glyph ink is a token, so a theme switch has to reach icons that were built once (the same pass the rail
        # does for its own SVG set).
        from sli_ui_toolkit.theme import ThemeManager

        ThemeManager.get_instance().theme_changed.connect(self._retint_glyphs)

        self._pane.installEventFilter(self)
        self.setGeometry(self._pane.rect())
        self.top_bar.show()
        self.bottom_bar.show()
        self.show()
        self.raise_()
        self._place()

    # -- construction -----------------------------------------------------------------------------

    def _retint_glyphs(self, *_args) -> None:
        """Re-paint every bar glyph in the current theme's ink (the icons are vectors, the colour is a token)."""
        for spec in ACTIONS:
            button = self._buttons.get(spec.id)
            if button is None:
                continue
            source = button.property("glyph_source")
            if source is None or source.isNull():
                continue
            button.setIcon(themed_glyph(source, glyph_ink(spec.id, parent)))
            button.update()

    def _make_bar(self) -> QWidget:
        bar = QWidget(self)
        bar.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        layout = QHBoxLayout(bar)
        scale_layout(layout, margins=(0, 0, 0, 0))
        layout.setSpacing(scaled_px(BAR_GAP))
        bar._row = layout                     # noqa: SLF001 - the row is this module's private detail
        return bar

    def _add_button(self, layout: QHBoxLayout, spec: ActionSpec) -> Button:
        button = self._prepare_button(spec, layout.parentWidget())
        layout.addWidget(button)
        return button

    def _prepare_button(self, spec: ActionSpec, parent: QWidget, *,
                        corner_radii: tuple[int, int, int, int] | None = None,
                        outline_when_checked: bool = False) -> Button:
        """Build + wire one catalog entry. The layout that hosts it is the caller's (a bar row or a group capsule).

        `corner_radii` nests the button into its capsule (design px, tl/tr/br/bl); `outline_when_checked` installs the
        state-gated accent ring the group's current member wears.
        """
        extra_layers = [CheckedOutlineLayer()] if outline_when_checked else None
        button = build_button(spec, parent=parent, corner_radii=corner_radii, extra_layers=extra_layers)
        # The bundled glyphs are white (the dark theme's look); the plate they sit on is a token, so the ink is one
        # too. The source is kept on the widget so a theme switch can re-tint without rebuilding the bar.
        source = spec.icon
        if source is not None and not source.isNull():
            button.setProperty("glyph_source", source)
            button.setIcon(themed_glyph(source, glyph_ink(spec.id, parent)))
        if outline_when_checked:
            # The ring follows the STATE, through one property the painter reads: `set_state` is its only writer.
            button.setProperty("outlineAllowed", False)
            self._outline_buttons.append(button)
            # The ring's weight is the toolkit's own `borderWidth` property (read by `outline_width`); 2 design px is
            # visible over the picture without turning the control into a plate.
            button.setProperty("borderWidth", float(scaled_px(2)))
        # StrongFocus, NOT NoFocus: a bar you can click but cannot Tab/arrow to is an island. The toolkit's Button
        # already carries FocusLayer, so the ring paints for keyboard focus only; the picture keeps its own chords
        # because the shortcuts in `_build_shortcuts` are WidgetShortcut on the pane (they fire when the PANE has
        # focus, not when a child button does).
        button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        button.setAccessibleDescription(
            "Preview control. Left/Right or Home/End move along the bar; Enter/Space activate; "
            "Up/Down leave the bar.")
        self._nav_buttons.append(button)
        button.installEventFilter(self)
        if spec.checkable:
            if spec.group:
                # The toolkit's Button is a QWidget, not a QAbstractButton, so a `QButtonGroup` cannot hold it. The
                # toolkit's own exclusive policy for standalone toggle buttons is `ButtonFamily.setExclusive(True)`
                # (the rank-pill idiom in BUTTON_API): checking one member unchecks the rest. The STATE is still the
                # source of truth (`set_state` re-applies `checked` every pass); the family is only widget exclusivity.
                family = self._groups.get(spec.group)
                if family is None:
                    family = ButtonFamily()
                    family.setExclusive(True)
                    self._groups[spec.group] = family
                family.addButton(button)
            button.toggled.connect(self._make_toggle_handler(spec))
        else:
            button.clicked.connect(lambda _=False, s=spec: self.commandRequested.emit(s.command, s.value))
        self._buttons[spec.id] = button
        return button

    def _add_group(self, layout: QHBoxLayout, name: str, spec_ids: tuple[str, ...], *,
                   corner_recipe: str = CORNER_NESTED, outline_checked: bool = False) -> SurfacePanel:
        """A group capsule: one toolkit surface behind ghost buttons - the backing the owner asked for.

        The group is ONE unit for the overflow too: a capsule with half its buttons in a menu and half on the bar is
        not a control a person can read. The corners come from `group_corner_radii`, so the shape of every member is
        decided once for the capsule (`corner_recipe`), not per index: `UNIFORM` is the mode row's identical pills,
        `NESTED` is the zoom row's one-outline capsule.

        The plate's padding is `CAPSULE_PAD` (one design point more than the gutter, owner 2026-11-28): the row's
        margins carry that value and the gutter between the buttons stays `GROUP_INSET`, so the plate widens by exactly
        one point on each side while the buttons keep their size and their distance. The top bar grew by the same point
        on each side (`TOP_HEIGHT`), so each plate is two design points wider AND two design points taller than before;
        at scale 1.0 it renders the full 3 design px of horizontal pad and what the 34-px bar leaves vertically around
        a 30-px button.
        """
        # The plate wears the STANDALONE surface button's own fill and stroke (the fullscreen button's variant), not the
        # flyout colour: the modes and the zoom row are the same kind of control as the button beside them, and the owner
        # read the difference as two visual languages in one bar (2026-11-26: "2 группы контролов сверху нужно перекрасить
        # подложку в стиль кнопки fullscreen"). The tokens are the toolkit's, so a theme change moves both together.
        panel = SurfacePanel(self.top_bar,
                             background_token="button.dialog.default.background",
                             border_token="button.dialog.default.border",
                             radius=scaled_px(GROUP_RADIUS))
        row = QHBoxLayout(panel)
        pad = scaled_px(CAPSULE_PAD)
        row.setContentsMargins(pad, pad, pad, pad)
        row.setSpacing(scaled_px(GROUP_INSET))
        for spec_id, radii in zip(spec_ids, group_corner_radii(len(spec_ids), corner_recipe)):
            row.addWidget(self._prepare_button(self._specs[spec_id], panel, corner_radii=radii,
                                               outline_when_checked=outline_checked))
        self._group_panels[name] = panel
        self._group_specs[name] = tuple(spec_ids)
        layout.addWidget(panel)
        return panel

    def _make_toggle_handler(self, spec: ActionSpec):
        def handle(checked: bool) -> None:
            if not checked:
                return
            self.commandRequested.emit(spec.command, spec.value)
        return handle

    def _make_unprocessed_note(self) -> SurfacePanel:
        """The "not processed yet" plate: a toolkit surface with one caption line, above the picture, inert to the mouse."""
        plate = SurfacePanel(self, background_token="dialog.background", border_token="dialog.border",
                             radius=scaled_px(6))
        plate.setObjectName("previewUnprocessedNote")
        plate.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        row = QHBoxLayout(plate)
        pad = scaled_px(CAPSULE_PAD)
        row.setContentsMargins(pad, scaled_px(2), pad, scaled_px(2))
        row.setSpacing(0)
        self.unprocessed_text = Text(UNPROCESSED_NOTE, variant="caption", color_token="label.text", parent=plate)
        self.unprocessed_text.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        row.addWidget(self.unprocessed_text)
        plate.setVisible(False)
        return plate

    def _build_top(self) -> None:
        layout = self.top_bar._row                   # noqa: SLF001
        layout.addStretch(1)
        self._add_group(layout, "view_mode", ("mode_single", "mode_sbs", "mode_split"),
                        corner_recipe=CORNER_UNIFORM, outline_checked=True)
        self._add_group(layout, "zoom", ("zoom_out", "zoom_fit", "zoom_one", "zoom_in"))

        # The overflow affordance for a narrow pane: the lowest-priority tools collapse here instead of shrinking.
        self.overflow_button = Button(text="\u2026", variant="surface", size=(scaled_px(30), scaled_px(30)),
                                      parent=self.top_bar)
        self.overflow_button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.overflow_button.setAccessibleDescription(
            "More preview tools. Left/Right or Home/End move along the bar; Enter/Space open; Up/Down leave.")
        self._nav_buttons.append(self.overflow_button)
        self.overflow_button.installEventFilter(self)
        self.overflow_button.setToolTip("More preview tools")
        self.overflow_button.clicked.connect(self._show_overflow_menu)
        self.overflow_button.setVisible(False)
        layout.addWidget(self.overflow_button)

    def _build_bottom(self) -> None:
        layout = self.bottom_bar._row                # noqa: SLF001
        self._add_button(layout, self._specs["step_back"])
        self._add_button(layout, self._specs["play"])
        self._add_button(layout, self._specs["step_forward"])

        self.time_text = Text(format_content_time(0.0), variant="caption", minimum_width=scaled_px(TIME_MIN_WIDTH))
        self.time_text.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        layout.addWidget(self.time_text, 0, Qt.AlignmentFlag.AlignVCenter)

        self.timeline = PreviewTimeline(self.bottom_bar)
        #: Named for the control surface: a strip is a custom-painted widget, so a probe can only reach it by name and
        #: a point (`click:preview_timeline@x,y`) - and a seek is exactly the gesture that must be provable live, not
        #: inferred from a screenshot (2026-11-25: an unnamed strip made "the press did nothing" indistinguishable
        #: from "the press never landed").
        self.timeline.setObjectName("preview_timeline")
        self.timeline.seekRequested.connect(self._on_seek_requested)
        layout.addWidget(self.timeline, 1)

    def _build_shortcuts(self) -> None:
        """The catalog's keyboard routes, on the pane itself - the transport's keyboard contract.

        `WidgetShortcut` (not `WidgetWithChildren`): the slider keeps its own arrow navigation, and the pane only
        answers when it has the focus, exactly as it did for the strip's presses.
        """
        # The map is a contract, so the pane states it where a screen reader and a live probe can read it.
        self._pane.setAccessibleDescription(
            "Preview. Space plays or pauses; Left/Right seek one second back or forward, Shift+Left/Right ten; "
            "comma and period step one frame; Home and End go to the ends; "
            "1, 2 and 3 choose single, side by side or split; plus and minus zoom, 0 fits, 9 is one to one; "
            "F11 toggles full screen.")
        self._shortcuts: list[QShortcut] = []
        for spec in ACTIONS:
            if not spec.shortcut:
                continue
            shortcut = QShortcut(QKeySequence(spec.shortcut), self._pane)
            shortcut.setContext(Qt.ShortcutContext.WidgetShortcut)
            shortcut.activated.connect(lambda s=spec: self.commandRequested.emit(s.command, s.value))
            self._shortcuts.append(shortcut)
        # The pane's own transport keys, beyond the catalog's one-route-per-button. They are `WidgetShortcut` on the
        # PANE, so they fire when the preview holds the keyboard and never while a text field elsewhere has it: typing
        # a path must not pause a playing preview.
        for keys, handler in (
            ("Left", lambda: self.seek_by(-self.SEEK_STEP)),
            ("Right", lambda: self.seek_by(self.SEEK_STEP)),
            ("Shift+Left", lambda: self.seek_by(-self.SEEK_JUMP)),
            ("Shift+Right", lambda: self.seek_by(self.SEEK_JUMP)),
            ("Home", self.seek_to_start),
            ("End", self.seek_to_end),
            # The unshifted key next to Backspace: on a US layout "+" is Shift+=, so a viewer who presses the key the
            # cap shows must get the same zoom as one who presses "=".
            ("=", lambda: self.commandRequested.emit(PreviewCommand.ZOOM_IN, None)),
            ("F11", lambda: self.commandRequested.emit(PreviewCommand.TOGGLE_FULLSCREEN, None)),
        ):
            shortcut = QShortcut(QKeySequence(keys), self._pane)
            shortcut.setContext(Qt.ShortcutContext.WidgetShortcut)
            shortcut.activated.connect(handler)
            self._shortcuts.append(shortcut)

    # -- geometry ---------------------------------------------------------------------------------

    def focus_chain(self) -> list[Button]:
        """The reachable bar buttons, in visual order (hidden overflow tools drop out)."""
        return [button for button in self._nav_buttons if button.isVisible() and button.isEnabled()]

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 - Qt spelling
        if event.type() == QEvent.Type.KeyPress and watched in self._nav_buttons:
            if self._bar_key(watched, event):
                return True
        if watched is self._pane and event.type() in (QEvent.Type.Resize, QEvent.Type.Show):
            self.setGeometry(QRect(0, 0, self._pane.width(), self._pane.height()))
            self._place()
        return super().eventFilter(watched, event)

    def _bar_key(self, button: Button, event) -> bool:
        """Left/Right/Home/End walk the bar; Up/Down and Enter/Space stay with the section and the Button.

        The toolkit owns Space/Return activation and the FocusLayer ring; this app owns only the horizontal row walk.
        At the ends the arrow is IGNORED - Tab and the navigation section are the documented exits, and the bar never
        becomes a dead end.
        """
        key = event.key()
        if key not in (Qt.Key.Key_Left, Qt.Key.Key_Right, Qt.Key.Key_Home, Qt.Key.Key_End):
            return False
        chain = self.focus_chain()
        if button not in chain:
            return False
        index = chain.index(button)
        if key == Qt.Key.Key_Home:
            target = chain[0]
        elif key == Qt.Key.Key_End:
            target = chain[-1]
        else:
            step = -1 if key == Qt.Key.Key_Left else 1
            target = chain[index + step] if 0 <= index + step < len(chain) else None
        if target is None:
            event.ignore()          # the row's edge yields to the section, as every arrow at an edge does
            return True
        target.setFocus(Qt.FocusReason.OtherFocusReason)
        event.accept()
        return True

    def _show_unprocessed(self, shown: bool) -> None:
        """Show or hide the "not processed yet" plate and re-shape the overlay's mask around it."""
        shown = bool(shown)
        note = getattr(self, "unprocessed_note", None)
        if note is None:
            return
        if shown != self._unprocessed_shown:
            self._unprocessed_shown = shown
            note.setVisible(shown)
            self._place()
        elif note.isVisible() != shown:
            note.setVisible(shown)

    def _place(self) -> None:
        width = max(0, self.width())
        height = max(0, self.height())
        margin = scaled_px(BAR_MARGIN)
        span = max(0, width - 2 * margin)
        self._apply_overflow(span)
        top_rect = QRect(margin, margin, span, scaled_px(TOP_HEIGHT))
        bottom = max(scaled_px(BOTTOM_HEIGHT), height - margin - scaled_px(BOTTOM_HEIGHT))
        bottom_rect = QRect(margin, bottom, span, scaled_px(BOTTOM_HEIGHT))
        # Only what actually changed is written (see `_mask`): the state pass runs ten times a second and once per
        # seek, and an unchanged layout written again is a pure churn - the bars' geometry and the overlay's mask are
        # window-system facts, not paint state.
        if top_rect != self.top_bar.geometry():
            self.top_bar.setGeometry(top_rect)
        if bottom_rect != self.bottom_bar.geometry():
            self.bottom_bar.setGeometry(bottom_rect)
        self.top_bar.raise_()
        self.bottom_bar.raise_()
        # The note sits in the picture's middle (it is only up while the pane's output does not exist); `_place` is the
        # only writer of its geometry, like the bars'.
        note_rect = QRect()
        note = getattr(self, "unprocessed_note", None)
        if note is not None:
            note.adjustSize()
            hint = note.size()
            note_rect = QRect(max(0, (width - hint.width()) // 2), max(0, (height - hint.height()) // 2),
                              hint.width(), hint.height())
            if note.geometry() != note_rect:
                note.setGeometry(note_rect)
            note.raise_()
        # Only the bars take the mouse; the rest of the overlay is a hole the pane's compare/pan sees through.
        mask = QRegion(top_rect) | QRegion(bottom_rect)
        if getattr(self, "_unprocessed_shown", False) and not note_rect.isEmpty():
            mask = mask | QRegion(note_rect)
        if mask == self._mask:
            return
        self._mask = mask
        self.setMask(mask)

    def _top_specs(self) -> list[ActionSpec]:
        return list(actions_for("top"))

    def _apply_overflow(self, available: int) -> None:
        """Collapse the lowest-priority tools into the "…" button when the row cannot hold them at this scale."""
        if available <= 0:
            return
        for spec in self._top_specs():
            self._buttons[spec.id].setVisible(visible_for(spec, self._state))
        for panel in self._group_panels.values():
            panel.setVisible(True)
        self._hidden_top = []
        needed = self.top_bar.sizeHint().width()
        if needed <= available:
            self.overflow_button.setVisible(False)
            return
        # Collapse by UNIT (a whole exclusive group moves together - half a mode row in a menu and half on the bar is
        # not a choice a person can read). Highest priority survives; zoom goes first, the modes last.
        units: dict[str, list[ActionSpec]] = {}
        for spec in self._top_specs():
            units.setdefault(spec.group or spec.id, []).append(spec)
        for _unit, specs in sorted(units.items(), key=lambda item: min(spec.priority for spec in item[1])):
            if needed <= available:
                break
            visible = [spec for spec in specs if not self._buttons[spec.id].isHidden()
                       and visible_for(spec, self._state)]
            if not visible:
                continue
            for spec in visible:
                self._buttons[spec.id].setVisible(False)
                self._hidden_top.append(spec)
            panel = self._group_panels.get(_unit)
            if panel is not None:
                panel.setVisible(False)     # the whole capsule went with its last visible button
            needed = self.top_bar.sizeHint().width()
        self.overflow_button.setVisible(bool(self._hidden_top))

    def _show_overflow_menu(self) -> None:
        """The collapsed tools, as a toolkit context menu anchored to the "…" button."""
        if not self._hidden_top:
            return
        from sli_ui_toolkit.widgets import entries_from_callbacks, popup_context_menu_for_anchor

        entries = []
        for spec in self._hidden_top:
            label = spec.text or spec.tip or spec.id
            entries.append((label, self._make_menu_handler(spec)))
        popup_context_menu_for_anchor(self.window(), self.overflow_button, entries_from_callbacks(entries))

    def _make_menu_handler(self, spec: ActionSpec):
        def handle() -> None:
            self.commandRequested.emit(spec.command, spec.value)
        return handle

    # -- the one state pass ------------------------------------------------------------------------

    def set_state(self, state: PreviewState) -> None:
        """Apply the state to every widget in ONE pass; signals blocked while `checked` is written."""
        self._state = state
        # The ring is a claim about the CURRENT mode; with nothing on the pane there is no mode to claim. One property
        # write per pass, read by `CheckedOutlineLayer.applies` (the painter's own gate).
        for outlined in self._outline_buttons:
            outlined.setProperty("outlineAllowed", bool(state.picture))
        for spec in ACTIONS:
            button = self._buttons.get(spec.id)
            if button is None:
                continue
            button.setVisible(visible_for(spec, state))
            button.setEnabled(enabled_for(spec, state))
            if spec.checkable:
                checked = checked_for(spec, state)
                blocked = button.blockSignals(True)
                try:
                    if button.isChecked() != checked:
                        button.setChecked(checked)
                finally:
                    button.blockSignals(blocked)
            if spec.icon_when is not None:
                glyph = spec.icon_when(state)
                if glyph is not None:
                    button.setIcon(themed_glyph(glyph, glyph_ink(spec.id, button.parentWidget())))

        self.time_text.setText(
            f"{format_content_time(state.playhead)} / {format_content_time(state.duration)}")
        self.timeline.set_state(state)
        # THE PANE'S EMPTY STATE AT AN UNPRODUCED MOMENT: nothing has been upscaled at this position, so the plate says
        # so instead of leaving the input's picture to read as the result. The same fact disables the transport: there
        # is no timeline of produced frames to play (the queue item whose job has written nothing).
        self._show_unprocessed(position_unprocessed(state))
        if output_missing(state):
            for spec_id in ("play", "step_back", "step_forward"):
                button = self._buttons.get(spec_id)
                if button is not None:
                    button.setEnabled(False)
        # Visibility changes above can widen the row; re-run the collapse so the bars keep their place in the pane.
        self._place()

    # -- transport ---------------------------------------------------------------------------------

    #: One arrow press moves this far; Shift moves ten times as far. Seconds, because the preview's clock is content
    #: time and the timeline reports it that way (`SEEK_TO` takes seconds).
    SEEK_STEP = 1.0
    SEEK_JUMP = 10.0

    def _playhead(self) -> float:
        """Where the viewer is: the frame on SCREEN when known, else the requested position."""
        state = self._state
        if state.played is not None:
            return float(state.played)
        return float(state.playhead)

    def seek_by(self, delta: float) -> None:
        """Move the view by `delta` seconds through the session, which is the only place a target is clamped."""
        target = max(0.0, self._playhead() + float(delta))
        if self._state.duration > 0.0:
            target = min(target, float(self._state.duration))
        self.commandRequested.emit(PreviewCommand.SEEK_TO, target)

    def seek_to_start(self) -> None:
        self.commandRequested.emit(PreviewCommand.SEEK_TO, 0.0)

    def seek_to_end(self) -> None:
        if self._state.duration > 0.0:
            self.commandRequested.emit(PreviewCommand.SEEK_TO, float(self._state.duration))

    def _on_seek_requested(self, seconds: float) -> None:
        self.commandRequested.emit(PreviewCommand.SEEK_TO, float(seconds))

    def button(self, spec_id: str) -> Button | None:
        """The widget behind an id (tests and the live proof read the real button, not a look-alike)."""
        return self._buttons.get(spec_id)

    def hidden_tools(self) -> list[str]:
        return [spec.id for spec in self._hidden_top]
