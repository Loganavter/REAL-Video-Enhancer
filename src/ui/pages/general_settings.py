"""Page `generalSettings` (QWidget), split out of the Designer-generated mainwindow.py.

Hand-maintained since 2026-11-23: the tree is the Designer's, the controls are the toolkit's. The Designer is no longer
a reference in this tree - the fixture, the splitter that emitted these pages and every "matches the Designer" gate
were removed - so this page answers to `tests/test_toolkit_native.py`: the toolkit's controls and type scale,
`layout.addStretch()` instead of a `QSpacerItem`, and no new `name_<N>` object name or wrapper `QWidget` beyond the
counts that gate records.
"""

from __future__ import annotations

import json
import os

from dataclasses import dataclass

from PySide6.QtCore import (QCoreApplication, QElapsedTimer, QEvent, QObject, QPointF, QRectF, QSettings,
    QSize, QStandardPaths, Qt, QTimer)
from PySide6.QtGui import QColor, QGuiApplication, QKeySequence, QPainterPath, QShortcut
from PySide6.QtWidgets import (QAbstractScrollArea, QApplication, QGridLayout, QHBoxLayout,
    QSizePolicy, QSpacerItem, QStyle, QVBoxLayout, QWidget)
import resources_rc  # noqa: F401 - registers the compiled Qt resources
# The page builds the toolkit's own controls: `Text` where the Designer had a `QLabel`, `CustomLineEdit` for a
# `QLineEdit`, `Button` for a `QPushButton`, `CheckBox` for a `QCheckBox`, `ComboBox` for a `QComboBox` and
# `DoubleSpinBox` for a `QDoubleSpinBox`. Nothing here needs a Qt-shaped compatibility adapter.
from sli_ui_toolkit.managers import scaled_px
from sli_ui_toolkit.widgets import RowsContent
from sli_ui_toolkit.widgets import (Button, ButtonRegion, ButtonRow, CheckBox, ComboBox, CustomLineEdit, DoubleSpinBox,
    OverlayScrollArea, ProgressBar, SurfacePanel, SurfaceScrollArea, Text)
from src.ui.layout.combo_policy import COMBO_HEIGHT_PX, apply_combo_height
from src.ui.layout.combo_policy import cap_combo_to_row
from src.ui.widgets.tile_preview import TilePreview
from ..text.typography import apply, apply_control_fonts, BODY_PT, CAPTION_PT, GROUP_TITLE_PT, label_px
from ..widgets.queue_table import (QueueRowMetrics, queue_row_colors, render_queue)
from ..render.render_jobs import fps_number, task_rate
from src.ui.pages.handles import GeneralSettingsHandles
from ..layout.scale_follower import ScaleFollower
from ..text import i18n
from ..theme.toolkit_boot import MONO_ROLE
from ..theme.toolkit_theme import BARE_VARIANT
from ..layout.layout_metrics import scale_layout
from ..theme.icons import themed_lazy

#: RVE's window QSS scrollbar (`QScrollBar:vertical{width:8}`). A scroll area that RESERVES a bar must reserve this,
#: not the toolkit's default 10: measured on these settings rows, the 2 px difference narrowed every row.
STOCK_SCROLLBAR_WIDTH = 8

#: The Designer's `QFrame` separator is a 3 px sunken line. The toolkit's `Divider` is a button-region spec, not a
#: widget, so the line is a token-painted panel of that height (`SEPARATOR_HEIGHT` in the layer this page dropped).
#: DESIGN px: a painted line still grows with the factor, or it turns into a hairline against a 45 px row.
SEPARATOR_HEIGHT = 3

#: Stage-card model labels yield their width to the combo: they elide down to the first three letters plus an
#: ellipsis (the card header already names the stage; the full label stays in the tooltip).
MODEL_LABEL_MIN_LETTERS = 3

#: Stage-card model combos reserve width for at most this many characters; longer model names elide inside the field
#: (the full name stays in the field tooltip and the combo stays bounded by the row cap).
MODEL_COMBO_MAX_CHARS = 20

#: The four states of the reuse selector, in combo index order. The item DATA is the statistic the settings
#: store and `build_command` use; "off" maps onto ("False", "mean_abs") and the other three onto "True" with
#: their statistic. Labels are catalogue keys translated in `retranslate()`.
REUSE_MODE_VALUES = ("off", "mean_abs", "coarse", "auto")
REUSE_MODE_LABELS = (
    "ui.process.general_settings.label_off",
    "ui.process.general_settings.label_reuse",
    "ui.process.general_settings.label_reuse_cel",
    "ui.process.general_settings.label_auto_calibrate",
)

#: The settings row's height in DESIGN px (measured 2026-11-24): the rows, the path fields, the combo boxes and the value
#: spin boxes all state this one row. It is the toolkit's combobox height (`COMBO_HEIGHT_PX`, the control's own
#: minimum) because the row must never be shorter than the tallest control it hosts: at 30 the six combos this page
#: capped to that row rendered 3 px below their own `minimumSizeHint` and read squashed (measured 2026-11-28). 33 at 1.0,
#: 50 at 1.5 and 66 at 2.0 come from `scaled_px()` at apply time, never from an import-time snapshot.
ROW_HEIGHT_PX = COMBO_HEIGHT_PX

#: A value spin box's width in DESIGN px; its height is `ROW_HEIGHT_PX` (the Designer's 75x30 field, in the row that
#: the toolkit's 33 px combobox now sets).
FIELD_WIDTH_PX = 75

#: The page body's gap and inset in DESIGN px: the Designer's 11 between rows and around the body.
PAGE_GAP_PX = 11

#: A settings section's inner inset in DESIGN px (the Designer's 9 around the interpolation/upscale groups).
SECTION_INSET_PX = 9

#: The upscale section's tighter design gap (the Designer's 6 between its two rows).
SECTION_GAP_PX = 6

#: The path fields' ONE design width ceiling. The Designer gave the input field 1000 and the output field 10000, so
#: above a 1000 px column the two inline pairs stated different width rules - measured 2026-12-05: a 1600 px window
#: left the input field 1000 px under its 1576 px pair while the output field spanned its own pair. Both fields now
#: state the same ceiling, so each spans exactly the pair above it at every width this app ships; the ceiling itself
#: only stops a five-digit-wide column from stretching a one-line path field.
PATH_FIELD_MAX_WIDTH_PX = 10000

#: The gutter inside an inline button pair, in DESIGN px. Both pairs state it through `scale_layout`, so the split is
#: the same at every factor: the input row used to pass a literal 4 while the output row left the toolkit's default 6,
#: which is the 1-2 px difference the user read as "different width logic" (2026-12-05).
INLINE_PAIR_GAP_PX = 6

#: The render-queue action icon's design px.
ACTION_ICON_PX = 32

#: The pane's nine rows, in the Designer's order. These are internal DATA keys (not the text on screen): every name
#: is painted from `i18n.translate(_INFO_LABEL_KEYS[key])` at build and retranslate time, and the VALUES are stored
#: beside them, so a language switch rebuilds the block from the data instead of rewriting painted lines.
INFO_LABELS = ("FPS:", "Resolution:", "Frame Count:", "Encoder:", "Container:", "Color Space:",
               "Pixel Format:", "Is HDR:", "Bit Depth:")

#: The semantic JSON-pack key each internal facts-row identifier is painted from.
_INFO_LABEL_KEYS = {
    "FPS:": "ui.process.general_settings.info_fps",
    "Resolution:": "ui.process.general_settings.info_resolution",
    "Frame Count:": "ui.process.general_settings.info_frame_count",
    "Encoder:": "ui.process.general_settings.info_encoder",
    "Container:": "ui.process.general_settings.info_container",
    "Color Space:": "ui.process.general_settings.info_color_space",
    "Pixel Format:": "ui.process.general_settings.info_pixel_format",
    "Is HDR:": "ui.process.general_settings.info_is_hdr",
    "Bit Depth:": "ui.process.general_settings.info_bit_depth",
}

#: The two facts the Encoder cell can report, named by the settings key each is read from. `encoder` is the row's
#: setting and is the truth while the app generates the command line; `encoder_command` is the command the user typed,
#: which is what EXECUTES once it exists (`src/ui/tabs/SettingsTab.py::publishEncoderSource`).
ENCODER_SOURCE_ROW = "encoder"
ENCODER_SOURCE_COMMAND = "encoder_command"

#: The pane's values are aligned digits that must not jitter while a run counts, so they keep one monospace face.
INFO_MONO_FAMILY = "Fira Mono Medium"

#: The pane's own DESIGN geometry (the chosen mockup, variant A). The column's WIDTH is the page's (never stated
#: here); these are only the insets the three blocks breathe with.
INFO_CARD_RADIUS_PX = 6
INFO_BLOCK_GAP_PX = 8
INFO_CARD_INSET_PX = 12
INFO_CELL_INSET_PX = 7
INFO_HAIRLINE_PX = 1
INFO_COLUMN_GAP_PX = 12
INFO_RUN_GAP_PX = 7
#: The horizontal rhythm INSIDE one row of the run card (counter line, transport line), and the gap between the
#: transport's own two buttons. Both are the numbers the card shipped with (the transport row's 10/6), stated here as
#: design lengths so a factor change re-resolves them instead of leaving them at 1.0.
INFO_RUN_ITEM_GAP_PX = 10
#: The gap between the fps label and its number inside the pill (design px).
INFO_FPS_LABEL_GAP_PX = 6
#: Digits the fps number's column always reserves: a render that climbs 9 -> 10 -> 100 must not move the plate.
INFO_FPS_DIGITS = 4
#: The widest the run card's fps number can be (capped at 99.9 and always one decimal); the plate reserves THIS.
INFO_FPS_RESERVE = "99.9"
INFO_ACTION_GAP_PX = 6
INFO_TAG_INSET_X_PX = 6
INFO_TAG_INSET_Y_PX = 3
INFO_PILL_RADIUS_PX = 9
INFO_BAR_HEIGHT_PX = 6

#: The compact Render Queue card: FOUR rows of toolkit Buttons (one per job), then a scrolling box. The rows' own
#: geometry lives in `src/ui/widgets/queue_table/` (thumbnail, title block, properties column, status, badge, menu) because
#: the row - and its narrow-width decision - is that module's; this page owns only how many rows the card shows and
#: what the empty card says. Four rows is the card's whole budget in the info column: the box is exactly
#: `INFO_QUEUE_ROWS * row_height` and the fifth row scrolls inside it.
INFO_QUEUE_ROWS = 4

def _catalogue_key(text: str) -> str:
    """Mark an English source string as a catalogue key (translated where the tooltip/text is built)."""
    return text


#: The card's two sentences, as semantic JSON-pack keys (translated at build/retranslate time, never stored translated).
INFO_QUEUE_EMPTY = "ui.process.general_settings.queue_empty"
#: Legacy English sentence kept as the public constant's compatibility alias; the call site uses the dotted key.
INFO_QUEUE_PIN_TOOLTIP = _catalogue_key("Open the Render Queue tab")
INFO_QUEUE_PIN_TOOLTIP_KEY = "ui.process.general_settings.tooltip_queue_pin"

#: The card's action is a normal text button ("all"), not a 16 px map-pin icon (measured 2026-12-01). Its height is the
#: app's shared control height (`ROW_HEIGHT_PX` == `COMBO_HEIGHT_PX`), and its width comes from its text via
#: `size=(0, ...)` - the same convention `addToRenderQueueButton` uses, so the label is never elided at any factor.
#: "all" is a catalogue KEY, not the painted word: the Russian locale states its own text for it.
INFO_QUEUE_PIN_LABEL = "ui.process.general_settings.button_all"

#: The frame-chain ribbon's own DESIGN geometry: a 16 px track band (centred node dot, active underline), a
#: 4 px gap to the three text rows. The gaps INSIDE a
#: stage (name->value 4, value->sub 2) are the stage Button's own row gap - one widget paints all three lines, so this
#: page cannot state them separately. `INFO_VALUE_GAP_PX` still exists because the queue card below reuses its 4 px.
INFO_TRACK_HEIGHT_PX = 16
INFO_TRACK_GAP_PX = 4
INFO_TRACK_DOT_RADIUS_PX = 4
INFO_TRACK_UNDERLINE_PX = 2
#: Reserved band below the text rows: gap above the active underline, then the bar, then padding to the cell bottom.
#: The underline sits inside this band instead of flush with the last text row and the cell edge (measured 2026-12-27).
INFO_TRACK_UNDERLINE_GAP_PX = 4
INFO_TRACK_UNDERLINE_BOTTOM_PAD_PX = 4
INFO_RIBBON_BUTTON_GAP_PX = 8
INFO_VALUE_GAP_PX = 4
INFO_RIBBON_STRIP_PAD_PX = 8
INFO_RIBBON_STRIP_GAP_PX = 0
INFO_RIBBON_STRIP_RADIUS_PX = 8
#: The hollow off ring: a control-hairline token, deliberately NOT `list_item.background.hover` (the two are the same
#: hex in the dark palette, which made the ring read as the hover plate).
INFO_STAGE_TRACK_TOKEN = "input.border.thin"

#: The narrowest a stage's TEXT may average before the ribbon reflows to another row, in DESIGN px. Measured offscreen
#: at factor 1.0 (the app's own fonts, `CAPTION_PT`): Interpolate 78, Decompress 86, Denoise 60, Deblur 52, Upscale 58
#: - 334 px of caption for five stages; 82 px is the average floor the card's shipped column grants one of five stages
#: once the strip padding is subtracted (`_ribbon_available_px`). The shares in
#: `INFO_STAGE_ORDER` are unequal by design and ride the stage widths, so the reflow floor stays a per-stage average.
INFO_STAGE_MIN_PX = 82

#: The stage cell's caption size in DESIGN px: `CAPTION_PT` is a point size (the toolkit `Text` path resolves it through
#: `label_px`), while `ButtonRow.size` is a pixel size. 10 pt -> 13 px at the design DPI, which is the size the three
#: Text labels painted at factor 1.0 before the cell became one Button.
INFO_STAGE_FONT_PX = label_px(CAPTION_PT)
#: The MINIMUM caption line boxes every stage cell reserves. A longer locale (ru: "Устранение размытия") wraps onto a
#: second line instead of eliding, and a short name leaves its second line blank; a narrow cell can need THREE or more
#: natural lines (`wrapped_line_count` is a floor, not a cap). All five cells share the height the tallest stage needs at
#: its real width, so the name never clips and the value rows stay aligned.
INFO_STAGE_NAME_RESERVE_LINES = 2

#: A ribbon band is ONE widget per stage: the stage's Button carries the WHOLE cell - its track band, its gap and its
#: three text rows - as REGIONS (`ButtonRegion.rect_fn`), so a band is the button row and the gutter between two bands
#: (`INFO_RIBBON_BAND_ROWS`). The old band was rail / rail gap / button / gutter (four grid rows) plus a separate
#: chevron COLUMN between two stages; all of it is inside the cell now (the track replaced the chevron columns).
INFO_RIBBON_TEXT_ROW = 0
INFO_RIBBON_GUTTER_ROW = 1
INFO_RIBBON_BAND_ROWS = 2

#: One stage's Button is TWO regions: `main` carries the three rows and the hover plate, `accent` carries the
#: stage's ring/dot and active underline. `main` is FIRST so the toolkit's `group=` fill belongs to it; `accent`
#: uses the documented `path_fn` exception to paint its own shapes inside the same hover group. Hover is mirrored
#: across both regions, so a pointer anywhere on the cell lights the same plate.
INFO_STAGE_MAIN_REGION = "main"
INFO_STAGE_ACCENT_REGION = "accent"
#: The hover group the regions share: one cell, one hover surface (`region_states` reports HOVERED on both).
INFO_STAGE_HOVER_GROUP = "stage"
#: The DESIGN gap between two ribbon bands: a stage stacked under another needs to read as its own row, not as a
#: fourth line of the one above.
INFO_ROW_GAP_PX = 10

#: The five stages in the order the renderer runs them, each with the share of the ribbon's width it takes. The upscale
#: stage carries the longest value (a model name plus its scale), so it keeps room for a name that elides by design.
#: The names are internal identifiers (`_STAGE_LABEL_KEYS` maps each to its semantic pack key), never painted text.
#: (stage key, column share). The shares follow the LABEL width, not the stage's importance: they are measured, not
#: guessed. At factor 1.0 the captions measure Interpolate 78, Decompress 86, Denoise 60, Deblur 52 and Upscale 58
#: (plus a model file name, which elides by design); the 13/14/10/9/12 shares keep every caption whole on the shipped
#: column and let a reflowed band keep its labels when the strip splits into 4+1 or 3+2.
INFO_STAGE_ORDER = (("Interpolate", 13), ("Decompress", 14), ("Denoise", 10), ("Deblur", 9), ("Upscale", 12))

#: Internal stage identifiers -> their semantic JSON-pack label keys.
_STAGE_LABEL_KEYS = {
    "Interpolate": "ui.process.general_settings.label_interpolate",
    "Decompress": "ui.process.general_settings.label_decompress",
    "Denoise": "ui.process.general_settings.label_denoise",
    "Deblur": "ui.process.general_settings.label_deblur",
    "Upscale": "ui.process.general_settings.label_upscale",
}

#: Internal run-state words -> their semantic JSON-pack keys.
_RUN_STATE_KEYS = {
    "Idle": "ui.process.general_settings.state_idle",
    "Preparing": "ui.process.general_settings.state_preparing",
    "Building engine…": "ui.process.general_settings.state_building_engine",
    "Rendering": "ui.process.general_settings.state_rendering",
    "Finalising": "ui.process.general_settings.state_finalising",
    "Paused": "ui.process.general_settings.state_paused",
    "Failed": "ui.process.general_settings.state_failed",
    "Not yet started": "ui.process.general_settings.state_not_yet_started",
}

#: The ribbon's stage key -> the deck's tile id: the one seam between the two catalogues, stated as data. The keys are
#: catalogue KEYS (never a painted, translated label) and the ids are the `TileDeck` ones the page builds in
#: `_deck_stages`/`STAGE_ACCENTS`/`TILE_PREVIEW_EFFECTS`; a cell click opens the card of ITS stage through this map, so
#: a language switch can never retarget a click and no label is parsed ((measured 2026-12-04)
#: open that stage's card).
INFO_STAGE_TILE_IDS = {
    "Interpolate": "interpolate",
    "Decompress": "decompress",
    "Denoise": "denoise",
    "Deblur": "deblur",
    "Upscale": "upscale",
}

def _deck_trace_enabled() -> bool:
    """Is the deck's diagnostic trace wanted?

    The trace (one `deck-open`/`-settled`/`-closed` line per gesture, carrying the card's box, the alpha ramp, the
    per-tick record and the whole tick journal) exists for a live measurement of the deck's motion: whoever reads a
    recording can join its frames to these ticks by the machine-wide monotonic clock. The probe that used to do that
    join (`harness/scripts/deck_motion_probe.py`, with its 12 reference frames under `harness/fixtures/`) was removed
    on 2026-12-08 - it cited no record, page, verdict or test - so the trace has no consumer in the tree today and
    stays self-describing for the next one. It is OFF unless the host says so explicitly with `RVE_DECK_TRACE=1` - the
    control channel does NOT switch it on by itself any more: measured 2026-12-07 (twice), a run with the channel
    available wrote wall-sized `deck-open ... ticklog=[...]` lines into `log.txt`. `boot_live.sh` sets the variable;
    nothing else does.
    """
    flag = os.environ.get("RVE_DECK_TRACE")
    if flag is None:
        return False
    return flag.strip().lower() not in ("", "0", "false", "no", "off")


#: The map read backwards: deck tile id -> ribbon stage key (the deck's signals name tiles, the page's stages are keyed
#: by the catalogue key). Derived once from the map above, so the two directions cannot drift.
INFO_TILE_STAGE_KEYS = {tile_id: key for key, tile_id in INFO_STAGE_TILE_IDS.items()}

#: The palette tokens a stage cell's hover plate is resolved from, in order: the wash this page's own list rows use,
#: then the dialog control's plate. Resolved per pointer entry, never cached (`_token_color`), so a theme switch cannot
#: leave a stale QColor on the next hover.
INFO_STAGE_HOVER_TOKENS = ("list_item.background.hover", "button.dialog.default.background")

#: The ribbon footer's one fact (measured 2026-12-01): the preset and reuse switches stay on the settings rows, but their
#: duplicated summary is gone from the footer. The key is a catalogue entry, like the stage names.

#: A model file name is a fact, not a prose line: a long filename would paint a wall of text in a hover tooltip. Cap the
#: name at this many characters (48) with an ellipsis; the full name is still the one in the combo and the render command.
INFO_STAGE_TOOLTIP_MODEL_CHARS = 48

#: The preset VALUES the render reads, mapped to the catalogue key the General tab's combo paints. A hover states the
#: word the user selected ("Fast"), never the raw `--quality_preset` token; an unknown value states nothing at all
#: rather than guessing a default. The map is the display half of `SettingsTab.QUALITY_PRESET_LABELS` (which maps the
#: other way, from the combo's label to the stored value).
INFO_PRESET_LABELS = {
    "best": "ui.process.general_settings.label_best_quality",
    "fast": "ui.process.general_settings.label_fast",
}

#: Qt's spin-box text alignment (`QAbstractSpinBox().alignment()` is AlignLeft|AlignVCenter); the toolkit field
#: defaults to centre, which would move every value to the middle of its box.
SPIN_ALIGNMENT = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter

#: The deck's faces carry one procedural preview each. The app calls the second stage "Decompress" while
#: `TilePreview` calls that picture "compression" (the 8x8 before/after wipe); this map is the seam between
#: the two catalogues. It is data, not a second copy of the stage state.
#: The mockup's per-stage accents shared with the queue row (see `src/ui/theme/stage_accents.py`); the strings are
#: turned into QColor inside `build()` / paint - a QColor built at import is what the toolkit's theme-read-at-build
#: gate forbids.
from ..theme.stage_accents import STAGE_ACCENTS  # noqa: E402
TILE_PREVIEW_EFFECTS = {
    "interpolate": "interpolation",
    "decompress": "compression",
    "denoise": "denoise",
    "deblur": "deblur",
    "upscale": "upscale",
}
#: ONE page-owned clock at ~30 fps (plan-tile-deck-motion, P2). Neither a face nor a header preview
#: creates a timer of its own; the deck owns their geometry, the page owns their phase.
PREVIEW_INTERVAL_MS = 33


def _kde_animation_factor() -> float | None:
    """`[KDE] AnimationDurationFactor` from kdeglobals, or None when the desktop does not state one.

    Plan-tile-deck-motion §3.10: on Linux the portable Qt hint is not wired to the desktop's motion knob,
    so the KDE factor is the third spelling of "the user asked for no animation". 0 means instant.
    """
    path = QStandardPaths.locate(QStandardPaths.StandardLocation.ConfigLocation, "kdeglobals",
                                 QStandardPaths.LocateOption.LocateFile)
    if not path:
        return None
    try:
        value = QSettings(path, QSettings.Format.IniFormat).value("KDE/AnimationDurationFactor")
        return float(value) if value is not None else None
    except (TypeError, ValueError, OSError):
        return None


def reduced_motion(*, preference=None, duration_hint=None, kde_factor=None) -> bool:
    """True when ANY of Qt's motion preference, the style's duration hint or the KDE factor says "no motion".

    The parameters are the seams the tests drive; with none supplied the values are read from the live
    application. The deck ALREADY settles in one pass when `SH_Widget_Animation_Duration == 0`
    (verified by `test_zero_duration_hint_settles_the_deck_without_our_help`), so the page does not
    duplicate that gate on the deck - it only uses this answer for the previews' `set_still` and to carry
    the preference the deck cannot see into `set_animated`.
    """
    if preference is None:
        hints = QGuiApplication.styleHints()
        accessibility = getattr(hints, "accessibility", None)
        # THE API IS NEWER THAN THIS APP'S RUNTIME. `motionPreference()` landed in Qt 6.12; the app runs on a
        # PySide6 6.8 venv (measured: `hasattr(QtCore.Qt, "MotionPreference") is False` there), and reaching for
        # `Qt.MotionPreference` on it CRASHED THE APP AT STARTUP - caught by the live proof, invisible to the
        # offscreen tests, which run on the system 6.12 interpreter. Every attribute of this chain is guarded;
        # on an older runtime the style hint and the KDE factor below are the only sources, which is correct.
        if accessibility is not None:
            reader = getattr(accessibility(), "motionPreference", None)
            if callable(reader):
                try:
                    preference = reader()
                except Exception:  # pragma: no cover - a platform plugin that cannot answer
                    preference = None
    preferences = getattr(Qt, "MotionPreference", None)
    reduced = getattr(preferences, "ReducedMotion", None) if preferences is not None else None
    if reduced is not None and preference == reduced:
        return True
    if duration_hint is None:
        try:
            duration_hint = QApplication.style().styleHint(QStyle.StyleHint.SH_Widget_Animation_Duration)
        except Exception:  # pragma: no cover - no QApplication yet, or a style that cannot answer
            duration_hint = None
    if duration_hint == 0:
        return True
    if kde_factor is None:
        kde_factor = _kde_animation_factor()
    return kde_factor is not None and kde_factor <= 0


class _DeckWiringRelay(QObject):
    """Page-side Qt hooks for the deck: ONLY the one preview clock's show/hide lifecycle.

    `GeneralSettingsPage` is a plain Python object, so a bound method connected to a Qt event would outlive
    the widgets it drives. A QObject PARENTED to the page root gets Qt's automatic disconnect, the same
    shape `_ThemeRepaintRelay` and `_RibbonReflowFilter` already use here. The deck now parents and places
    both pictures itself, so there is no tile Resize hook left in this page.
    """

    def __init__(self, page: "GeneralSettingsPage") -> None:
        super().__init__(page.generalSettings)
        self._page = page

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 - Qt API
        if watched is self._page.generalSettings:
            if event.type() == QEvent.Type.Show:
                self._page._start_preview_clock()
            elif event.type() == QEvent.Type.Hide:
                self._page._stop_preview_clock()
        return False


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


def _as_int(text: str) -> int:
    """``text`` as a frame count, or 0 when it is not one (the pane never trusts a formatted string to be a number)."""
    try:
        return max(0, int(float(str(text).strip())))
    except (TypeError, ValueError):
        return 0


@dataclass(frozen=True)
class PipelineStage:
    """One stage of the configured pipeline, as the ribbon states it.

    `key` is the catalogue key the name is painted from (`"Interpolate"`, `"Upscale"`, ... - the same words the General
    tab's rows use). `model` is the model the user selected - the text the combo shows, which
    `getCurrentRenderOptions` maps through `getModels` to the file the backend is handed - and `factor` is the
    multiplier the render applies (interpolation times, the requested upscale scale). Both stay empty/``None`` when the
    stage does not run, so a stage that was switched off cannot leave its old parameter on screen.
    """

    key: str
    enabled: bool = False
    model: str = ""
    factor: int | None = None
    #: The model's OWN scale factor (the table's declared one), when the stage has a model. The upscale cell paints the
    #: requested `factor`; a hover states both only when they differ, because `Scale` OVERRIDES the output size instead
    #: of multiplying the model (`RenderVideo` resizes the frame to `input x factor` after the model's own pass).
    native: int | None = None


@dataclass(frozen=True)
class PipelineFacts:
    """The configured pipeline: the stages in render order, then the settings-backed footer facts.

    Frozen and comparable on purpose - `ProcessTab` holds the last facts it handed over and only repaints the pane when
    this value changes, so the 100 ms tick costs one tuple compare on an idle second. Every field is a fact the render
    command actually reads: a stage's switch and parameter, `render_options.backend`, `settings['quality_preset']`,
    `settings['temporal_reuse']` and `settings['temporal_reuse_statistic']`.
    """

    stages: tuple[PipelineStage, ...] = ()
    backend: str = ""
    preset: str = ""
    #: `reuse`/`by_cel` are a DISPLAY of the stored pair for the ribbon's hover. They are not the gate:
    #: nothing is enabled, disabled or executed from them - the render obeys `src/ui/render/render_command.py`,
    #: and the four-state selector maps onto that pair in `SettingsTab`.
    reuse: bool = False
    by_cel: bool = False
    #: The interpolate stage's own switches. They live on two tabs (SloMo on General, Ensemble and Dynamic scaled flow
    #: on Advanced) and the ribbon has no room for any of them, so they are facts a hover can state and the cell cannot.
    slomo: bool = False
    ensemble: bool = False
    dynamic_flow: bool = False

    @classmethod
    def from_render_options(cls, options, tables=(), settings=None):
        """The QUEUED plan, as the ribbon states it: the `RenderOptions` the backend command is built from.

        The live widgets are the draft for the NEXT queue item; an item already in the queue is a snapshot. The ribbon
        must read the selected item's plan, or "what the render will do" is read off a checkbox that was changed after
        the item was added (live finding 2026-12-14: Denoise ON in the ribbon, "Upscale 2x" in the queued item).
        """
        import os as _os

        def label(file: str | None) -> str:
            if not file:
                return ""
            base = _os.path.basename(str(file))
            for table in tables:
                for name, entry in (table or {}).items():
                    files = entry if isinstance(entry, (tuple, list)) else (entry,)
                    if any(_os.path.basename(str(f)) == base for f in files):
                        return str(name)
            return base

        stages = (
            PipelineStage("Interpolate", bool(options.interpolateModelFile),
                          label(options.interpolateModelFile), options.interpolateTimes),
            PipelineStage("Decompress", bool(options.decompressModelFile),
                          label(options.decompressModelFile)),
            PipelineStage("Denoise", bool(options.denoiseModelFile), label(options.denoiseModelFile)),
            PipelineStage("Deblur", bool(options.deblurModelFile), label(options.deblurModelFile)),
            PipelineStage("Upscale", bool(options.upscaleModelFile),
                          label(options.upscaleModelFile), options.overrideUpscaleScale,
                          options.modelScale),
        )
        stored = getattr(settings, "settings", {}) or {}
        allowed = getattr(settings, "allowedSettings", {}) or {}
        preset = str(stored.get("quality_preset", "best"))
        if preset not in allowed.get("quality_preset", (preset,)):
            preset = "best"
        reuse = str(stored.get("temporal_reuse", "True")) != "False"
        by_cel = reuse and str(stored.get("temporal_reuse_statistic", "auto")) == "coarse"
        return cls(
            stages=stages,
            backend=str(options.backend or "").split(" ")[0].strip().lower(),
            preset=preset,
            reuse=reuse,
            by_cel=by_cel,
            slomo=bool(getattr(options, "sloMoMode", False)),
            ensemble=bool(getattr(options, "ensemble", False)),
            dynamic_flow=bool(getattr(options, "dynamicScaleOpticalFlow",
                                      getattr(options, "dyanmicScaleOpticalFlow", False))),
        )


def ribbon_columns_for(available: int, minimum: int, arrow: int, stages: int) -> int:
    """How many stages fit side by side in ``available`` px at ``minimum`` per stage - the ribbon's reflow decision.

    ``n`` stages cost ``n * minimum + (n - 1) * arrow`` (a chevron BETWEEN two stages), so the answer is
    ``(available + arrow) // (minimum + arrow)``, clamped to ``[1, stages]``. Pure arithmetic on purpose: the splitter
    calls it on every pixel of a drag, and a decision that needs a widget measured would make the drag the expensive
    part. An unresolved width (0 - the first layout pass) answers the shipped one-row design.

    This page passes ``arrow=0`` and ``minimum = INFO_STAGE_MIN_PX``: the stage cells sit side by side on the
    neutral track with no chevron column between them, so the cell cost is its text floor plus the inter-button gap.
    """
    if stages <= 0:
        return 1
    if available <= 0:
        return stages
    per_row = (available + max(0, arrow)) // (max(1, minimum) + max(0, arrow))
    return max(1, min(stages, per_row))


def ribbon_row_spans(count: int, slots: int) -> tuple[tuple[int, int], ...]:
    """The grid columns each of ``count`` stages spans on ONE ribbon row, flush at both edges.

    The grid has one stage slot per stage on its widest row (``slots``) and one column per slot: a stage IS one widget
    now (track band and rows are its regions), so no extra chevron column sits between two slots. A row that
    holds fewer stages than the grid has slots lets every stage keep one slot and hands the leftover to the TAIL stage,
    so the row starts flush at column 0 and ends flush on the ribbon's right edge. Only the short last band is ever
    shorter than ``slots`` (the rows above it are full), and the tail is the stage that carries a model name in its
    value - the one that wants the leftover.
    """
    count = max(1, min(count, slots))
    sizes = [1] * count
    sizes[-1] = slots - (count - 1)
    spans = []
    first_slot = 0
    for size in sizes:
        spans.append((first_slot, first_slot + size - 1))
        first_slot += size
    return tuple(spans)


def stage_track_height_px() -> int:
    """The height of the band above the stage rows: the centred dot and the active underline live here."""
    return max(1, scaled_px(INFO_TRACK_HEIGHT_PX))


def stage_accent_rect(rect: QRectF) -> QRectF:
    """The accent region's own rect: the whole cell, so the hover group's united fill covers every pixel.

    The painted shapes are the explicit `path_fn` path (`stage_accent_path`), not this rectangle: the toolkit fills a
    region that declares a path with that path, and hit-testing uses the same path. The full-cell rect here is what
    the group's united fill (the page's hover plate) reads from the first member.
    """
    return QRectF(rect)

def stage_underline_band_height_px() -> int:
    """The height reserved below the text rows for the underline gap, bar and bottom padding."""
    return (max(0, scaled_px(INFO_TRACK_UNDERLINE_GAP_PX))
            + max(1, scaled_px(INFO_TRACK_UNDERLINE_PX))
            + max(0, scaled_px(INFO_TRACK_UNDERLINE_BOTTOM_PAD_PX)))


def stage_underline_rect(rect: QRectF) -> QRectF:
    """The active stage's underline inside its reserved bottom band in the cell's own coordinates."""
    bar_h = max(1, scaled_px(INFO_TRACK_UNDERLINE_PX))
    inset = max(2, scaled_px(6))
    bottom_pad = max(0, scaled_px(INFO_TRACK_UNDERLINE_BOTTOM_PAD_PX))
    y = rect.bottom() - bottom_pad - bar_h
    width = max(0.0, rect.width() - inset)
    return QRectF(rect.left() + inset / 2.0, y, width, float(bar_h))


def stage_accent_path(enabled: bool):
    """The stage's own track mark, centred on its button: a hollow neutral ring when off, a filled accent dot and
    accent underline when the stage runs. There is no connecting line across the ribbon any more - only these dots.
    """
    def path_fn(rect: QRectF) -> QPainterPath:
        path = QPainterPath()
        band = float(stage_track_height_px())
        center_y = rect.top() + band / 2.0
        radius = max(1.5, float(scaled_px(INFO_TRACK_DOT_RADIUS_PX)))
        dot_x = rect.center().x()
        if not enabled:
            path.setFillRule(Qt.FillRule.OddEvenFill)
            path.addEllipse(QPointF(dot_x, center_y), radius, radius)
            inner = max(1.0, radius * 0.58)
            path.addEllipse(QPointF(dot_x, center_y), inner, inner)
            return path
        path.setFillRule(Qt.FillRule.WindingFill)
        path.addEllipse(QPointF(dot_x, center_y), radius, radius)
        underline = stage_underline_rect(rect)
        if underline.width() > 0.0:
            path.addRoundedRect(underline, underline.height() / 2.0, underline.height() / 2.0)
        return path
    return path_fn
def stage_main_rect(rect: QRectF) -> QRectF:
    """Below the track band and its gap, above the reserved underline band: the plate and the three text rows."""
    top = rect.top() + stage_track_height_px() + max(0, scaled_px(INFO_TRACK_GAP_PX))
    bottom = rect.bottom() - stage_underline_band_height_px()
    return QRectF(rect.left(), top, max(0.0, rect.width()),
                  max(0.0, bottom - top))


class _ThemeRepaintRelay(QObject):
    """Repaint the stage rows when the palette moves, and die with the page's widget.

    `GeneralSettingsPage` is a plain Python object, so a bound method connected to the process-wide
    `ThemeManager.theme_changed` would outlive the C++ widgets it paints in: a later theme switch would call
    `setRows` on a deleted button. A small QObject PARENTED to the page widget gets the automatic disconnect Qt gives a
    receiver that is destroyed, which is the same shape `_RibbonReflowFilter` uses for the card's Resize.
    """

    def __init__(self, page: "GeneralSettingsPage") -> None:
        super().__init__(page.generalSettings)
        self._page = page

    def refresh(self) -> None:
        self._page._on_theme_changed()


class _RibbonReflowFilter(QObject):
    """Re-arrange the ribbon when the CARD it lives in changes width.

    The card is the ribbon's width source, and its own Resize is the ONE trigger: the ribbon is a grid inside it, so a
    card that got a new box can paint in it and a card that did not, cannot. `ScaleFollower` covers the interface
    factor; a splitter drag or a window resize changes the card's width without one, and lands here.

    What used to be here and is not any more: a pin flag (`_ribbon_pinned`) and an ancestor-chain read
    (`_ribbon_effective_width`) that took the smallest width from the host up through the page, because the pinned-size
    splitter gesture kept the tab host at its press box while the column narrowed. Nothing pins a strip any more, so
    the card's Resize carries the truth and a chain could only add a second, disagreeing answer.
    """

    def __init__(self, page: "GeneralSettingsPage") -> None:
        super().__init__(page.generalSettings)
        self._page = page

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 - Qt API
        if event.type() in (QEvent.Type.Resize, QEvent.Type.Show):
            width = watched.width()
            if width > 0:
                self._page._ribbon_width_known = True
            self._page._reflow_ribbon(width)
        return False


class _CustomModelRowFilter(QObject):
    """Re-wrap the custom-model pair when the page changes width.

    The pair is two captions that must stay unclipped; whether they fit one line is a question about the width they are
    given, so the page's own Resize is the trigger - the same shape `_RibbonReflowFilter` uses for the ribbon, and the
    page root is the one watcher that already resizes with a splitter drag or a window resize. The OTHER width change -
    the upscale card opening - arrives through `_deck_opened`, which measures once the deck has settled. ONE object,
    parented to the page widget, so Qt disconnects it when the page goes.
    """

    def __init__(self, page: "GeneralSettingsPage") -> None:
        super().__init__(page.generalSettings)
        self._page = page

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 - Qt API
        if event.type() in (QEvent.Type.Resize, QEvent.Type.Show):
            self._page._reflow_custom_model_row()
        return False


class _RibbonStageHoverFilter(QObject):
    """The pointer plate of ONE stage cell, and nothing outside it.

    `bare` is the right variant for these cells - it paints no fill in any state, which is what stopped the toolkit's
    ghost washing a plate over all five at once (2026-12-02) - but a cell still has to answer the pointer (owner,
    2026-12-04: *"нужно у этих 5ти кнопко вернуть ховер"*). So the wash is stated by the page instead of a variant:
    Enter paints this cell's `main` region (the group's fill is the united cell rect, so the track band comes with
    it), Leave restores the exact colour the region carried before the pointer arrived.

    ONE object per cell, parented to the page widget like `_ThemeRepaintRelay`/`_RibbonReflowFilter`, so Qt
    disconnects it when the page goes. It is built once with the cell - never per repaint, never per event.
    """

    def __init__(self, page: "GeneralSettingsPage", stage_key: str) -> None:
        super().__init__(page.generalSettings)
        self._page = page
        self._stage_key = stage_key

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 - Qt API
        kind = event.type()
        if kind == QEvent.Type.Enter:
            self._page._set_stage_hovered(self._stage_key, True)
        elif kind == QEvent.Type.Leave:
            self._page._set_stage_hovered(self._stage_key, False)
        return False


class GeneralSettingsPage:
    """`generalSettings` - placed by its parent with `addTab`."""

    page_id = "generalSettings"

    #: The user-owned command line the pane must report instead of the Encoder row's setting ("" = the row is the
    #: fact). Declared at class level so a pane that has not rendered anything yet answers `encoder_source()` sanely.
    _encoder_command = ""
    #: The language the pane was last painted in: a late `set_encoder_command` re-renders in the SAME one instead of
    #: guessing from the app's current language (they differ for the moment a language switch is in flight).
    _info_language: str | None = None
    #: Proc page's build hands this page the SAME opt-in logger, so ribbon lines share the gesture's step counter.
    #: None (the standalone-page default) makes the site a single boolean check with no clock or file work.
    _split_profile = None

    def __init__(self, *, run_card: QWidget | None = None) -> None:
        """`run_card` is the plate the run's three lines are painted in, when its host owns that plate.

        The page owns the card's CONTENT - its numbers, its texts and its bar; `_render_run_status` is the one writer of
        all of them. The host owns the plate and where it stands: `ProcPagePage` hands its transport plate
        (`widget_13`, at the column's bottom) in because play/kill must stay pressable with no clip loaded and on every
        settings tab, and a card built inside `infoFilled` would vanish with both ((measured 2026-12-02)
        the transport are ONE card). A page built without a host (the standalone-page tests, a page whose host has no
        transport) creates the same card itself and appends it to the pane, so the two shapes never disagree about what
        the card contains.
        """
        self._run_card_host = run_card
        # The deck's page-side state: one clock for BOTH preview lists (a face per tile and the header
        # picture of the open stage), the "On" captions that retranslate restates, and the tile that
        # opened the current panel. The deck paints the header name itself, so there is no panel heading.
        self._tile_previews: dict[str, TilePreview] = {}
        self._header_previews: dict[str, TilePreview] = {}
        self._deck_on_labels: dict[str, Text] = {}
        self._deck_escape: list[QShortcut] = []
        self._deck_opener: QWidget | None = None
        self._deck_motion_disabled = False

    def build(self):
        """Build the widget tree and return the page root."""
        sizePolicy2 = QSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        sizePolicy2.setHorizontalStretch(0)
        sizePolicy2.setVerticalStretch(0)
        sizePolicy3 = QSizePolicy(QSizePolicy.Policy.MinimumExpanding, QSizePolicy.Policy.Expanding)
        sizePolicy3.setHorizontalStretch(0)
        sizePolicy3.setVerticalStretch(0)
        sizePolicy5 = QSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Minimum)
        sizePolicy5.setHorizontalStretch(0)
        sizePolicy5.setVerticalStretch(0)
        # splitter: skipped 'sizePolicy2.setHeightForWidth(self.label.sizePolicy().hasHeightForWidth())' (['label'] live outside this page)
        # splitter: skipped 'sizePolicy3.setHeightForWidth(self.processInfoContainer.sizePolicy().hasHeightForWidth())' (['processInfoContainer'] live outside this page)
        # splitter: skipped 'sizePolicy5.setHeightForWidth(self.processContainer.sizePolicy().hasHeightForWidth())' (['processContainer'] live outside this page)
        # splitter: skipped 'sizePolicy3.setHeightForWidth(self.processSettingsContainer.sizePolicy().hasHeightForWidth())' (['processSettingsContainer'] live outside this page)
        # splitter: skipped 'sizePolicy2.setHeightForWidth(self.widget_34.sizePolicy().hasHeightForWidth())' (['widget_34'] live outside this page)
        # splitter: skipped 'sizePolicy5.setHeightForWidth(self.OutputFilesListWidget.sizePolicy().hasHeightForWidth())' (['OutputFilesListWidget'] live outside this page)
        # splitter: skipped 'sizePolicy3.setHeightForWidth(self.advancedSettings.sizePolicy().hasHeightForWidth())' (['advancedSettings'] live outside this page)
        # splitter: skipped 'sizePolicy3.setHeightForWidth(self.scrollArea_5.sizePolicy().hasHeightForWidth())' (['scrollArea_5'] live outside this page)
        # splitter: skipped 'sizePolicy2.setHeightForWidth(self.scrollAreaWidgetContents_5.sizePolicy().hasHeightForWidth())' (['scrollAreaWidgetContents_5'] live outside this page)
        # splitter: skipped 'sizePolicy2.setHeightForWidth(self.generalContainer.sizePolicy().hasHeightForWidth())' (['generalContainer'] live outside this page)
        # splitter: skipped 'sizePolicy2.setHeightForWidth(self.upscaleContainer.sizePolicy().hasHeightForWidth())' (['upscaleContainer'] live outside this page)
        # splitter: skipped 'sizePolicy2.setHeightForWidth(self.interpolateContainer_2.sizePolicy().hasHeightForWidth())' (['interpolateContainer_2'] live outside this page)
        # splitter: skipped 'sizePolicy5.setHeightForWidth(self.uninstallAppBtn.sizePolicy().hasHeightForWidth())' (['uninstallAppBtn'] live outside this page)
        # splitter: skipped 'sizePolicy5.setHeightForWidth(self.downloadRecommendedBtn.sizePolicy().hasHeightForWidth())' (['downloadRecommendedBtn'] live outside this page)
        # splitter: skipped 'sizePolicy5.setHeightForWidth(self.downloadNCNNBtn.sizePolicy().hasHeightForWidth())' (['downloadNCNNBtn'] live outside this page)
        # splitter: skipped 'sizePolicy5.setHeightForWidth(self.uninstallNCNNBtn.sizePolicy().hasHeightForWidth())' (['uninstallNCNNBtn'] live outside this page)
        # splitter: skipped 'sizePolicy5.setHeightForWidth(self.downloadTorchBtn.sizePolicy().hasHeightForWidth())' (['downloadTorchBtn'] live outside this page)
        # splitter: skipped 'sizePolicy5.setHeightForWidth(self.uninstallTorchBtn.sizePolicy().hasHeightForWidth())' (['uninstallTorchBtn'] live outside this page)
        # splitter: skipped 'sizePolicy5.setHeightForWidth(self.downloadTensorRTBtn.sizePolicy().hasHeightForWidth())' (['downloadTensorRTBtn'] live outside this page)
        # splitter: skipped 'sizePolicy5.setHeightForWidth(self.uninstallTensorRTBtn.sizePolicy().hasHeightForWidth())' (['uninstallTensorRTBtn'] live outside this page)
        # splitter: skipped 'sizePolicy5.setHeightForWidth(self.downloadDirectMLBtn.sizePolicy().hasHeightForWidth())' (['downloadDirectMLBtn'] live outside this page)
        # splitter: skipped 'sizePolicy5.setHeightForWidth(self.uninstallDirectMLBtn.sizePolicy().hasHeightForWidth())' (['uninstallDirectMLBtn'] live outside this page)
        self.generalSettings = SurfacePanel(background_token="surface.page")
        self.generalSettings.setObjectName(u"generalSettings")
        sizePolicy3.setHeightForWidth(self.generalSettings.sizePolicy().hasHeightForWidth())
        self.generalSettings.setSizePolicy(sizePolicy3)
        self.generalSettings.setMaximumSize(QSize(16777215, 16777215))
        self.verticalLayout_10 = QVBoxLayout(self.generalSettings)
        scale_layout(self.verticalLayout_10, spacing=0)
        self.verticalLayout_10.setObjectName(u"verticalLayout_10")
        scale_layout(self.verticalLayout_10, margins=(0, 0, 0, 0))
        self.widget_5 = QWidget(self.generalSettings)
        self.widget_5.setObjectName(u"widget_5")
        sizePolicy3.setHeightForWidth(self.widget_5.sizePolicy().hasHeightForWidth())
        self.widget_5.setSizePolicy(sizePolicy3)
        self.horizontalLayout_13 = QHBoxLayout(self.widget_5)
        self.horizontalLayout_13.setObjectName(u"horizontalLayout_13")
        scale_layout(self.horizontalLayout_13, margins=(0, 0, 0, 0))
        # `reserve_scrollbar_space=False`: the tab's rows keep ONE width whether this area's bar is up or not. With the
        # default reserve the bar took 8 design px from the rows the moment they outgrew the viewport - which is
        # exactly what a stage card opening does (measured 2026-12-09: the user's two screenshots put the General
        # tab's content edge 16 px apart, 8 logical px at the 2x capture, and this area's scroll maximum goes 763 ->
        # 637 when the card opens - it overflows in both states on a small window and in the open state only on a
        # full-screen one, which is why it looked like "opening the card widens the content").
        self.scrollArea_4 = SurfaceScrollArea(self.widget_5, surface_token=None, content_inset=1,
            scrollbar_width=STOCK_SCROLLBAR_WIDTH, reserve_scrollbar_space=False)
        self.scrollArea_4.setObjectName(u"scrollArea_4")
        sizePolicy2.setHeightForWidth(self.scrollArea_4.sizePolicy().hasHeightForWidth())
        self.scrollArea_4.setSizePolicy(sizePolicy2)
        self.scrollArea_4.setMaximumSize(QSize(16777215, 16777215))
        apply(self.scrollArea_4, BODY_PT)
        # No native scrollbar policy on a toolkit scroll area: it owns an overlay bar that appears on overflow, and a
        # native bar on top of it took another 14 px out of the viewport (measured: 456 px where the stock viewport was
        # 470, which narrowed every row of this page).
        self.scrollArea_4.setSizeAdjustPolicy(QAbstractScrollArea.SizeAdjustPolicy.AdjustToContents)
        self.scrollArea_4.setWidgetResizable(True)
        self.scrollAreaWidgetContents_4 = QWidget()
        self.scrollAreaWidgetContents_4.setObjectName(u"scrollAreaWidgetContents_4")
        # The content follows the VIEWPORT, not its own widest row: a resizable scroll area sizes its widget to the
        # viewport only while the widget's minimum allows it, and one wide row (the model combo, a long checkbox label)
        # then pins the content 40-70 px wider than the pane. Measured live 2026-12-02: after a slow splitter drag the
        # content stayed 540 px inside a 480 px area, so every row and the ribbon were laid out for a width nobody can
        # see and the pane clipped them. `Ignored` removes the layout's horizontal vote from the content as a whole -
        # the rows keep their own policies and elide inside the width they are given.
        self.scrollAreaWidgetContents_4.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        # No `setGeometry`: the Designer's 470x1040 preview rect is overwritten by the resizable area on the first
        # layout (measured after settle: 470x1025 at 1.0, 961x1952 at 2.0 - the width is the viewport's, the height is
        # the rows' own). A pinned rect here is dead text, not a design length the interface honours
        # (`raw-chrome-px` in `harness/scripts/ui_gates.py`).
        self.verticalLayout_32 = QVBoxLayout(self.scrollAreaWidgetContents_4)
        self.verticalLayout_32.setObjectName(u"verticalLayout_32")
        self.inputFileContainer = QWidget(self.scrollAreaWidgetContents_4)
        self.inputFileContainer.setObjectName(u"inputFileContainer")
        self.horizontalLayout_4 = QHBoxLayout(self.inputFileContainer)
        # ONE inline-pair rule for this page (the input pair, the output pair and the custom-model buttons): the gap
        # is this page's stated design number, never the toolkit's default in one row and a literal in the other.
        scale_layout(self.horizontalLayout_4, spacing=INLINE_PAIR_GAP_PX)
        self.horizontalLayout_4.setObjectName(u"horizontalLayout_4")
        scale_layout(self.horizontalLayout_4, margins=(0, 0, 0, 0))
        # The label is passed HERE, not only in `retranslate`: the toolkit's empty-label transition
        # (`_apply_text_geometry`) raises the minimum height to 32 and unbounds the maximum, which would drop the
        # Designer's 30 px row (the adapter restored those pins after every `setText`). A button born with its text
        # takes no such pass, and the row height is applied by `_apply_scale` at the end of `build` (and again on
        # every `UiScale.scale_changed`), so this is the size the layout sees.
        self.inputFileSelectButton = Button(parent=self.inputFileContainer,
            text=i18n.tr("ui.process.general_settings.button_select_input_file"), variant="surface",
            content_align=Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            content_padding=(10, 5, 10, 5), corner_radius=10, size=(0, 0))
        self.inputFileSelectButton.setObjectName(u"inputFileSelectButton")
        apply(self.inputFileSelectButton, BODY_PT)
        # QPushButton's own policy (as wide as it needs, exactly as tall as its hint): the toolkit button is happy to
        # fill the cell, which turns a row button into a slab when the page is taller than its contents. `size=(0, 0)`
        # above drops the standalone 36x36 control size; this states the row's share. The Designer's `setStyleSheet("")`
        # states no rule - a toolkit button paints itself - so it is dropped rather than kept as dead text.
        self.inputFileSelectButton.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
        self.horizontalLayout_4.addWidget(self.inputFileSelectButton, 1)
        self.batchSelectButton = Button(parent=self.inputFileContainer,
            text=i18n.tr("ui.process.general_settings.button_batch_select"), variant="surface",
            content_align=Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            content_padding=(10, 5, 10, 5), corner_radius=10, size=(0, 0))
        self.batchSelectButton.setObjectName(u"batchSelectButton")
        apply(self.batchSelectButton, BODY_PT)
        self.batchSelectButton.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
        self.horizontalLayout_4.addWidget(self.batchSelectButton, 1)
        self.verticalLayout_32.addWidget(self.inputFileContainer)
        self.inputFileText = CustomLineEdit(self.scrollAreaWidgetContents_4)
        self.inputFileText.setObjectName(u"inputFileText")
        sizePolicy7 = QSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        sizePolicy7.setHorizontalStretch(0)
        sizePolicy7.setVerticalStretch(0)
        sizePolicy7.setHeightForWidth(self.inputFileText.sizePolicy().hasHeightForWidth())
        self.inputFileText.setSizePolicy(sizePolicy7)
        self.inputFileText.setReadOnly(False)
        self.verticalLayout_32.addWidget(self.inputFileText)
        self.outputFileContainer = QWidget(self.scrollAreaWidgetContents_4)
        self.outputFileContainer.setObjectName(u"outputFileContainer")
        self.horizontalLayout_5 = QHBoxLayout(self.outputFileContainer)
        self.horizontalLayout_5.setObjectName(u"horizontalLayout_5")
        # The same pair rule the input row states: one gap, two equal shares, both from `INLINE_PAIR_GAP_PX`.
        scale_layout(self.horizontalLayout_5, spacing=INLINE_PAIR_GAP_PX)
        scale_layout(self.horizontalLayout_5, margins=(0, 0, 0, 0))
        self.outputFileSelectButton = Button(parent=self.outputFileContainer,
            text=i18n.tr("ui.process.general_settings.button_select_output_folder"), variant="surface",
            content_align=Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            content_padding=(10, 5, 10, 5), corner_radius=10, size=(0, 0))
        self.outputFileSelectButton.setObjectName(u"outputFileSelectButton")
        self.outputFileSelectButton.setEnabled(False)
        apply(self.outputFileSelectButton, BODY_PT)
        self.outputFileSelectButton.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
        self.horizontalLayout_5.addWidget(self.outputFileSelectButton, 1)
        self.openOutputFolderButton = Button(parent=self.outputFileContainer,
            text=i18n.tr("ui.process.general_settings.button_open_output_folder"), variant="surface",
            content_align=Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            content_padding=(10, 5, 10, 5), corner_radius=10, size=(0, 0))
        self.openOutputFolderButton.setObjectName(u"openOutputFolderButton")
        self.openOutputFolderButton.setEnabled(False)
        apply(self.openOutputFolderButton, BODY_PT)
        self.openOutputFolderButton.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
        self.horizontalLayout_5.addWidget(self.openOutputFolderButton, 1)
        self.verticalLayout_32.addWidget(self.outputFileContainer)
        self.outputFileText = CustomLineEdit(self.scrollAreaWidgetContents_4)
        self.outputFileText.setObjectName(u"outputFileText")
        self.outputFileText.setEnabled(False)
        # `Expanding`, not the Designer's `MinimumExpanding`: the latter has no ShrinkFlag, so `qSmartMinSize` takes
        # the field's `sizeHint` - its TEXT width - as the row's MINIMUM, and a long output path then sets the whole
        # General tab's minimum width (measured 2026-11-24: a 464 px path made the content 486 px inside a 470 px
        # viewport, clipping every field at the column's edge after a page switch). `Expanding` keeps the field
        # filling its row while letting it shrink, which is what the input field next door already does.
        sizePolicy8 = QSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        sizePolicy8.setHorizontalStretch(0)
        sizePolicy8.setVerticalStretch(0)
        sizePolicy8.setHeightForWidth(self.outputFileText.sizePolicy().hasHeightForWidth())
        self.outputFileText.setSizePolicy(sizePolicy8)
        self.verticalLayout_32.addWidget(self.outputFileText)
        # A separator is one painted pixel of the Designer's 3 px sunken `QFrame`. The toolkit's `Divider` is a
        # button-region spec, not a widget, so the line is a token-painted panel of `SEPARATOR_HEIGHT` (the deleted
        # rule painted the frame white, which is `dialog.border`).
        self.line = SurfacePanel(self.scrollAreaWidgetContents_4, background_token="dialog.border")
        self.line.setObjectName(u"line")
        self.line.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.verticalLayout_32.addWidget(self.line)
        self.widget_3 = QWidget(self.scrollAreaWidgetContents_4)
        self.widget_3.setObjectName(u"widget_3")
        self.horizontalLayout_11 = QHBoxLayout(self.widget_3)
        self.horizontalLayout_11.setObjectName(u"horizontalLayout_11")
        scale_layout(self.horizontalLayout_11, margins=(0, 0, 0, 0))
        self.label_12 = Text(parent=self.widget_3)
        self.label_12.setObjectName(u"label_12")
        apply(self.label_12, BODY_PT)
        self.horizontalLayout_11.addWidget(self.label_12)
        self.backendComboBox = ComboBox(self.widget_3)
        self.backendComboBox.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        cap_combo_to_row(self.backendComboBox)
        self.backendComboBox.setObjectName(u"backendComboBox")
        sizePolicy8.setHeightForWidth(self.backendComboBox.sizePolicy().hasHeightForWidth())
        self.backendComboBox.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self.backendComboBox.setMinimumSize(QSize(0, 0))
        self.horizontalLayout_11.addWidget(self.backendComboBox)
        self.verticalLayout_32.addWidget(self.widget_3)
        self.widget_35 = QWidget(self.scrollAreaWidgetContents_4)
        self.widget_35.setObjectName(u"widget_35")
        self.horizontalLayout_7 = QHBoxLayout(self.widget_35)
        self.horizontalLayout_7.setObjectName(u"horizontalLayout_7")
        scale_layout(self.horizontalLayout_7, margins=(0, 0, 0, 0))
        self.widget_37 = QWidget(self.widget_35)
        self.widget_37.setObjectName(u"widget_37")
        self.horizontalLayout_56 = QHBoxLayout(self.widget_37)
        self.horizontalLayout_56.setObjectName(u"horizontalLayout_56")
        scale_layout(self.horizontalLayout_56, margins=(0, 0, 0, 0))
        self.label_76 = Text(parent=self.widget_37)
        self.label_76.setObjectName(u"label_76")
        apply(self.label_76, BODY_PT)
        self.horizontalLayout_56.addWidget(self.label_76)
        self.horizontalSpacer_21 = QSpacerItem(40, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        self.horizontalLayout_56.addItem(self.horizontalSpacer_21)
        # A two-state box: the Designer's `setTristate(False)` below states exactly what the toolkit box is.
        self.interpolateCheckBox = _row_checkbox(self.widget_37)
        self.interpolateCheckBox.setObjectName(u"interpolateCheckBox")
        self.interpolateCheckBox.setTristate(False)
        self.horizontalLayout_56.addWidget(self.interpolateCheckBox)
        self.horizontalLayout_7.addWidget(self.widget_37)
        self.interpolationContainer = QWidget(self.scrollAreaWidgetContents_4)
        self.interpolationContainer.setObjectName(u"interpolationContainer")
        self.interpolationContainer.setEnabled(True)
        self.verticalLayout_38 = QVBoxLayout(self.interpolationContainer)
        self.verticalLayout_38.setObjectName(u"verticalLayout_38")
        self.widget_28 = QWidget(self.interpolationContainer)
        self.widget_28.setObjectName(u"widget_28")
        self.horizontalLayout_45 = QHBoxLayout(self.widget_28)
        self.horizontalLayout_45.setObjectName(u"horizontalLayout_45")
        scale_layout(self.horizontalLayout_45, margins=(0, 0, 0, 0))
        self.label_14 = Text(parent=self.widget_28)
        self.label_14.setObjectName(u"label_14")
        apply(self.label_14, BODY_PT)
        self.horizontalLayout_45.addWidget(self.label_14)
        self.interpolateModelComboBox = ComboBox(self.widget_28)
        self.interpolateModelComboBox.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        cap_combo_to_row(self.interpolateModelComboBox)
        self.interpolateModelComboBox.setObjectName(u"interpolateModelComboBox")
        sizePolicy8.setHeightForWidth(self.interpolateModelComboBox.sizePolicy().hasHeightForWidth())
        self.interpolateModelComboBox.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self.interpolateModelComboBox.setMinimumSize(QSize(0, 0))
        # The Designer's `setSizeIncrement(QSize(230, 0))` is gone: `QWidget.sizeIncrement` only governs the steps of
        # a user's interactive resize of a TOP-LEVEL window, and this combo is laid out by its row at every factor
        # (measured 230x0 at 1.0 and 2.0 before this line was removed, with the combo's geometry unchanged either
        # way). It is not a design length the interface honours, so it is retired rather than scaled.
        self.horizontalLayout_45.addWidget(self.interpolateModelComboBox)
        self.verticalLayout_38.addWidget(self.widget_28)
        self.interpolationContainer2 = QWidget(self.interpolationContainer)
        self.interpolationContainer2.setObjectName(u"interpolationContainer2")
        self.horizontalLayout_55 = QHBoxLayout(self.interpolationContainer2)
        self.horizontalLayout_55.setObjectName(u"horizontalLayout_55")
        scale_layout(self.horizontalLayout_55, margins=(0, 0, 0, 0))
        self.label_11 = Text(parent=self.interpolationContainer2)
        self.label_11.setObjectName(u"label_11")
        apply(self.label_11, BODY_PT)
        self.horizontalLayout_55.addWidget(self.label_11)
        # `single_step=0.1` is the adapter's "Qt clamps and rounds to `decimals`" semantic, stated as the step the field
        # actually shows: the toolkit's `DoubleSpinBox.setValue` SNAPS to `single_step` (its default 1.0 turns a stored
        # `3.5` into `3.0`). The Designer then pins this box to `decimals(0)`, so the field shows whole multipliers - and
        # the toolkit raises its step to that display quantum, otherwise the ▲/▼ arrows move the value by a tenth the
        # text cannot show and read as dead (measured 2026-11-22).
        # `show_step_buttons=True`, like every Designer spin box: the toolkit's DoubleSpinBox defaults the step gutter
        # OFF, so this row rendered as a bare box while its neighbours (scene-change threshold, start/end time) had arrows
        # (measured 2026-11-22).
        self.interpolationMultiplierSpinBox = DoubleSpinBox(self.interpolationContainer2, single_step=0.1, decimals=1,
            show_step_buttons=True, alignment=SPIN_ALIGNMENT)
        self.interpolationMultiplierSpinBox.setObjectName(u"interpolationMultiplierSpinBox")
        sizePolicy5.setHeightForWidth(self.interpolationMultiplierSpinBox.sizePolicy().hasHeightForWidth())
        self.interpolationMultiplierSpinBox.setSizePolicy(sizePolicy5)
        # No `setButtonSymbols`: the toolkit's gutter is not symbol-mode driven (it draws ▲/▼ whenever it is on), and
        # `UpDownArrows` is the only mode the Designer ever asks for, so there is nothing left to state.
        self.interpolationMultiplierSpinBox.setDecimals(0)
        # Qt's `setMinimum` is the one range spelling the toolkit field does not answer (`DoubleSpinBox` carries
        # `setRange` only): the second bound is the layer's Qt default maximum (99.99), not the toolkit field's 100.0.
        self.interpolationMultiplierSpinBox.setRange(2.000000000000000, 99.99)
        self.interpolationMultiplierSpinBox.setValue(2.000000000000000)
        self.horizontalLayout_55.addWidget(self.interpolationMultiplierSpinBox)
        self.verticalLayout_38.addWidget(self.interpolationContainer2)
        self.sloMoModeContainer = QWidget(self.interpolationContainer)
        self.sloMoModeContainer.setObjectName(u"sloMoModeContainer")
        self.horizontalLayout_31 = QHBoxLayout(self.sloMoModeContainer)
        self.horizontalLayout_31.setObjectName(u"horizontalLayout_31")
        scale_layout(self.horizontalLayout_31, margins=(0, 0, 0, 0))
        self.label_36 = Text(parent=self.sloMoModeContainer)
        self.label_36.setObjectName(u"label_36")
        apply(self.label_36, BODY_PT)
        self.horizontalLayout_31.addWidget(self.label_36)
        self.horizontalSpacer_16 = QSpacerItem(226, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        self.horizontalLayout_31.addItem(self.horizontalSpacer_16)
        self.sloMoModeCheckBox = _row_checkbox(self.sloMoModeContainer)
        self.sloMoModeCheckBox.setObjectName(u"sloMoModeCheckBox")
        self.horizontalLayout_31.addWidget(self.sloMoModeCheckBox)
        self.verticalLayout_38.addWidget(self.sloMoModeContainer)
        self.decompressModelContainer_2 = QWidget(self.scrollAreaWidgetContents_4)
        self.decompressModelContainer_2.setObjectName(u"decompressModelContainer_2")
        self.horizontalLayout_65 = QHBoxLayout(self.decompressModelContainer_2)
        self.horizontalLayout_65.setObjectName(u"horizontalLayout_65")
        scale_layout(self.horizontalLayout_65, margins=(0, 0, 0, 0))
        self.label_86 = Text(parent=self.decompressModelContainer_2)
        self.label_86.setObjectName(u"label_86")
        apply(self.label_86, BODY_PT)
        self.horizontalLayout_65.addWidget(self.label_86)
        self.horizontalSpacer_33 = QSpacerItem(324, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        self.horizontalLayout_65.addItem(self.horizontalSpacer_33)
        self.decompressCheckBox = _row_checkbox(self.decompressModelContainer_2)
        self.decompressCheckBox.setObjectName(u"decompressCheckBox")
        self.horizontalLayout_65.addWidget(self.decompressCheckBox)
        self.decompressContainer = QWidget(self.scrollAreaWidgetContents_4)
        self.decompressContainer.setObjectName(u"decompressContainer")
        self.horizontalLayout_66 = QHBoxLayout(self.decompressContainer)
        self.horizontalLayout_66.setObjectName(u"horizontalLayout_66")
        self.label_87 = Text(parent=self.decompressContainer)
        self.label_87.setObjectName(u"label_87")
        apply(self.label_87, BODY_PT)
        self.horizontalLayout_66.addWidget(self.label_87)
        self.decompressModelComboBox = ComboBox(self.decompressContainer)
        self.decompressModelComboBox.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        cap_combo_to_row(self.decompressModelComboBox)
        self.decompressModelComboBox.setObjectName(u"decompressModelComboBox")
        sizePolicy8.setHeightForWidth(self.decompressModelComboBox.sizePolicy().hasHeightForWidth())
        self.decompressModelComboBox.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self.decompressModelComboBox.setMinimumSize(QSize(0, 0))
        self.horizontalLayout_66.addWidget(self.decompressModelComboBox)
        self.denoiseCheckBoxContainer = QWidget(self.scrollAreaWidgetContents_4)
        self.denoiseCheckBoxContainer.setObjectName(u"denoiseCheckBoxContainer")
        self.horizontalLayout_62 = QHBoxLayout(self.denoiseCheckBoxContainer)
        self.horizontalLayout_62.setObjectName(u"horizontalLayout_62")
        scale_layout(self.horizontalLayout_62, margins=(0, 0, 0, 0))
        self.label_82 = Text(parent=self.denoiseCheckBoxContainer)
        self.label_82.setObjectName(u"label_82")
        apply(self.label_82, BODY_PT)
        self.horizontalLayout_62.addWidget(self.label_82)
        self.horizontalSpacer_32 = QSpacerItem(337, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        self.horizontalLayout_62.addItem(self.horizontalSpacer_32)
        self.denoiseCheckBox = _row_checkbox(self.denoiseCheckBoxContainer)
        self.denoiseCheckBox.setObjectName(u"denoiseCheckBox")
        self.horizontalLayout_62.addWidget(self.denoiseCheckBox)
        self.denoiseContainer = QWidget(self.scrollAreaWidgetContents_4)
        self.denoiseContainer.setObjectName(u"denoiseContainer")
        self.horizontalLayout_64 = QHBoxLayout(self.denoiseContainer)
        self.horizontalLayout_64.setObjectName(u"horizontalLayout_64")
        self.widget_44 = QWidget(self.denoiseContainer)
        self.widget_44.setObjectName(u"widget_44")
        self.horizontalLayout_63 = QHBoxLayout(self.widget_44)
        self.horizontalLayout_63.setObjectName(u"horizontalLayout_63")
        scale_layout(self.horizontalLayout_63, margins=(0, 0, 0, 0))
        self.label_83 = Text(parent=self.widget_44)
        self.label_83.setObjectName(u"label_83")
        apply(self.label_83, BODY_PT)
        self.horizontalLayout_63.addWidget(self.label_83)
        self.denoiseModelComboBox = ComboBox(self.widget_44)
        self.denoiseModelComboBox.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        cap_combo_to_row(self.denoiseModelComboBox)
        self.denoiseModelComboBox.setObjectName(u"denoiseModelComboBox")
        sizePolicy8.setHeightForWidth(self.denoiseModelComboBox.sizePolicy().hasHeightForWidth())
        self.denoiseModelComboBox.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self.denoiseModelComboBox.setMinimumSize(QSize(0, 0))
        self.horizontalLayout_63.addWidget(self.denoiseModelComboBox)
        self.horizontalLayout_64.addWidget(self.widget_44)
        self.deblurCheckBoxContainer = QWidget(self.scrollAreaWidgetContents_4)
        self.deblurCheckBoxContainer.setObjectName(u"deblurCheckBoxContainer")
        self.horizontalLayout_59 = QHBoxLayout(self.deblurCheckBoxContainer)
        self.horizontalLayout_59.setObjectName(u"horizontalLayout_59")
        scale_layout(self.horizontalLayout_59, margins=(0, 0, 0, 0))
        self.label_78 = Text(parent=self.deblurCheckBoxContainer)
        self.label_78.setObjectName(u"label_78")
        apply(self.label_78, BODY_PT)
        self.horizontalLayout_59.addWidget(self.label_78)
        self.horizontalSpacer_28 = QSpacerItem(40, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        self.horizontalLayout_59.addItem(self.horizontalSpacer_28)
        self.deblurCheckBox = _row_checkbox(self.deblurCheckBoxContainer)
        self.deblurCheckBox.setObjectName(u"deblurCheckBox")
        self.horizontalLayout_59.addWidget(self.deblurCheckBox)
        self.deblurContainer = QWidget(self.scrollAreaWidgetContents_4)
        self.deblurContainer.setObjectName(u"deblurContainer")
        self.verticalLayout_41 = QVBoxLayout(self.deblurContainer)
        scale_layout(self.verticalLayout_41, spacing=0)
        self.verticalLayout_41.setObjectName(u"verticalLayout_41")
        scale_layout(self.verticalLayout_41, margins=(0, 0, 0, 0))
        self.widget_43 = QWidget(self.deblurContainer)
        self.widget_43.setObjectName(u"widget_43")
        self.horizontalLayout_60 = QHBoxLayout(self.widget_43)
        self.horizontalLayout_60.setObjectName(u"horizontalLayout_60")
        self.label_79 = Text(parent=self.widget_43)
        self.label_79.setObjectName(u"label_79")
        apply(self.label_79, BODY_PT)
        self.horizontalLayout_60.addWidget(self.label_79)
        self.deblurModelComboBox = ComboBox(self.widget_43)
        self.deblurModelComboBox.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        cap_combo_to_row(self.deblurModelComboBox)
        self.deblurModelComboBox.setObjectName(u"deblurModelComboBox")
        sizePolicy8.setHeightForWidth(self.deblurModelComboBox.sizePolicy().hasHeightForWidth())
        self.deblurModelComboBox.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self.deblurModelComboBox.setMinimumSize(QSize(0, 0))
        self.horizontalLayout_60.addWidget(self.deblurModelComboBox)
        self.verticalLayout_41.addWidget(self.widget_43)
        self.widget_38 = QWidget(self.scrollAreaWidgetContents_4)
        self.widget_38.setObjectName(u"widget_38")
        self.horizontalLayout_58 = QHBoxLayout(self.widget_38)
        self.horizontalLayout_58.setObjectName(u"horizontalLayout_58")
        scale_layout(self.horizontalLayout_58, margins=(0, 0, 0, 0))
        self.widget_39 = QWidget(self.widget_38)
        self.widget_39.setObjectName(u"widget_39")
        self.horizontalLayout_57 = QHBoxLayout(self.widget_39)
        self.horizontalLayout_57.setObjectName(u"horizontalLayout_57")
        scale_layout(self.horizontalLayout_57, margins=(0, 0, 0, 0))
        self.label_77 = Text(parent=self.widget_39)
        self.label_77.setObjectName(u"label_77")
        apply(self.label_77, BODY_PT)
        self.horizontalLayout_57.addWidget(self.label_77)
        self.horizontalSpacer_27 = QSpacerItem(40, 0, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        self.horizontalLayout_57.addItem(self.horizontalSpacer_27)
        self.upscaleCheckBox = _row_checkbox(self.widget_39)
        self.upscaleCheckBox.setObjectName(u"upscaleCheckBox")
        self.horizontalLayout_57.addWidget(self.upscaleCheckBox)
        self.horizontalLayout_58.addWidget(self.widget_39)
        self.generalUpscaleContainer = QWidget(self.scrollAreaWidgetContents_4)
        self.generalUpscaleContainer.setObjectName(u"generalUpscaleContainer")
        self.verticalLayout_39 = QVBoxLayout(self.generalUpscaleContainer)
        self.verticalLayout_39.setObjectName(u"verticalLayout_39")
        self.widget = QWidget(self.generalUpscaleContainer)
        self.widget.setObjectName(u"widget")
        self.horizontalLayout = QHBoxLayout(self.widget)
        self.horizontalLayout.setObjectName(u"horizontalLayout")
        scale_layout(self.horizontalLayout, margins=(0, 0, 0, 0))
        self.label_7 = Text(parent=self.widget)
        self.label_7.setObjectName(u"label_7")
        apply(self.label_7, BODY_PT)
        self.horizontalLayout.addWidget(self.label_7)
        self.upscaleModelComboBox = ComboBox(self.widget)
        self.upscaleModelComboBox.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        cap_combo_to_row(self.upscaleModelComboBox)
        self.upscaleModelComboBox.setObjectName(u"upscaleModelComboBox")
        sizePolicy8.setHeightForWidth(self.upscaleModelComboBox.sizePolicy().hasHeightForWidth())
        self.upscaleModelComboBox.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self.upscaleModelComboBox.setMinimumSize(QSize(0, 0))
        self.horizontalLayout.addWidget(self.upscaleModelComboBox)
        #: The five stage-card model labels: `Ignored` horizontally (they take what the combo leaves), eliding to the
        #: first `MODEL_LABEL_MIN_LETTERS` letters plus the ellipsis so the combo keeps its own content width instead
        #: of being squeezed.
        self._model_row_labels = (
            self.label_14, self.label_87, self.label_83, self.label_79, self.label_7,
        )
        for label in self._model_row_labels:
            label.setElide(True)
            label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            label.setProperty("sliYieldsToCombo", True)
        #: The five stage-card model combos share the 20-character width reservation: a long filename elides in the
        #: field instead of stretching the card.
        self._model_row_combos = (
            self.interpolateModelComboBox, self.decompressModelComboBox, self.denoiseModelComboBox,
            self.deblurModelComboBox, self.upscaleModelComboBox,
        )
        for combo in self._model_row_combos:
            combo.setMaximumContentsLength(MODEL_COMBO_MAX_CHARS)
        self.verticalLayout_39.addWidget(self.widget)
        # -- the custom-model import row: the upscale stage's own, under the model combo --------------------
        # (measured 2026-12-04) ("это нужно переместить на страницу инференса внутрь окна апскейлинга"): the row was
        # the Download page's, which made an upscale input look like an app-install action. It is a plain row of the
        # card (a layout, not another wrapper widget) and nothing here is gated by the stage switch: the card stays
        # operable whatever `upscaleCheckBox` says (`src/ui/render/stage_cards.py:keep_stage_cards_operable`).
        # TWO lines, not one ((measured 2026-12-05) and "очень странная политика по
        # тексту и ширине этих кнопок - нужно её приравнять к остальным кнопкам"). On ONE line the label, the stretch
        # and two model buttons competed for a ~446 px card: the label elided and both buttons clipped their own text
        # ("Select Model (PyT", "Select Model (NC"). The label now owns its line and the two buttons are the line under
        # it. `customModelImportRow` keeps its name and its slot under the combo (the row test keys off both) and now
        # stacks those two lines.
        self.customModelImportRow = QVBoxLayout()
        self.customModelImportRow.setObjectName(u"customModelImportRow")
        scale_layout(self.customModelImportRow, spacing=SECTION_GAP_PX)
        self.customModelImportLabelRow = QHBoxLayout()
        self.customModelImportLabelRow.setObjectName(u"customModelImportLabelRow")
        scale_layout(self.customModelImportLabelRow, margins=(0, 0, 0, 0))
        self.customModelImportLabel = Text(parent=self.generalUpscaleContainer, word_wrap=True)
        self.customModelImportLabel.setObjectName(u"customModelImportLabel")
        apply(self.customModelImportLabel, BODY_PT)
        self.customModelImportLabelRow.addWidget(self.customModelImportLabel)
        # The label is the line's only content and it WRAPS instead of eliding: a known label is never silently cut
        # with an ellipsis (at factor 2.0 in the shipped window the caption is 458 px against a 446 px card, so an
        # eliding label would read "Import Custom Upscale ..."). The stretch keeps it left-aligned at its text width
        # wherever the card has that width, and the wrap takes the extra line where it does not.
        self.customModelImportLabelRow.addStretch(1)
        self.customModelImportRow.addLayout(self.customModelImportLabelRow)
        # The pair states the SAME policy as the page's two inline pairs: width from the caption (Minimum), equal shares
        # of the line, the page's one pair gap. The grid exists so the pair can wrap when the card is narrower than both
        # captions together (`_reflow_custom_model_row`); a QHBoxLayout would clip them instead.
        self.customModelButtonsLayout = QGridLayout()
        self.customModelButtonsLayout.setObjectName(u"customModelButtonsLayout")
        scale_layout(self.customModelButtonsLayout, spacing=INLINE_PAIR_GAP_PX)
        self.customModelButtonsLayout.setContentsMargins(0, 0, 0, 0)
        # The text is passed HERE, like the Select Input File pair, and both buttons take the page's body typography:
        # born with `text=""` and no `apply(..., BODY_PT)` the toolkit button's hint inflated to 1167 px at factor 2.0
        # where its caption is 559 px (measured 2026-12-05 in this clone), so the pair could never fit and clipped its
        # captions even when it had the whole line to itself.
        self.selectPytorchCustomModel = Button(parent=self.generalUpscaleContainer,
            text=i18n.tr("ui.process.general_settings.button_select_model_pytorch"),
            variant="surface",
            content_align=Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            content_padding=(10, 5, 10, 5), corner_radius=10, size=(0, 0))
        self.selectPytorchCustomModel.setObjectName(u"selectPytorchCustomModel")
        apply(self.selectPytorchCustomModel, BODY_PT)
        self.selectPytorchCustomModel.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
        self.selectNCNNCustomModel = Button(parent=self.generalUpscaleContainer,
            text=i18n.tr("ui.process.general_settings.button_select_model_ncnn"),
            variant="surface",
            content_align=Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            content_padding=(10, 5, 10, 5), corner_radius=10, size=(0, 0))
        self.selectNCNNCustomModel.setObjectName(u"selectNCNNCustomModel")
        apply(self.selectNCNNCustomModel, BODY_PT)
        self.selectNCNNCustomModel.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
        self.customModelButtonsLayout.addWidget(self.selectPytorchCustomModel, 0, 0)
        self.customModelButtonsLayout.addWidget(self.selectNCNNCustomModel, 0, 1)
        self.customModelButtonsLayout.setColumnStretch(0, 1)
        self.customModelButtonsLayout.setColumnStretch(1, 1)
        self.customModelImportRow.addLayout(self.customModelButtonsLayout)
        #: Whether the pair is currently on ONE line (`True`), wrapped one per line (`False`), or not placed yet
        #: (`None`) - the state `_reflow_custom_model_row` compares against so a resize does not re-add every pass.
        self._custom_model_one_line: bool | None = None
        self.verticalLayout_39.addLayout(self.customModelImportRow)
        self._custom_row_filter = _CustomModelRowFilter(self)
        self.generalSettings.installEventFilter(self._custom_row_filter)
        self.widget_42 = QWidget(self.generalUpscaleContainer)
        self.widget_42.setObjectName(u"widget_42")
        self.horizontalLayout_50 = QHBoxLayout(self.widget_42)
        self.horizontalLayout_50.setObjectName(u"horizontalLayout_50")
        scale_layout(self.horizontalLayout_50, margins=(0, 0, 0, 0))
        self.label_72 = Text(parent=self.widget_42)
        self.label_72.setObjectName(u"label_72")
        apply(self.label_72, BODY_PT)
        self.horizontalLayout_50.addWidget(self.label_72)
        # Same `single_step`/`decimals` statement as the interpolation multiplier: the toolkit field snaps `setValue`
        # to its step, the Designer pins this box to whole scale factors (`decimals(0)`), and the toolkit lifts the step
        # to that quantum so one ▲ press is one visible scale factor.
        self.upscaleScaleSpinBox = DoubleSpinBox(self.widget_42, single_step=0.1, decimals=1, show_step_buttons=True,
            alignment=SPIN_ALIGNMENT)
        self.upscaleScaleSpinBox.setObjectName(u"upscaleScaleSpinBox")
        sizePolicy5.setHeightForWidth(self.upscaleScaleSpinBox.sizePolicy().hasHeightForWidth())
        self.upscaleScaleSpinBox.setSizePolicy(sizePolicy5)
        # No `setButtonSymbols`: the gutter is not symbol-mode driven (see the interpolation multiplier above).
        self.upscaleScaleSpinBox.setDecimals(0)
        # Qt's two range statements are the one call the toolkit field answers (`setRange`).
        self.upscaleScaleSpinBox.setRange(1.000000000000000, 4.000000000000000)
        self.upscaleScaleSpinBox.setValue(2.000000000000000)
        self.horizontalLayout_50.addWidget(self.upscaleScaleSpinBox)
        self.verticalLayout_39.addWidget(self.widget_42)
        # -- the pipeline deck: the five stages as tiles, one of them open at a time ---------------------------
        # (measured 2026-12-03) ("наподобие этого", a page of tiles that opens one into a rail + stage): the stages were
        # ten stacked rows, so "what is my pipeline" cost a scroll and an eye. A tile says the stage, whether it is on
        # and which model; the stage's own controls sit in the panel it opens into. Each panel holds the SAME widgets
        # the form had - they are reparented, so every handle, signal and test that reaches them keeps working.
        from sli_ui_toolkit.widgets import TileDeck

        self.pipelineDeck = TileDeck(self.scrollAreaWidgetContents_4)
        # A click on a card or on its ribbon cell SWAPS the open stage; a stage that ADDS instead of replacing is the
        # rail card's own control (top-right, on hover), so the deck's `stacking` stays off: the click means "show me
        # this one", and the ambiguity is resolved by an explicit target ((measured 2026-12-07)
        # добавление карточки вместо свопа последней открытой ... клик мимо неё - своп").
        self.pipelineDeck.set_stacking(False)
        self.pipelineDeck.setObjectName(u"pipelineDeck")
        # The deck's island rows are ONE PER FOCUSABLE control, not one per visual line: `TileDeck.nav_rows()` sorts
        # every focusable leaf by global y/x and returns them flat (measured 2026-12-05 on this clone), and the nested
        # section then makes each a row of one. For a card that stacks its controls that is right; for the custom-model
        # PAIR - two buttons on one visual line - it turned the line into a column: Right did nothing and Down stepped
        # between the two. The page is the only owner of that line, so it re-states the deck's rows with the pair folded
        # into one row while the buttons share a band (`_deck_nav_rows`); everything else stays the deck's own answer.
        self._deck_nav_rows_base = self.pipelineDeck.nav_rows
        self.pipelineDeck.nav_rows = self._deck_nav_rows
        # A stage's height follows its panel's hint (up to this cap, in WIDGET px - `scaled_px` resolves the
        # design number once here). The deck's default 420 px cap clipped the last row of a two-card stage.
        self._deck_stage_max_height = scaled_px(640)
        self.pipelineDeck.set_stage_max_height(self._deck_stage_max_height)
        # ONE page-owned clock for the five faces AND the five header pictures (plan-tile-deck-motion,
        # P2/P4). `showEvent`/`hideEvent` are observed through `_deck_relay`; a preview never creates a
        # timer or reads the wall clock itself.
        self._preview_clock = QTimer(self.generalSettings)
        self._preview_clock.setObjectName(u"previewClock")
        self._preview_clock.setInterval(PREVIEW_INTERVAL_MS)
        self._preview_clock.setTimerType(Qt.TimerType.PreciseTimer)
        self._preview_clock.timeout.connect(self._advance_previews)
        self._preview_elapsed = QElapsedTimer()
        self._deck_relay = _DeckWiringRelay(self)
        self.generalSettings.installEventFilter(self._deck_relay)
        #: (tile id, the stage's checkbox row, its parameter container, the row's title label, its checkbox, its combo)
        self._deck_stages = (
            ("interpolate", self.widget_35, self.interpolationContainer, self.label_76,
             self.interpolateCheckBox, self.interpolateModelComboBox),
            ("decompress", self.decompressModelContainer_2, self.decompressContainer, self.label_86,
             self.decompressCheckBox, self.decompressModelComboBox),
            ("denoise", self.denoiseCheckBoxContainer, self.denoiseContainer, self.label_82,
             self.denoiseCheckBox, self.denoiseModelComboBox),
            ("deblur", self.deblurCheckBoxContainer, self.deblurContainer, self.label_78,
             self.deblurCheckBox, self.deblurModelComboBox),
            ("upscale", self.widget_38, self.generalUpscaleContainer, self.label_77,
             self.upscaleCheckBox, self.upscaleModelComboBox),
        )
        card_padding = scaled_px(16)
        card_radius = scaled_px(16)
        for tile_id, row, params, title_label, check, combo in self._deck_stages:
            panel = QWidget()
            panel.setObjectName(f"{tile_id}StagePanel")
            panel_layout = QVBoxLayout(panel)
            scale_layout(panel_layout, margins=(0, 0, 0, 0))
            panel_layout.setSpacing(scaled_px(12))
            # The deck's header band names the stage, so no heading lives inside the panel. With NO proxy
            # the panel is its own focus target (Qt refuses `setFocusProxy(self)` with a warning), so
            # `setFocus` on open lands here and the panel-scoped Escape still fires.
            panel.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

            # Card 1 - the enable row: a NEW "On" caption on the left, the form's original checkbox on the
            # right. Only the checkbox is reparented; the old title row stays out of the panel entirely.
            enable_card = SurfacePanel(panel, background_token="dialog.background",
                                       radius=card_radius, border_token=None)
            enable_card.setObjectName(f"{tile_id}EnableCard")
            enable_layout = QHBoxLayout(enable_card)
            enable_layout.setContentsMargins(card_padding, card_padding, card_padding, card_padding)
            on_label = Text(parent=enable_card)
            on_label.setObjectName(f"{tile_id}EnableLabel")
            apply(on_label, BODY_PT)
            self._deck_on_labels[tile_id] = on_label
            enable_layout.addWidget(on_label)
            enable_layout.addStretch(1)
            enable_layout.addWidget(check)
            panel_layout.addWidget(enable_card)

            # Card 2 - the parameters, unchanged: the model combo (and the upscale scale row) keep their
            # own rows, object names and signals. A plate with no border of its own, inside the deck's
            # 20 px body padding.
            params_card = SurfacePanel(panel, background_token="dialog.background",
                                       radius=card_radius, border_token=None)
            params_card.setObjectName(f"{tile_id}ParamsCard")
            params_layout = QVBoxLayout(params_card)
            params_layout.setContentsMargins(card_padding, card_padding, card_padding, card_padding)
            params_layout.addWidget(params)
            panel_layout.addWidget(params_card)

            # The tile's header names the stage, so the flat form's caption is no longer painted twice.
            title_label.setVisible(False)

            tile = self.pipelineDeck.add_tile(tile_id, accent=QColor(STAGE_ACCENTS[tile_id]))
            tile.set_panel(panel)
            # TWO pictures, both host-owned and both advanced by the one page clock: the face slot and
            # the open stage's 126x84 header slot. The deck parents and positions them - no page geometry.
            face = TilePreview(TILE_PREVIEW_EFFECTS[tile_id], tile)
            face.setObjectName(f"deckPreview_{tile_id}")
            # A 60 px mini tile is smaller than TilePreview's standalone floor: this is a picture, not a
            # standalone control, so it must be free to shrink with the tile.
            face.setMinimumSize(0, 0)
            face.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            self._tile_previews[tile_id] = face
            tile.set_face_picture(face)
            header = TilePreview(TILE_PREVIEW_EFFECTS[tile_id], tile)
            header.setObjectName(f"deckHeaderPreview_{tile_id}")
            header.setMinimumSize(0, 0)
            header.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            self._header_previews[tile_id] = header
            tile.set_header_picture(header)
            # The header is the OPEN stage's artwork and the page clock must never pause it ((measured 2026-12-04):
            # *"анимацию сверху нельзя прерывать даже когда курсор убран или направление на кнопку другой карточки"*).
            # It is told ONCE that it is playing; `advance` still skips it while its stage is hidden or reduced motion
            # is on, so a closed tile costs nothing. The pointer rule belongs to the FACE alone (`_set_tile_hovered`).
            header.set_hovered(True)
            # The artwork PLAYS only while the card is pointed at (measured 2026-12-04), and starts from its first frame;
            # the tile reports the pointer for both pictures of this stage.
            tile.hovered_changed.connect(
                lambda hovered, name=tile_id: self._set_tile_hovered(name, hovered))
            # Escape is scoped to THIS panel and its children: a key press elsewhere in the window is not ours.
            escape = QShortcut(QKeySequence(Qt.Key.Key_Escape), panel)
            escape.setObjectName(f"deckEscape_{tile_id}")
            escape.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            escape.activated.connect(self.pipelineDeck.close)
            self._deck_escape.append(escape)
        # A stage's controls are this panel's reason to exist: whatever hid them in the flat form (a fit rule, a
        # restated option) must not leave an empty stage. The deck names the tile; the page shows its parameters.
        self.pipelineDeck.opened.connect(self._deck_opened)
        self.pipelineDeck.closed.connect(self._deck_closed)
        # Reduced motion is a property of the desktop, so it is applied at build AND on every show.
        self._apply_preview_motion()
        self.verticalLayout_32.addWidget(self.pipelineDeck, 0, Qt.AlignmentFlag.AlignTop)

        self.qualityPresetContainer = QWidget(self.scrollAreaWidgetContents_4)
        self.qualityPresetContainer.setObjectName(u"qualityPresetContainer")
        self.verticalLayout_qualityPreset = QVBoxLayout(self.qualityPresetContainer)
        scale_layout(self.verticalLayout_qualityPreset, spacing=2)
        self.verticalLayout_qualityPreset.setObjectName(u"verticalLayout_qualityPreset")
        self.qualityPresetRow = QWidget(self.qualityPresetContainer)
        self.qualityPresetRow.setObjectName(u"qualityPresetRow")
        self.horizontalLayout_qualityPresetRow = QHBoxLayout(self.qualityPresetRow)
        self.horizontalLayout_qualityPresetRow.setObjectName(u"horizontalLayout_qualityPresetRow")
        scale_layout(self.horizontalLayout_qualityPresetRow, margins=(0, 0, 0, 0))
        self.qualityPresetLabel = Text(parent=self.qualityPresetRow)
        self.qualityPresetLabel.setObjectName(u"qualityPresetLabel")
        apply(self.qualityPresetLabel, BODY_PT)
        self.horizontalLayout_qualityPresetRow.addWidget(self.qualityPresetLabel)
        self.horizontalSpacer_qualityPreset = QSpacerItem(237, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        self.horizontalLayout_qualityPresetRow.addItem(self.horizontalSpacer_qualityPreset)
        self.qualityPresetComboBox = ComboBox(self.qualityPresetRow)
        self.qualityPresetComboBox.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        cap_combo_to_row(self.qualityPresetComboBox)
        self.qualityPresetComboBox.addItem("")
        self.qualityPresetComboBox.addItem("")
        self.qualityPresetComboBox.setObjectName(u"qualityPresetComboBox")
        self.qualityPresetComboBox.setMinimumSize(QSize(0, 0))
        self.horizontalLayout_qualityPresetRow.addWidget(self.qualityPresetComboBox)
        self.verticalLayout_qualityPreset.addWidget(self.qualityPresetRow)
        self.reuseModeRowLayout = QHBoxLayout()
        scale_layout(self.reuseModeRowLayout, margins=(0, 0, 0, 0))
        self.reuseModeLabel = Text(parent=self.qualityPresetContainer)
        self.reuseModeLabel.setObjectName(u"reuseModeLabel")
        apply(self.reuseModeLabel, BODY_PT)
        self.reuseModeRowLayout.addWidget(self.reuseModeLabel)
        self.reuseModeRowLayout.addStretch(1)
        self.reuseMode = ComboBox(self.qualityPresetContainer)
        self.reuseMode.setObjectName(u"reuseMode")
        self.reuseMode.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        cap_combo_to_row(self.reuseMode)
        for index, value in enumerate(REUSE_MODE_VALUES):
            self.reuseMode.addItem("")
            self.reuseMode.setItemData(index, value)
        self.reuseMode.setCurrentIndex(REUSE_MODE_VALUES.index("auto"))
        self.reuseModeRowLayout.addWidget(self.reuseMode)
        self.verticalLayout_qualityPreset.addLayout(self.reuseModeRowLayout)
        # The quality preset and the reuse selector belong to the UPSCALE stage ((measured 2026-12-04)
        # you threw the reuse settings out of the upscale card"). They used to sit BELOW the deck, which after the deck
        # wave read as removed - and the app hides the block while upscale is off, so it simply was not there. It is a
        # third card in the upscale panel now; the page keeps the attribute and the hide rule (`REAL-Video-Enhancer.py`
        # sets it from `isUpscale`), so the block appears exactly when the stage that uses it is switched on.
        upscale_tile = self.pipelineDeck.tile("upscale")
        upscale_panel = upscale_tile.panel() if upscale_tile is not None else None
        reuse_card = None
        if upscale_panel is not None and upscale_panel.layout() is not None:
            reuse_card = SurfacePanel(upscale_panel, background_token="dialog.background",
                                      radius=scaled_px(16), border_token=None)
            reuse_card.setObjectName("upscaleReuseCard")
            reuse_layout = QVBoxLayout(reuse_card)
            reuse_layout.setContentsMargins(scaled_px(16), scaled_px(16), scaled_px(16), scaled_px(16))
            reuse_layout.addWidget(self.qualityPresetContainer)
            upscale_panel.layout().addWidget(reuse_card)
        else:
            # A page without the deck (a harness double) keeps the block on the page rather than losing it.
            self.verticalLayout_32.addWidget(self.qualityPresetContainer)
        self._upscale_reuse_card = reuse_card
        # The deck keeps each stage panel parentless until first open, so the window-wide control-font walk never sees
        # these controls; once attached under the page's 12 pt body container they would inherit 16 px and look one
        # step larger than the identical controls outside the card. Pin each panel's toolkit controls here with the
        # same window rule; UiFont.apply keeps them on the live scale/family path after the reparent.
        for tile in self.pipelineDeck.tiles():
            panel = tile.panel()
            if panel is not None:
                apply_control_fonts(panel)
        self.widget_25 = QWidget(self.scrollAreaWidgetContents_4)
        self.widget_25.setObjectName(u"widget_25")
        self.horizontalLayout_40 = QHBoxLayout(self.widget_25)
        scale_layout(self.horizontalLayout_40, spacing=0)
        self.horizontalLayout_40.setObjectName(u"horizontalLayout_40")
        scale_layout(self.horizontalLayout_40, margins=(0, 0, 0, 0))
        self.addToRenderQueueButton = Button(parent=self.widget_25,
            text=i18n.tr("ui.process.general_settings.button_add_to_render_queue"), variant="surface",
            content_align=Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            content_padding=(10, 5, 10, 5), corner_radius=10, size=(0, 35))
        self.addToRenderQueueButton.setObjectName(u"addToRenderQueueButton")
        sizePolicy5.setHeightForWidth(self.addToRenderQueueButton.sizePolicy().hasHeightForWidth())
        self.addToRenderQueueButton.setSizePolicy(sizePolicy5)
        # The Designer pinned 200x35, and 200 was NARROWER than this button's own text ((measured 2026-11-28)
        # rendered "Add to Render Que…"). A button whose text is known must take its width from that text, not from a
        # literal: `size=(0, 35)` means "width from the content, height fixed" (the toolkit's own convention - the zoom
        # buttons use `size=(0, 30)`), so the label is never elided at any factor.

        # No stylesheet: a toolkit button paints itself; the deleted rule only repeated its own alignment.
        # The glyph is the bundled WHITE artwork; a raw `QIcon` painted it white on the light theme's white plate.
        # `themed_lazy` resolves it against the palette at paint time (the Button repaints on `theme_changed`).
        self.addToRenderQueueButton.setIcon(themed_lazy(u":/icons/icons/plus-circle.svg"))
        self.horizontalLayout_40.addWidget(self.addToRenderQueueButton)
        self.verticalLayout_32.addWidget(self.widget_25)
        self.widget_26 = QWidget(self.scrollAreaWidgetContents_4)
        self.widget_26.setObjectName(u"widget_26")
        # The same rule one level up: this host wraps the pane, and with a `Minimum` policy (no ShrinkFlag) the pane's
        # hint became the host's minimum, i.e. the column's - the clip survived either policy alone (measured 766 px
        # content at 1.0 ru). Both must shrink.
        host_policy = QSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        host_policy.setHeightForWidth(False)
        self.widget_26.setSizePolicy(host_policy)
        # The video-info pane: the pipeline plan (a card that speaks with no clip loaded) over three stacked toolkit
        # blocks (transition headline, facts grid, run card) that size themselves. No ceiling and no floor here - the
        # pane's vertical policy is Fixed, so its height is the content's
        # (the old 190 px floor made a short body always reach the same position; (measured 2026-11-26)).
        self.horizontalLayout_22 = QHBoxLayout(self.widget_26)
        self.horizontalLayout_22.setObjectName(u"horizontalLayout_22")
        scale_layout(self.horizontalLayout_22, margins=(0, 0, 0, 0))
        self._build_video_info_pane()
        self.horizontalLayout_22.addWidget(self.videoInfoPane)
        self.verticalLayout_32.addWidget(self.widget_26)
        # The list is a column of fixed rows; the layout's leftover height is NOT theirs to share. Without a spacer the
        # box layout hands the slack to the rows (each `QWidget` defaults to a Preferred vertical policy, which grows),
        # so a row was 47 px when the page had room and 30 px the moment a settings section took that room: every row
        # in the column changed height together and the tab looked like it was breathing (measured 2026-11-22 on a
        # 1920x1080 window: `inputFileContainer` 47 -> 30 px on one checkbox click, layout hint 779 -> 910). The spacer
        # takes the slack instead, so a row is always its own height and opening a section only inserts that section.
        self._settingsFiller = QSpacerItem(0, 0, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding)
        self.verticalLayout_32.addItem(self._settingsFiller)
        self.scrollArea_4.setWidget(self.scrollAreaWidgetContents_4)
        self.horizontalLayout_13.addWidget(self.scrollArea_4)
        self.verticalLayout_10.addWidget(self.widget_5)
        self.interpolateModelComboBox.setCurrentIndex(-1)
        # The glue's typed edge over this tab; every field is required, so a widget that stops being built fails
        # here (TypeError) instead of surfacing as an AttributeError or a silent `getattr(..., None)` at click time.
        self._handles = GeneralSettingsHandles(
            inputFileSelectButton=self.inputFileSelectButton,
            batchSelectButton=self.batchSelectButton,
            inputFileText=self.inputFileText,
            outputFileText=self.outputFileText,
            outputFileSelectButton=self.outputFileSelectButton,
            openOutputFolderButton=self.openOutputFolderButton,
            backendComboBox=self.backendComboBox,
            interpolateCheckBox=self.interpolateCheckBox,
            interpolateModelComboBox=self.interpolateModelComboBox,
            interpolationMultiplierSpinBox=self.interpolationMultiplierSpinBox,
            sloMoModeCheckBox=self.sloMoModeCheckBox,
            decompressCheckBox=self.decompressCheckBox,
            decompressModelComboBox=self.decompressModelComboBox,
            denoiseCheckBox=self.denoiseCheckBox,
            denoiseModelComboBox=self.denoiseModelComboBox,
            deblurCheckBox=self.deblurCheckBox,
            deblurModelComboBox=self.deblurModelComboBox,
            upscaleCheckBox=self.upscaleCheckBox,
            upscaleModelComboBox=self.upscaleModelComboBox,
            selectPytorchCustomModel=self.selectPytorchCustomModel,
            selectNCNNCustomModel=self.selectNCNNCustomModel,
            upscaleScaleSpinBox=self.upscaleScaleSpinBox,
            qualityPresetComboBox=self.qualityPresetComboBox,
            qualityPresetRow=self.qualityPresetRow,
            reuseMode=self.reuseMode,
            addToRenderQueueButton=self.addToRenderQueueButton,
            generalSettings=self.generalSettings,
            widget_5=self.widget_5,
            scrollArea_4=self.scrollArea_4,
            scrollAreaWidgetContents_4=self.scrollAreaWidgetContents_4,
            outputFileContainer=self.outputFileContainer,
            interpolationContainer=self.interpolationContainer,
            decompressContainer=self.decompressContainer,
            denoiseContainer=self.denoiseContainer,
            deblurCheckBoxContainer=self.deblurCheckBoxContainer,
            deblurContainer=self.deblurContainer,
            generalUpscaleContainer=self.generalUpscaleContainer,
            qualityPresetContainer=self.qualityPresetContainer,
        )
        # The page pass needs a QObject to walk; the relay is that object and forwards
        # `retranslate(lang)` to this builder (`src/ui/text/i18n.py`).
        i18n.bind_page(self, self.generalSettings)
        self.retranslate()
        # Every design number in this page is stated once in `_apply_scale`: the first run is construction, and the
        # follower re-runs it on a live factor change. After `retranslate` so the labels are final.
        self._scale = ScaleFollower(self.generalSettings, self._apply_scale)
        # The shell reads declarations off the PAGE WIDGET (not the discarded builder); attach the same methods so a
        # page registered by either path walks the same rows and the same nested slots.
        self.generalSettings.nav_rows = self.nav_rows
        self.generalSettings.decorate_navigation = self.decorate_navigation
        return self.generalSettings

    # -- keyboard navigation: one ordered set of rows ------------------------------------------------

    def nav_rows(self) -> list[QWidget]:
        """The page's navigable regions in visual order (top to bottom).

        Rows are CONTAINERS, never bare controls, and they do not overlap: a stage's checkbox row and its expanded
        parameter section are separate slots, so a control can be reached exactly once. Hidden stage sections are
        filtered by `ToolbarRowsSection._rows()` when the walk is built. The deck occupies one slot and the queue
        card one slot; their tables are nested sections (below) instead of extra rows of the page.
        """
        return [
            self.inputFileContainer,
            self.inputFileText,
            self.outputFileContainer,
            self.outputFileText,
            self.widget_3,                      # backend
            self.widget_35,                     # interpolation switch
            self.decompressModelContainer_2,
            self.denoiseCheckBoxContainer,
            self.deblurCheckBoxContainer,
            self.widget_38,                     # upscale switch
            # The four `*Container` PARAMETER blocks are not page rows: each lives inside its stage's card
            # (`interpolateParamsCard` -> `interpolateStagePanel` -> `deckTile_interpolate` -> `pipelineDeck`), so a
            # page row held controls that belong to the deck's nested island. `_slot_of` matched the page row first,
            # the island was bypassed and Down from a card control walked the page behind it (measured 2026-12-04 on
            # all five stages: the model combo moved to the stage panel or to the page's backend combo instead of the
            # next card row). A row must never contain another row's owner.
            # The deck is ONE slot and its OPEN CARD is a nested island: `generalUpscaleContainer` and
            # `qualityPresetContainer` live INSIDE the open stage panel (their parent chain runs through
            # `upscaleStagePanel`/`deckTile_upscale`), so listing them here made the page's row an ancestor of the
            # island's own row. `_slot_of` then matched the page row first, the island was bypassed, and Down from a
            # card control walked the page behind it (measured 2026-12-04: the model combo did not move on Down and Up
            # jumped to the page's backend combo). Rows must not contain another row's owner.
            self.pipelineDeck,
            self.widget_25,                     # add to queue
            self.infoPipelineCard,              # the video-info pane's ribbon row
            # ONE row for the card: the pin is the table's HEADER (`infoQueueStrip` is `infoQueueRows.header()`), so the
            # table's island already walks pin -> rows -> pin. Declaring the strip as a row of its own nested one row
            # inside another and Down from the pin returned to the pin (measured 2026-12-04).
            self.infoQueueCard,
        ]

    def nav_nested(self):
        """Slots whose content is a 2-D island, with edges that yield back to the page's row walk."""
        return (
            (self.pipelineDeck, self.pipelineDeck),
            (self.infoQueueCard, self.infoQueueRows),
        )

    def _deck_nav_rows(self):
        """The deck's island rows, with the custom-model pair on ONE visual line treated as ONE keyboard row.

        `TileDeck.nav_rows()` reports one element per focusable control (flat, sorted by global y then x), so the
        section's documented banding never runs inside an open card: a pair laid out side by side became two vertical
        stops (measured 2026-12-05 at the shipped width - Right from "Select Model (PyTorch...)" did nothing, Down moved
        to the NCNN button). The pair's line is the PAGE's fact, not the deck's: `_reflow_custom_model_row` decides
        whether the two buttons share a line or are stacked, so this provider folds them into one row exactly while
        `group_visual_rows` puts them in one band - and leaves them as two rows when the narrow card has stacked them.

        Every other row is passed through untouched, including the closed deck's tiles; the method is read on every key
        press, so a narrow -> wide reflow is picked up without rebuilding the section (the stale-list case).
        """
        rows = self._deck_nav_rows_base()
        first, second = self.selectPytorchCustomModel, self.selectNCNNCustomModel
        if not (first.isVisible() and second.isVisible()):
            return rows
        if not (any(row is first for row in rows) and any(row is second for row in rows)):
            return rows
        # The toolkit's own banding (the one `AutoNavigationSection` documents): one band while the pair is one line,
        # two bands once `_reflow_custom_model_row` has stacked them.
        from sli_ui_toolkit.managers import group_visual_rows

        if len(group_visual_rows([first, second])) != 1:
            return rows
        folded = []
        for row in rows:
            if row is first:
                folded.append([first, second])
            elif row is second:
                continue
            else:
                folded.append(row)
        return folded

    def decorate_navigation(self, section) -> None:
        """Shell seam: attach the deck and the queue table to their row slots, not as extra registered sections."""
        from ..navigation.page_navigation import decorate_nested

        decorate_nested(section, self.nav_nested, tag="general")

    # -- video-info pane (variant A: transition headline, facts grid, run card) ----------------------

    def _build_video_info_pane(self) -> None:
        """Build the pane once: the pipeline plan (a card of its own), the facts card, then the run card.

        Everything here is a toolkit control (`SurfacePanel`, `Text`, `ProgressBar`) in plain box layouts - no QSS, no
        custom paint, no hand-drawn rectangle. The states are built together and toggled by `set_video_info` /
        `set_pipeline`, so a language switch or a scale change only re-states text and design numbers, never rebuilds
        the tree.

        The PLAN card is separate from the rest because the two answer different questions: the pipeline is what the
        user configured (true before any video exists - the mockup's idle state), while the headline, the facts table
        and the run card describe a loaded clip and a run. The run card is separate again: it is the transport's plate
        (see the block that builds it), so it stays on screen when the clip-dependent blocks go.
        """
        self._video_values: dict[str, tuple[str, str]] | None = None
        self._pipeline: PipelineFacts | None = None
        self._run_frame = 0
        self._run_total = 0
        self._run_percent = 0.0
        self._run_eta = ""
        self._run_fps = ""
        self._run_state = "Idle"
        self._run_elapsed = "0:00:00"

        # The pane host paints nothing: the cards below carry the plates, and the page already paints `surface.page`.
        self.videoInfoPane = SurfacePanel(self.widget_26, background_token=None)
        self.videoInfoPane.setObjectName("videoInfoPane")
        self.videoInfoPane.setAccessibleDescription(u"")
        # HORIZONTAL `Ignored`, and that is the whole point of a wide label ((measured 2026-11-28)
        # settings). `MinimumExpanding` has no ShrinkFlag, so `qSmartMinSize` takes this pane's SIZE HINT as its
        # minimum - and the pipeline ribbon's grid hint is the summed text widths of five labels plus a model name
        # (measured: 744 px at 1.0 ru inside a 470 px viewport). `Ignored` says the pane takes the width the column
        # gives it and never votes on it; the cards below then wrap/elide inside that width.
        info_policy = QSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        info_policy.setHeightForWidth(False)
        self.videoInfoPane.setSizePolicy(info_policy)
        self.videoInfoLayout = QVBoxLayout(self.videoInfoPane)
        scale_layout(self.videoInfoLayout, margins=(0, 0, 0, 0))
        self.videoInfoLayout.setSpacing(scaled_px(INFO_BLOCK_GAP_PX))

        # -- the plan: the pipeline ribbon (variant A), a card of its own above the fill ------------------
        self.infoPipelineCard = SurfacePanel(self.videoInfoPane, background_token="surface.list",
                                             radius=scaled_px(INFO_CARD_RADIUS_PX))
        self.infoPipelineCard.setObjectName("videoInfoPipelineCard")
        pipeline_layout = QVBoxLayout(self.infoPipelineCard)
        scale_layout(pipeline_layout, margins=(0, 0, 0, 0))
        scale_layout(pipeline_layout, spacing=0)

        # The chain strip sits on the info card's own substrate (`surface.list`); the contrast comes from the track
        # and accent tokens, not from painting the band a different colour. No frame anchors/pictograms/labels.
        self.infoRibbonStrip = SurfacePanel(self.infoPipelineCard, background_token="surface.list",
                                            radius=scaled_px(INFO_RIBBON_STRIP_RADIUS_PX))
        self.infoRibbonStrip.setObjectName("videoInfoRibbonStrip")
        self.infoRibbonStripLayout = QHBoxLayout(self.infoRibbonStrip)
        scale_layout(self.infoRibbonStripLayout,
                     margins=(INFO_RIBBON_STRIP_PAD_PX, INFO_RIBBON_STRIP_PAD_PX,
                              INFO_RIBBON_STRIP_PAD_PX, INFO_RIBBON_STRIP_PAD_PX),
                     spacing=INFO_RIBBON_STRIP_GAP_PX)

        ribbon_host = QWidget(self.infoRibbonStrip)
        # The grid host is the whole stage area - there is no left/right frame anchor or frame count.
        self.infoRibbonHost = ribbon_host
        self.infoRibbonStripLayout.addWidget(ribbon_host, 1)
        # A GRID with ONE cell per stage: a band is the stage's Button and the gutter under it. Everything INSIDE the
        # cell - the 16 px track band with its line/node/active underline, the 4 px gap, and the three rows - is a
        # REGION of that one Button, so the plate the pointer lights is the cell and not the three rows (`QSpacerItem`
        # may not come back to this page - `tests/test_toolkit_native.py::test_no_new_spacer_items`). Every stage
        # shares the same rows, so two stage names can never sit at different heights.
        self.infoRibbonLayout = QGridLayout(ribbon_host)
        scale_layout(self.infoRibbonLayout, margins=(0, 0, 0, 0))
        self.infoRibbonLayout.setHorizontalSpacing(scaled_px(INFO_RIBBON_BUTTON_GAP_PX))
        self.infoRibbonLayout.setVerticalSpacing(0)
        #: stage key -> `{"button": Button}` - ONE widget per stage, whose two REGIONS paint the track (line, node
        #: dot, active underline) and the three rows (`INFO_STAGE_*_REGION`). Kept keyed by stage because a repaint
        #: re-states the button's rows, the track's colour/path and the stage's accent.
        self.infoStages: dict[str, dict] = {}
        #: stage key -> the enabled flag the accent path was last built for (path rebuilt only on a move).
        self._infoStageEnabled: dict[str, bool] = {}
        #: stage key -> the `ButtonRow`s the button currently carries, i.e. exactly what is painted. Kept beside the
        #: widgets because a Button has no public rows getter and a repaint is the only place the words are resolved.
        self.infoStageRows: dict[str, list[ButtonRow]] = {}
        #: How many stages per ribbon row the current arrangement holds, and the `(stages per row, width class)` it was
        #: chosen at. The width class is the per-stage minimum resolved at the factor in force, so a drag at one factor
        #: costs one rebuild per column boundary while a factor change re-arranges once (all its design numbers move).
        self._ribbon_columns = len(INFO_STAGE_ORDER)
        self._ribbon_reflow_key: tuple[int, int, int] | None = None
        #: Whether a real width has been resolved yet. A newly built child has a placeholder geometry (100 px) and the
        #: page is built before it is laid out, so until the host's first Resize the arrangement stays the shipped one
        #: instead of stacking five stages in a width that means nothing.
        self._ribbon_width_known = False
        #: The rebuilds so far - the counter that says a splitter drag is not a per-pixel re-layout.
        self._ribbon_rebuilds = 0
        self._ribbon_rebuilding = False
        #: Reentrancy guard for `_apply_ribbon_rows`: its geometry propagation can deliver the card's Resize back into
        #: `_reflow_ribbon` before the height just stated has settled.
        self._ribbon_applying_rows = False
        #: One pointer filter per cell, built with the cell and kept here so the list is inspectable (the parent keeps
        #: them alive too). Never rebuilt: a reflow only re-places the buttons.
        self._stage_hover_filters: list[_RibbonStageHoverFilter] = []
        #: stage key -> the `main` region's `override_bg_color` from BEFORE the pointer entered it (`None` at rest). The
        #: leave restores exactly that, so a future resting colour on `main` cannot be wiped by a hover.
        self._stage_hover_restore: dict[str, QColor | None] = {}
        for stage_key, _share in INFO_STAGE_ORDER:
            # `Ignored` horizontally: a model name is long and a stage is ~80 px, so the button takes what the grid
            # gives it and its rows elide - its own text must never become the page's minimum width
            # (`test_general_tab_fit`). `Fixed` vertically because `_apply_ribbon_rows` states the height the cell needs
            # (the rail, its gap and the rows).
            narrow = QSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            # `bare`, not `ghost` ((measured 2026-12-02), screenshot of the five cells: "вот тут 5 кнопок - нужно прозрачный
            # сделать ховер"). A cell IS the card's surface - the rail, the rows and the chevron are painted regions of
            # it - so a ghost hover washed a plate over all five cells under the pointer. `bare` paints no fill in any
            # state; the hover is the PAGE's now (`_RibbonStageHoverFilter`): one cell under the pointer, never five.
            button = Button(parent=ribbon_host, variant=BARE_VARIANT, size=(0, 0),
                            content_align=Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter,
                            regions=self._stage_regions(stage_key))
            button.setObjectName(f"videoInfoStage{stage_key}")
            button.setSizePolicy(narrow)
            button.setMinimumWidth(0)
            hover_filter = _RibbonStageHoverFilter(self, stage_key)
            button.installEventFilter(hover_filter)
            self._stage_hover_filters.append(hover_filter)
            # A click on the cell opens that stage's card (measured 2026-12-04). The tile id comes from the page's own
            # map (`INFO_STAGE_TILE_IDS`), never from the painted - and translated - caption; the lambda carries it so
            # the connection cannot read a label later.
            #
            # A REAL pointer click on a THREE-REGION button is the toolkit's `regionClicked(id)`, not the widget-level
            # `clicked`: measured 2026-12-05 on this clone, `QTest.mouseClick` on a `Button(regions=[...])` emits
            # regionPressed/regionReleased/regionClicked and NEVER pressed/clicked, while `.click()` bypasses the
            # region path and emits `clicked` alone. The old connection listened to `clicked`, so every test that
            # called `.click()` was green and every real click in the window did nothing (the user's screenshot).
            # `clicked` stays connected for the OTHER activation path the same control states: a focused cell answers
            # Space/Return with pressed/released/clicked, and that must open the card too. A real click emits only the
            # region signal, so the two listeners never fire for one press.
            button.regionClicked.connect(
                lambda _region_id, tile_id=INFO_STAGE_TILE_IDS[stage_key]: self._toggle_stage_card(tile_id))
            button.clicked.connect(
                lambda tile_id=INFO_STAGE_TILE_IDS[stage_key]: self._toggle_stage_card(tile_id))
            self.infoStages[stage_key] = {"button": button}
        # The shipped arrangement, placed before any width exists; the first Resize re-arranges it if the column cannot
        # hold five (a page built in a narrow window starts stacked instead of flashing five slivers).
        self._rebuild_ribbon(self._ribbon_columns)
        self._ribbon_filter = _RibbonReflowFilter(self)
        # ONE watch point: the card the ribbon paints in. It is the ribbon's width source, so its Resize is the trigger;
        # watching the host and the pane as well only made the same question arrive two or three times per layout.
        self.infoPipelineCard.installEventFilter(self._ribbon_filter)
        # A `Text(color_token=...)` follows the theme by itself; a `ButtonRow.color` is a QColor resolved once, so the
        # rows have to be restated when the palette moves. The page's one painter (`_render_pipeline`) is the listener:
        # a switch re-resolves the muted colour and the button repaints, same as a language switch restates the words.
        from sli_ui_toolkit.theme import ThemeManager
        self._theme_relay = _ThemeRepaintRelay(self)
        ThemeManager.get_instance().theme_changed.connect(self._theme_relay.refresh)
        pipeline_layout.addWidget(self.infoRibbonStrip)

        self.videoInfoLayout.addWidget(self.infoPipelineCard)

        # -- the filled state: the facts card, which describes a clip ---------------------------------
        # (the run card is NOT in here: it is the transport's plate at the column's bottom and paints in both states -
        # see the block below.)
        self.infoFilled = QWidget(self.videoInfoPane)
        self.infoFilled.setObjectName("videoInfoFilled")
        filled_layout = QVBoxLayout(self.infoFilled)
        scale_layout(filled_layout, margins=(0, 0, 0, 0))
        filled_layout.setSpacing(scaled_px(INFO_BLOCK_GAP_PX))

        # Block 1 + 2 share one card: the headline, a hairline, then two columns x three rows of facts.
        # The facts are the BOTTOM HALF of the plan card, not a plate of their own: one card states the result, the
        # stage path and the clip's own facts (measured 2026-12-02; mockup
        # projects/rve/docs/design/mockups/panel-2026-12-02/panel.html).
        # `infoFilled` IS that half - no second widget stands between it and the rows, so the bare-wrapper ratchet
        # (`test_no_new_bare_wrapper_widgets`) does not grow for a container that already exists.
        self.infoFactsCard = self.infoFilled
        facts_card_layout = filled_layout
        scale_layout(facts_card_layout, margins=(0, 0, 0, 0))
        scale_layout(facts_card_layout, spacing=0)

        transition = QWidget(self.infoFactsCard)
        self.infoTransitionLayout = QHBoxLayout(transition)
        self.infoTransitionLayout.setSpacing(scaled_px(INFO_COLUMN_GAP_PX))
        self.infoTransitionLayout.setAlignment(Qt.AlignmentFlag.AlignVCenter)
        self.infoSizeIn = Text(parent=transition)
        apply(self.infoSizeIn, GROUP_TITLE_PT, bold=True, family=INFO_MONO_FAMILY)
        self.infoSizeOut = Text(parent=transition)
        apply(self.infoSizeOut, GROUP_TITLE_PT, bold=True, family=INFO_MONO_FAMILY)
        self.infoMetaIn = Text(parent=transition, color_token="label.text.muted")
        apply(self.infoMetaIn, CAPTION_PT)
        self.infoMetaOut = Text(parent=transition, color_token="label.text.muted")
        apply(self.infoMetaOut, CAPTION_PT)
        # Each side is its own column (size over its meta line); `addStretch` inside the column is not needed because
        # both sides take an equal share of the row and the tag is pushed to the right by the second share.
        for size_label, meta_label in ((self.infoSizeIn, self.infoMetaIn), (self.infoSizeOut, self.infoMetaOut)):
            side = QWidget(transition)
            side_layout = QVBoxLayout(side)
            scale_layout(side_layout, margins=(0, 0, 0, 0))
            scale_layout(side_layout, spacing=1)
            side_layout.addWidget(size_label)
            side_layout.addWidget(meta_label)
            self.infoTransitionLayout.addWidget(side, 1)
            if size_label is self.infoSizeIn:
                self.infoArrow = Text(parent=transition, text=u"\u2192", color_token="label.text.muted")
                apply(self.infoArrow, GROUP_TITLE_PT, family=INFO_MONO_FAMILY)
                self.infoTransitionLayout.addWidget(self.infoArrow, 0,
                                                    Qt.AlignmentFlag.AlignVCenter)
        # No tag: the "Nx upscale" plate was a second statement of the two resolutions in the same row (owner,
        # 2026-12-09). The names stay as None so a caller asking for them reads "there is no tag".
        self.infoTagPlate = None
        self.infoTag = None
        facts_card_layout.addWidget(transition)

        self.infoHairlines: list[SurfacePanel] = []
        self.infoColumnHairlines: list[SurfacePanel] = []
        self.infoCellLayouts: list[QHBoxLayout] = []
        self.infoFactLabels: dict[str, Text] = {}
        self.infoFactValues: dict[str, Text] = {}

        def add_hairline() -> None:
            hairline = SurfacePanel(self.infoFactsCard, background_token="separator.color")
            hairline.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            facts_card_layout.addWidget(hairline)
            self.infoHairlines.append(hairline)

        add_hairline()
        fact_pairs = (("Encoder:", "Container:"), ("Color Space:", "Pixel Format:"),
                      ("Bit Depth:", "Is HDR:"))
        for index, pair in enumerate(fact_pairs):
            fact_row = QWidget(self.infoFactsCard)
            fact_row_layout = QHBoxLayout(fact_row)
            scale_layout(fact_row_layout, margins=(0, 0, 0, 0))
            scale_layout(fact_row_layout, spacing=0)
            for column, key in enumerate(pair):
                if column:
                    column_hairline = SurfacePanel(fact_row, background_token="separator.color")
                    column_hairline.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding)
                    fact_row_layout.addWidget(column_hairline)
                    self.infoColumnHairlines.append(column_hairline)
                cell = QWidget(fact_row)
                cell_layout = QHBoxLayout(cell)
                scale_layout(cell_layout, spacing=8)
                label = Text(parent=cell, color_token="label.text.muted")
                apply(label, CAPTION_PT)
                value = Text(parent=cell, alignment=Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                apply(value, CAPTION_PT, family=INFO_MONO_FAMILY)
                cell_layout.addWidget(label)
                if key == "Encoder:":
                    # A user command can be far wider than this column (F5). The value scrolls in its own HORIZONTAL
                    # OverlayScrollArea, and `reserve_scrollbar_space=False` keeps the overlay bar off the row's
                    # height. The content is resizable but its minimum width IS the value's whole text, so a long
                    # command keeps it wider than the viewport and the native horizontal axis grows, while a short
                    # one fits - the facts card never widens. The caption stays `Encoder` - WHICH of the two encoder
                    # facts it reports is stated by the cell's tooltip, not by a painted suffix.
                    #
                    # NO SPACER IN THIS CELL (measured 2026-12-09): the other cells push their value to the right
                    # edge, but this one is the longest text on the page, so the stretch left the scroller 35-177 px
                    # wide - the command was invisible and the bar had nothing to drag. The scroller takes every
                    # pixel after the caption, so the value starts next to `Encoder` and the viewport is most of the
                    # cell. The bar keeps the toolkit's default behaviour (hide 1.2 s after scrolling, back on
                    # hover): a deviation here would be one scroll area behaving unlike every other in the app.
                    encoder_scroll = OverlayScrollArea(cell, content_inset=0, reserve_scrollbar_space=False,
                                                      corner_radius=0)
                    encoder_scroll.setObjectName("encoderFactScroll")
                    encoder_scroll.setWidgetResizable(True)
                    encoder_content = QWidget(encoder_scroll)
                    encoder_content_layout = QHBoxLayout(encoder_content)
                    scale_layout(encoder_content_layout, margins=(0, 0, 0, 0), spacing=0)
                    encoder_content_layout.setAlignment(Qt.AlignmentFlag.AlignVCenter)
                    encoder_content_layout.addWidget(value)
                    encoder_scroll.setWidget(encoder_content)
                    # NOTHING SCROLLS VERTICALLY HERE, and the widget must not say otherwise: an
                    # `OverlayScrollArea` reserves a bar's thickness in `minimumSizeHint` (measured 2026-12-09:
                    # 68 px against a 16 px line at scale 1.0), so a cell that only ever scrolls sideways made
                    # its whole fact ROW twice as tall as its neighbours - the row pair shares one height, so
                    # Container grew with it. Pinning the height to the value's own line keeps the row the
                    # height of every other fact.
                    encoder_scroll.setFixedHeight(max(1, value.sizeHint().height()))
                    self.encoderFactScroll = encoder_scroll
                    cell_layout.addWidget(encoder_scroll, 1)
                else:
                    cell_layout.addStretch(1)
                    cell_layout.addWidget(value)
                self.infoCellLayouts.append(cell_layout)
                self.infoFactLabels[key] = label
                self.infoFactValues[key] = value
                fact_row_layout.addWidget(cell, 1)
            facts_card_layout.addWidget(fact_row)
            if index < len(fact_pairs) - 1:
                add_hairline()
        # The clip block (result header + facts) is the card's lower half; `_render_video_info` hides it when there is
        # nothing to describe, and the card then holds the plan alone - the state the user painted before any clip.
        pipeline_layout.addWidget(self.infoFilled)

        # Block 3: the run card - the counters, the toolkit bar, then the transport itself with fps/status/elapsed.
        #
        # ONE card (measured 2026-12-02): this block used to be a card
        # of its own inside `infoFilled`, while the play/kill buttons and a second bar stood in the transport row at the
        # column's bottom. Two plates said the same thing and two bars could disagree about the same render. The host
        # now hands its plate in (`_run_card_host`, `proc_page.widget_13`) and this page fills it with the three rows
        # the mockup draws: the counters, the ONE bar, then the transport on the left and the readouts on the right.
        #
        # Why the card lives at the column's bottom and not inside `infoFilled`: the transport is what STARTS a render,
        # so its buttons must stay pressable with no clip loaded and while another settings tab is open. `infoFilled`
        # disappears on both (its early return in `_render_video_info` is unchanged and still hides the facts), so a
        # card built there would take the only render control off screen. The card therefore paints in both states: with
        # no clip it states the idle numbers (`frame 0 / -`, `0% - - left`, `- fps`, `Idle`, `0:00:00 elapsed`).
        if self._run_card_host is not None:
            self.infoRunCard = self._run_card_host
        else:
            # No host: the same card, its own plate. Keep the shape identical, so a standalone page measures what the
            # real page shows (the card is NOT a child of `infoFilled` in either case, and it is added BELOW the facts
            # - where the transport stands on the real page - just after them).
            self.infoRunCard = SurfacePanel(self.videoInfoPane, background_token="surface.list",
                                            radius=scaled_px(INFO_CARD_RADIUS_PX))
            self.infoRunCard.setObjectName("videoInfoRunCard")
        self.infoRunLayout = QVBoxLayout(self.infoRunCard)
        self.infoRunLayout.setSpacing(scaled_px(INFO_RUN_GAP_PX))

        # Row 1: the frame counter and the percent/remaining caption. One shrinkable group, so neither line's text can
        # become the card's minimum width (see `_shrinkable`).
        self.infoRunCounters = QWidget(self.infoRunCard)
        self.infoRunCounters.setObjectName("videoInfoRunCounters")
        self.infoRunCounters.setSizePolicy(self._shrinkable(self.infoRunCounters.sizePolicy()))
        self.infoRunCountersLayout = QHBoxLayout(self.infoRunCounters)
        scale_layout(self.infoRunCountersLayout, margins=(0, 0, 0, 0))
        self.infoRunCountersLayout.setSpacing(scaled_px(INFO_RUN_ITEM_GAP_PX))
        self.infoFrameLine = Text(parent=self.infoRunCounters)
        apply(self.infoFrameLine, CAPTION_PT, family=INFO_MONO_FAMILY)
        self.infoRemainingLine = Text(parent=self.infoRunCounters, color_token="label.text.muted",
                                      alignment=Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        # Named for the control surface and for the typography test: this is the caption-scale text the shell builds
        # (the transport row's own caption line was removed 2026-11-28, so the run card is the surviving example).
        self.infoRemainingLine.setObjectName("videoInfoRemaining")
        apply(self.infoRemainingLine, CAPTION_PT, family=INFO_MONO_FAMILY)
        self.infoRunCountersLayout.addWidget(self.infoFrameLine)
        self.infoRunCountersLayout.addStretch(1)
        self.infoRunCountersLayout.addWidget(self.infoRemainingLine)
        self.infoRunLayout.addWidget(self.infoRunCounters)

        # Row 2: the ONE bar. `_render_run_status` is its only writer (`setRange`/`setValue` from the same frame/total
        # pair the counters are painted from), so no second bar and no second source can exist.
        self.infoProgress = ProgressBar(self.infoRunCard, height=INFO_BAR_HEIGHT_PX)
        self.infoProgress.setObjectName("videoInfoProgress")
        self.infoRunLayout.addWidget(self.infoProgress)

        # Row 3: the transport's two buttons on the left (the host inserts them into `infoRunActions`), then the
        # readouts: the fps pill, the state, and the elapsed clock at the card's right edge.
        self.infoRunFoot = QWidget(self.infoRunCard)
        self.infoRunFoot.setObjectName("videoInfoRunFoot")
        # A row of controls is as tall as its controls (the toolkit buttons are exactly their hint); the card itself is
        # `Fixed` too, so the height never becomes a share of the column's leftover space.
        self.infoRunFoot.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self.infoRunFootLayout = QHBoxLayout(self.infoRunFoot)
        scale_layout(self.infoRunFootLayout, margins=(0, 0, 0, 0))
        self.infoRunFootLayout.setSpacing(scaled_px(INFO_RUN_ITEM_GAP_PX))
        #: The slot the transport's controls stand in - `ProcPagePage` adds the play button and the kill layout here, so
        #: the controls stay the transport's (`page_handles.proc`) while their plate is the run card.
        self.infoRunActions = QHBoxLayout()
        self.infoRunActions.setSpacing(scaled_px(INFO_ACTION_GAP_PX))
        self.infoRunFootLayout.addLayout(self.infoRunActions)
        # The readouts travel as ONE group that takes no vote on the card's width (`Ignored`, see `_shrinkable`): the
        # splitter can drag the column narrow, and four labels' full text as a minimum would overflow the plate before
        # the two buttons ever elided. The group is where the leftover row width goes, so the pill/state cluster is
        # centred between the buttons and the clock, as the mockup draws it.
        self.infoRunReadouts = QWidget(self.infoRunFoot)
        self.infoRunReadouts.setObjectName("videoInfoRunReadouts")
        self.infoRunReadouts.setSizePolicy(self._shrinkable(self.infoRunReadouts.sizePolicy()))
        self.infoRunReadoutsLayout = QHBoxLayout(self.infoRunReadouts)
        scale_layout(self.infoRunReadoutsLayout, margins=(0, 0, 0, 0))
        self.infoRunReadoutsLayout.setSpacing(scaled_px(INFO_RUN_ITEM_GAP_PX))
        # The fps readout stands NEXT TO the transport (measured 2026-12-02),
        # not with the status and the clock at the far right: it describes the render the two buttons drive. Inside it the
        # LABEL sits left and the NUMBER right, and the number's own column reserves three digits from the start, so a
        # render that climbs 9 -> 10 -> 100 fps never resizes the plate or shifts what is beside it.
        self.infoFpsPlate = SurfacePanel(self.infoRunFoot, background_token="card.chip.background",
                                         radius=scaled_px(INFO_PILL_RADIUS_PX))
        self.infoFpsPlate.setObjectName("videoInfoFpsPlate")
        self.infoFpsLayout = QHBoxLayout(self.infoFpsPlate)
        self.infoFpsLayout.setSpacing(scaled_px(INFO_FPS_LABEL_GAP_PX))
        self.infoFpsLabel = Text(parent=self.infoFpsPlate, color_token="label.text.muted")
        apply(self.infoFpsLabel, CAPTION_PT)
        self.infoFps = Text(parent=self.infoFpsPlate, color_token="accent",
                            alignment=Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        apply(self.infoFps, CAPTION_PT, family=INFO_MONO_FAMILY)
        self.infoFpsLayout.addWidget(self.infoFpsLabel)
        self.infoFpsLayout.addStretch(1)
        self.infoFpsLayout.addWidget(self.infoFps)
        # Directly after the play/kill pair: the readout belongs to the buttons it describes.
        self.infoRunFootLayout.addWidget(self.infoFpsPlate)
        self.infoStatus = Text(parent=self.infoRunReadouts, color_token="label.text.muted")
        apply(self.infoStatus, CAPTION_PT)
        self.infoElapsed = Text(parent=self.infoRunReadouts, color_token="label.text.muted",
                                alignment=Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, elide=True)
        apply(self.infoElapsed, CAPTION_PT, family=INFO_MONO_FAMILY)
        self.infoRunReadoutsLayout.addStretch(1)
        self.infoRunReadoutsLayout.addWidget(self.infoStatus)
        self.infoRunReadoutsLayout.addStretch(1)
        self.infoRunReadoutsLayout.addWidget(self.infoElapsed)
        self.infoRunFootLayout.addWidget(self.infoRunReadouts)
        self.infoRunLayout.addWidget(self.infoRunFoot)

        # (`infoFilled` is inside the plan card now - see the block above.)
        if self._run_card_host is None:
            # The standalone page's card sits where the transport stands on the real page: under the facts.
            self.videoInfoLayout.addWidget(self.infoRunCard)

        # -- the compact Render Queue card: the queue's rows as BUTTONS, four visible, under the run card --------
        # User (2026-12-02): *"в виджете queue нужно тоже всё переделать на кнопки"* - every row is a toolkit
        # `Button` in a three-column table (Exports / Properties / Status), not a painted `TextListWidget` row. The
        # model is still `RenderQueue` (the glue hands this view the SAME `QueueRowSource` the tab's painter carries),
        # so this is a second VIEW of one queue, never a second owner. It is a sibling of `infoFilled` (not a child)
        # because a queue exists with no clip loaded, and the card must say so there instead of disappearing behind
        # the pane's placeholder rule.
        self._queue_preview_names: list[str] | None = None
        self.infoQueueCard = SurfacePanel(self.videoInfoPane, background_token="surface.list",
                                          radius=scaled_px(INFO_CARD_RADIUS_PX))
        self.infoQueueCard.setObjectName("videoInfoQueueCard")
        self.infoQueueLayout = QVBoxLayout(self.infoQueueCard)
        scale_layout(self.infoQueueLayout, spacing=0)
        # The card's own inset, stated HERE as well as on every scale pass (`_apply_info_scale`): the band may not sit
        # flush against the rounded top edge, and the top margin is the same design inset as the other three - the
        # user's second half of 2026-12-02 (*"сделать закругления у окна и отступ сверху"*).
        card_inset = scaled_px(INFO_CARD_INSET_PX)
        self.infoQueueLayout.setContentsMargins(card_inset, card_inset, card_inset, card_inset)
        # ONE widget for the queue: the SAME `RenderQueueTable` the Render Queue tab builds ((measured 2026-12-02):
        # *"Это что за выполнение двойной работы?"*). It owns the column band, the row area and the rows, so the card
        # states only the box it wants - FOUR rows, scrolling past that. The properties column, the fixed status block
        # and the width thresholds all belong to `src/ui/widgets/queue_table/`.
        #
        # `surface_token=None` - the card paints the plate, not the table's own `dialog.background` default. Measured
        # 2026-12-02 on the built page: the card did paint its 6 px radius and hold its 12 px margins, but the table's
        # body painted an OPAQUE SQUARE `dialog.background` (31,35,42) block 12 px inside the rounded `surface.list`
        # (44,49,60) card, and that block - not the card - is what the eye reads as the mini queue widget; the card's
        # arc and the inset above the band were a 12 px halo around it. One plate instead of a plate inside a plate:
        # the rounded card is the window, the band sits one inset below its top edge, and the rows keep their own
        # selection/hover plates. The row height and the four-visible-rows box are untouched (`visible_rows`).
        self.infoQueueRows = render_queue(rows=INFO_QUEUE_ROWS, parent=self.infoQueueCard,
                                          selection_mode="single", surface_token=None)
        self.infoQueueRows.setObjectName("videoInfoQueueRows")
        # The band and the pin are the table's own parts; the page keeps the names the glue and the probes read.
        self.infoQueueStrip = self.infoQueueRows.header()
        self.infoQueueStrip.setObjectName("videoInfoQueueStrip")
        self.infoQueuePin = Button(parent=self.infoQueueStrip,
                                   text=i18n.tr(INFO_QUEUE_PIN_LABEL),
                                   variant="surface",
                                   content_align=Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter,
                                   content_padding=(10, 5, 10, 5), corner_radius=10,
                                   size=(0, ROW_HEIGHT_PX))
        self.infoQueuePin.setObjectName("videoInfoQueuePin")
        self.infoQueueRows.set_action(self.infoQueuePin)
        self.infoQueueLayout.addWidget(self.infoQueueRows)
        self.infoQueueEmpty = Text(parent=self.infoQueueCard, color_token="label.text.muted", word_wrap=True)
        self.infoQueueEmpty.setObjectName("videoInfoQueueEmpty")
        apply(self.infoQueueEmpty, CAPTION_PT)
        self.infoQueueLayout.addWidget(self.infoQueueEmpty)
        self.videoInfoLayout.addWidget(self.infoQueueCard)
        # The colours are the palette's, resolved once here and restated on a theme/scale pass (a `ButtonRow.color`
        # is a QColor taken once - unlike a `Text(color_token=...)`, a row cannot follow the theme by itself).
        self._apply_queue_row_colors()
        # The card opens in its EMPTY state: one muted line, no four-row hole. The first glue sync (or the first
        # item) replaces it through `set_queue_preview_names`, the card's only content writer.
        self.set_queue_preview_names([])

    @staticmethod
    def _shrinkable(policy: QSizePolicy) -> QSizePolicy:
        """A readout GROUP's policy with the horizontal vote removed: it takes the width its row has left.

        A `Text`'s minimum is its full text, and a run card is three rows of strings that can be long ("frame 1000 /
        1000", "100% · 1:23:45 left", "0:00:08 elapsed"). The splitter can drag the column narrow, and `qSmartMinSize`
        would add every one of those widths up as the card's MINIMUM - the plate would then be wider than its strip and
        clip at the splitter (the overflow `test_transport_plate_padding` measures at a narrow column).

        The policy goes on the GROUP, never on the labels: the toolkit's `Text` re-states its own policy inside
        `_apply_style` (a font/colour change, i.e. every UI factor), so a policy set on a label survives only until the
        next style pass - measured while this card was being built: the labels were 0 px wide at 1.0 and their full hint
        at 1.5, because the factor change had re-stated `Preferred` over the `Ignored`. A plain `QWidget` has no style
        path of its own, so its `Ignored` holds: the group takes whatever width its row has left and its labels keep
        their natural hints inside that width.

        Returned rather than applied, so the caller states it on the widget itself
        (`self.group.setSizePolicy(self._shrinkable(...))`) and a reader can see which widget carries it.
        """
        # `QSizePolicy(policy)` is NOT portable: the copy constructor is rejected by the PySide6 the live window runs
        # (measured 2026-12-02: `QSizePolicy.__init__(QSizePolicy)` TypeError on startup, live.sh never reached the
        # control channel) while the test interpreter accepted it, so an offscreen-green tree could not boot. State the
        # three fields explicitly through the constructor signature every binding supports.
        relaxed = QSizePolicy(policy.horizontalPolicy(), policy.verticalPolicy(), policy.controlType())
        relaxed.setHorizontalPolicy(QSizePolicy.Policy.Ignored)
        return relaxed

    def set_pipeline(self, facts: PipelineFacts | None) -> None:
        """State the configured pipeline - the ribbon's ONE input, fed by `ProcessTab` from the settings the run reads.

        `None` means "nothing states a plan yet" (no render surface to read it from) and hides the card. A later
        language switch or scale change repaints from the stored facts, so the labels follow the catalogue while the
        pipeline itself does not move - the same rule the three filled blocks already follow.
        """
        if facts == self._pipeline:
            return
        self._pipeline = facts
        self._render_video_info(self._info_language or i18n.current_language())

    def set_video_info(self, values: dict[str, tuple[str, str]] | None) -> None:
        """Fill the pane. `values` is keyed by the `INFO_LABELS` keys ("FPS:", "Resolution:", ...) and each value is
        (input, output); None restores the nine-row placeholder. A language switch re-renders from the stored values."""
        previous = self._video_values
        if values is None:
            self._video_values = None
            self._reset_run_status()
        else:
            self._video_values = {
                key: (str(pair[0]), str(pair[1])) if isinstance(pair, (tuple, list)) and len(pair) >= 2
                else (str(pair), "")
                for key, pair in values.items()
            }
            total = _as_int(self._video_values.get("Frame Count:", ("", ""))[1])
            if previous is None or total != self._run_total:
                self._run_total = total
                self._run_frame = 0
                self._run_percent = 0.0
        self._render_video_info()

    def video_info_text(self) -> str:
        """The nine rows as the plain text the control probe reads ("FPS: 24.0 -> 24.0" per line), or "" when empty."""
        if self._video_values is None:
            return ""
        _, encoder_value = self.encoder_source()
        lines = []
        for key in INFO_LABELS:
            value_in, value_out = self._video_values.get(key, ("", ""))
            if key == "Encoder:":
                # The probe reads what the pane reports - one source for both (F5), not the row's key when the
                # user's command is what runs.
                value_out = encoder_value
            lines.append(f"{key} {value_in} -> {value_out}".rstrip())
        return "\n".join(lines)

    def set_encoder_command(self, command: str = "") -> None:
        """Declare which encoder fact will run: `""` = the Encoder row's setting, else the user's command line.

        `MainWindow.updateVideoGUIText` paints the row from `settings['encoder']`, and that is the truth only while
        the app generates the command. Once the user has typed one, the field is what executes (`SettingsTab` stops
        regenerating it) and the row's key is not - the pane then reported an encoder the run would not use
        (settings audit 2026-11-27, F5). `src/ui/tabs/SettingsTab.py::publishEncoderSource` owns the ownership flag and
        hands it here; the pane names the setting it read in the cell's label and tooltip.
        """
        command = (command or "").strip()
        if command == self._encoder_command:
            return
        self._encoder_command = command
        if self._video_values is not None:
            self._render_video_info(self._info_language)

    def encoder_source(self) -> tuple[str, str]:
        """`(the settings key read, the value reported)` - the Encoder cell's one source of truth.

        `("encoder", <row value>)` while the app generates the command line, `("encoder_command", <the command>)` while
        the user owns it. The label, the value, the tooltip and `video_info_text()` all read this pair, so the pane
        cannot state one encoder in its cell and another in the probe's text.
        """
        if self._encoder_command:
            return (ENCODER_SOURCE_COMMAND, self._encoder_command)
        row = (self._video_values or {}).get("Encoder:", ("", ""))[1]
        return (ENCODER_SOURCE_ROW, str(row))

    def set_run_status(self, *, frame: int | None = None, total: int | None = None,
                       percent: float | None = None, eta: str | None = None, fps: str | None = None,
                       status: str | None = None, elapsed: str | None = None) -> None:
        """State the run card's counters (`frame`, `total`, `percent`, `eta`, `fps`, `status`, `elapsed`).

        The pane is the block's owner; the process tick that knows these numbers is outside this page, so it hands
        them over here and the pane paints what it was given. Omitted arguments keep their current value.
        """
        if frame is not None:
            self._run_frame = max(0, int(frame))
        if total is not None:
            self._run_total = max(0, int(total))
        if percent is not None:
            self._run_percent = float(percent)
        if eta is not None:
            self._run_eta = str(eta)
        if fps is not None:
            self._run_fps = str(fps)
        if status is not None:
            self._run_state = str(status)
        if elapsed is not None:
            self._run_elapsed = str(elapsed)
        self._render_video_info()

    def reset_run_status(self) -> None:
        """Return the run card to its idle state - the tick's "no render is live" branch.

        `_reset_run_status` clears the stored counters; the repaint is unconditional because the card is the
        transport's plate: it is on screen with no clip loaded too, and a hidden-tree guard here would leave the last
        job's numbers frozen on the one card the user can still press.
        """
        self._reset_run_status()
        self._render_run_status()

    def _reset_run_status(self) -> None:
        self._run_frame = 0
        self._run_total = 0
        self._run_percent = 0.0
        self._run_eta = ""
        self._run_fps = ""
        self._run_state = "Idle"
        self._run_elapsed = "0:00:00"

    # -- the compact queue card (four visible rows, a column band, a pin) -------------------------------

    @property
    def infoQueueList(self):
        """The glue's name for the card's rows (`ProcessTab.installQueueRows` hands it the painter).

        It is the card's `RenderQueueTable` itself - the same class the Render Queue tab builds. The property keeps the
        one call site the page does not own working without teaching the glue about a second widget.
        """
        return self.infoQueueRows

    def queue_preview_rows(self) -> int:
        """How many rows the card's box holds at the factor in force - the visible-row contract, stated."""
        return INFO_QUEUE_ROWS

    def task_state(self):
        """The queue's one task state (fps + this task's clock + percent), or None when the model cannot answer.

        The card is a READER of the model, not a second owner of the numbers (defect 3/10, 2026-12-08). It reaches the
        state through the table it already binds (`infoQueueRows`) - the same `QueueRowSource` both views share - so
        the card, the queue cell and the row hover describe one task at one moment. A page built without a queue (a
        widget test, the standalone page) answers None and the card paints the values the tick handed it.
        """
        table = getattr(self, "infoQueueRows", None)
        source = table.source() if table is not None else None
        state_getter = getattr(source, "current_task_state", None) if source is not None else None
        if not callable(state_getter):
            return None
        return state_getter()

    def queue_preview_scroll_maximum(self) -> int:
        """The card's vertical scroll range - 0 while its four rows hold every item.

        Reads the view's own scroll bar: the test asserts that more items than fit scroll rather than grow the card.
        """
        return self.infoQueueRows.scroll_maximum()

    def set_queue_preview_names(self, names) -> None:
        """Mirror the render queue's rows into the compact card - the card's ONE content writer.

        The glue calls this with the model's names (the same list the Render Queue tab shows); the view builds one
        Button per job from the model it was handed (`QueueRowSource`), so a row's resolution, properties and status
        are the queue's own fields and never a re-parse of a painted line. An unchanged queue is a no-op, so a
        progress tick restates the rows (`refresh_queue_preview_rows`) without resetting the scroll position, and a
        language switch re-states the words, never the list object.
        """
        names = [str(name) for name in (names or ())]
        if names == self._queue_preview_names:
            return
        self._queue_preview_names = names
        self.infoQueueRows.set_rows(names)
        has_rows = bool(names)
        # The table hides its own row area (and its captions) when it has no rows; only the empty sentence is the
        # page's, because it replaces the four-row hole the table would otherwise be.
        self.infoQueueEmpty.setVisible(not has_rows)
        if not has_rows:
            self._render_queue_preview_text(self._info_language)
        # A row appears or the empty sentence goes: the card's height moves by a row area, and the pane's height with
        # it. Stated here, in this pass, so the cards under it do not jump on the paint that follows (reported
        # 2026-12-11: adding the first job to the queue moved the queue card's own rows two frames late).
        self._propagate_geometry(self.infoQueueCard)

    def refresh_queue_preview_rows(self) -> None:
        """Repaint the card's rows from the model - the one refresh call a state change already makes.

        Safe from the render thread: the view posts the restating to its own GUI thread instead of writing a widget
        from a worker (the old list only needed `update()`, which was thread-safe by construction).
        """
        self.infoQueueRows.refresh()

    def _apply_queue_row_colors(self) -> None:
        """Hand the card the row palette (restated on a theme or scale pass).

        The mapping itself lives in `queue_table.queue_row_colors()`: the Render Queue TAB is the same table widget and
        was resolving nothing at all, so one host had colours and the other did not. One mapping, and the table
        re-resolves it on `theme_changed` by itself - this call keeps the card's own scale/theme pass explicit.
        """
        # surface_token=None: the card's ground is its own surface.list plate, so the palette steps clear of it.
        self.infoQueueRows.set_colors(queue_row_colors(surface_token=None))

    def _render_queue_preview_text(self, language: str | None = None) -> None:
        """The card's one sentence and its column captions, from the catalogue - restated on every pane pass."""
        self.infoQueueEmpty.setText(i18n.translate(INFO_QUEUE_EMPTY, language))
        self.infoQueueStrip.set_language(language)
        self.infoQueueRows.set_language(language)

    @staticmethod
    def _fact_name(key: str, language: str | None) -> str:
        """A facts-grid name from the catalogue, without the row's trailing colon (the mockup's cell labels)."""
        return i18n.translate(_INFO_LABEL_KEYS[key], language).rstrip(":").strip()

    @staticmethod
    def _meta_line(fps: str, frames: str, language: str | None) -> str:
        """`24 fps · 493 frames` under one side of the headline, from that side's own values."""
        parts = []
        if fps:
            parts.append(f"{fps} {i18n.translate('ui.process.general_settings.unit_fps', language)}")
        if frames:
            parts.append(f"{frames} {i18n.translate('ui.process.general_settings.unit_frames', language)}")
        return " · ".join(parts)

    def _render_video_info(self, language: str | None = None) -> None:
        """Repaint the pane from the STORED values at ``language`` - the plan alone when there are none.

        This is the only writer of the pane's text. A language switch calls it again, so the row names follow the
        catalogue while every value stays byte-identical (the regression the old line-rewriting relabel guarded).
        """
        self._info_language = i18n.current_language() if language is None else language
        language = self._info_language
        self._render_pipeline(language)
        # ONE card holds the plan and the clip block; it is on screen when either has something to state.
        self.infoPipelineCard.setVisible(self._pipeline is not None or self._video_values is not None)
        # The queue card's one sentence follows the same rule (a language switch must not touch its list).
        self._render_queue_preview_text(language)
        # The run card paints in BOTH states: it is the transport's plate too, so it stays on screen with no clip (idle
        # numbers) - unlike the facts below it, which describe a clip and are hidden with one absent (`infoFilled`'s
        # early return, unchanged). It is the only writer of the card, so a language switch and the tick agree.
        self._render_run_status(language)
        if self._video_values is None:
            # Nothing to describe: the facts card is invisible rather than a labelled skeleton (owner,
            # 2026-11-26: "зачем мы это рисуем пока не выбрано ни одно видео? Какой-то рудимент"). The host paints
            # nothing of its own, so a hidden card collapses the block completely. The PLAN stays: it is what the user
            # configured, and with no clip loaded it is the whole answer. The RUN card stays too (painted above), and
            # that is deliberate: it carries the transport that starts a render. No sentence explains the empty state
            # any more (measured 2026-12-04) - the plan above it is the statement.
            self.infoFilled.setVisible(False)
            self._propagate_geometry(self.infoFilled)
            return

        self.infoFilled.setVisible(True)
        get = self._video_values.get
        resolution_in, resolution_out = get("Resolution:", ("", ""))
        fps_in, fps_out = get("FPS:", ("", ""))
        frames_in, frames_out = get("Frame Count:", ("", ""))
        self.infoSizeIn.setText(resolution_in or u"\u2014")
        self.infoSizeOut.setText(resolution_out or u"\u2014")
        self.infoMetaIn.setText(self._meta_line(fps_in, frames_in, language))
        self.infoMetaOut.setText(self._meta_line(fps_out, frames_out, language))
        source_key, encoder_value = self.encoder_source()
        for key, widget in self.infoFactLabels.items():
            name = self._fact_name(key, language)
            # The caption is the catalogue name ALONE - never a `(encoder_command)` suffix. WHICH fact the cell
            # reports is carried by its tooltip below, so a long source name cannot deform the facts grid.
            widget.setText(name)
        for key, widget in self.infoFactValues.items():
            if key == "Encoder:":
                # The cell states the PAIR (source codec -> encoder), exactly as Container states `mov -> mkv`; the full
                # command is the tooltip below, not a cell that elides mid-flag (measured 2026-12-09).
                value_in, value_out = get(key, ("", ""))
                if value_in and value_out and value_in != value_out:
                    widget.setText(f"{value_in} \u2192 {value_out}")
                else:
                    widget.setText(value_out or value_in or u"\u2014")
            else:
                value_in, value_out = get(key, ("", ""))
                # The pair is (source, plan) and the card used to paint the PLAN alone, so a 10-bit bt709 source
                # read `8 bit` / `yuv420p` with auto-HDR off and nothing said which of the two it was (owner,
                # 2026-12-09: "there is 10 bit and yuv420p10le, why 8?"). When they differ the cell states both.
                if value_in and value_out and value_in != value_out:
                    widget.setText(f"{value_in} \u2192 {value_out}")
                else:
                    widget.setText(value_out or u"\u2014")
        encoder_cell = self.infoFactValues.get("Encoder:")
        if encoder_cell is not None:
            # The command alone. The key that used to prefix it named the SETTINGS ROW the value came from, which is
            # provenance nobody reading a tooltip needs.
            tooltip = self._encoder_command or encoder_value or ""
            encoder_cell.setToolTip(tooltip)
            encoder_cell.setStatusTip(tooltip)

        # No tag to update: the resolution row states both sizes (see the build site).
        # THE NEIGHBOURS SEE THE CLIP BLOCK IN THIS PASS. A clip makes `infoFilled` visible, which is the plan card's
        # height and therefore the run and queue cards' position: `setVisible` POSTS a LayoutRequest, and the paint
        # that follows the load (an update was already requested) is served from the OLD placement - the pane's rows
        # then jump a couple of frames later (reported 2026-12-11, the same shape as the ribbon's band). Activating
        # the chain states the new geometry before anything paints it. Start at the block that MOVED: the chain has
        # to clear the size its parent layout cached for it, and starting at the pane left that cache answering the
        # old hint (measured 2026-12-11: the pane stayed 419 px with a 171 px hint until the next event loop turn).
        self._propagate_geometry(self.infoFilled)

    def _stage_regions(self, stage_key: str) -> list[ButtonRegion]:
        """The three regions one stage's Button is made of, in paint order.

        `main` is FIRST because the toolkit paints a `group=` as a single fill: the first member's background is the
        united group rect (the whole cell) and its siblings' fills are empty, so the plate - the wash the user's
        screenshot shows - belongs to the rows region and covers the track band as well. The rail (the neutral
        connecting line) and the accent (the stage's ring/dot and active underline) state their own colours through
        `path_fn` - the one region kind that always paints itself - with `bg_locked` so a hover never repaints the
        track as a plate. All three regions are the same on every stage.
        """
        track = self._token_color(INFO_STAGE_TRACK_TOKEN)
        return [
            ButtonRegion(id=INFO_STAGE_MAIN_REGION, rect_fn=stage_main_rect, rows=[],
                         group=INFO_STAGE_HOVER_GROUP),
            ButtonRegion(id=INFO_STAGE_ACCENT_REGION, rect_fn=stage_accent_rect, path_fn=stage_accent_path(False),
                         bg_locked=True, override_bg_color=track,
                         group=INFO_STAGE_HOVER_GROUP),
        ]


    @staticmethod
    def _token_color(token: str) -> QColor | None:
        """A theme token as the exact `QColor` a region's `override_bg_color` needs, or `None` if the palette lacks it."""
        from sli_ui_toolkit.theme import ThemeManager

        return ThemeManager.get_instance().try_get_color(token)

    def _stage_hover_color(self) -> QColor | None:
        """The plate a pointed-at stage cell paints: the list-row wash, then the dialog plate as the fallback.

        Resolved on every pointer ENTRY, not cached: `_token_color` answers the live palette, so a theme switch costs
        nothing here and a hover can never carry the previous theme's colour.
        """
        for token in INFO_STAGE_HOVER_TOKENS:
            colour = self._token_color(token)
            if colour is not None:
                return colour
        return None

    def _set_stage_hovered(self, stage_key: str, hovered: bool) -> None:
        """Wash ONE cell under the pointer; clear every sibling and restore this one on the way out.

        `bare` paints no fill, so the plate is the page's statement: `main` carries the `override_bg_color`, and because
        the three regions share one `group=` the toolkit paints that fill as the UNITED cell rect - the track band comes
        with the rows. Only the pointed-at cell may carry it: entering a cell clears the others (a missed
        `Leave` cannot leave a plate behind), and leaving restores exactly the colour `main` had before the pointer
        arrived (`_stage_hover_restore`, `None` at rest).
        """
        widgets = self.infoStages.get(stage_key)
        if widgets is None:
            return
        button = widgets["button"]
        if hovered:
            for other_key, other in self.infoStages.items():
                if other_key != stage_key:
                    self._clear_stage_hover(other_key)
            colour = self._stage_hover_color()
            if colour is None:
                return
            self._stage_hover_restore[stage_key] = button.region(INFO_STAGE_MAIN_REGION).override_bg_color
            button.update_region(INFO_STAGE_MAIN_REGION, override_bg_color=colour)
            return
        self._clear_stage_hover(stage_key)

    def _clear_stage_hover(self, stage_key: str) -> None:
        """Put `main` back to the colour it carried before the pointer arrived, and forget the saved one."""
        widgets = self.infoStages.get(stage_key)
        if widgets is None:
            return
        if stage_key not in self._stage_hover_restore:
            return
        button = widgets["button"]
        button.update_region(INFO_STAGE_MAIN_REGION,
                             override_bg_color=self._stage_hover_restore.pop(stage_key))

    def _toggle_stage_card(self, tile_id: str) -> None:
        """A click on a stage cell opens that stage's card - and closes it again on the next click.

        `toggle`, not `open`: `TileDeck.open` returns early for the tile that is already open, so a click on the cell of
        the card in view would be a silent no-op. The cell is the deck tile's own summary, and a tile click closes its
        stage, so the cell does the same. The opening half is untouched - `open` still emits `opened`, which
        `_deck_opened` answers with focus and the scroll.

        The click SWAPS: one stage at a time. A second stage is added by the rail card's own top-right control, which
        the deck wires to `open(..., exclusive=False)` ((measured 2026-12-07)
        свопа последней открытой ... Клик мимо неё - своп").
        """
        self.pipelineDeck.toggle(tile_id)

    def _render_pipeline(self, language: str | None = None) -> None:
        """Paint the frame-chain ribbon from the stored facts - the only writer of its text, tracks and anchor.

        Every stage the plan does not name is drawn in its OFF form (muted, `off`), because the ribbon's job is to show
        the whole path: a reader must see that Decompress sits between interpolation and denoise even when it does not
        run. An enabled stage states its own parameter - and only its own, so switching one off cannot leave its old
        model or factor on screen. A running stage carries its own accent on its filled dot, active underline and value
        row; an off stage is muted with a hollow neutral ring. There is no connecting line and no frame anchor.
        """
        facts = self._pipeline
        # The card is visible when it has ANYTHING to say: the plan, or the clip's own facts. The clip block lives
        # inside it now, so hiding the card with "no plan stated yet" would take a loaded clip's facts off screen -
        # `_render_video_info` owns the card's visibility, this pass only paints what it has.
        if facts is None:
            return

        muted = self._muted_color()
        track = self._token_color(INFO_STAGE_TRACK_TOKEN)
        by_key = {stage.key: stage for stage in facts.stages}
        for key, widgets in self.infoStages.items():
            stage = by_key.get(key) or PipelineStage(key=key)
            button = widgets["button"]
            accent = self._stage_accent_color(key)
            # The accent region carries the stage's own hue when it runs and the hollow muted ring when it does not.
            accent_color = accent if stage.enabled else track
            if (accent_color is not None
                    and button.region(INFO_STAGE_ACCENT_REGION).override_bg_color != accent_color):
                button.update_region(INFO_STAGE_ACCENT_REGION, override_bg_color=accent_color)
            if self._infoStageEnabled.get(key) != bool(stage.enabled):
                button.update_region(INFO_STAGE_ACCENT_REGION, path_fn=stage_accent_path(bool(stage.enabled)))
                self._infoStageEnabled[key] = bool(stage.enabled)
            if stage.enabled:
                value, sub = self._stage_state(stage, language)
            else:
                value, sub = i18n.translate("ui.process.general_settings.value_off", language), ""
            # An off stage paints name and value muted; the sub line is the muted column at every state; an enabled
            # stage's value takes its stage accent (same colour as its filled dot/underline and deck tile).
            stage_color = None if stage.enabled else muted
            value_color = accent if stage.enabled else muted
            rows = [
                ButtonRow(text=i18n.translate(_STAGE_LABEL_KEYS[key], language), size=INFO_STAGE_FONT_PX,
                          wrap=True, wrap_anywhere=True, reserve_lines=INFO_STAGE_NAME_RESERVE_LINES, elide=False,
                          h_align=Qt.AlignmentFlag.AlignHCenter, color=stage_color),
                ButtonRow(text=value, size=INFO_STAGE_FONT_PX, elide=True, h_align=Qt.AlignmentFlag.AlignHCenter,
                          family=MONO_ROLE, color=value_color),
                ButtonRow(text=sub, size=INFO_STAGE_FONT_PX, elide=True, h_align=Qt.AlignmentFlag.AlignHCenter,
                          family=MONO_ROLE, color=muted),
            ]
            self.infoStageRows[key] = rows
            # `update_region` rebuilds the region list (it keeps the runtime state by region id, so a hover survives a
            # repaint) - the rows are replaced in place rather than through `setRows`, which only knows `_main`.
            button.update_region(INFO_STAGE_MAIN_REGION, rows=rows)
            # The ONE button carries the stage's hover: the three lines used to share a tooltip because each was a
            # widget; now the button is the region a pointer can enter, so it is also the region that explains it.
            # `_stage_tooltip` gets the SAME `facts` and `PipelineStage` the rows came from, so a tooltip can never
            # disagree with the ribbon; a language switch or a plan change re-runs this pass and restates it.
            tooltip = self._stage_tooltip(facts, stage, language)
            button.setToolTip(tooltip)
            # The deck's rail is those same five stages, so its mini card states the SAME hover facts as the cell below
            # it (measured 2026-12-04) - one text, written
            # once here, never a second copy invented by the tile. What the host states is the FACTS only: the card
            # puts its own name first and decides whether to hover at all (only a rail mini does - a grid card paints
            # its name, (measured 2026-12-07)). The
            # OPEN card's face is not a rail card, so its facts are left as they are until it folds back.
            tile_id = INFO_STAGE_TILE_IDS.get(key)
            if tile_id is not None and not self.pipelineDeck.is_open(tile_id):
                deck_tile = self.pipelineDeck.tile(tile_id)
                if deck_tile is not None:
                    # The rail card puts its own title first: the cell's hover leads with the stage name, so only the
                    # fact rows belong here (measured 2026-12-27).
                    deck_tile.set_hover_facts("\n".join(tooltip.splitlines()[1:]))
                    # The rail's add control names itself in the page's language (2026-12-07): a 24 px glyph over the
                    # artwork has no other label; the Russian catalogue entry carries the same translation.
                    control = deck_tile.add_control()
                    if control is not None:
                        control.setToolTip(i18n.translate("ui.process.general_settings.action_add", language))

        # Every stage's rows are now restated, so ONE height can be measured across all five real widths (a language
        # switch changes name lengths, a scale pass changes fonts). State it before the first paint of this pass.
        self._sync_ribbon_cell_height()
        # A language switch only repaints text: the stage names can change width, so the count is recomputed through
        # the one reflow path - and rebuilt only if the column could hold a different number of stages now.
        self._reflow_ribbon()


    def _stage_accent_color(self, key: str) -> QColor:
        """The stage's accent from the deck tile's own table; falls back to the theme accent when unknown."""
        tile_id = INFO_STAGE_TILE_IDS.get(key)
        value = STAGE_ACCENTS.get(tile_id or "")
        return QColor(value) if value else (self._token_color("accent") or QColor(255, 255, 255))

    @staticmethod
    def _muted_color():
        """The theme's muted text colour as a `QColor`, or `None` when the palette has no such token.

        `ButtonRow.color` is a QColor, not a token: the toolkit's `Text(color_token=...)` follows a theme switch by
        itself, a row does not. It is resolved per paint and re-resolved by `_on_theme_changed`, never cached at build.
        """
        from sli_ui_toolkit.theme import ThemeManager

        return ThemeManager.get_instance().try_get_color("label.text.muted")

    def _on_theme_changed(self) -> None:
        """Re-resolve the stage rows when the palette moves - the one thing a ButtonRow cannot follow on its own.

        The queue card's rows are `ButtonRow`s too (a QColor taken once), so the same pass restates their palette.
        """
        self._apply_queue_row_colors()
        if not self.infoStages:
            return
        self._render_pipeline(getattr(self, "_info_language", None) or i18n.current_language())

    def _stage_main_width(self, key: str) -> int:
        """The live width of one stage's `main` region - the exact width its wrapped name rows paint in."""
        widgets = self.infoStages.get(key)
        width = 0
        if widgets is not None:
            width = int(round(widgets["button"].region_rect(INFO_STAGE_MAIN_REGION).width()))
        if width <= 0:
            # No laid-out cell width yet: a conservative share of the ribbon's real available width (never a
            # fabricated 10_000 px, never 1), replaced by the real widths on the first Resize.
            available = self._ribbon_available_px()
            width = max(1, available // max(1, len(INFO_STAGE_ORDER))) if available > 0 else 1
        return width

    def _shared_name_lines(self) -> int:
        """The name line count ALL five stages reserve: at least two, or the tallest natural wrap at live widths.

        `wrapped_line_count` (the toolkit's own count, used by `_row_layout`) floors a wrapping name at
        `reserve_lines` but does not cap it. Measuring each stage's name at its real `main` width and taking the max
        gives the shared reservation, so a 3-line Russian caption grows all five rows together and every value/sub
        row lands on the same y. With no pipeline yet the empty placeholder rows keep the two-line reservation.
        """
        from sli_ui_toolkit.managers import ui_font
        from sli_ui_toolkit.ui.widgets.text.plain import wrapped_line_count

        lines = INFO_STAGE_NAME_RESERVE_LINES
        for key, _share in INFO_STAGE_ORDER:
            rows = self.infoStageRows.get(key)
            if not rows:
                continue
            spec = rows[0]
            font = ui_font(pixel_size=spec.size, bold=(spec.weight == "bold"), family=spec.family)
            natural = wrapped_line_count(font, spec.text or "", self._stage_main_width(key),
                                         wrap_anywhere=spec.wrap_anywhere, reserve_lines=0)
            lines = max(lines, natural)
        return lines

    def _update_shared_name_reserve(self) -> bool:
        """State the shared `reserve_lines` on ALL five name rows and restate the buttons that paint them."""
        shared = self._shared_name_lines()
        changed = False
        for key, _share in INFO_STAGE_ORDER:
            rows = self.infoStageRows.get(key)
            widgets = self.infoStages.get(key)
            if not rows or widgets is None:
                continue
            if rows[0].reserve_lines != shared:
                rows[0].reserve_lines = shared
                widgets["button"].update_region(INFO_STAGE_MAIN_REGION, rows=rows)
                changed = True
        return changed

    def _stage_rows_height(self) -> int:
        """The rows height the TALLEST of the five stages needs at its real cell width and the live factor.

        Every stage's name now reserves the SAME shared line count (`_shared_name_lines`); measuring each stage's own
        `RowsContent` at its `main` region's live width and taking the max leaves `RowsContent.measure_height` to do
        the row arithmetic (line spacing, fonts and row gaps), so the cell cannot drift from what `_row_layout`
        paints. Before the first layout, empty placeholder rows still carry the two reserved caption boxes at any width.
        """
        placeholder = [
            ButtonRow(text="", size=INFO_STAGE_FONT_PX, wrap=True, wrap_anywhere=True,
                      reserve_lines=INFO_STAGE_NAME_RESERVE_LINES, elide=False),
            ButtonRow(text="", size=INFO_STAGE_FONT_PX, family=MONO_ROLE),
            ButtonRow(text="", size=INFO_STAGE_FONT_PX, family=MONO_ROLE),
        ]
        height = 0
        for key, _share in INFO_STAGE_ORDER:
            rows = self.infoStageRows.get(key) or placeholder
            height = max(height, RowsContent(rows=rows, compact=True).measure_height(self._stage_main_width(key)))
        return height

    def _stage_cell_height(self) -> int:
        """The WHOLE cell: track band, gap, text rows, then the reserved underline gap / bar / bottom pad."""
        return (stage_track_height_px() + max(0, scaled_px(INFO_TRACK_GAP_PX))
                + self._stage_rows_height() + stage_underline_band_height_px())

    def _sync_ribbon_cell_height(self) -> bool:
        """Restate the shared caption reservation and cell height when the current widths need more (or fewer) lines.

        A card Resize on the SAME column count changes the width every name wraps at without rebuilding the grid, so
        the reflow key alone cannot see it. The layouts are activated first so the measurement uses the card's current
        box, and the geometry is only re-stated when the reservation or height actually moved.
        """
        if self._ribbon_applying_rows or self._ribbon_rebuilding or not self.infoStages:
            return False
        card_layout = self.infoPipelineCard.layout()
        if card_layout is not None:
            card_layout.activate()
        if self.infoRibbonStripLayout is not None:
            self.infoRibbonStripLayout.activate()
        self.infoRibbonLayout.activate()
        reserve_changed = self._update_shared_name_reserve()
        height = self._stage_cell_height()
        if not reserve_changed and height == self.infoStages[INFO_STAGE_ORDER[0][0]]["button"].height():
            return False
        self._apply_ribbon_rows()
        return True

    def _ribbon_minimum_px(self) -> int:
        """The width class: the narrowest a stage may average before the ribbon takes another row, at the live factor."""
        return max(1, scaled_px(INFO_STAGE_MIN_PX))

    def _ribbon_width_px(self) -> int:
        """The width the ribbon can paint in: the card's own box, and nothing above it.

        The ribbon is a grid inside `infoPipelineCard`, whose layout margins are zero, so the card's width IS the
        ribbon's width. This used to walk the ancestor chain and take the smallest width/cap it found, because the
        pinned-size splitter gesture kept the tab host at its press box while the column narrowed - a second answer for
        a question the card's own Resize already answers. No strip is pinned any more, so the walk has no job: what the
        card says is what the ribbon gets, and a zero width (a card that never had a box) stays zero so the shipped
        arrangement is kept until the first real layout pass.
        """
        return max(0, self.infoPipelineCard.width())

    def _ribbon_available_px(self, width: int | None = None) -> int:
        """The width the stage grid actually gets: the card minus the strip padding."""
        effective = self._ribbon_width_px() if width is None else int(width)
        if effective <= 0:
            return 0
        strip_layout = getattr(self, "infoRibbonStripLayout", None)
        if strip_layout is not None:
            margins = strip_layout.contentsMargins()
            spacing = int(strip_layout.spacing())
            left, right = margins.left(), margins.right()
        else:
            left = right = spacing = 0
        grid = getattr(self, "infoRibbonLayout", None)
        gm = grid.contentsMargins() if grid is not None and hasattr(grid, "contentsMargins") else None
        grid_margins = (gm.left() + gm.right()) if gm is not None else 0
        # The strip's horizontal padding is the only overhead: there are no frame anchors or count label.
        return max(0, int(effective) - left - right - grid_margins)

    def _reflow_ribbon(self, width: int | None = None) -> bool:
        """Re-arrange the ribbon only when the number of stages a row can hold changed.

        This is what the card's Resize calls, so it must be cheap: two subtractions, one division, one tuple compare. A
        splitter drag changes the available width on every pixel but the column count only at its boundaries, so a whole
        drag costs a rebuild per boundary instead of one per pixel. The cached key is `(stages per row, width class)`;
        the class is the per-stage minimum at the live factor, which a factor change moves on its own (and the scale
        pass re-states every design number anyway).

        The width is the CARD's own - passed by its Resize, or read from `infoPipelineCard` when a caller that has no
        event to hand (a language switch repainting the stage names) asks for a fresh decision. There is no third
        answer: the old code could fall back to the smallest width on the ancestor chain, which was the same question
        asked of widgets that had not resized yet.

        A language switch also lands here (through `_render_pipeline`): the stage names can change width, but the
        minimum is a design number, so the count is recomputed and normally is the same - the grid is left alone and
        only the text is repainted.
        """
        prof = self._split_profile
        started = prof.mark() if (prof is not None and prof.step >= 0) else None
        try:
            effective = self._ribbon_width_px() if width is None else width
            available = self._ribbon_available_px(effective)
            minimum = self._ribbon_minimum_px()
            if not self._ribbon_width_known or available < minimum:
                # No real width has been resolved yet: a freshly built child answers a ~100 px placeholder, which would
                # otherwise stack five stages one per row before the first layout. Keep the shipped design instead.
                return False
            # The cells cost their text floor plus the horizontal gap between two buttons (the track dots live on
            # each cell's own centred track segment; no chevron column any more).
            gap = scaled_px(INFO_RIBBON_BUTTON_GAP_PX)
            columns = ribbon_columns_for(available, minimum, gap, len(INFO_STAGE_ORDER))
            if (columns, minimum, gap) == self._ribbon_reflow_key:
                # Same arrangement, possibly a different card width: the wrap count (and therefore the shared cell
                # height) can still change without a grid rebuild.
                self._sync_ribbon_cell_height()
                return False
            if columns == self._ribbon_columns:
                self._ribbon_reflow_key = (columns, minimum, gap)
                self._sync_ribbon_cell_height()
                return False
            if self._ribbon_rebuilding:
                # A rebuild is laying out the grid right now and may itself deliver a Resize. Do not cache a key whose
                # arrangement was never written - the next call recomputes it from the finished layout.
                return False
            self._rebuild_ribbon(columns)
            self._ribbon_reflow_key = (columns, minimum, gap)
            self._sync_ribbon_cell_height()
            return True
        finally:
            # One `ribbon_reflow` line per step at most: a rebuild's own Resize, the pin release and the strip's
            # explicit trigger can all land on the same step, and the profiler rejects a duplicate stage.
            if started is not None:
                prof.emit("ribbon_reflow", started)

    def _rebuild_ribbon(self, columns: int) -> None:
        """Place the five stages ``columns`` per ribbon row - the arrangement's ONE writer.

        The grid has one column per stage slot, so the widest row fills the ribbon exactly and a shorter last row lets
        its stages span the leftover slots (`ribbon_row_spans`) - the row starts flush at column 0 and ends flush on
        the right edge. A band is the stage's Button and the gutter under it.

        Every cell carries the same three regions (rows + neutral line + accent), so the arrangement places the buttons and nothing
        else: no arrow widgets to hide, no column to reserve, and no stage whose regions differ from its neighbour's.

        The column WEIGHTS are part of the arrangement too: every slot keeps the design's per-stage share
        (13/14/10/9/12, measured off the caption widths), at the shipped width AND after a reflow. Equal slots used to
        make a 3-stage row at a ~301 px card give "Decompress" 84 px for an 86 px name - the squeeze the user
        reported. A stage spanning leftover slots takes those slots' shares, which is what the wider TAIL stage wants.
        The 82 px floor stays an average: at 422 px the five whole names fit by 6 px; below it, regrouping plus the
        measured shares keeps every name whole instead of buying one more column with elision.
        """
        if self._ribbon_rebuilding:
            return
        self._ribbon_rebuilding = True
        try:
            layout = self.infoRibbonLayout
            while layout.count():
                layout.takeAt(0)
            keys = list(self.infoStages)
            for band_index, start in enumerate(range(0, len(keys), columns)):
                band = keys[start:start + columns]
                top = band_index * INFO_RIBBON_BAND_ROWS
                spans = ribbon_row_spans(len(band), columns)
                for position, key in enumerate(band):
                    first, last = spans[position]
                    layout.addWidget(self.infoStages[key]["button"], top + INFO_RIBBON_TEXT_ROW,
                                     first, 1, last - first + 1)
            self._ribbon_columns = columns
            self._ribbon_rebuilds += 1
            self._apply_ribbon_rows()
            self.videoInfoPane.updateGeometry()
        finally:
            self._ribbon_rebuilding = False

    def _apply_ribbon_rows(self) -> None:
        """State the geometry of the current arrangement at the factor in force: margins, cell heights, gutters, shares.

        The heights depend on how many bands the arrangement has and the shares on how many stages a row holds, so this
        runs on every scale pass AND after every rebuild. Rows past the last band are zeroed: a ribbon that lost a band
        must not leave its heights behind as dead space under the remaining one. (Qt never shrinks a `QGridLayout`'s
        row count, so the rows still EXIST - the point of zeroing them is that they measure 0 and the card's height is
        the remaining band's.)
        """
        if self._ribbon_applying_rows:
            return
        self._ribbon_applying_rows = True
        try:
            self._apply_ribbon_rows_now()
        finally:
            self._ribbon_applying_rows = False

    def _apply_ribbon_rows_now(self) -> None:
        """The single geometry pass behind `_apply_ribbon_rows`."""
        layout = self.infoRibbonLayout
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setHorizontalSpacing(scaled_px(INFO_RIBBON_BUTTON_GAP_PX))
        # Activate the card -> strip -> grid before measuring: a Resize that did not change the column count leaves the
        # buttons at the NEW widths only once the layouts have been activated against the card's current box.
        card_layout = self.infoPipelineCard.layout()
        if card_layout is not None:
            card_layout.activate()
        if self.infoRibbonStripLayout is not None:
            self.infoRibbonStripLayout.activate()
        layout.activate()
        self._update_shared_name_reserve()
        cell_height = self._stage_cell_height()
        for widgets in self.infoStages.values():
            # The height is the rail, its gap and the rows' measured need, not a scaled design constant: the old cell
            # pinned the name/value/sub rows and clipped an 18 px glyph into a 13 px box at 1.0 (measured 13/20/27 px
            # boxes against 18/27/36 px lines). `RowsContent.measure_height` is the one place that answers this, so the
            # cell cannot drift from the text it paints.
            widgets["button"].setFixedHeight(cell_height)
        bands = max(1, -(-len(self.infoStages) // max(1, self._ribbon_columns)))
        for index in range(bands):
            top = index * INFO_RIBBON_BAND_ROWS
            gutter = scaled_px(INFO_ROW_GAP_PX) if index < bands - 1 else 0
            layout.setRowMinimumHeight(top + INFO_RIBBON_GUTTER_ROW, gutter)
        for row in range(bands * INFO_RIBBON_BAND_ROWS, layout.rowCount()):
            layout.setRowMinimumHeight(row, 0)
        # The rows are a MINIMUM for the card, not a hint a crowded pane may shrink: the pane's vertical policy is
        # `Fixed`, so a shortfall between the pane's hint and what its children paint comes out of whatever card sat
        # above the gap - which is the stage cell itself. Stating the band height here keeps the text whole and lets the
        # last block take the squeeze. A restore to one band lowers the minimum back.
        gutter_px = max(0, scaled_px(INFO_ROW_GAP_PX))
        content = bands * cell_height + max(0, bands - 1) * gutter_px
        strip_layout = getattr(self, "infoRibbonStripLayout", None)
        if strip_layout is not None:
            sm = strip_layout.contentsMargins()
            strip_pad = sm.top() + sm.bottom()
        else:
            strip_pad = 0
        host_min = strip_pad + content
        self.infoRibbonHost.setMinimumHeight(content)
        strip = getattr(self, "infoRibbonStrip", None)
        if strip is not None:
            strip.setMinimumHeight(host_min)
        # No hairline under the ribbon any more ((measured 2026-12-04)
        # горизонтальное"*): the card's minimum is its content's, exactly.
        self.infoPipelineCard.setMinimumHeight(host_min)
        # Every column the grid has ever held is reset first: Qt never shrinks a QGridLayout's column count, so a grid
        # that has been through a 5-stage arrangement still carries its columns 8 and 9 - and a leftover 14/58 stretch
        # there would eat the width of a 4-stage row it no longer belongs to.
        for column in range(layout.columnCount()):
            layout.setColumnMinimumWidth(column, 0)
            layout.setColumnStretch(column, 0)
        for slot in range(max(1, self._ribbon_columns)):
            # The shares follow the caption widths, so they are kept at EVERY width, not just in the shipped row.
            # Equal weights in a reflowed 3-stage row cut "Decompress" to 84 px for an 86 px name.
            layout.setColumnStretch(slot, INFO_STAGE_ORDER[slot][1])
        # THE NEIGHBOURS SEE THE NEW BAND IN THIS PASS. The pane is vertically `Fixed`, so its height is its cached
        # size HINT: `updateGeometry` only POSTS a LayoutRequest, which is delivered after the paint that draws the
        # card - and for that one pass the ribbon's last row paints clipped under the queue card below it (reported
        # 2026-12-10: the facts row under the stage names cut in half). Activating the chain applies the minimum that
        # just moved, before anything paints it.
        self._propagate_geometry(self.infoPipelineCard)

    @staticmethod
    def _propagate_geometry(widget) -> None:
        """Place a widget whose size just moved NOW, not on the next layout request.

        A `updateGeometry()` posts the request; the request is served after the current event, i.e. after the paint
        that would show the stale arrangement. Walking the parents and activating their layouts makes the new geometry
        the one this pass paints - which is what "the neighbour's geometry arrived too late" means for the ribbon and
        the cards under it.

        TOP-DOWN, `invalidate` before `activate`, and both are the point. A layout places its items in the size its
        widget has NOW, and a `Fixed` pane's height is decided by the layout ABOVE it: activating from the pane upward
        therefore re-placed the cards inside the pane's OLD height (the clip block hiding left the plan card 240 px
        tall for one pass, measured 2026-12-11). And a layout whose item sizes were cached still answers the old hint,
        so `invalidate` is what makes `activate` compute the new one. Bounded (six parents) because a page that has not
        been placed yet has no chain to walk.
        """
        chain = []
        current = widget
        for _ in range(6):
            if current is None:
                break
            chain.append(current)
            current = current.parentWidget()
        for current in chain:
            # `updateGeometry` on every level: it is what clears the CACHED item size the layout above holds for this
            # widget (`QWidgetItemV2`), and `QLayout::invalidate` alone leaves that cache answering the old hint - the
            # clip block collapsing kept the pane at 419 px with a 171 px hint (measured 2026-12-11).
            current.updateGeometry()
        for current in reversed(chain):
            layout = current.layout()
            if layout is None:
                continue
            try:
                layout.invalidate()
                layout.activate()
            except Exception:  # pragma: no cover - a layout mid-teardown must not break a rule pass
                return
        # THE SCROLL AREA`S OWN PASS IS NOT A LAYOUT `activate()` CAN REACH: it resizes its content widget from a
        # POSTED `LayoutRequest`, so a pane that grew past the content's current height stayed short for one frame
        # (measured 2026-12-11: a ribbon band put the pane at 456 px with a 707 px hint). Delivering the pending layout
        # requests - never Paint - applies every size that has already been decided, before this pass draws anything.
        try:
            from PySide6.QtCore import QEvent
            from PySide6.QtWidgets import QApplication

            QApplication.sendPostedEvents(None, QEvent.LayoutRequest)
        except Exception:  # pragma: no cover - no application or a platform without posted events
            pass

    def _settle_queue_band_action(self) -> None:
        """Re-state the compact queue card's pin at the live factor and place the band around it.

        The pin was built with a fixed width from its construction factor and the band's placement keeps the larger of
        the current width and the live hint, so a hidden scale cycle left it permanently at another factor's width
        (measured 2026-12-27: 113 px at 0.75 instead of the live hint). Re-stating the width from the live hint and
        running the band's own placement keeps one answer for the pin and its captions.
        """
        pin = self.infoQueuePin
        hint = max(1, int(pin.sizeHint().width()))
        if pin.minimumWidth() != hint or pin.maximumWidth() != hint:
            pin.setFixedWidth(hint)
        strip = self.infoQueueStrip
        if hasattr(strip, "_placed_key"):
            strip._placed_key = None
        place = getattr(strip, "_place", None)
        if callable(place):
            try:
                place()
            except Exception:  # pragma: no cover - a band mid-teardown must not break a scale pass
                pass

    def _settle_collapsed_info_panes(self) -> None:
        """Lay out the hidden video-info blocks at the live factor.

        `infoPipelineCard` and `infoFilled` toggle visibility with the plan/clip state. A hidden widget's own minimum
        can grow at one factor and shrink at the next without the parent layout resizing it - Qt layouts skip hidden
        items - so after a hidden scale cycle the card kept the 2.0 height (220 px at 0.75 instead of the fresh
        shell's factor box) and its ribbon cells kept that box's rows (measured 2026-12-27). For the hidden blocks
        only, restate the height from the live hint and activate the subtree's layouts so the children match a fresh
        shell at the same factor.
        """
        try:
            from sli_ui_toolkit.managers import settle_layout
        except Exception:  # pragma: no cover - toolkit absent in a bare import
            return
        for pane in (self.infoPipelineCard, self.infoFilled):
            if pane is None or not pane.isHidden():
                continue
            hint_height = int(pane.sizeHint().height())
            if hint_height > 0 and pane.height() != hint_height:
                pane.resize(pane.width(), hint_height)
            try:
                # Two positional arguments keep this page-local hidden-pane adjust distinct from the shell's
                # one-page deep settle (the call shape the page-fit spy counts as a page settle).
                settle_layout(pane, None, deep=True)
            except Exception:  # pragma: no cover - a pane mid-teardown must not break a scale pass
                pass

    @staticmethod
    def _stage_state(stage: PipelineStage, language: str | None) -> tuple[str, str]:
        """The `(value, sub)` an ENABLED stage states: its parameter, never a placeholder.

        A model and a factor on one stage is the upscale case (`model` over `scale ×N`); a model alone is deblur/denoise/
        decompress; a factor alone is interpolation (`×2`); neither is a switch with no parameter.
        """
        if stage.key == "Interpolate":
            # The multiplier IS the interpolation cell: a factor alone, never the model. The model is a hover fact
            # (`_stage_tooltip`) because the ribbon has no room for two parameters and "rife x2 / scale x2" read as if
            # the model were a file the scaling applied to (user's screenshot, 2026-12-02).
            return ((f"×{stage.factor}", "") if stage.factor is not None
                    else (i18n.translate("ui.process.general_settings.value_on", language), ""))
        if stage.model and stage.factor is not None:
            scale = i18n.translate("ui.process.general_settings.value_scale", language)
            return (stage.model, f"{scale} ×{stage.factor}")
        if stage.model:
            return (stage.model, "")
        if stage.factor is not None:
            return (f"×{stage.factor}", "")
        return (i18n.translate("ui.process.general_settings.value_on", language), "")

    @staticmethod
    def _stage_tooltip(facts: PipelineFacts, stage: PipelineStage, language: str | None) -> str:
        """The hover for one stage: always its translated name plus at least one `Label: value` fact row.

        Every stage button has a tooltip (measured 2026-12-27), including off stages (`Status: <off>`) and enabled
        model-only stages (`Model: <model>`, capped, or `Status: <on>` when no model was stated). Upscale states its
        selected model under `Model` and its own factor separately under `Native scale` (measured 2026-12-27).
        Interpolate and Upscale keep their own fact rows. The shared render settings (Backend, Quality Preset, Reuse)
        are NOT facts of stages other than Upscale: two of them are not even global (the Best/Fast body attaches to the upscale
        object only, and the reuse gate is never created while interpolation runs). Interpolate's own switches
        (SloMo, Ensemble, Dynamic scaled flow) and its model live on two tabs and are painted nowhere in the ribbon.
        """
        name = i18n.translate(_STAGE_LABEL_KEYS[stage.key], language)
        rows: list[tuple[str, str]] = []
        on_key = "ui.process.general_settings.value_on"
        off_key = "ui.process.general_settings.value_off"
        model_key = "ui.process.general_settings.label_model"
        status_key = "ui.process.general_settings.label_status"

        if not stage.enabled:
            rows.append((i18n.translate(status_key, language), i18n.translate(off_key, language)))
        elif stage.key == "Interpolate":
            if stage.model:
                rows.append((i18n.translate(model_key, language), GeneralSettingsPage._capped(stage.model)))
            rows.append((i18n.translate("ui.process.general_settings.label_slomo_mode_tooltip", language),
                         i18n.translate(on_key if facts.slomo else off_key, language)))
            rows.append((i18n.translate("ui.process.general_settings.label_ensemble", language),
                         i18n.translate(on_key if facts.ensemble else off_key, language)))
            rows.append((i18n.translate("ui.process.general_settings.label_dynamic_scaled_flow", language),
                         i18n.translate(on_key if facts.dynamic_flow else off_key, language)))
        elif stage.key == "Upscale":
            if stage.model:
                rows.append((i18n.translate(model_key, language), GeneralSettingsPage._capped(stage.model)))
            # The model's own factor is a different fact from its name (measured 2026-12-27): stating `2× native`
            # under `Model` hid the selected filename the cell elided.
            if stage.native is not None:
                rows.append((i18n.translate("ui.process.general_settings.label_native_scale", language),
                             f"\u00d7{stage.native}"))
            # The requested scale is painted in the cell; it is repeated ONLY when it departs from the model's own
            # factor, because that is the case where the cell alone reads as if the model produced it.
            if stage.factor is not None and stage.native is not None and stage.factor != stage.native:
                rows.append((i18n.translate("ui.process.general_settings.label_scale", language),
                             f"\u00d7{stage.factor}"))
            preset_key = INFO_PRESET_LABELS.get(facts.preset)
            if preset_key:
                body = i18n.translate(
                    "ui.process.general_settings.value_int8_body" if facts.preset == "fast"
                    else "ui.process.general_settings.value_fp16_body", language)
                rows.append((i18n.translate("ui.process.general_settings.label_quality_preset", language),
                             f"{i18n.translate(preset_key, language)} \u00b7 {body}"))
            reuse = ("ui.process.general_settings.value_by_cel"
                     if (facts.reuse and facts.by_cel) else (on_key if facts.reuse else off_key))
            rows.append((i18n.translate("ui.process.general_settings.label_reuse", language),
                         i18n.translate(reuse, language)))
        elif stage.model:
            rows.append((i18n.translate(model_key, language), GeneralSettingsPage._capped(stage.model)))
        else:
            rows.append((i18n.translate(status_key, language), i18n.translate(on_key, language)))

        lines = [name] + [f"{label}: {value}" for label, value in rows]
        return "\n".join(lines)

    @staticmethod
    def _capped(model: str) -> str:
        """The model name as a hover states it: the whole name unless it would paint a wall of text."""
        if len(model) <= INFO_STAGE_TOOLTIP_MODEL_CHARS:
            return model
        return model[:INFO_STAGE_TOOLTIP_MODEL_CHARS - 1] + "\u2026"

    def _render_run_status(self, language: str | None = None) -> None:
        """Paint the run card: the counter line, the ONE bar, then fps/status/elapsed.

        The card is the transport's plate as well (`_run_card_host`), so this is the single writer of the bar the
        control surface reads (`page_handles.proc.progressBar` IS this widget) and of every number on the card. Called
        from `_render_video_info` in both states - with no clip it paints the idle row - and from `reset_run_status`
        when the tick sees no live render.
        """
        total = self._run_total or _as_int(self._video_values.get("Frame Count:", ("", ""))[1]
                                           if self._video_values else "")
        frame = min(self._run_frame, total) if total else self._run_frame
        total_text = str(total) if total else u"\u2014"
        self.infoFrameLine.setText(i18n.translate("ui.process.general_settings.frame_prefix", language)
                                   + f"{frame} / {total_text}")
        eta = self._run_eta or u"\u2014"
        percent = self._run_percent
        fps = self._run_fps or u"\u2014"
        elapsed = self._run_elapsed
        # The task's own state is the ONE provider (defect 3/10, 2026-12-08): the card reads its rate, its share and
        # its clock instead of the pass-wide numbers the tick hands over. While a task runs that is its `elapsed()`
        # from its own start (the second queued video resets to 0:00:00); when the pass is over, the card describes the
        # job that finished last, and its state still holds that job's own numbers.
        state = self.task_state()
        if state is not None:
            status = str(getattr(state, "status", "") or "")
            rate = task_rate(state)
            if status == "rendering":
                if rate > 0:
                    fps = fps_number(rate)
                elapsed = self._task_elapsed_text(state)
                percent = 100.0 * state.percent()
            elif status in ("done", "failed", "cancelled") and self._run_state in ("", "Idle", "Failed"):
                if rate > 0:
                    fps = fps_number(rate)
                elapsed = self._task_elapsed_text(state)
                percent = 100.0 * state.percent()
                # The tick's last ETA is the mid-render estimate and must not stay beside a terminal percent
                # (`100% · 0:07:56 left` on a job that ended early, measured 2026-12-14).
                eta = "0:00:00" if status == "done" and percent >= 100.0 else u"\u2014"
        self.infoProgress.setRange(0, max(1, total))
        self.infoProgress.setValue(frame if total else 0)
        # Whole percent: the frame counter beside it carries the precision, and `%g` printed five decimals
        # ("7.39336%") where a reader only needs to see that the bar moves (measured 2026-12-09).
        self.infoRemainingLine.setText(f"{percent:.0f}% · {eta}"
                                       + i18n.translate("ui.process.general_settings.left_suffix", language))
        # Label left, number right: the word is catalogue text set once, the value never carries it.
        self.infoFpsLabel.setText(i18n.translate("ui.process.general_settings.unit_fps", language))
        self.infoFps.setText(str(fps))
        # The plate is TIGHT: label + gap + the three reserved digits + the plate's own insets. A language switch
        # changes the word's width, so the width is restated with the text.
        self.infoFpsPlate.setFixedWidth(self._fps_plate_width_px())
        self.infoStatus.setText(i18n.translate(_RUN_STATE_KEYS.get(self._run_state, self._run_state), language))
        self.infoElapsed.setText(elapsed + i18n.translate("ui.process.general_settings.elapsed_suffix", language))

    @staticmethod
    def _task_elapsed_text(state) -> str:
        """The task's own run time in the card's `h:mm:ss` shape, from the state's per-task clock."""
        from ...preview.transport.channel import format_eta

        return format_eta(max(0.0, float(state.elapsed())))

    def _fps_number_width_px(self) -> int:
        """The width `INFO_FPS_DIGITS` digits take in the face the fps number is painted in at the live factor.

        Measured on the widget's own font, not on a design constant: the number is mono and scaled, and a plate sized to
        "19" jumps when the render reaches three digits. The floor is reserved on the value's column, so the label and the
        plate around it never move.
        """
        from PySide6.QtGui import QFontMetrics

        metrics = QFontMetrics(self.infoFps.font())
        return metrics.horizontalAdvance(INFO_FPS_RESERVE)

    def _fps_plate_width_px(self) -> int:
        """The plate's own width: its label, the gap, the reserved digits and its two insets - and nothing else.

        The plate used to be a `Preferred` panel inside the run row, so it absorbed whatever width the row had left and
        read like it reserved ten thousand fps ((measured 2026-12-02)
        фпс?"). One number computed from the pieces it actually holds, restated wherever the label or the scale moves.
        """
        from PySide6.QtGui import QFontMetrics

        margins = self.infoFpsLayout.contentsMargins()
        label = QFontMetrics(self.infoFpsLabel.font()).horizontalAdvance(self.infoFpsLabel.text())
        return int(margins.left() + label + self.infoFpsLayout.spacing()
                   + self._fps_number_width_px() + margins.right())

    def _apply_info_scale(self) -> None:
        """Resolve the pane's design geometry at the factor in force (called from `_apply_scale`)."""
        gap = scaled_px(INFO_BLOCK_GAP_PX)
        inset = scaled_px(INFO_CARD_INSET_PX)
        cell_inset = scaled_px(INFO_CELL_INSET_PX)
        hairline = max(1, scaled_px(INFO_HAIRLINE_PX))
        radius = scaled_px(INFO_CARD_RADIUS_PX)
        tag_x = scaled_px(INFO_TAG_INSET_X_PX)
        tag_y = scaled_px(INFO_TAG_INSET_Y_PX)

        self.videoInfoLayout.setSpacing(gap)
        # The run card's plate belongs to its HOST when one handed it in (`proc_page.widget_13`, whose radius is the
        # transport plate's own design 10): restating it here would repaint the transport's plate in the info card's
        # radius. Only a card this page built is its to round.
        # ONE card now: the facts block is a plain widget inside the plan card, so only the card has a plate to round.
        self.infoPipelineCard.set_radius(radius)
        self.infoRibbonStrip.set_radius(scaled_px(INFO_RIBBON_STRIP_RADIUS_PX))
        if self._run_card_host is None:
            self.infoRunCard.set_radius(radius)
        self.infoTransitionLayout.setContentsMargins(inset, inset, inset, inset)
        self.infoTransitionLayout.setSpacing(scaled_px(INFO_COLUMN_GAP_PX))
        self.infoFpsLayout.setContentsMargins(tag_x, tag_y, tag_x, tag_y)
        self.infoFpsPlate.set_radius(scaled_px(INFO_PILL_RADIUS_PX))
        # Three digits wide from the first paint, measured in the face the number is painted in at this factor; the
        # plate around them is exactly that wide too, never the row's leftover space.
        self.infoFps.setMinimumWidth(self._fps_number_width_px())
        self.infoFpsPlate.setFixedWidth(self._fps_plate_width_px())
        for cell_layout in self.infoCellLayouts:
            cell_layout.setContentsMargins(inset, cell_inset, inset, cell_inset)
        for line in self.infoHairlines:
            line.setFixedHeight(hairline)
        for line in self.infoColumnHairlines:
            line.setFixedWidth(hairline)
        self.infoRunLayout.setContentsMargins(inset, inset, inset, inset)
        self.infoRunLayout.setSpacing(scaled_px(INFO_RUN_GAP_PX))
        item_gap = scaled_px(INFO_RUN_ITEM_GAP_PX)
        self.infoRunCountersLayout.setSpacing(item_gap)
        self.infoRunFootLayout.setSpacing(item_gap)
        self.infoRunReadoutsLayout.setSpacing(item_gap)
        self.infoRunActions.setSpacing(scaled_px(INFO_ACTION_GAP_PX))

        # The queue card: one Button per row, so a scale change re-resolves the row (height, thumbnail, columns) and
        # then the box that holds four of them. The band's height follows the pin it hosts, the captions follow the
        # columns.
        self.infoQueueCard.set_radius(radius)
        self.infoQueueLayout.setContentsMargins(inset, inset, inset, inset)
        self.infoQueueLayout.setSpacing(scaled_px(INFO_VALUE_GAP_PX))
        metrics = QueueRowMetrics.resolve()
        self.infoQueueRows.set_metrics(metrics)
        self.infoQueueRows.set_visible_rows(INFO_QUEUE_ROWS)
        self._apply_queue_row_colors()
        # The band's pin was stated at the factor it was built with, and its own placement only ever grew it. Re-state
        # its width from the live hint and re-place the band so a hidden scale cycle cannot leave the button carrying
        # another factor's width (measured 2026-12-27: 113 px at 0.75 instead of the 53 px fresh shell).
        self._settle_queue_band_action()

        # The plan's frame-chain ribbon: one Button per stage - its track band and the three rows are that cell's own
        # regions, so this pass only moves the strip's geometry, the cell height and the shares (`_apply_ribbon_rows`).
        self._apply_ribbon_rows()
        self._reflow_ribbon()

    def _apply_scale(self) -> None:
        """Resolve this page's design numbers at the factor in force now.

        The rows, the value fields, the separator and the design gaps are the Designer's numbers in DESIGN px; each is
        resolved through `scaled_px()` HERE (at construction and on every `UiScale.scale_changed`), never at import,
        where it would freeze the factor the page happened to be built with. 1.0 resolves to the same numbers the page
        stated before this wave, so the look does not move when the feature is off.
        """
        row = scaled_px(ROW_HEIGHT_PX)
        field_width = scaled_px(FIELD_WIDTH_PX)
        gap = scaled_px(PAGE_GAP_PX)
        inset = scaled_px(SECTION_INSET_PX)
        section_gap = scaled_px(SECTION_GAP_PX)

        for button in (self.inputFileSelectButton, self.batchSelectButton,
                       self.outputFileSelectButton, self.openOutputFolderButton):
            button.setMinimumSize(QSize(0, row))
            button.setMaximumSize(QSize(16777215, row))
        for edit, max_width in ((self.inputFileText, PATH_FIELD_MAX_WIDTH_PX),
                                (self.outputFileText, PATH_FIELD_MAX_WIDTH_PX)):
            edit.setMinimumSize(QSize(0, row))
            edit.setMaximumSize(QSize(scaled_px(max_width), row))
        for combo in (self.backendComboBox, self.interpolateModelComboBox, self.decompressModelComboBox,
                      self.denoiseModelComboBox, self.deblurModelComboBox, self.upscaleModelComboBox,
                      self.qualityPresetComboBox):
            # The combobox's height is the toolkit's number (`COMBO_HEIGHT_PX`), not this page's row literal: the row
            # was shorter than the control's own minimum, which is what squashed six fields at 1.0 (2026-11-28).
            apply_combo_height(combo)
        for spin in (self.interpolationMultiplierSpinBox, self.upscaleScaleSpinBox):
            spin.setMinimumSize(QSize(field_width, row))
            spin.setMaximumSize(QSize(field_width, row))

        self.line.setFixedHeight(scaled_px(SEPARATOR_HEIGHT))
        icon = scaled_px(ACTION_ICON_PX)
        self.addToRenderQueueButton.setIconSize(QSize(icon, icon))

        self.verticalLayout_32.setSpacing(gap)
        self.verticalLayout_32.setContentsMargins(gap, gap, gap, gap)
        self.verticalLayout_38.setContentsMargins(inset, inset, inset, inset)
        self.horizontalLayout_60.setContentsMargins(inset, inset, inset, inset)
        self.verticalLayout_39.setSpacing(section_gap)
        self.verticalLayout_39.setContentsMargins(inset, inset, inset, inset)
        self.horizontalLayout_50.setSpacing(section_gap)

        # The custom-model pair's own two gaps and its wrap decision: the row's line spacing and the pair's gutter are
        # this page's design numbers, restated with the factor, and which line the second button sits on is measured
        # again because both captions moved with the font.
        scale_layout(self.customModelImportRow, spacing=section_gap)
        scale_layout(self.customModelButtonsLayout, spacing=INLINE_PAIR_GAP_PX)
        self._reflow_custom_model_row()
        self._fit_model_row_labels()

        self._apply_info_scale()
        # Re-state the pane at the factor just resolved: the texts are unchanged, but the fragments (units, frames,
        # elapsed) are rebuilt so nothing is left frozen from the previous language/scale pass.
        self._render_video_info(i18n.current_language())
        # Visibility toggles in `_render_video_info` can leave the collapsed blocks hidden; land their children on
        # this factor's geometry after the state is final.
        self._settle_collapsed_info_panes()

    def _fit_model_row_labels(self) -> None:
        """Keep each stage-card model label readable at its three-letter floor and elide the rest.

        The five model rows share a label and a combo. The label is horizontally `Ignored` so the layout gives the
        combo its content width first; this width is the floor the label keeps (the first three letters plus the
        ellipsis), resolved by `Text.elided_width_for` so the toolkit owns the elision padding and Qt rounding. The
        full translated text lives in the tooltip.
        """
        for label in self._model_row_labels:
            original = label.get_original_text() or ""
            label.setToolTip(original)
            label.setElide(True)
            label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            if not original:
                label.setMinimumWidth(0)
                continue
            sample = original[:MODEL_LABEL_MIN_LETTERS]
            if len(original) > MODEL_LABEL_MIN_LETTERS:
                sample += "…"
            label.setMinimumWidth(label.elided_width_for(sample))

    def _reflow_custom_model_row(self) -> None:
        """Place the two import buttons on ONE line when their full captions fit it, one per line when they do not.

        The pair's width policy is the page's inline-pair policy: a caption decides the width (`Minimum`), both take an
        equal share of the line, one gutter between them. What a `QHBoxLayout` cannot do is wrap: a toolkit `Button`'s
        minimum is its caption, so in a narrow card the two shrink into each other and clip ("Select Model (PyT",
        "Select Model (NC" - the user's 2026-12-05 screenshot). This measures the card's own inner width against the
        two captions plus the gutter and moves the second button to the next grid row when they do not fit. That is the
        explicit two-line layout the narrow column needs; a wide window keeps both on the line under the label.

        The result is remembered (`_custom_model_one_line`) because re-adding a widget on every Resize would churn the
        layout; a genuine width change flips it at most once per side.
        """
        first, second = self.selectPytorchCustomModel, self.selectNCNNCustomModel
        layout = self.customModelButtonsLayout
        # The row layout's own geometry is the width the pair is given: the card's inner width with its margins
        # already taken out by the parent layout, and a value that only exists once the layout has run.
        inner = self.customModelImportRow.geometry().width()
        needed = first.minimumSizeHint().width() + layout.spacing() + second.minimumSizeHint().width()
        # An unlaid card reports a placeholder width; keep the shipped arrangement until a real width arrives.
        one_line = inner <= 0 or needed <= inner
        if one_line == self._custom_model_one_line:
            return
        self._custom_model_one_line = one_line
        for widget in (first, second):
            layout.removeWidget(widget)
        layout.addWidget(first, 0, 0)
        layout.addWidget(second, 0 if one_line else 1, 1 if one_line else 0)
        layout.setColumnStretch(0, 1)
        layout.setColumnStretch(1, 1 if one_line else 0)
        # The stage's height follows its panel's hint, and the deck applies that height when it lays the stage out. A
        # hint that changed AFTER the card opened (this wrap) is only re-read by a relayout, so the page re-states the
        # one stage cap it handed the deck at build - the toolkit's public refresh, with the same value (measured
        # 2026-12-05: without it the upscale panel kept the pre-wrap 433 px and clipped its last row).
        deck = getattr(self, "pipelineDeck", None)
        stage_cap = getattr(self, "_deck_stage_max_height", None)
        if deck is not None and stage_cap is not None:
            deck.set_stage_max_height(stage_cap)

    # -- the deck's one clock, focus, scroll and motion ------------------------------------------------

    def _start_preview_clock(self) -> None:
        """showEvent: both preview lists, one dt, one timer."""
        self._apply_preview_motion()
        if self._preview_clock.isActive():
            return
        self._preview_elapsed.restart()
        self._preview_clock.start()

    def _stop_preview_clock(self) -> None:
        """hideEvent: a hidden page owns no live timer, so it cannot wake the GUI loop."""
        self._preview_clock.stop()

    def _preview_lists(self):
        """Both pictures share one phase: a hidden one skips itself inside ``TilePreview.advance``."""
        return (*self._tile_previews.values(), *self._header_previews.values())

    def _advance_previews(self) -> None:
        dt = self._preview_elapsed.restart() / 1000.0
        for preview in self._preview_lists():
            preview.advance(dt)

    def _apply_preview_motion(self) -> None:
        reduced = reduced_motion()
        for preview in self._preview_lists():
            preview.set_still(reduced)
        if reduced != self._deck_motion_disabled:
            # The deck already settles at a 0 style hint; this only carries the preference it cannot see
            # (motionPreference / KDE factor) into its one-pass path.
            self.pipelineDeck.set_animated(not reduced)
            self._deck_motion_disabled = reduced

    def _set_tile_hovered(self, tile_id: str, hovered: bool) -> None:
        """The FACE picture's pointer state, for the card that was pointed at - and only the face.

        The header is the open stage's artwork: it is told `set_hovered(True)` once at build and the page clock advances
        it while its stage is visible, so leaving the card (or pointing at a different one) cannot rewind it. Those were
        one call until 2026-12-04, when the paused header read as a broken animation (owner: *"анимацию сверху нельзя
        прерывать"*).
        """
        preview = self._tile_previews.get(tile_id)
        if preview is not None:
            preview.set_hovered(bool(hovered))

    def _ensure_deck_visible(self) -> None:
        """Bring the opened stage into view - the deck, not the page top (see `_deck_opened`)."""
        self.scrollArea_4.ensureWidgetVisible(self.pipelineDeck, 0, scaled_px(12))

    def _deck_opened(self, tile_id: str) -> None:
        """A stage came up: its parameters show, focus enters its panel, the deck returns to its top."""
        focus = QApplication.focusWidget()
        opener = focus if focus in self.pipelineDeck.tiles() else self.pipelineDeck.tile(tile_id)
        self._deck_opener = opener
        for name, _row, params, _label, _check, _combo in self._deck_stages:
            if name != tile_id:
                continue
            params.setVisible(True)
            params.updateGeometry()
            break
        tile = self.pipelineDeck.tile(tile_id)
        if tile is not None and tile.panel() is not None:
            tile.panel().setFocus(Qt.FocusReason.OtherFocusReason)

        # The instant half and the deferred half of one scroll decision (plan P3): `setValue(0)` is the PAGE top, so
        # on a narrow window (the deck below the fold) the card opened off-screen - measured 2026-12-04 at 950x870:
        # the page stayed at 0 with 186 px of range. Scroll to the DECK instead, once now and once after the morph
        # settles (the deck is still growing while the tiles move).
        QTimer.singleShot(0, self.pipelineDeck, self._ensure_deck_visible)
        QTimer.singleShot(420, self.pipelineDeck, self._ensure_deck_visible)
        # The upscale card is where the custom-model pair lives; opening it is the one width change the page root does
        # not resize for, so the pair's line question is measured again once the morph has placed the card.
        # The FIRST pass runs NOW: `opened` is emitted inside the deck's `open()`, before the deck's own settle
        # re-measures the stage, so a wrap decided here is already part of the box the deck animates to. Deferred to
        # a timer it landed after the flight and the form re-flowed under the settled card ((measured 2026-12-05)
        # content took its coordinates only after the animation - the trace showed the stage 38 px taller at the open
        # than at the settle).
        self._reflow_custom_model_row()
        QTimer.singleShot(0, self.generalSettings, self._reflow_custom_model_row)
        QTimer.singleShot(420, self.generalSettings, self._reflow_custom_model_row)
        self._safe_log_deck_placement("open", tile_id)
        QTimer.singleShot(900, self.generalSettings,
                          lambda tile_id=tile_id: self._safe_log_deck_placement("settled", tile_id))

    def _safe_log_deck_placement(self, tag: str, tile_id: str) -> None:
        """A diagnostic must never break an open - the tile may be gone, the host may have no logger."""
        try:
            self._log_deck_placement(tag, tile_id)
        except Exception:
            # Deliberate: a diagnostic must never break an open - the tile may be gone by the deferred call and a
            # harness page has no app logger.
            pass

    def _log_deck_placement(self, tag: str, tile_id: str) -> None:
        """One line per stage about where the deck put its content - the harness's join key, not a normal log line.

        The card's content looked misplaced only in the user's window, so the deck states the facts it cannot argue
        with: the tile's box, the body the panel is placed in, the scroller, the panel itself, whether the fade's effect
        is still installed, and the per-tick record a recorded frame can be judged against (measured 2026-12-05).
        Written only where a control server is attached - see `_deck_trace_enabled`; a normal run stays silent.
        """
        if not _deck_trace_enabled():
            return
        live = self.pipelineDeck.tile(tile_id)
        if live is None:
            return
        ticks, elapsed = live.flight_report() if hasattr(live, "flight_report") else (0, 0.0)
        line = (
            f"deck-{tag} {tile_id}: tile={live.geometry().getRect()} body={live.body_rect().getRect()} "
            f"scroll={live._scroll.geometry().getRect() if live._scroll else None} "
            f"panel={live.panel().geometry().getRect() if live.panel() else None} "
            f"effect={getattr(live, '_panel_effect', None) is not None} "
            f"ticks={ticks} flight_ms={elapsed:.0f} "
            f"alphas={live.alpha_trace() if hasattr(live, 'alpha_trace') else []} "
            f"violations={live.paint_violations() if hasattr(live, 'paint_violations') else []} "
            f"t0={live.flight_start_wall() if hasattr(live, 'flight_start_wall') else None} "
            f"ticklog={json.dumps([list(tick) for tick in live.flight_ticks()[-120:]]) if hasattr(live, 'flight_ticks') else []}"
        )
        print(line, flush=True)
        try:
            from src.Util import log as _log
            _log(line)
        except Exception:
            # Deliberate: a harness without the app's logger still shows the terminal line printed above.
            pass

    def _deck_closed(self, tile_id: str) -> None:
        """Focus goes back to the tile that opened the panel, not wherever it landed in between."""
        # The trace is taken once the close's FLIGHT is over: `closed` fires when it starts, and the fade's ramp is
        # only complete at the settle (the thin line is a diagnostic, not a UI event).
        QTimer.singleShot(900, self.generalSettings,
                          lambda tile_id=tile_id: self._safe_log_deck_placement("closed", tile_id))
        opener = self._deck_opener
        self._deck_opener = None
        # The card states the ribbon's hover facts as of now: a plan that changed while the stage was open was skipped
        # by `_render_pipeline` (an open card is left alone) and would otherwise come back with the older text. One
        # widget's tooltip, taken from the cell - still no second copy of the facts. Whether that hover is SHOWN belongs
        # to the card: it is silent when the deck lands back in the grid, and names itself when it lands in the rail.
        key = INFO_TILE_STAGE_KEYS.get(tile_id)
        widgets = self.infoStages.get(key) if key is not None else None
        deck_tile = self.pipelineDeck.tile(tile_id)
        if deck_tile is not None:
            tooltip = widgets["button"].toolTip() if widgets is not None else ""
            deck_tile.set_hover_facts("\n".join(tooltip.splitlines()[1:]))
        if opener is not None:
            opener.setFocus(Qt.FocusReason.OtherFocusReason)

    def retranslate(self, language: str | None = None) -> None:
        self.inputFileSelectButton.setText(i18n.tr("ui.process.general_settings.button_select_input_file"))
        self.batchSelectButton.setText(i18n.tr("ui.process.general_settings.button_batch_select"))
        self.outputFileSelectButton.setText(i18n.tr("ui.process.general_settings.button_select_output_folder"))
        self.openOutputFolderButton.setText(i18n.tr("ui.process.general_settings.button_open_output_folder"))
        self.label_12.setText(i18n.tr("ui.process.general_settings.label_backend"))
        self.label_76.setText(i18n.tr("ui.process.general_settings.label_interpolate"))
        self.interpolateCheckBox.setText("")
        self.label_14.setText(i18n.tr("ui.process.general_settings.label_interpolate_model"))
        self.label_11.setText(i18n.tr("ui.process.general_settings.label_interpolation_multiplier"))
        self.label_36.setText(i18n.tr("ui.process.general_settings.label_slomo_mode"))
        self.sloMoModeCheckBox.setText("")
        self.sloMoModeCheckBox.setToolTip(i18n.tooltip(
            "ui.process.general_settings.tooltip_slomo_title",
            "ui.process.general_settings.tooltip_slomo_line_1",
        ))
        self.label_86.setText(i18n.tr("ui.process.general_settings.label_decompress"))
        self.decompressCheckBox.setText("")
        self.label_87.setText(i18n.tr("ui.process.general_settings.label_decompress_model"))
        self.label_82.setText(i18n.tr("ui.process.general_settings.label_denoise"))
        self.denoiseCheckBox.setText("")
        self.label_83.setText(i18n.tr("ui.process.general_settings.label_denoise_model"))
        self.label_78.setText(i18n.tr("ui.process.general_settings.label_deblur"))
        self.deblurCheckBox.setText("")
        self.label_79.setText(i18n.tr("ui.process.general_settings.label_deblur_model"))
        self.label_77.setText(i18n.tr("ui.process.general_settings.label_upscale"))
        self.upscaleCheckBox.setText("")
        self.label_7.setText(i18n.tr("ui.process.general_settings.label_upscale_model"))
        self._fit_model_row_labels()
        # The import row's own three strings, moved with it from the Download page (the semantic pack keys carry the
        # same exact English and Russian strings).
        self.customModelImportLabel.setText(i18n.tr("ui.process.general_settings.label_import_custom_model"))
        self.selectNCNNCustomModel.setText(i18n.tr("ui.process.general_settings.button_select_model_ncnn"))
        self.selectPytorchCustomModel.setText(i18n.tr("ui.process.general_settings.button_select_model_pytorch"))
        # The deck's faces carry the stage names: ONE catalogue key each, the same ones the rows use.
        for tile_id, title in (("interpolate", self.label_76.text()), ("decompress", self.label_86.text()),
                               ("denoise", self.label_82.text()), ("deblur", self.label_78.text()),
                               ("upscale", self.label_77.text())):
            tile = getattr(self, "pipelineDeck", None)
            if tile is None:
                continue
            deck_tile = tile.tile(tile_id)
            if deck_tile is not None:
                # The title alone: the detail line belongs to the settings, and `set_content` would blank it.
                deck_tile.set_title(title)
            # The enable card's caption is a catalogue key ("On"), like the rest of the page.
            on_label = self._deck_on_labels.get(tile_id)
            if on_label is not None:
                on_label.setText(i18n.tr("ui.process.general_settings.label_on"))
        # The artwork is localized too (measured 2026-12-07). Both pictures of
        # every stage follow the page's language; the switch happens IN PLACE - `TilePreview.set_language`
        # carries the phase over and seeks the new layer to the same frame, so a playing clip neither restarts
        # nor jumps and a still stays the one fixed moment. Nothing here touches the page's clock.
        artwork_language = language or i18n.current_language()
        for preview in (*self._tile_previews.values(), *self._header_previews.values()):
            preview.set_language(artwork_language)
        self.label_72.setText(i18n.tr("ui.process.general_settings.label_upscale_scale"))
        self.upscaleScaleSpinBox.setToolTip(i18n.tooltip(
            "ui.process.general_settings.tooltip_upscale_scale_title",
            "ui.process.general_settings.tooltip_upscale_scale_line_1",
        ))
        self.qualityPresetLabel.setText(i18n.tr("ui.process.general_settings.label_quality_preset"))
        self.reuseModeLabel.setText(i18n.tr("ui.process.general_settings.label_frame_reuse"))
        self.qualityPresetComboBox.setItemText(0, i18n.tr("ui.process.general_settings.label_best_quality"))
        self.qualityPresetComboBox.setItemText(1, i18n.tr("ui.process.general_settings.label_fast"))
        # VALUE for the backend (`--quality_preset`); the text is a catalogue label.
        self.qualityPresetComboBox.setItemData(0, "best")
        self.qualityPresetComboBox.setItemData(1, "fast")
        for index, key in enumerate(REUSE_MODE_LABELS):
            self.reuseMode.setItemText(index, i18n.tr(key))
        self.addToRenderQueueButton.setText(i18n.tr("ui.process.general_settings.button_add_to_render_queue"))
        # The queue card's button states two catalogue keys; the four-row list below it is data, not text.
        self.infoQueuePin.setText(i18n.tr(INFO_QUEUE_PIN_LABEL))
        self.infoQueuePin.setToolTip(i18n.tooltip(INFO_QUEUE_PIN_TOOLTIP_KEY))
        # Last: the pane re-renders from its STORED values, so the nine row names follow the catalogue while the
        # values a loaded video put there stay byte-identical.
        self._render_video_info(language)
        # The custom-model captions are new words in a new font width: whether the two fit one line is a measurement,
        # so it is taken again here instead of being frozen from the language the card was built in.
        self._reflow_custom_model_row()
        # Cross-wave seam (wave Q): the process page owns the model combos and refreshes them after this pass.
        hook = getattr(self, "_retranslate_models", None)
        if callable(hook):
            hook()
