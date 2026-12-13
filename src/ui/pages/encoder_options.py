"""Page `encoder_options` (QWidget), split out of the Designer-generated mainwindow.py.

Hand-maintained since 2026-11-23: the tree is the Designer's, the controls are the toolkit's. The Designer is no longer
a reference in this tree - the fixture, the splitter that emitted these pages and every "matches the Designer" gate
were removed - so this page answers to `tests/test_toolkit_native.py`: the toolkit's controls and type scale,
`layout.addStretch()` instead of a `QSpacerItem`, and no new `name_<N>` object name or wrapper `QWidget` beyond the
counts that gate records.
"""

from __future__ import annotations

from PySide6.QtCore import (QCoreApplication, QObject, QSize)
from PySide6.QtWidgets import (QHBoxLayout, QSizePolicy, QSpacerItem, QVBoxLayout,
    QWidget)
import resources_rc  # noqa: F401 - registers the compiled Qt resources
# The page builds the toolkit's own controls: `Text` where the Designer had a `QLabel`, `ComboBox` where it had a
# `QComboBox`, `CustomLineEdit` where it had a `QLineEdit`. Nothing here needs a Qt-shaped compatibility adapter.
from sli_ui_toolkit.widgets import ComboBox, CustomLineEdit, OverlayScrollArea, SurfacePanel, Text
from sli_ui_toolkit.ui.managers.ui_scale import scaled_px
from src.ui.widgets.combo_width import MINIMUM_FIELD_WIDTH, cap_combo_to_row
from ..text.typography import apply, BODY_PT, GROUP_TITLE_PT
from ..layout.scale_follower import ScaleFollower
from src.ui.pages.handles import EncoderHandles
from ..text import i18n
from ..layout.layout_metrics import scale_layout
from src.models import VideoEncoderCatalog as catalog

#: RVE's window QSS scrollbar (`QScrollBar:vertical{width:8}`). A scroll area that RESERVES a bar must reserve this,
#: not the toolkit's default 10: measured on the settings rows, the 2 px difference narrowed every row. The value used
#: to come from the compatibility layer (`STOCK_SCROLLBAR_WIDTH`), which this page no longer imports.
STOCK_SCROLLBAR_WIDTH = 8

#: The encoder-options log row in DESIGN px: the header band the group title and the command row live in, and the row
#: itself (the field's line height plus its frame). Both are host geometry, so they take the UI factor; the field's
#: own hint is a toolkit metric and already scales with its font.
ENCODER_HEADER_MAX_HEIGHT_PX = 100
ENCODER_ROW_HEIGHT_PX = 50

#: The encoder-command field's floor: about 30 characters, so the field stays usable in a narrow column and the page
#: never has to honour a floor it cannot fit (`tests/test_page_overflow.py`). It used to be 900 px - wider than
#: the column itself - and the field was drawn over the preview pane (owner, 2026-11-24). A design value: the floor
#: grows with the row it guards, so a raised factor does not leave it narrower than the text it must show.
ENCODER_COMMAND_MIN_WIDTH = 200

#: The one entry a codec without a speed control shows: its own state, not a preset the user could pick.
NO_SPEED_LABEL = "—"


def encoder_codec(encoder_combo) -> str:
    """The stored encoder name the speed row must be built for.

    The encoder row carries its value as text (its items are not translated), so `currentText()` is the
    stored name; item data wins when a future row states one explicitly.
    """
    data = encoder_combo.currentData()
    return str(data) if data is not None else encoder_combo.currentText()


def _with_speed_note(document: str, note: str) -> str:
    """Append one plain paragraph to a catalogue tooltip document (the note is code, not a catalogue key)."""
    return document.replace("</body></html>", f"<p>{note}</p></body></html>")


def speed_tooltip(codec: str) -> str:
    """The speed row's tooltip for this codec: the catalogue document, plus what the row can do here."""
    document = i18n.tooltip(
        'Encoder Speed:',
        '- Speed at which the encoder processes the video, Slower processing time means Better results for the file size.'
    )
    found = catalog.spec(codec)
    if found is None or not catalog.has_speed(codec):
        return _with_speed_note(
            document,
            "This encoder has no speed control: there is no speed option to choose for it.")
    if found.option == "-cpu-used":
        return _with_speed_note(
            document,
            "libvpx-vp9 has no -preset: its speed is -cpu-used 0..8, where 8 is the fastest.")
    return document


def populate_video_encoder_speed(speed_combo, encoder_combo, stored_value=None) -> str:
    """Fill `speed_combo` from the catalog for the encoder `encoder_combo` selects; return the token selected.

    The ladder is the codec's own (`catalog.options`), fastest first, and every item carries its stored
    token as item data (`currentData()` is what the settings writer reads). `stored_value` may be a
    legacy class name - every existing `settings.txt` carries one - or a native token; `catalog.coerce`
    lands it on a rung THIS codec runs.

    Signals are blocked across the rebuild: repopulating a row is not a user edit, so neither the
    items' own changes nor the index change may reach the settings writer. The caller states the
    chosen value once, in the encoder's own language. A codec with no speed option gets ONE neutral
    entry and a disabled row; no preset is offered and nothing is stored for it.

    A rebuild is NOT done when the list already says what this call would say. `retranslate` runs this
    function, and the toolkit fans a retranslate out over the page whenever it is asked to (measured
    2026-12-08: showing the dropdown's overlay triggers its late-cover pass, which reaches this page
    while the list is OPEN). A blind `clear()` there closed the dropdown in the same event cycle it
    opened in - the field darkened and no list ever appeared, on every open, for exactly the one row
    this wave made data-driven. Identical items plus the same codec is a no-op now, so a retranslate
    with nothing to say cannot take the list away from under the pointer.
    """
    codec = encoder_codec(encoder_combo)
    rows = catalog.options(codec)
    no_speed = not rows
    wanted = (
        [(QCoreApplication.translate("MainWindow", NO_SPEED_LABEL, None), "")] if no_speed
        else [(QCoreApplication.translate("MainWindow", label, None), value) for label, value in rows]
    )
    current = [
        (speed_combo.itemText(index), speed_combo.itemData(index))
        for index in range(speed_combo.count())
    ]
    chosen = catalog.coerce(codec, stored_value) if rows else ""
    if current == wanted and speed_combo.isEnabled() == (not no_speed):
        # Nothing to rebuild. Only the SELECTION may need to move (a stored value arrived, or the caller
        # names a rung other than the one shown), and that is done without touching the items.
        index = speed_combo.findData(chosen) if rows else 0
        if index >= 0 and index != speed_combo.currentIndex():
            was_blocked = speed_combo.signalsBlocked()
            speed_combo.blockSignals(True)
            try:
                speed_combo.setCurrentIndex(index)
            finally:
                speed_combo.blockSignals(was_blocked)
        speed_combo.setToolTip(speed_tooltip(codec))
        return chosen
    was_blocked = speed_combo.signalsBlocked()
    speed_combo.blockSignals(True)
    try:
        speed_combo.clear()
        rows = catalog.options(codec)
        if rows:
            for label, value in rows:
                # The label is the catalogue key: `placebo` keeps its translation, and numeric/NVENC
                # tokens fall through unchanged because the catalogue has no entry for them.
                speed_combo.addItem(QCoreApplication.translate("MainWindow", label, None), value)
            speed_combo.setEnabled(True)
            chosen = catalog.coerce(codec, stored_value)
            index = speed_combo.findData(chosen)
            speed_combo.setCurrentIndex(index if index >= 0 else 0)
        else:
            speed_combo.addItem(QCoreApplication.translate("MainWindow", NO_SPEED_LABEL, None), "")
            speed_combo.setEnabled(False)
            speed_combo.setCurrentIndex(0)
    finally:
        speed_combo.blockSignals(was_blocked)
    speed_combo.setToolTip(speed_tooltip(codec))
    return chosen


def tune_tooltip(codec: str) -> str:
    """The tune row's tooltip for this codec: what a tune is here, or that this codec has none."""
    document = i18n.tooltip(
        'Video Tune:',
        '- The encoder tuning preset, on par with quality for the codecs that expose one '
        '(x264/x265 tunes, NVENC hq/uhq, VP9 tune-content).',
        '- Default passes no tune flag: the encoder own tuning applies.',
    )
    if not catalog.has_tune(codec):
        return _with_speed_note(
            document, "This encoder has no tune option: there is no tune to choose for it.")
    return document


def populate_video_tune(tune_combo, encoder_combo, stored_value=None) -> str:
    """Fill `tune_combo` from the catalog for the encoder `encoder_combo` selects.

    Mirrors `populate_video_encoder_speed`: signal-blocked rebuild, identical items are a
    no-op (a retranslate during an open list must not close it), the stored value coerced
    to a tune this codec accepts ("" = the encoder default, no flag). A codec without a
    tune gets ONE neutral entry and a disabled row.
    """
    codec = encoder_codec(encoder_combo)
    rows = catalog.tune_options(codec)
    no_tune = not rows
    wanted = [(QCoreApplication.translate("MainWindow", NO_SPEED_LABEL, None), "")] if no_tune else list(rows)
    current = [(tune_combo.itemText(index), tune_combo.itemData(index)) for index in range(tune_combo.count())]
    chosen = catalog.coerce_tune(codec, stored_value)
    if current == wanted and tune_combo.isEnabled() == (not no_tune):
        index = tune_combo.findData(chosen)
        if index >= 0 and index != tune_combo.currentIndex():
            was_blocked = tune_combo.signalsBlocked()
            tune_combo.blockSignals(True)
            try:
                tune_combo.setCurrentIndex(index)
            finally:
                tune_combo.blockSignals(was_blocked)
        # No row container to cap against (a layout row, not a wrapper): cap at the widest item.
        tune_combo.setMaximumWidth(max(MINIMUM_FIELD_WIDTH, tune_combo.sizeHint().width()))
        tune_combo.setToolTip(tune_tooltip(codec))
        return chosen
    was_blocked = tune_combo.signalsBlocked()
    tune_combo.blockSignals(True)
    try:
        tune_combo.clear()
        for label, value in wanted:
            tune_combo.addItem(label, value)
        tune_combo.setEnabled(not no_tune)
        index = tune_combo.findData(chosen)
        tune_combo.setCurrentIndex(index if index >= 0 else 0)
    finally:
        tune_combo.blockSignals(was_blocked)
    tune_combo.setMaximumWidth(max(MINIMUM_FIELD_WIDTH, tune_combo.sizeHint().width()))
    tune_combo.setToolTip(tune_tooltip(codec))
    return chosen


class _EncoderCommandTooltip(QObject):
    """Keep the whole encoder command in the field's tooltip: the field itself is only as wide as its column.

    A `QObject` **parented to the field**, not a method on the page. The page classes are plain objects and the shell
    that builds them is discarded after `build()`, so a page method connected to a widget signal is collected with the
    page and the connection stops firing - measured here: the tooltip kept the description and never grew the command.
    The same reason `src/ui/widgets/combo_width.py` wraps its event filter in a `QObject`.
    """

    def __init__(self, field, help_text: str) -> None:
        super().__init__(field)
        self._field = field
        self._help = help_text
        field.textChanged.connect(self.refresh)
        self.refresh()

    def set_help(self, help_text: str) -> None:
        self._help = help_text
        self.refresh()

    def refresh(self) -> None:
        command = self._field.text()
        self._field.setToolTip(f"{self._help}\n\n{command}" if command else self._help)


class EncoderOptionsPage:
    """`encoder_options` - placed by its parent with `addTab`."""

    page_id = "encoderOptions"

    def build(self):
        """Build the widget tree and return the page root."""
        sizePolicy2 = QSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        sizePolicy2.setHorizontalStretch(0)
        sizePolicy2.setVerticalStretch(0)
        sizePolicy7 = QSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        sizePolicy7.setHorizontalStretch(0)
        sizePolicy7.setVerticalStretch(0)
        # splitter: skipped 'sizePolicy2.setHeightForWidth(self.label.sizePolicy().hasHeightForWidth())' (['label'] live outside this page)
        # splitter: skipped 'sizePolicy2.setHeightForWidth(self.scrollArea_4.sizePolicy().hasHeightForWidth())' (['scrollArea_4'] live outside this page)
        # splitter: skipped 'sizePolicy7.setHeightForWidth(self.inputFileText.sizePolicy().hasHeightForWidth())' (['inputFileText'] live outside this page)
        # splitter: skipped 'sizePolicy2.setHeightForWidth(self.scrollAreaWidgetContents_5.sizePolicy().hasHeightForWidth())' (['scrollAreaWidgetContents_5'] live outside this page)
        # splitter: skipped 'sizePolicy2.setHeightForWidth(self.generalContainer.sizePolicy().hasHeightForWidth())' (['generalContainer'] live outside this page)
        # splitter: skipped 'sizePolicy2.setHeightForWidth(self.upscaleContainer.sizePolicy().hasHeightForWidth())' (['upscaleContainer'] live outside this page)
        # splitter: skipped 'sizePolicy2.setHeightForWidth(self.interpolateContainer_2.sizePolicy().hasHeightForWidth())' (['interpolateContainer_2'] live outside this page)
        # splitter: skipped 'sizePolicy7.setHeightForWidth(self.progressBar.sizePolicy().hasHeightForWidth())' (['progressBar'] live outside this page)
        self.encoderOptions = SurfacePanel(background_token="surface.page")
        self.encoderOptions.setObjectName(u"encoderOptions")
        self.horizontalLayout_43 = QHBoxLayout(self.encoderOptions)
        self.horizontalLayout_43.setObjectName(u"horizontalLayout_43")
        self.widget_6 = QWidget(self.encoderOptions)
        self.widget_6.setObjectName(u"widget_6")
        self.verticalLayout_15 = QVBoxLayout(self.widget_6)
        self.verticalLayout_15.setObjectName(u"verticalLayout_15")
        # Layer B: a stock QScrollArea has a StyledPanel frame (content = area - 2 px) and, on this page, no
        # page QSS rule over it, so the stock geometry is `content_inset=1` and no reserved scrollbar gutter.
        self.scrollArea_7 = OverlayScrollArea(self.widget_6, content_inset=1, scrollbar_width=STOCK_SCROLLBAR_WIDTH)
        self.scrollArea_7.setObjectName(u"scrollArea_7")
        self.scrollArea_7.setWidgetResizable(True)
        self.encoderSettings = QWidget()
        self.encoderSettings.setObjectName(u"encoderSettings")
        # No `setGeometry`: the Designer's 453x581 preview rect is overwritten by the resizable area on the first
        # layout (measured with this tab current: 442x490 at 1.0, 933x994 at 2.0 - the column's width and the group's
        # height). It never reached the screen, so it is not a design length (`raw-chrome-px` in
        # `harness/scripts/ui_gates.py`).
        self.verticalLayout_40 = QVBoxLayout(self.encoderSettings)
        self.verticalLayout_40.setObjectName(u"verticalLayout_40")
        self.widget_34 = QWidget(self.encoderSettings)
        self.widget_34.setObjectName(u"widget_34")
        sizePolicy2.setHeightForWidth(self.widget_34.sizePolicy().hasHeightForWidth())
        self.widget_34.setSizePolicy(sizePolicy2)
        self.verticalLayout_36 = QVBoxLayout(self.widget_34)
        scale_layout(self.verticalLayout_36, spacing=0)
        self.verticalLayout_36.setObjectName(u"verticalLayout_36")
        scale_layout(self.verticalLayout_36, margins=(0, 0, 0, 0))
        self.widget_33 = QWidget(self.widget_34)
        self.widget_33.setObjectName(u"widget_33")
        sizePolicy9 = QSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        sizePolicy9.setHorizontalStretch(0)
        sizePolicy9.setVerticalStretch(0)
        sizePolicy9.setHeightForWidth(self.widget_33.sizePolicy().hasHeightForWidth())
        self.widget_33.setSizePolicy(sizePolicy9)
        self.widget_33.setMaximumSize(QSize(16777215, scaled_px(ENCODER_HEADER_MAX_HEIGHT_PX)))
        self.verticalLayout_9 = QVBoxLayout(self.widget_33)
        self.verticalLayout_9.setObjectName(u"verticalLayout_9")
        scale_layout(self.verticalLayout_9, margins=(0, 0, 0, 0))
        self.label_74 = Text(parent=self.widget_33)
        self.label_74.setObjectName(u"label_74")
        apply(self.label_74, GROUP_TITLE_PT, underline=True)
        self.verticalLayout_9.addWidget(self.label_74)
        self.widget_32 = QWidget(self.widget_33)
        self.widget_32.setObjectName(u"widget_32")
        self.horizontalLayout_51 = QHBoxLayout(self.widget_32)
        self.horizontalLayout_51.setObjectName(u"horizontalLayout_51")
        # same stock geometry as `scrollArea_7` (framed, no page rule, no reserved bar)
        self.scrollArea_6 = OverlayScrollArea(self.widget_32, content_inset=1, reserve_scrollbar_space=False)
        self.scrollArea_6.setObjectName(u"scrollArea_6")
        sizePolicy7.setHeightForWidth(self.scrollArea_6.sizePolicy().hasHeightForWidth())
        self.scrollArea_6.setSizePolicy(sizePolicy7)
        self.scrollArea_6.setMinimumSize(QSize(0, scaled_px(ENCODER_ROW_HEIGHT_PX)))
        self.scrollArea_6.setMaximumSize(QSize(16777215, scaled_px(ENCODER_ROW_HEIGHT_PX)))
        # The overlay area owns both affordances; a native bar would sit on top of its own and steal viewport space.
        self.scrollArea_6.setWidgetResizable(True)
        self.scrollAreaWidgetContents_6 = QWidget()
        self.scrollAreaWidgetContents_6.setObjectName(u"scrollAreaWidgetContents_6")
        # No `setGeometry`: the Designer's 918x48 preview rect is overwritten by the resizable area on the first
        # layout (measured with this tab current: 404x50 at 1.0, 895x98 at 2.0 - the row's own scaled height). It never
        # reached the screen, so it is not a design length (`raw-chrome-px` in `harness/scripts/ui_gates.py`).
        self.horizontalLayout_54 = QHBoxLayout(self.scrollAreaWidgetContents_6)
        self.horizontalLayout_54.setObjectName(u"horizontalLayout_54")
        # This content is ONE line, and the row's own fixed height is its ceiling. The layout's default vertical
        # padding (the style's 9 px top + bottom) made the content's minimum 50 px inside a 48 px viewport (the 50 px
        # row minus the frame's 2 x 1 px inset), so the overlay area saw 2 px of content below the fold and kept a
        # VERTICAL bar available for a single-line row - the bar the owner reported (2026-12-04: "why does an inline
        # row have a scrollbar for the whole control"). The field's line height plus the row's fixed height already
        # place the text: there is no vertical padding to give, and with none the content always fits, so the axis
        # never overflows and the bar never becomes available. Horizontal padding stays the row's design 9 px
        # (`download_page.py` states the same number), so the field keeps its distance from the frame.
        scale_layout(self.horizontalLayout_54, margins=(9, 0, 9, 0))
        self.EncoderCommand = CustomLineEdit(self.scrollAreaWidgetContents_6)
        self.EncoderCommand.setObjectName(u"EncoderCommand")
        # A command is a line that can be longer than its column, and this row holds nothing else: the field takes the
        # row's width and scrolls its own text to the caret. A width driven by the text - or a 900 px floor, which is
        # what this page used to state - is a control outside its page: the layout gives it the minimum, and the field
        # paints past the column and under the preview pane (owner, 2026-11-24; the gate is
        # `tests/test_page_overflow.py`). The tooltip carries the whole command, because the field shows only
        # the part that fits.
        self.EncoderCommand.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.EncoderCommand.setMinimumWidth(scaled_px(ENCODER_COMMAND_MIN_WIDTH))
        self._encoder_command_tooltip = _EncoderCommandTooltip(self.EncoderCommand, "")
        self.horizontalLayout_54.addWidget(self.EncoderCommand)
        self.scrollArea_6.setWidget(self.scrollAreaWidgetContents_6)
        self.horizontalLayout_51.addWidget(self.scrollArea_6)
        self.verticalLayout_9.addWidget(self.widget_32)
        self.verticalLayout_36.addWidget(self.widget_33)
        self.verticalLayout_40.addWidget(self.widget_34)
        self.widget_15 = QWidget(self.encoderSettings)
        self.widget_15.setObjectName(u"widget_15")
        self.verticalLayout_26 = QVBoxLayout(self.widget_15)
        self.verticalLayout_26.setObjectName(u"verticalLayout_26")
        self.widget_17 = QWidget(self.widget_15)
        self.widget_17.setObjectName(u"widget_17")
        self.horizontalLayout_15 = QHBoxLayout(self.widget_17)
        self.horizontalLayout_15.setObjectName(u"horizontalLayout_15")
        self.encoderLabel = Text(parent=self.widget_17)
        self.encoderLabel.setObjectName(u"encoderLabel")
        apply(self.encoderLabel, BODY_PT)
        self.horizontalLayout_15.addWidget(self.encoderLabel)
        self.horizontalSpacer_9 = QSpacerItem(40, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        self.horizontalLayout_15.addItem(self.horizontalSpacer_9)
        self.encoder = ComboBox(self.widget_17)
        self.encoder.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        cap_combo_to_row(self.encoder)
        self.encoder.addItem("")
        self.encoder.addItem("")
        self.encoder.addItem("")
        self.encoder.addItem("")
        self.encoder.addItem("")
        self.encoder.addItem("")
        self.encoder.addItem("")
        self.encoder.addItem("")
        self.encoder.addItem("")
        self.encoder.addItem("")
        self.encoder.setObjectName(u"encoder")
        self.encoder.setMinimumSize(QSize(0, 0))
        self.horizontalLayout_15.addWidget(self.encoder)
        self.verticalLayout_26.addWidget(self.widget_17)
        self.widget_16 = QWidget(self.widget_15)
        self.widget_16.setObjectName(u"widget_16")
        self.horizontalLayout_36 = QHBoxLayout(self.widget_16)
        self.horizontalLayout_36.setObjectName(u"horizontalLayout_36")
        self.encoderLabel_2 = Text(parent=self.widget_16)
        self.encoderLabel_2.setObjectName(u"encoderLabel_2")
        apply(self.encoderLabel_2, BODY_PT)
        self.horizontalLayout_36.addWidget(self.encoderLabel_2)
        self.horizontalSpacer_22 = QSpacerItem(237, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        self.horizontalLayout_36.addItem(self.horizontalSpacer_22)
        self.video_encoder_speed = ComboBox(self.widget_16)
        self.video_encoder_speed.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        cap_combo_to_row(self.video_encoder_speed)
        self.video_encoder_speed.addItem("")
        self.video_encoder_speed.addItem("")
        self.video_encoder_speed.addItem("")
        self.video_encoder_speed.addItem("")
        self.video_encoder_speed.addItem("")
        self.video_encoder_speed.setObjectName(u"video_encoder_speed")
        self.video_encoder_speed.setMinimumSize(QSize(0, 0))
        self.horizontalLayout_36.addWidget(self.video_encoder_speed)
        self.verticalLayout_26.addWidget(self.widget_16)
        # The tune row, between speed and quality: a layout, not a wrapper widget (the
        # bare-wrapper ratchet counts containers, not rows). Only some codecs expose a
        # tune; the row says so (disabled "—") for the rest, like the speed row does.
        self.videoTuneLayout = QHBoxLayout()
        self.videoTuneLayout.setObjectName(u"videoTuneLayout")
        # The sibling rows carry their insets as wrapper-layout margins (9px, the captured
        # design default); this layout states the same numbers so the row aligns with them.
        scale_layout(self.videoTuneLayout, spacing=6, margins=(9, 9, 9, 9))
        self.encoderLabelTune = Text(parent=self.widget_15)
        self.encoderLabelTune.setObjectName(u"encoderLabelTune")
        apply(self.encoderLabelTune, BODY_PT)
        self.videoTuneLayout.addWidget(self.encoderLabelTune)
        self.videoTuneLayout.addStretch(1)
        self.video_tune = ComboBox(self.widget_15)
        self.video_tune.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self.video_tune.setObjectName(u"video_tune")
        self.video_tune.setMinimumSize(QSize(0, 0))
        self.videoTuneLayout.addWidget(self.video_tune)
        self.verticalLayout_26.addLayout(self.videoTuneLayout)
        self.widget_18 = QWidget(self.widget_15)
        self.widget_18.setObjectName(u"widget_18")
        self.horizontalLayout_33 = QHBoxLayout(self.widget_18)
        self.horizontalLayout_33.setObjectName(u"horizontalLayout_33")
        self.encoderLabel_5 = Text(parent=self.widget_18)
        self.encoderLabel_5.setObjectName(u"encoderLabel_5")
        apply(self.encoderLabel_5, BODY_PT)
        self.horizontalLayout_33.addWidget(self.encoderLabel_5)
        self.horizontalSpacer_17 = QSpacerItem(40, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        self.horizontalLayout_33.addItem(self.horizontalSpacer_17)
        self.video_quality = ComboBox(self.widget_18)
        self.video_quality.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        cap_combo_to_row(self.video_quality)
        self.video_quality.addItem("")
        self.video_quality.addItem("")
        self.video_quality.addItem("")
        self.video_quality.addItem("")
        self.video_quality.addItem("")
        self.video_quality.addItem("")
        self.video_quality.setObjectName(u"video_quality")
        self.video_quality.setMinimumSize(QSize(0, 0))
        self.horizontalLayout_33.addWidget(self.video_quality)
        self.verticalLayout_26.addWidget(self.widget_18)
        self.widget_27 = QWidget(self.widget_15)
        self.widget_27.setObjectName(u"widget_27")
        self.horizontalLayout_44 = QHBoxLayout(self.widget_27)
        self.horizontalLayout_44.setObjectName(u"horizontalLayout_44")
        self.label_49 = Text(parent=self.widget_27)
        self.label_49.setObjectName(u"label_49")
        apply(self.label_49, BODY_PT)
        self.horizontalLayout_44.addWidget(self.label_49)
        self.horizontalSpacer_19 = QSpacerItem(437, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        self.horizontalLayout_44.addItem(self.horizontalSpacer_19)
        self.video_container = ComboBox(self.widget_27)
        self.video_container.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        cap_combo_to_row(self.video_container)
        self.video_container.addItem("")
        self.video_container.addItem("")
        self.video_container.addItem("")
        self.video_container.addItem("")
        self.video_container.addItem("")
        self.video_container.setObjectName(u"video_container")
        self.horizontalLayout_44.addWidget(self.video_container)
        self.verticalLayout_26.addWidget(self.widget_27)
        self.widget_21 = QWidget(self.widget_15)
        self.widget_21.setObjectName(u"widget_21")
        self.horizontalLayout_35 = QHBoxLayout(self.widget_21)
        self.horizontalLayout_35.setObjectName(u"horizontalLayout_35")
        self.encoderLabel_7 = Text(parent=self.widget_21)
        self.encoderLabel_7.setObjectName(u"encoderLabel_7")
        apply(self.encoderLabel_7, BODY_PT)
        self.horizontalLayout_35.addWidget(self.encoderLabel_7)
        self.horizontalSpacer_20 = QSpacerItem(469, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        self.horizontalLayout_35.addItem(self.horizontalSpacer_20)
        self.video_pixel_format = ComboBox(self.widget_21)
        self.video_pixel_format.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        cap_combo_to_row(self.video_pixel_format)
        self.video_pixel_format.addItem("")
        self.video_pixel_format.addItem("")
        self.video_pixel_format.addItem("")
        self.video_pixel_format.addItem("")
        self.video_pixel_format.addItem("")
        self.video_pixel_format.addItem("")
        self.video_pixel_format.setObjectName(u"video_pixel_format")
        self.video_pixel_format.setMinimumSize(QSize(0, 0))
        self.horizontalLayout_35.addWidget(self.video_pixel_format)
        self.verticalLayout_26.addWidget(self.widget_21)
        self.verticalLayout_40.addWidget(self.widget_15)
        self.verticalSpacer_2 = QSpacerItem(20, 50000, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding)
        self.verticalLayout_40.addItem(self.verticalSpacer_2)
        self.scrollArea_7.setWidget(self.encoderSettings)
        self.verticalLayout_15.addWidget(self.scrollArea_7)
        self.horizontalLayout_43.addWidget(self.widget_6)
        self._handles = EncoderHandles(
            encoder=self.encoder,
            EncoderCommand=self.EncoderCommand,
            video_container=self.video_container,
            video_pixel_format=self.video_pixel_format,
            video_quality=self.video_quality,
            video_encoder_speed=self.video_encoder_speed,
            video_tune=self.video_tune,
            encoderSettings=self.encoderSettings,
        )
        # The page pass needs a QObject to walk; the relay is that object and forwards
        # `retranslate(lang)` to this builder (`src/ui/text/i18n.py`).
        i18n.bind_page(self, self.encoderOptions)
        self.retranslate()
        # The log row is host geometry: re-stated at the factor in force now and on every later change, so the header
        # band and the command row grow with the text inside them instead of clipping it.
        self._log_row_scale = ScaleFollower(self.encoderOptions, self._apply_log_row_geometry)
        self.encoderOptions.nav_rows = self.nav_rows
        return self.encoderOptions

    # -- keyboard navigation -------------------------------------------------------------------------

    def nav_rows(self):
        """The command row, then each encoder option in visual order; the console field is a leaf in row one."""
        return [
            self.widget_33,
            self.widget_17,
            self.widget_16,
            self.widget_18,
            self.widget_27,
            self.widget_21,
        ]

    def _apply_log_row_geometry(self) -> None:
        """State the encoder log row's boxes at the factor in force now (design px through `scaled_px`).

        The header band is the group title plus the command row; the row's height is the field's line height plus its
        frame; the field's floor is stated with it so a raised factor does not leave the floor narrower than the
        text it must show. All three are host geometry, so all three take the factor once.
        """
        header = scaled_px(ENCODER_HEADER_MAX_HEIGHT_PX)
        row = scaled_px(ENCODER_ROW_HEIGHT_PX)
        self.widget_33.setMaximumSize(QSize(16777215, header))
        self.scrollArea_6.setMinimumSize(QSize(0, row))
        self.scrollArea_6.setMaximumSize(QSize(16777215, row))
        self.EncoderCommand.setMinimumWidth(scaled_px(ENCODER_COMMAND_MIN_WIDTH))

    def set_encoder_applicability(self, predicate) -> None:
        """Restrict the Video Encoder row to codecs this machine can run (`None` = all).

        `SettingsTab` states the predicate after its hardware probe (compute capability +
        DRM render-node vendors); inapplicable codecs are not offered at all instead of
        carrying a hint label the row cannot enforce.
        """
        self._encoder_applicable = predicate
        self._populate_encoders()

    def _populate_encoders(self) -> None:
        """Rebuild the Video Encoder row from the catalog, filtered by applicability.

        Display text is the ffmpeg name, item data the catalog token (what the store
        carries). Signal-blocked rebuild preserving the selection by data, and a no-op
        when the row already says the same thing - a language pass reaches this page
        while the dropdown may be open, and a blind clear there closes it under the pointer.
        """
        combo = self.encoder
        predicate = getattr(self, "_encoder_applicable", None)
        wanted = [
            (spec.ffmpeg_name, spec.settings_name)
            for spec in catalog.ENCODERS.values()
            if predicate is None or predicate(spec.settings_name)
        ]
        if not wanted:
            wanted = [(spec.ffmpeg_name, spec.settings_name)
                      for spec in catalog.ENCODERS.values()][:1]
        current = [(combo.itemText(i), combo.itemData(i)) for i in range(combo.count())]
        if current == wanted:
            return
        selected = combo.currentData()
        was_blocked = combo.signalsBlocked()
        combo.blockSignals(True)
        try:
            combo.clear()
            for text, data in wanted:
                combo.addItem(text, data)
            index = combo.findData(selected) if selected is not None else -1
            combo.setCurrentIndex(index if index >= 0 else 0)
        finally:
            combo.blockSignals(was_blocked)
        combo.updateGeometry()
        combo.update()

    def populate_video_encoder_speed(self, stored_value=None) -> str:
        """Repaint the speed row for the encoder selected now and return the token it lands on.

        `SettingsTab` calls this again when the encoder changes (the row cannot know the new codec's ladder
        on its own) and `retranslate` calls it again when the language changes; both times the rebuild is
        signal-blocked and the value is coerced to a rung the selected codec accepts.
        """
        return populate_video_encoder_speed(self.video_encoder_speed, self.encoder, stored_value)

    def populate_video_tune(self, stored_value=None) -> str:
        """Repaint the tune row for the encoder selected now and return the token it lands on."""
        return populate_video_tune(self.video_tune, self.encoder, stored_value)

    def retranslate(self, language: str | None = None) -> None:
        self._encoder_command_tooltip.set_help(QCoreApplication.translate(
            "MainWindow",
            u"Encoder command: the encoder settings passed to FFMpeg, can be manually tweaked. "
            u"The field shows the part that fits; the whole command is in this tooltip.",
            None))
        self.label_74.setText(QCoreApplication.translate("MainWindow", u"Encoder Settings", None))
        self.encoderLabel.setText(QCoreApplication.translate("MainWindow", u"Video Encoder", None))
        # The row shows the ffmpeg encoder names; the stored setting keeps its catalog token
        # as item data (the catalog translates token -> ffmpeg name for the command line, and
        # settings files/backend tags keep the token they have always carried). Inapplicable
        # codecs are filtered out by the predicate SettingsTab states after its probe.
        self._populate_encoders()
        self.encoderLabel_2.setText(QCoreApplication.translate("MainWindow", u"Video Encoder Speed", None))
        # The ladder is per codec (`src/VideoEncoderCatalog.py`), fastest first; the language pass rebuilds
        # it so the labels are translated while the user's own rung stays selected. The tooltip is rebuilt
        # with it, because it names the option this codec actually has (VP9's is `-cpu-used`).
        self.populate_video_encoder_speed(self.video_encoder_speed.currentData())
        self.encoderLabelTune.setText(QCoreApplication.translate("MainWindow", u"Video Tune", None))
        self.populate_video_tune(self.video_tune.currentData())
        self.encoderLabel_5.setText(QCoreApplication.translate("MainWindow", u"Video Quality", None))
        self.video_quality.setItemText(0, QCoreApplication.translate("MainWindow", u"Lossless", None))
        self.video_quality.setItemText(1, QCoreApplication.translate("MainWindow", u"Ultra", None))
        self.video_quality.setItemText(2, QCoreApplication.translate("MainWindow", u"Very_High", None))
        self.video_quality.setItemText(3, QCoreApplication.translate("MainWindow", u"High", None))
        self.video_quality.setItemText(4, QCoreApplication.translate("MainWindow", u"Medium", None))
        self.video_quality.setItemText(5, QCoreApplication.translate("MainWindow", u"Low", None))
        # The VALUE the builder reads back; the visible text is a catalogue string.
        self.video_quality.setItemData(0, 'Lossless')
        self.video_quality.setItemData(1, 'Ultra')
        self.video_quality.setItemData(2, 'Very_High')
        self.video_quality.setItemData(3, 'High')
        self.video_quality.setItemData(4, 'Medium')
        self.video_quality.setItemData(5, 'Low')
        self.label_49.setText(QCoreApplication.translate("MainWindow", u"Video Container", None))
        self.video_container.setItemText(0, u"mkv")
        self.video_container.setItemText(1, u"mp4")
        self.video_container.setItemText(2, u"mov")
        self.video_container.setItemText(3, u"webm")
        self.video_container.setItemText(4, u"avi")
        self.encoderLabel_7.setText(QCoreApplication.translate("MainWindow", u"Video Pixel Format", None))
        self.video_pixel_format.setItemText(0, u"yuv420p")
        self.video_pixel_format.setItemText(1, u"yuv422p")
        self.video_pixel_format.setItemText(2, u"yuv444p")
        self.video_pixel_format.setItemText(3, u"yuv420p (10 bit)")
        self.video_pixel_format.setItemText(4, u"yuv422p (10 bit)")
        self.video_pixel_format.setItemText(5, u"yuv444p (10 bit)")
        # Tooltips are catalogue documents assembled from parts (`src/ui/text/i18n.py::tooltip`), so they are rebuilt in
        # this pass: a `setToolTip` left in `build()` keeps the language the page was built in. The encoder command's
        # tooltip is already rebuilt above through `_encoder_command_tooltip.set_help`.
        self.encoder.setToolTip(i18n.tooltip(
            'Encoder:',
            '- Compression algorithm for video, most common is libx264',
            '- Any encoder without a device label is a CPU encoder.',
            '- Lossy Encoders:',
            '- libx264 (mkv, mp4, mov, avi)',
            '- libx265 (mkv, mp4, mov)',
            '- vp9 (mkv, webm)',
            '- av1 (mkv, mp4, webm)',
            '- Lossless Encoders:',
            '- prores (mkv, mov)',
            '- ffv1 (mkv, avi)'
        ))
        self.video_container.setToolTip(i18n.tooltip(
            'Video Container',
            '- Changes the video container in the default output file generated container.',
            '- mkv is recomended due to its extensive support for different formats.',
            'WARNING: Changing this MAY break encoder compadibility.',
            'Please look at the audio and video encoder tooltips for compadibility.'
        ))
        self.video_pixel_format.setToolTip(i18n.tooltip(
            'Pixel Format',
            '- Defines how color information is stored for each pixel in a video frame.',
            '- yuv420p: Most common, removes the most information. (mkv, mp4, mov, avi, webm)',
            '- yuv422p: In between 420p and 444p. (mkv, mov, mp4)',
            '- yuv444p: Keeps the most information. (mkv, mov, mp4)',
            '- yuv 420/422/444 p10le: 10 bit version of each. (MKV and MP4 containers only) (mkv, mov, mp4)'
        ))
        # The depth warning restates this tooltip with its warning inside it (the overlay helper on
        # the combo), so a language switch hands the helper the new base text instead of losing
        # the warning until the next encoder change.
        depth_warning = getattr(self.video_pixel_format, "_pixel_format_depth_warning", None)
        if depth_warning is not None:
            depth_warning.set_base_tooltip(self.video_pixel_format.toolTip())
