from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Callable

from PySide6.QtCore import QCoreApplication, QEvent, QTimer
from PySide6.QtWidgets import QApplication, QMainWindow
from sli_ui_toolkit.i18n import translatable_callback
from ...constants import PLATFORM
from ...Util import currentDirectory, open_folder, log
# `settings.txt` has its own owner since P3 of the seam plan (`src/ui/settings/settings_store.py`). Re-exported because the
# window's entry point and `ProcessTab` import `Settings` from this module, and that edge is not this move's subject.
from ..settings.settings_store import Settings, validate_theme, validate_ui_scale
from ...media.VideoInfo import VideoLoader
from ...media.encode_plan import (PIXEL_FORMAT_ITEMS, EncodeFacts, EncodePlan, SourceFacts, describe_encode,
                                  pixel_format_label, resolve_encode_plan)
from ...media.video_probe import is_probeable_input, source_bit_depth
from ..widgets.combo_depth_warning import ComboDepthWarning, depth_warning_state
from ..pages.handles import WindowHandles
from ..pages.encoder_options import populate_video_encoder_speed, populate_video_tune
from ..quality_preset import (
    QualityPresetAvailability,
    quality_preset_applicability,
    upscale_model_architecture,
)
from ..text import i18n
from ..files import output_path

# the combo box shows user words, the backend wants flag values.
# this is the single place where the two are mapped.
QUALITY_PRESET_LABELS = {
    "Best quality": "best",
    "Fast": "fast",
}


def qualityPresetLabelToValue(label: str) -> str:
    """Maps a combo box label to the value the backend's --quality_preset expects."""
    return QUALITY_PRESET_LABELS.get(label, "best")


# --- the controls' side of a stored value (settings audit 2026-11-27, F4) --------------------------------
#
# A stored value is a string, and each control reports it through a different read: a translated combo keeps its
# VALUE in item data (`currentData`), an encoder row shows the value as its text (`currentText`), a check box is
# `isChecked`, a spin box is `value`. A comparator that picked one repr would compare two unrelated things, so each
# row is paired with the read its OWN write handler uses below.

def _text(control) -> str:
    """The read of a combo/line edit whose visible text IS the value (precision, encoder, container...)."""
    return control.currentText()


def _field_text(control) -> str:
    """The read of a line edit that holds a stored string (the user's command line)."""
    return control.text()


def _data(control) -> str:
    """The read of a combo that carries the backend value in item data and a translated label as its text."""
    data = control.currentData()
    return "" if data is None else str(data)


def _data_or_text(control) -> str:
    """The read of a combo that may carry item data; text when it does not (the encoder row's own writer)."""
    data = control.currentData()
    return control.currentText() if data is None else str(data)


def _quality_preset(control) -> str:
    """The quality preset's writer: item data, or the label map for a combo that has none."""
    data = control.currentData()
    return str(data) if data else qualityPresetLabelToValue(control.currentText())


def _checked(control) -> str:
    return "True" if control.isChecked() else "False"


def _coarse(control) -> str:
    """The cel-reuse box is a choice inside the reuse switch: checked means the coarse statistic."""
    return "coarse" if control.isChecked() else "mean_abs"


def _number(control) -> str:
    return str(control.value())


def _scale_factor(control) -> str:
    """The interface-scale slider's stored value: hundredths on the track, two decimals in `settings.txt`."""
    return f"{control.value() / 100.0:.2f}"


def _blend_toward(front, back, amount: float):
    """`front` shifted `amount` of the way toward `back` (per channel, alpha kept from `front`)."""
    from PySide6.QtGui import QColor

    out = QColor(front)
    out.setRed(round(front.red() + (back.red() - front.red()) * amount))
    out.setGreen(round(front.green() + (back.green() - front.green()) * amount))
    out.setBlue(round(front.blue() + (back.blue() - front.blue()) * amount))
    return out


def _encoder_pale_overrides() -> dict[str, Any]:
    """The veil colours for an inert encoder row, derived from the look in force.

    The plate blends toward the page surface (it recedes), the ink blends from the disabled
    ink toward the plate (it dims): both moves are visible in either look, unlike the
    disabled plate token itself - in these palettes it equals the enabled plate, so writing
    it as the override changed no pixel (measured live 2026-12-13).
    """
    try:
        from sli_ui_toolkit.theme import ThemeManager

        manager = ThemeManager.get_instance()
        plate = manager.try_get_color("input.background")
        ink = manager.try_get_color("input.text")
        if plate is None or ink is None:
            return {}
        page = manager.try_get_color("dialog.background") or manager.try_get_color("surface.background")
        disabled_ink = manager.try_get_color("input.text.disabled") or ink
        overrides: dict[str, Any] = {}
        veil_bg = _blend_toward(plate, page, 0.62) if page is not None else plate
        overrides["input.background"] = veil_bg
        overrides["input.background.hover"] = veil_bg
        overrides["input.text"] = _blend_toward(disabled_ink, plate, 0.35)
        return overrides
    except Exception:
        return {}


@dataclass(frozen=True)
class ControlFact:
    """A stored key, the control that mirrors it, and the read that control's write handler uses."""

    key: str
    control: Any
    read: Callable[[object], str]


def _same_value(stored: str, shown: str) -> bool:
    """Equality with one numeric allowance: `5` and `5.0` are the same setting, `5` and `4` are not."""
    if stored == shown:
        return True
    try:
        return float(stored) == float(shown)
    except ValueError:
        return False


# What the Best/Fast switch actually does since 2026-11-18: it selects the precision of the sixteen body
# convolutions (fp16 engine against the int8 body). The wording is the measurement, not a promise - the
# picture effect depends on the model and the material, which is exactly what the tooltip says.
def _catalogue_key(text: str) -> str:
    """Mark an English source string as a catalogue key (translated where the tooltip is built/refreshed)."""
    return text


QUALITY_PRESET_TOOLTIP = _catalogue_key(
    "Speed or fidelity.\n"
    "Best quality: full precision, the model's own picture.\n"
    "Fast: about 1.6x faster - 8-bit inner layers, full precision at the ends. Very close to Best; "
    "fine line art can differ once the video is encoded."
)

#: The reuse switches' tooltip keys (catalogue strings in `ru_settings.py`, translated per build/switch).
FRAME_REUSE_TOOLTIP_KEY = (
    "Skip re-upscaling frames that barely changed and reuse the previous result, corrected for "
    "whatever did change - about 1.9x faster on held animation. The gate still refuses frames it "
    "cannot certify, so this only decides whether it is allowed to try."
)
CEL_REUSE_TOOLTIP_KEY = (
    "Decide reuse on the drawing instead of on the film: a 3 px low-pass with the scan's sub-pixel "
    "wobble compensated, and the reused frame is moved by that estimate. On a denoised animation this "
    "raises the reusable share from ~12% to ~64% at the same acceptance, because a half-pixel wobble "
    "of a 1-2 px line otherwise reads as a changed cel. It also means grain, dust dots and the scan's "
    "own jitter are NOT preserved on the reused frames - that is the trade this switch makes."
)


def applyQualityPresetTooltip(comboBox, extra: str = "") -> None:
    """Attach the explanation to the Best/Fast switch, from one place.

    The combo box and the "?" label next to it used different texts - the label still carried the pre-2026-11-18
    wording about frame/tile reuse, which stopped being true when the switch became the fp16/int8 choice. The "?"
    label no longer exists on the page, and the old read of it was a `getattr(..., None)` that hid that fact; the
    tooltip now has exactly one subject, the combo box it explains.
    """
    text = i18n.translate(QUALITY_PRESET_TOOLTIP) + (f"\n{extra}" if extra else "")
    if comboBox.toolTip() != text:
        comboBox.setToolTip(text)


def quality_preset_extra_text(card_available: bool, available: bool, reason: str) -> str:
    """The availability paragraph appended to the preset tooltip, in the language in force."""
    if available:
        return ""
    if not card_available:
        if "Triton" in reason:
            return i18n.translate(
                "Not offered: the Fast preset needs Triton in the backend Python. "
                "Install the PyTorch/CUDA dependencies on the Download page."
            )
        return i18n.translate(
            "Not offered on this card: it needs an NVIDIA card whose int8 tensor cores our kernels can "
            "target (Ampere / RTX 30-series or newer)."
        )
    return i18n.trf("Not offered: {reason}.", reason=i18n.translate(reason))


def _quality_preset_card_availability(parent) -> tuple[bool, str]:
    """Card/Triton probe cached per window: it shells out to nvidia-smi/torch and never changes mid-run."""
    cached = getattr(parent, "_int8_card_availability", None)
    if cached is None:
        from ..system.GPUDetect import int8_body_available

        cached = int8_body_available()
        try:
            setattr(parent, "_int8_card_availability", cached)
        except Exception:
            pass
    return cached


def _quality_preset_live_context(parent) -> tuple[str, bool] | None:
    """(selected upscale model architecture, tiling enabled) from the live page controls when present."""
    handles = getattr(parent, "page_handles", None)
    general = getattr(handles, "general", None)
    model_combo = getattr(general, "upscaleModelComboBox", None)
    backend_combo = getattr(general, "backendComboBox", None)
    if model_combo is None or backend_combo is None:
        return None
    advanced = getattr(handles, "advanced", None)
    tiling = getattr(advanced, "tilingCheckBox", None)
    backend = str(backend_combo.currentText() or "")
    model_name = str(model_combo.currentText() or "")
    architecture = upscale_model_architecture(model_name, backend)
    tiling_enabled = bool(tiling.isChecked()) if tiling is not None else False
    return architecture, tiling_enabled


def apply_quality_preset_applicability(parent, settings) -> tuple[bool, str]:
    """THE single applicability pass for the Fast/Best row: visibility, clamp, tooltip and log.

    The row is hidden whenever the quality preset cannot change the render (card lacks int8 support,
    non-PyTorch/TensorRT backend, tiling on, non-Compact/unknown model architecture), and ``fast`` is
    clamped to ``best`` so the stored value the command reads never disagrees with the visible row.
    On a card that cannot run the int8 body at all, the Fast item is also removed (existing contract).
    """
    general = parent.page_handles.general
    combo = general.qualityPresetComboBox
    row = general.qualityPresetRow
    card_available, card_reason = _quality_preset_card_availability(parent)

    backend_combo = getattr(general, "backendComboBox", None)
    backend = str(backend_combo.currentText() or "") if backend_combo is not None else ""
    if card_available:
        live = _quality_preset_live_context(parent)
        if live is None:
            availability = QualityPresetAvailability(True, "")
        else:
            architecture, tiling_enabled = live
            availability = quality_preset_applicability(
                card_available=True,
                card_reason=card_reason,
                backend=backend,
                architecture=architecture,
                tiling_enabled=tiling_enabled,
            )
    else:
        availability = QualityPresetAvailability(False, card_reason)
    available, reason = availability.available, availability.reason

    removed = False
    if not card_available:
        # The key, never the label: the item's text is translated ("Быстрое" under `ru`), so `findText("Fast")` missed
        # it on the one translated language (settings audit, 2026-11-27).
        index = combo.findData("fast")
        removed = index >= 0
        if removed:
            combo.removeItem(index)
    if row is not None and row.isHidden() == available:
        row.setVisible(available)
        # The row lives inside the open Upscale stage panel; Qt posts the resulting LayoutRequests, and until they
        # are delivered the panel keeps its old height while its layout has already squeezed the rows (measured
        # 2026-12-22: Custom Import buttons dropped 33 -> 12 px for the transient frame before the deck re-placed).
        # Deliver the layout chain NOW, inside this same callback, so the deck/panel settle before any paint.
        if QApplication.instance() is not None:
            for _ in range(4):
                QApplication.sendPostedEvents(None, QEvent.Type.LayoutRequest)
    if not available:
        if settings.settings.get("quality_preset") == "fast":
            settings.writeSetting("quality_preset", "best")
        if combo.currentData() != "best":
            best = combo.findData("best")
            combo.setCurrentIndex(0 if best < 0 else best)
        extra = quality_preset_extra_text(card_available, False, reason)
        applyQualityPresetTooltip(combo, extra=extra)
    else:
        applyQualityPresetTooltip(combo)

    state = (available, reason, bool(card_available), removed)
    previous = getattr(parent, "_quality_preset_applicability_state", None)
    if previous != state:
        try:
            setattr(parent, "_quality_preset_applicability_state", state)
        except Exception:
            pass
        if not card_available:
            if removed:
                log(f"quality preset: Fast (int8) removed and the row is hidden on this card "
                    f"(int8 unavailable: {reason})")
            else:
                log(f"quality preset: not offered on this card (int8 unavailable: {reason}); "
                    f"no preset was removed")
        elif not available:
            log(f"quality preset: row hidden - {reason}")
        elif previous is not None:
            log("quality preset: row shown")
    return available, reason


def hide_int8_preset_if_unsupported(parent, settings) -> None:
    """Compatibility entry point; the decision lives in :func:`apply_quality_preset_applicability`."""
    apply_quality_preset_applicability(parent, settings)


#: What the unsaved-changes prompt can answer. `stay` is the closed/escape case too: a dialog dismissed without a
#: choice must not silently commit or throw away edits.
UNSAVED_APPLY = "apply"
UNSAVED_DISCARD = "discard"
UNSAVED_STAY = "stay"


def ask_unsaved_settings(parent, message: str, *, apply_text: str = "Apply",
                         discard_text: str = "Discard", stay_text: str = "Stay") -> str:
    """Ask what to do with pending edits: Apply, Discard or Stay.

    Built on the app's one dialog wrapper (`ToolkitDialog` + its button helpers in `src/ui/dialogs/toolkit_dialogs.py`)
    so it paints with the toolkit's surface and typography like every other prompt. The texts are arguments because
    the caller translates them through the catalogue; the default is **Stay**, which is the answer that changes
    nothing (the same safe default `ConfirmPopup` gives its No).
    """
    from ..dialogs.toolkit_dialogs import ToolkitDialog, _action_row, _message_row, _tk_button

    # The badge and the content-sized floor, the same shape the message windows use: no width constant here, the
    # dialog takes what the question and its three buttons need.
    dialog = ToolkitDialog(parent=parent, title="REAL Video Enhancer", min_width=0, min_height=0, modal=True)
    # Pinned width + the label kept, like the message windows: without them the label has
    # no width to wrap at when the dialog is built, and its first frame clips (the same
    # defect `_fit_to_text` exists for on the other dialogs).
    message_row, dialog.label, _ = _message_row(dialog, str(message), "warning", text_width=400)
    dialog.root_layout.addLayout(message_row, 1)
    dialog._fit_to_text()

    answer = {"value": UNSAVED_STAY}

    def choose(value: str) -> Callable[[], None]:
        def handler() -> None:
            answer["value"] = value
            dialog.accept()
        return handler

    row = _action_row()
    stay_button = _tk_button(stay_text, dialog)
    stay_button.clicked.connect(dialog.reject)
    discard_button = _tk_button(discard_text, dialog)
    discard_button.clicked.connect(choose(UNSAVED_DISCARD))
    apply_button = _tk_button(apply_text, dialog)
    apply_button.clicked.connect(choose(UNSAVED_APPLY))
    row.addWidget(stay_button)
    row.addWidget(discard_button)
    row.addWidget(apply_button)
    dialog.root_layout.addLayout(row)
    stay_button.setFocus()
    dialog.exec()
    return answer["value"]


class SettingsTab:
    def __init__(
        self,
        parent: QMainWindow,
        halfPrecisionSupport,
        pytorch_gpu_count,
        ncnn_gpu_count,
    ):
        self.parent = parent
        #: The typed page surface (`window.page_handles`). Required dataclass fields: a page that drops a widget
        #: fails while building, instead of handing this glue an `AttributeError` or a silent `getattr(..., None)`.
        self.page_handles: WindowHandles = parent.page_handles  # type: ignore[attr-defined]
        self.input_file = None
        #: True once the user has typed in the command line: from then on the app does NOT regenerate it (that is what
        #: made it "reset on any little thing" - nine signals rewrote it from the settings on every change).
        self.encoder_command_user = False
        self.ffmpegInfoWrapper = None
        self.color_space = None
        self.color_primaries = None
        self.color_transfer = None
        self.in_pix_fmt = ""
        self.hdr_mode = False
        #: What the probe found and what will therefore be encoded (`src/encode_plan.py`). Empty before a
        #: clip is read, so every reader starts from a plan rather than a half-set of attributes.
        self._source_facts = SourceFacts()
        self.encode_plan: EncodePlan | None = None
        #: What the effective encoder LINE encodes - the single source the pane and the queue read.
        self.encode_facts: EncodeFacts | None = None
        # Audio and subtitles are ALWAYS copied (measured 2026-11-24), so they are no longer controls this glue mirrors. The settings keys stay in
        # `settings_store` for file compatibility; nothing reads them for the command any more.
        #
        # The three encoder rows used to be collected here so `updateFFMpegCommand` could write them from the widgets
        # on every call; that write is gone (it silently replaced a stored value the combo could not display), and each
        # row now has its own write handler in `connectWriteSettings` like every other row.
        # ONE settings object for the window and this tab. Two instances over one file was a lost-update hazard, and
        # the output path is the fact it would have eaten: the window writes the path the user typed, the tab writes
        # every other row, and whichever wrote last serialised its own stale copy of the path.
        #
        # THE STORE IS THE ONLY AUTHORITY (2026-12-10). There is no draft object: a control the user touches holds the
        # not-yet-applied value itself, and `applySettings` is the one harvest point. Nothing a row handler does may
        # write this object, `settings.txt` or an applied effect - the widgets ARE the pending edit.
        self.settings: Settings = getattr(parent, "settings", None) or Settings()
        #: Whether the output-path field is the user's own pending answer (`textEdited`), not a derived default. A
        #: derived path is never a setting; only a typed one is harvested, so opening the page is not "dirty".
        self.output_path_owned = False
        #: A row the command line is built from moved after the user had typed a command: the stored manual line is
        #: pending removal even though `encoder_command_user` is now False (the field no longer owns it).
        self.encoder_command_cleared = False
        log("Settings: " + str(self.settings.settings))
        # `normalize=True`: the restore may correct an inconsistent stored pair (the cel mode under an off reuse
        # switch). That is the app's own correction, not a user edit, and it is committed immediately.
        self.connectSettingText(normalize=True) # has to be in this order, otherwise settings wont stick.
        self.connectWriteSettings()
        self.restoreEncoderCommand()
        

        # disable half option if its not supported
        if not halfPrecisionSupport:
            self.page_handles.render_settings.precision.removeItem(1)

        # The probe prints one line per device, so the report carries COUNTS - a maximum id is `count - 1`, and 0
        # means "no GPU of this backend", not "the only GPU". The Render Settings page owns its two rows and turns
        # each count into the honest control (disabled row / fixed id / a live `0 .. count - 1` stepper); this glue
        # passes counts and never touches a widget of that page.
        self._render_settings_page().apply_gpu_counts(
            ncnn_gpu_count=ncnn_gpu_count,
            pytorch_gpu_count=pytorch_gpu_count,
        )
        self.page_handles.app_settings.openRVEFolderBtn.clicked.connect(lambda:open_folder(currentDirectory()))
        

        self.updateFFMpegCommand()
        # The restore is over and the probe's rows are clamped: say out loud which controls could not show the value
        # the file holds. This runs LAST on purpose - it reports the state the user actually sees, not an intermediate
        # one (`precision` loses `float16` a few lines above; a GPU stepper is bounded by its count).
        self.report_setting_mirror("startup")
        self._sync_encoder_field_muted()
        self._bind_apply()
        # The language switch restates the reuse and quality-preset tooltips in place (toolkit signal, widget
        # lifetime); the callable also runs once now so the tooltips match the language in force at build.
        translatable_callback(self.page_handles.general.frameReuse, self._retranslate_tooltips)

    def _retranslate_tooltips(self, language: str | None = None) -> None:
        """Restate the quality-preset and reuse tooltips in the language in force without rebuilding rows."""
        general = getattr(self.page_handles, "general", None)
        if general is None:
            return
        frame_reuse = getattr(general, "frameReuse", None)
        if frame_reuse is not None:
            frame_reuse.setToolTip(i18n.translate(FRAME_REUSE_TOOLTIP_KEY))
        cel_reuse = getattr(general, "celReuse", None)
        if cel_reuse is not None:
            cel_reuse.setToolTip(i18n.translate(CEL_REUSE_TOOLTIP_KEY))
        combo = getattr(general, "qualityPresetComboBox", None)
        if combo is None:
            return
        state = getattr(self.parent, "_quality_preset_applicability_state", None)
        if state is not None and len(state) == 4:
            available, reason, card_available, _removed = state
            extra = quality_preset_extra_text(card_available, available, reason)
            applyQualityPresetTooltip(combo, extra=extra)
        else:
            applyQualityPresetTooltip(combo)

    def _render_settings_page(self):
        """The Render Settings tab's owner object (`RenderSettingsPage`), which owns the two GPU-id rows.

        Pages are not on the typed widget surface (`page_handles` names controls, not pages), so the page is reached
        through the shell exactly as `ProcessTab._general_settings_page` reaches the general page - one path for the
        glue and the capture probes. The page, not this glue, decides what a device count means for its own row.
        """
        return self.parent.shell.settingsPage_page.render_settings_page  # type: ignore[attr-defined]

    # -- one harvest point: the Apply button, the dirty state, and the tab-change guard --------------------

    def _bind_apply(self) -> None:
        """Wire Apply and the tab-change guard to the WIDGETS.

        There is no draft object to subscribe to, so every settings control's own change signal refreshes the Apply
        state. Reading the controls is cheap (one dict compare); it is the only way the button can be honest when the
        pending edit exists only as widget state.
        """
        button = self.page_handles.settings.applySettingsBtn
        button.clicked.connect(self.applySettings)
        for control in self._pending_controls():
            signal = self._change_signal(control)
            if signal is not None:
                signal.connect(self._refresh_apply_state)
        # A typed path and a typed command line are user ownership, not generic "text changed": the programmatic
        # `setText` from the derivation and the command builder must never look like an edit.
        self.page_handles.general.outputFileText.textEdited.connect(self._refresh_apply_state)
        self.page_handles.encoder.EncoderCommand.textEdited.connect(self._refresh_apply_state)
        self._refresh_apply_state()

        self._settings_tab_guard_busy = False
        self._settings_tab_host = self.parent.shell.settingsPage_page.tabWidget  # type: ignore[attr-defined]
        self._settings_tab_index = self._settings_tab_host.currentIndex()
        self._settings_tab_host.currentChanged.connect(self._on_settings_tab_changed)
        # The guard asks BEFORE a click/activation switches (the host consults it while the old
        # tab is still current); the currentChanged handler below remains the backstop for
        # programmatic switches, which bypass the guard by design.
        self._settings_tab_host.set_tab_change_guard(self._settings_tab_change_guard)

    def _app_settings_tab(self):
        """The RVE Settings page object, which owns the three rows `page_handles` does not name (face/scale/look)."""
        return self.parent.shell.settingsPage_page.rve_settings_page  # type: ignore[attr-defined]

    def _pending_controls(self) -> list[object]:
        """Every control whose value is part of the pending edit, once each.

        The `ControlFact` map plus the three RVE Settings rows the shell builds (theme, font family, interface scale).
        `encoder_command` is conditional inside `_control_facts`; the path field is handled by
        `pending_changes`/`output_path_owned` because it carries a derived value until the user types in it.
        """
        # De-duplicate by identity: a row appears once in the map, but `_control_facts` is rebuilt on every call.
        unique: list[object] = []
        for fact in self._control_facts():
            if not any(fact.control is seen for seen in unique):
                unique.append(fact.control)
        return unique

    @staticmethod
    def _change_signal(control):
        """The change signal a control emits when the USER moves it (the one the Apply state follows).

        Duck-typed on purpose: the toolkit's `ComboBox` and `CheckBox` are custom `QWidget`s, not Qt's classes, and
        every one of them still carries the signal its row already used (`currentIndexChanged`, `toggled`,
        `valueChanged`, `textChanged`).
        """
        for name in ("currentIndexChanged", "valueChanged", "toggled", "textChanged"):
            signal = getattr(control, name, None)
            if signal is not None:
                return signal
        return None

    def _output_path_record(self) -> str:
        """The `output_file_path` value the field carries, in the store's own record format."""
        return output_path.record_value(
            self.page_handles.general.inputFileText.text(),
            self.page_handles.general.outputFileText.text(),
        )

    def pending_changes(self) -> dict[str, str]:
        """The keys whose widget value differs from the store - the whole definition of "unsaved".

        Computed on demand: nothing records an edit, so the comparison IS the record. `_same_value` keeps the one
        numeric allowance the mirror report uses (`5` and `5.0` are the same setting).
        """
        changes: dict[str, str] = {}
        for fact in self._control_facts():
            # A disabled row carries no choice: the speed row is off for an intra-only codec (prores/ffv1/utvideo),
            # and its empty "no preset" entry must not erase a token another codec can still run.
            if fact.key == "video_encoder_speed" and not fact.control.isEnabled():
                continue
            stored = str(self.settings.settings.get(fact.key, ""))
            shown = fact.read(fact.control)
            if not _same_value(stored, shown):
                changes[fact.key] = shown
        if self.output_path_owned:
            value = self._output_path_record()
            if value != str(self.settings.settings.get(output_path.KEY_PATH, "")):
                changes[output_path.KEY_PATH] = value
        if self.encoder_command_cleared and str(self.settings.settings.get("encoder_command", "")):
            changes["encoder_command"] = ""
        return changes

    def is_dirty(self) -> bool:
        """Whether the harvest differs from the store - the Apply button's state and the leave check."""
        return bool(self.pending_changes())

    def _refresh_apply_state(self, *_signal_args) -> None:
        """One slot every settings control's change signal reaches: the button follows the harvest.

        Signals carry a value (an index, a bool, text); the harvest reads the controls instead, so the arguments are
        ignored on purpose.
        """
        button = getattr(self.page_handles.settings, "applySettingsBtn", None)
        if button is not None:
            button.setEnabled(self.is_dirty())

    def _effect_handlers(self) -> list[tuple[str, Callable[[], None]]]:
        """The four applied effects plus the preview toggle, in the order Apply must run them.

        Each entry goes through the function the app ALREADY uses for that setting (`src/ui/shell/window.py` wires
        the same three rows there); nothing is reimplemented here. The shell methods are used when present because a
        window build has them; the fallbacks keep a tab built without a window shell (the suite) honest.
        """
        shell = getattr(self.parent, "shell", None)
        window = self.parent
        return [
            ("theme", lambda: self._apply_theme(shell, window)),
            ("font_family", lambda: self._apply_font_family(shell, window)),
            ("ui_scale", lambda: self._apply_ui_scale(shell, window)),
            ("language", self.applyLanguageSetting),
            ("preview_enabled", self._apply_preview_enabled),
        ]

    def _write_pending_changes(self) -> dict[str, str]:
        """Write the harvest differences into the store and the file once; return what was written.

        The shared half of Apply and of the exit path (`persist_pending_settings`): nothing here touches live
        effects, so a closing window can keep the user's pending choices without rebuilding pages or a theme.
        """
        changes = self.pending_changes()
        if changes:
            for key, value in changes.items():
                # One file write for the whole batch: the store's ordinary per-key save would rewrite it per key.
                self.settings.writeSetting(key, value, save=False)
            self.settings.writeOutCurrentSettings()
            self.encoder_command_cleared = False
            self.output_path_owned = False
        return changes

    def persist_pending_settings(self) -> dict[str, str]:
        """Exit path: save pending edits (presets on the Process page have no visible Apply button) without effects.

        The Encoder Options tab lives on the Process page while the one Apply button lives on the Settings page, so
        changing Video Encoder Speed / Video Tune / Quality Preset changes what the next render uses immediately but
        stayed pending in the widgets and was silently discarded when the window closed. Closing now writes the
        same harvest Apply would, without applying live effects (theme, language, scale) during teardown.
        """
        changes = self._write_pending_changes()
        if changes:
            try:
                log(f"settings: saved pending changes on exit {sorted(changes)}")
            except Exception:
                pass
        return changes

    def applySettings(self) -> None:
        """Harvest every settings control, write ONLY the differences, save once, then apply the effects.

        This is the one place a pending edit reaches the store. A row handler writes nothing - the widgets hold the
        value - so an unchanged form is a genuine no-op (no write, no save, no effect).
        """
        changes = self._write_pending_changes()
        if changes:
            # The command line is a DERIVED display, not an applied effect: rebuild it from what was just stored.
            self.updateFFMpegCommand()
            for _name, apply_effect in self._effect_handlers():
                apply_effect()
        self._refresh_apply_state()

    def _apply_theme(self, shell, window) -> None:
        """Apply the look the row shows (or the shell's own `_theme_chosen`, the existing call)."""
        handler = getattr(shell, "_theme_chosen", None)
        if callable(handler):
            handler(window)
        else:
            from PySide6.QtWidgets import QApplication
            from sli_ui_toolkit.theme import ThemeManager

            chosen = validate_theme(_data(self._app_settings_tab().theme))
            manager = ThemeManager.get_instance()
            if getattr(manager, "current_theme", None) != chosen:
                manager.set_theme(chosen, QApplication.instance(), await_ripples=False)
        # The pale overrides hold colours resolved in the previous look; restate them now.
        self._sync_encoder_field_muted()

    def _apply_encoder_applicability(self) -> None:
        """Filter the Video Encoder row to codecs this machine can run.

        The probe facts are the ones this tab already receives: the CUDA compute
        capability (NVIDIA presence + the Ada floor for AV1 NVENC) and the DRM
        render-node vendors (VAAPI/QSV/AMF applicability). Inapplicable codecs
        are not offered at all - no hint labels for encoders that cannot run.
        """
        try:
            from ...models import VideoEncoderCatalog as catalog
            from ..system.GPUDetect import compute_capability, host_gpu_vendors

            capability = compute_capability()
            vendors = host_gpu_vendors()
            if capability is not None:
                vendors = vendors | {"nvidia"}
            page = getattr(
                getattr(getattr(self.parent, "shell", None), "procPage_page", None),
                "encoder_options_page", None)
            setter = getattr(page, "set_encoder_applicability", None)
            if callable(setter):
                log(f"encoder row: hardware probe compute_capability={capability} "
                    f"vendors={sorted(vendors)} platform={PLATFORM}")
                setter(lambda name: catalog.encoder_applicable(
                    name, compute_capability=capability, vendors=vendors, platform=PLATFORM))
        except Exception:
            return

    def _apply_font_family(self, shell, window) -> None:
        """Apply the face the row shows (or the shell's own `_font_family_chosen`, the existing call)."""
        handler = getattr(shell, "_font_family_chosen", None)
        if callable(handler):
            handler(window)
            return
        from ..text.typography import apply_font_family, available_families

        apply_font_family(_data(self._app_settings_tab().font_family), available_families())

    def _apply_ui_scale(self, shell, window) -> None:
        """Apply the factor the slider shows (or the shell's own `_ui_scale_changed`, the existing call)."""
        handler = getattr(shell, "_ui_scale_changed", None)
        if callable(handler):
            handler(window)
            return
        from sli_ui_toolkit.managers import UiScale

        UiScale.get_instance().set_factor(
            float(validate_ui_scale(_scale_factor(self._app_settings_tab().ui_scale)))
        )

    def _apply_preview_enabled(self) -> None:
        """The preview switch has no live consumer: the render reads `preview_enabled` when a job starts.

        Applying it here means the stored value is the one the next render obeys; the method exists so the effect is
        named in one place (and a test can pin that Apply reaches it) rather than silently skipped.
        """
        return None

    def _on_settings_tab_changed(self, index: int) -> None:
        """Backstop for PROGRAMMATIC strip switches (the gesture guard asks before those).

        The guard covers the settings page's OWN strip (RVE Settings / Output Settings / Render Settings / Advanced /
        Logs), not the app's nav rail. User gestures are vetted by `_settings_tab_change_guard` while the old tab
        is still current and never reach here dirty; a programmatic `setCurrentIndex` bypasses the guard by design,
        so this handler still asks after the fact: `stay` reverts the index with a re-entry guard so the revert cannot
        ask again; `discard` drops the draft through `_discard_pending`; `apply` commits first and then lets the new
        tab stand.
        """
        if self._settings_tab_guard_busy or index == self._settings_tab_index:
            return
        if not self.is_dirty():
            self._settings_tab_index = index
            return
        # Name the pending keys in the log: the prompt itself only asks Apply/Discard/Stay, and
        # "why does it think anything changed" needs the list (measured 2026-12-13: the prompt
        # reappeared on every strip switch with nothing visibly edited).
        log(f"settings: leaving the strip with pending changes {sorted(self.pending_changes())}")
        answer = self._ask_unsaved_settings()
        if answer == UNSAVED_STAY:
            self._settings_tab_guard_busy = True
            try:
                self._settings_tab_host.setCurrentIndex(self._settings_tab_index)
            finally:
                self._settings_tab_guard_busy = False
            return
        if answer == UNSAVED_APPLY:
            self.applySettings()
        else:
            self._discard_pending()
        self._settings_tab_index = index

    def _discard_pending(self) -> None:
        """Drop the draft: widgets are seeded from the store again with signals blocked.

        Changes nothing in the store and writes nothing; the fogged command-line ownership is
        restored by `_restore_encoder_command` (see there).
        """
        self.connectSettingText()
        self._restore_output_path()
        self._restore_encoder_command()
        self._refresh_quality_preset_applicability()
        self.updateFFMpegCommand()
        self._refresh_apply_state()

    def _settings_tab_change_guard(self, index: int) -> bool:
        """Ask before a click/activation leaves the strip, while the OLD tab is still current.

        Stay refuses the switch outright - no flicker to the new page and back, which the
        after-the-fact revert in `_on_settings_tab_changed` produced for every mouse switch.
        Apply/Discard settle the pending edits here and let the gesture proceed; the
        currentChanged backstop then sees a clean form and simply records the new index.
        """
        if self._settings_tab_guard_busy or index == self._settings_tab_index or not self.is_dirty():
            return True
        log(f"settings: leaving the strip with pending changes {sorted(self.pending_changes())}")
        answer = self._ask_unsaved_settings()
        if answer == UNSAVED_STAY:
            return False
        if answer == UNSAVED_APPLY:
            self.applySettings()
        else:
            self._discard_pending()
        return True

    def _restore_encoder_command(self) -> None:
        """Discard's command-line half: the restore above cannot reach a taken-back command.

        `connectSettingText` only mirrors `encoder_command` while the user owns the field; after
        a row took the generated line back (`encoder_command_cleared`), the stored manual line is
        neither in the field nor owned, so Discard left it pending forever and the prompt returned
        on the next switch. Restoring ownership here makes Discard actually discard.
        """
        saved = str(self.settings.settings.get("encoder_command", "") or "")
        self.encoder_command_cleared = False
        self.encoder_command_user = bool(saved)
        field = getattr(
            getattr(self.page_handles, "encoder", None), "EncoderCommand", None)
        if field is not None and saved and field.text() != saved:
            field.setText(saved)
        self._sync_encoder_field_muted()

    def _ask_unsaved_settings(self) -> str:
        """The translated three-answer prompt (`ask_unsaved_settings`), as one call the tests can replace."""
        return ask_unsaved_settings(
            self.parent,
            QCoreApplication.translate(
                "MainWindow",
                u"You have unsaved settings changes. Apply them before leaving this tab?",
                None,
            ),
            apply_text=QCoreApplication.translate("MainWindow", u"Apply", None),
            discard_text=QCoreApplication.translate("MainWindow", u"Discard", None),
            stay_text=QCoreApplication.translate("MainWindow", u"Stay", None),
        )

    def _sync_pixel_format_depth_warning(self) -> None:
        """Restate the pixel-format depth warning from the probe facts and the pending rows.

        The chosen depth is what will actually encode: a hand-typed command line when the user owns
        it, otherwise the combo's pending value (the resolver no longer rewrites it, so the two
        agree). A partial handle surface (the probe tests' stands) simply skips the warning.
        """
        encoder_handles = getattr(getattr(self, "page_handles", None), "encoder", None)
        combo = getattr(encoder_handles, "video_pixel_format", None)
        if combo is None:
            return
        try:
            helper = getattr(combo, "_pixel_format_depth_warning", None)
            if helper is None:
                helper = ComboDepthWarning(combo)
                combo._pixel_format_depth_warning = helper
            app_handles = getattr(getattr(self, "page_handles", None), "app_settings", None)
            switch = getattr(app_handles, "pixel_format_depth_warning", None)
            if switch is not None:
                enabled = bool(switch.isChecked())
            else:
                enabled = str(self.settings.settings.get("pixel_format_depth_warning", "True")) == "True"
            chosen_depth = None
            if getattr(self, "encoder_command_user", False):
                field = getattr(encoder_handles, "EncoderCommand", None)
                if field is not None:
                    facts = describe_encode(field.text())
                    if facts.known:
                        chosen_depth = facts.bit_depth
            if chosen_depth is None:
                label = combo.currentText()
                chosen_depth = source_bit_depth(PIXEL_FORMAT_ITEMS.get(label, label))
            labels = [combo.itemText(index) for index in range(combo.count())]
            helper.refresh(depth_warning_state(
                source_format=self._source_facts.pixel_format,
                chosen_depth=chosen_depth,
                item_labels=labels,
                enabled=enabled,
            ))
        except Exception:
            # A stand without the combo's full surface must not take the command builder down.
            return

    def _sync_encoder_field_muted(self) -> None:
        """A row's whole field goes pale when its value is not the one the user's line runs.

        A hand-edited line means the combos no longer build it as a set; per row, the field
        fill (not only its arrow) says whether THIS row's value is the one in effect. The
        combos stay usable - picking one takes the line back (`takeBackEncoderCommand`) and
        the fill returns to full ink.

        The paling is the app's, by token override: a veil colour blended from the look in
        force (plate toward the page, ink toward the plate) is written as per-instance
        overrides on the rows (the generic toolkit mechanism), so no widget-specific
        muting API exists for this. The disabled tokens themselves cannot carry it: in this
        app's palettes the disabled plate is the same colour as the enabled one, so an
        override to it changed no pixel (measured live 2026-12-13).

        Per row: a field pales only when ITS value is not the one the manual line runs -
        the encoder row stays bright when the line encodes with the combo's own codec
        (`hevc_nvenc` in the line, `x265_nvenc` in the row), the speed row when the line
        carries the row's preset, and so on. The expected side is the command the combos
        would build (`FFMpegCommand` over their current values), read back through the
        same `describe_encode` as the manual line, so the two cannot disagree in spelling.
        """
        handles = getattr(self.page_handles, "encoder", None)
        if handles is None:
            return
        manual = None
        manual_tokens: list[str] = []
        expected = None
        expected_tokens: list[str] = []
        encoder_token = speed_token = tune_token = ""
        if bool(getattr(self, "encoder_command_user", False)):
            try:
                import shlex

                from ...media.GenerateFFMpegCommand import FFMpegCommand
                from ...models import VideoEncoderCatalog as catalog

                field = getattr(handles, "EncoderCommand", None)
                manual_text = field.text() if field is not None else ""
                manual_tokens = shlex.split(manual_text or "")
                manual = describe_encode(manual_tokens)
                encoder_combo = getattr(handles, "encoder", None)
                speed_combo = getattr(handles, "video_encoder_speed", None)
                quality_combo = getattr(handles, "video_quality", None)
                pixel_combo = getattr(handles, "video_pixel_format", None)
                encoder_token = _data_or_text(encoder_combo) if encoder_combo is not None else ""
                speed_token = _data(speed_combo) if speed_combo is not None else ""
                tune_combo = getattr(handles, "video_tune", None)
                tune_token = _data(tune_combo) if tune_combo is not None else ""
                quality_token = _data(quality_combo) if quality_combo is not None else ""
                pixel_label = pixel_combo.currentText() if pixel_combo is not None else ""
                pixel_ffmpeg = PIXEL_FORMAT_ITEMS.get(pixel_label, pixel_label)
                expected_tokens = FFMpegCommand(
                    encoder_token, speed_token, quality_token, pixel_ffmpeg,
                    False, None, None, None, video_tune=tune_token).build_command()
                expected = describe_encode(expected_tokens)
            except Exception:
                manual = None
                expected = None

        def _contains_run(tokens: list[str], run: list[str]) -> bool:
            return any(tokens[i:i + len(run)] == run for i in range(len(tokens) - len(run) + 1))

        def _row_pale(name: str) -> bool:
            if manual is None:
                return False
            if expected is None:
                return True  # unparseable on either side: the manual line owns it, blankly
            if name == "encoder":
                return manual.encoder != expected.encoder
            if name == "video_encoder_speed":
                from ...models import VideoEncoderCatalog as catalog

                args = catalog.option_args(encoder_token, speed_token)
                return bool(args) and not _contains_run(manual_tokens, args)
            if name == "video_tune":
                from ...models import VideoEncoderCatalog as catalog

                args = catalog.tune_args(encoder_token, tune_token)
                if args:
                    return not _contains_run(manual_tokens, args)
                found = catalog.spec(encoder_token)
                if found is None or not found.tune_option or found.tune_option not in manual_tokens:
                    return False
                manual_tune = manual_tokens[manual_tokens.index(found.tune_option) + 1] \
                    if manual_tokens.index(found.tune_option) + 1 < len(manual_tokens) else None
                default_tune = "hq" if found.ffmpeg_name.endswith("_nvenc") else "default"
                return manual_tune != default_tune
            if name == "video_quality":
                if expected.quality_flag is None:
                    return False  # codec carries no crf/qp (profile codecs): nothing to disagree on
                return (manual.quality_flag, manual.quality_value) != (
                    expected.quality_flag, expected.quality_value)
            return manual.pixel_format != expected.pixel_format

        overrides: dict[str, Any] = {}
        for name in ("encoder", "video_encoder_speed", "video_tune", "video_quality", "video_pixel_format"):
            combo = getattr(handles, name, None)
            if combo is None:
                continue
            # The arrow keeps its own flag at rest: the fill carries the signal now.
            chevron = getattr(combo, "set_chevron_muted", None)
            if callable(chevron):
                chevron(False)
            clear = getattr(combo, "clear_token_overrides", None)
            if callable(clear):
                for key in ("input.background", "input.background.hover", "input.text"):
                    clear(key)
            if _row_pale(name):
                if not overrides:
                    overrides = _encoder_pale_overrides()
                setter = getattr(combo, "set_token_overrides", None)
                if overrides and callable(setter):
                    setter(overrides)

    def restoreEncoderCommand(self) -> None:
        """A hand-edited command line comes back after a restart; an empty stored value means "generate it"."""
        saved = str(self.settings.settings.get("encoder_command", "") or "")
        if not saved:
            return
        self.encoder_command_user = True
        self.page_handles.encoder.EncoderCommand.setText(saved)
        self._sync_encoder_field_muted()

    def applyLanguageSetting(self) -> None:
        """Apply the language chosen in the row - no restart, and no write.

        `emit_language_changed` selects the language and lets the toolkit fan `retranslate(lang)` out to every bound
        page (`src/ui/text/i18n.py`); the Qt translator reads the same cached value, so each page's
        `QCoreApplication.translate(...)` calls resolve in the new language during that pass. This is the Apply
        effect: the stored value is written by the harvest, not by this method (the row itself does not persist).
        """
        selected = self.page_handles.app_settings.language.currentData()
        if not selected:
            return
        i18n.emit_language_changed(selected)

    def onEncoderCommandEdited(self) -> None:
        """The user typed in the command line: it is now a pending edit, held by the field.

        Clearing the field hands ownership back to the app: the next settings change regenerates it and Apply writes
        the empty value. Nothing is persisted here - `encoder_command_user` and the field are the record until Apply.
        """
        text = self.page_handles.encoder.EncoderCommand.text()
        self.encoder_command_user = bool(text.strip())
        self.encoder_command_cleared = not self.encoder_command_user
        self._sync_encoder_field_muted()
        # The pane's claim follows the ownership flag, not the next settings change: a typed command line is what
        # runs from this keystroke on.
        self.publishEncoderSource()
        self._sync_pixel_format_depth_warning()
        self.parent.updateVideoGUIText()  # type: ignore[attr-defined]

    def onVideoEncoderChanged(self) -> None:
        """The encoder row moved: the speed ladder is now that codec's, and its value is one it can run.

        `populate_video_encoder_speed` rebuilds the row with its signals blocked, so the rebuild is not an edit. The
        rung it lands on becomes the pending value (the widget is the record); Apply writes it. A codec without a
        speed control (prores / ffv1 / utvideo) leaves the stored value alone - another codec can still run it.

        Changing codec does not change the output bit depth: the Video Pixel Format selection is carried untouched
        across the speed/tune rebuild. The snapshot/restore is a guard against a toolkit rebuild touching a sibling
        combo on a live window; it logs only when it actually had to put the value back.
        """
        pixel_combo = getattr(self.page_handles.encoder, "video_pixel_format", None)
        pixel_before = pixel_combo.currentText() if pixel_combo is not None else None
        encoder = self.page_handles.encoder.encoder
        current = self.page_handles.encoder.video_encoder_speed.currentData()
        populate_video_encoder_speed(
            self.page_handles.encoder.video_encoder_speed, encoder, current or self.settings.settings.get(
                "video_encoder_speed", "")
        )
        populate_video_tune(
            self.page_handles.encoder.video_tune, encoder,
            self.page_handles.encoder.video_tune.currentData() or self.settings.settings.get(
                "video_tune", "")
        )
        if pixel_combo is not None and pixel_before and pixel_combo.currentText() != pixel_before:
            after = pixel_combo.currentText()
            was_blocked = pixel_combo.signalsBlocked()
            pixel_combo.blockSignals(True)
            try:
                pixel_combo.setCurrentText(pixel_before)
            finally:
                pixel_combo.blockSignals(was_blocked)
            log(f"encoder settings: codec change reset the pixel format to {after!r}; kept {pixel_before!r}")
        if pixel_combo is not None and pixel_before:
            log(f"encoder settings: codec changed to {encoder.currentText()!r} "
                f"(pixel format {pixel_before!r})")

    def _effective_settings(self) -> dict[str, str]:
        """The store's values with every settings control's current value laid over them.

        The widgets hold the pending edit, so a DERIVED row (the encoder line, the facts card) must read them; the
        store itself is not written. `_control_facts` is the same map Apply harvests, so the two cannot disagree
        about which controls are settings.
        """
        effective = dict(self.settings.settings)
        # Only the keys the plan reads, guarded by name: a tab built without its constructor (the probe tests, a
        # capture stand) hands `updateFFMpegCommand` a partial handle surface, and the derived line must still work.
        overrides = (
            (("encoder", "encoder"), _data_or_text),
            (("encoder", "video_encoder_speed"), _data),
            (("encoder", "video_tune"), _data),
            (("encoder", "video_quality"), _data),
            (("encoder", "video_pixel_format"), _text),
            (("render_settings", "auto_hdr_mode"), _checked),
        )
        for path, read in overrides:
            control = self.page_handles
            for name in path:
                control = getattr(control, name, None)
                if control is None:
                    break
            if control is not None:
                try:
                    effective[path[-1]] = read(control)
                except Exception:
                    # A stand without the control's read leaves the stored value in place - never a crash at build.
                    continue
        return effective

    def updateFFMpegCommand(self):
        """Build the encoder command line from the settings dict - a READER, not a writer.

        The three encoder rows used to be WRITTEN here (`ffmpeg_settings_dict`): every call - six signals plus the
        launch - copied whatever the combos showed into `encoder`, `video_quality` and `video_pixel_format`. A stored
        value one of those combos cannot display was therefore replaced by the combo's fallback before the user ever
        saw it ("an encoder that changed by itself after an upgrade", settings audit 2026-11-27). Each of the three
        now has its own `currentIndexChanged` handler in `connectWriteSettings`, like every other row, so the dict is
        written by the control the user touched and read here.
        """
        input_file = self.page_handles.general.inputFileText.text()
        # The window reads the selected file ONCE, on its own thread (`MainWindow._probeInputFile`), and keeps the
        # loader. While that read is in flight there is nothing to learn yet, and probing here would start a SECOND
        # backend interpreter on the GUI thread - which is exactly the freeze this replaced (measured 2026-12-08:
        # 1.2 s for one selection). So: return while the window is reading this path, and reuse the window's loader
        # when it has the answer. The tab's own probe stays for paths the window never probed (a URL typed by hand,
        # a tab built without a window in the suite).
        pending = getattr(self.parent, "videoProbePending", None)
        if pending and pending == input_file:
            return
        window_probe = getattr(self.parent, "videoProbe", None)
        probed = False
        if window_probe is not None and getattr(self.parent, "videoProbePath", None) == input_file:
            self.ffmpegInfoWrapper = window_probe
            self.input_file = input_file
            probed = True
        # Only ask the backend about a REAL file (or a URL): the field carries the batch sentinel `{ MULTIPLE_FILES }`
        # whenever a folder is loaded, and probing that produced no FPS line - which used to end in a ZeroDivisionError
        # on every encoder change (measured 2026-11-22).
        elif is_probeable_input(input_file) and self.input_file != input_file:
            # caching is nice: the probe launches a backend for cv2 + ffmpeg
            self.input_file = input_file
            try:
                self.ffmpegInfoWrapper = VideoLoader(self.input_file)
                self.ffmpegInfoWrapper.loadVideo()
                self.ffmpegInfoWrapper.getData()
            except Exception as probe_error:      # a broken file must not take the settings page down
                log(f"encoder settings: could not read {self.input_file} ({probe_error})")
            else:
                probed = True
        # One place reads the facts, whichever probe produced them: a second copy for the branch that reuses the
        # window's loader is how the two would drift (the colour tags would silently go missing on that path).
        if probed:
            self.in_pix_fmt = self.ffmpegInfoWrapper.pixel_format
            self._source_facts = SourceFacts(
                pixel_format=self.ffmpegInfoWrapper.pixel_format,
                color_space=self.ffmpegInfoWrapper.color_space or "",
                color_primaries=self.ffmpegInfoWrapper.color_primaries or "",
                color_transfer=self.ffmpegInfoWrapper.color_transfer or "",
            )
            # A newly probed source proposes its own matching delivery depth ONCE (visible pending choice, logged):
            # a 10-bit clip with the stored 8-bit default selects `yuv420p (10 bit)` before the command is built,
            # instead of quietly encoding 8-bit and making the user find the red depth warning. A deliberate choice
            # the user makes afterwards is kept; the resolver still never rewrites the combo behind their back.
            combo_pixel = getattr(getattr(self.page_handles, "encoder", None), "video_pixel_format", None)
            source_pixel = str(self._source_facts.pixel_format or "")
            if combo_pixel is not None and source_pixel:
                if source_pixel != getattr(self, "_pixel_format_auto_source", None):
                    self._pixel_format_auto_source = source_pixel
                    self._auto_pixel_format_for_source(combo_pixel, source_pixel)

        # The pending widgets are the not-yet-applied settings, so the line the page shows follows the ROWS (the
        # task allows re-deriving this dependent row from widget state) while the store stays untouched until Apply.
        effective = self._effective_settings()
        self.out_pixel_fmt = effective["video_pixel_format"]
        pxfmtDict = {
                "yuv420p": "yuv420p",
                "yuv422p": "yuv422p",
                "yuv444p": "yuv444p",
                "yuv420p (10 bit)": "yuv420p10le",
                "yuv422p (10 bit)": "yuv422p10le",
                "yuv444p (10 bit)": "yuv444p10le",
            }
        # The dict maps the combo's ITEMS; a stored value the combo cannot show is now kept (the restore no longer
        # overwrites it from the widget) and passed through instead of raising `KeyError` at launch. The row's
        # disagreement is named by `setting_mirror_mismatches`, not repaired here.
        self.out_pixel_fmt = pxfmtDict.get(self.out_pixel_fmt, self.out_pixel_fmt)

        # ONE RESOLVER for what will be encoded: the depth upgrade, the HDR rule and the tags used to be
        # spread between this method and `MainWindow.updateVideoGUIText`, and the card recomputed the depth
        # from the HDR flag while the command got it from the source (measured 2026-12-09).
        self.encode_plan = resolve_encode_plan(SimpleNamespace(settings=effective), self._source_facts)
        self.hdr_mode = self.encode_plan.hdr
        self.out_pixel_fmt = self.encode_plan.pixel_format
        self.color_space = self.encode_plan.color_space
        self.color_primaries = self.encode_plan.color_primaries
        self.color_transfer = self.encode_plan.color_transfer

        command = self.encode_plan.command()
        if not self.encoder_command_user:
            self.page_handles.encoder.EncoderCommand.setText(" ".join(command))
        # The LINE is the source of truth: it may be the one we just wrote or the user's own, and a hardware
        # encoder names its format its own way (`p010le`, `format=420p10le`). Everything that reports what
        # will be encoded reads THIS, not a second recomputation (measured 2026-12-09).
        effective = (self.page_handles.encoder.EncoderCommand.text() or " ".join(command)).strip()
        self.encode_facts = describe_encode(effective)
        if self.encode_facts.known:
            self.out_pixel_fmt = self.encode_facts.pixel_format
            self.hdr_mode = self.encode_facts.hdr
            # The FORMAT and the depth come from the line; the TAGS do not. An SDR line carries no
            # `-colorspace`/`-color_primaries` at all (only an HDR delivery declares them), so overwriting the
            # source tags with the line's empties made the card report `None` for a bt709 clip - the two reds
            # in test_input_probe_async. The source's tags are a fact about the FILE; the line's are a choice
            # about the delivery, and only its presence may speak.
            self.color_space = self.encode_facts.color_space or self.color_space
            self.color_primaries = self.encode_facts.color_primaries or self.color_primaries
            self.color_transfer = self.encode_facts.color_transfer or self.color_transfer
        self.publishEncoderSource()
        self._sync_pixel_format_depth_warning()
        self.parent.updateVideoGUIText()  # type: ignore[attr-defined]

    def _auto_pixel_format_for_source(self, combo, source_format: str) -> bool:
        """New source probed: select the source-matching delivery format when the current pick is shallower.

        Only the shallower case moves: a stored 10-bit choice is never lowered for an 8-bit source, and a user's
        choice after the probe (even a deliberate 8-bit one) is left to the warning, not overwritten on every tick.
        """
        labels = [combo.itemText(index) for index in range(combo.count())]
        if not labels:
            return False
        current = combo.currentText()
        chosen_depth = source_bit_depth(PIXEL_FORMAT_ITEMS.get(current, current))
        state = depth_warning_state(
            source_format=source_format,
            chosen_depth=chosen_depth,
            item_labels=labels,
            enabled=True,
        )
        if not state.active or not (0 <= state.recommended_index < len(labels)):
            return False
        label = labels[state.recommended_index]
        if not label or label == current:
            return False
        was_blocked = combo.signalsBlocked()
        combo.blockSignals(True)
        try:
            combo.setCurrentText(label)
        finally:
            combo.blockSignals(was_blocked)
        log(f"encoder settings: pixel format auto-set to {label!r} for source {source_format!r} "
            f"(was {current!r})")
        return True

    def _inherit_manual_pixel_format(self) -> None:
        """Carry the manual command line's bit depth into the Video Pixel Format row before rows take it back.

        A typed line (`-c:v hevc_nvenc ... -pix_fmt yuv420p10le`) is 10-bit even when the combo still sits on its
        stored/derived `yuv420p` default. On an encoder (or speed/tuning/quality) change the row takes the command
        back and the line is rebuilt from the rows - without this read the 10-bit choice vanished ("битность
        скидывается при смене кодировщика"). The combo's own change bypasses this so picking an 8-bit format still
        works. The move is signal-blocked: it is a carry-over, not a user edit and not another regeneration.
        """
        handles = getattr(self.page_handles, "encoder", None)
        field = getattr(handles, "EncoderCommand", None)
        combo = getattr(handles, "video_pixel_format", None)
        if field is None or combo is None:
            return
        text = str(field.text() or "").strip()
        if not text:
            return
        try:
            facts = describe_encode(text)
        except Exception:
            return
        if not getattr(facts, "known", False) or not getattr(facts, "pixel_format", None):
            return
        label = pixel_format_label(facts.pixel_format)
        if label is None or combo.currentText() == label:
            return
        was_blocked = combo.signalsBlocked()
        combo.blockSignals(True)
        try:
            combo.setCurrentText(label)
        finally:
            combo.blockSignals(was_blocked)
        log(f"encoder settings: kept the manual command's pixel format {facts.pixel_format!r} ({label})")

    def takeBackEncoderCommand(self, *, keep_pixel_format: bool = False) -> None:
        """A row change hands the command line back to the settings, once.

        `encoder_command` exists so a line the user TYPED survives a restart. It used to be able to outlive its own
        reason: once non-empty at launch, `encoder_command_user` stayed True and `updateFFMpegCommand` refused to write
        the field, so every later change of Video Encoder / Speed / Quality / Pixel Format silently rebuilt a command
        it then threw away - the rows moved, the command (which is what the render runs) did not. That is the "the
        combos change nothing" report: the field was frozen on a line from an older session.

        A user changing one of those rows is asking for a different command, so the row wins and the stored manual
        line is dropped. Nothing is taken back when the row was not touched: a typed command still survives a
        restart, which is the behaviour the setting exists for.

        `keep_pixel_format=True` is the Video Pixel Format row's own change: the combo is the new depth and must not
        be overwritten by the old line. Every other row inherits the line's pixel format first.
        """
        if not self.encoder_command_user:
            return
        if not keep_pixel_format:
            self._inherit_manual_pixel_format()
        self.encoder_command_user = False
        self._sync_encoder_field_muted()
        # The removal is PENDING: the stored manual line is still in the file until Apply writes the difference.
        self.encoder_command_cleared = True
        log("encoder settings: a row the command is built from changed - the generated command takes the field back")
        self.publishEncoderSource()

    def onPixelFormatRowChanged(self, *_args) -> None:
        """The Video Pixel Format row moved: it IS the new bit depth; the row takes the line back as-is."""
        self.takeBackEncoderCommand(keep_pixel_format=True)
        self.updateFFMpegCommand()
        combo = getattr(self.page_handles.encoder, "video_pixel_format", None)
        if combo is not None:
            log(f"encoder settings: pixel format row changed to {combo.currentText()!r}")

    def regenerateEncoderCommand(self) -> None:
        """The row changed: let the settings own the line again, then write it out.

        Deliberately no snapshot/restore around `updateFFMpegCommand`: that call may legitimately SELECT the
        source-matching format once on a newly probed source (`_auto_pixel_format_for_source`). The former guard
        here copied the pre-selection 8-bit value back and was the very "pixel format resets" defect: the 15:41
        log showed `pixel format auto-set to 'yuv420p (10 bit)'` immediately followed by
        `rebuilding the command reset the pixel format to 'yuv420p (10 bit)'; kept 'yuv420p'`.
        """
        self.takeBackEncoderCommand()
        self.updateFFMpegCommand()

    def effective_encoder(self) -> str:
        """The codec that will ENCODE, for the info/queue cards.

        `settings['encoder']` is the row's value and is the truth only while the app
        generates the line. Once a custom command is active it is what executes, so the
        card must read its `-c:v` (measured 2026-12-11: the queue said `libx264` while the ffmpeg log
        and the output file said `hevc_nvenc`, 2026-12-11).
        """
        if self.encoder_command_user:
            text = self.page_handles.encoder.EncoderCommand.text()
            tokens = text.split()
            for flag in ("-c:v", "-codec:v", "-vcodec"):
                if flag in tokens:
                    index = tokens.index(flag)
                    if index + 1 < len(tokens):
                        return tokens[index + 1]
        return str(self.settings.settings.get("encoder", ""))

    def publishEncoderSource(self) -> None:
        """Tell the General page's info pane WHICH encoder fact will run (settings audit 2026-11-27, F5).

        The pane paints its Encoder cell from `settings['encoder']`, which is the truth only while the app generates
        the command. Once the user has typed a command line the FIELD is what executes, and this glue is the one
        place that knows it (`encoder_command_user`). One fact, one owner: the flag and the field decide, the pane
        reports, and the pane names the setting it read (`encoder` or `encoder_command`).
        """
        text = self.page_handles.encoder.EncoderCommand.text() if self.encoder_command_user else ""
        self._general_settings_page().set_encoder_command(text)

    def _general_settings_page(self):
        """The General tab's owner object, whose video-info pane carries the encoder claim (F5).

        Reached through the shell like `_render_settings_page` reaches the Render tab: `page_handles` names controls,
        not pages.
        """
        return self.parent.shell.procPage_page.generalSettings_page
         

    def apply_backend_report(self, *, half_precision_support: bool,
                             pytorch_gpu_count: int, ncnn_gpu_count: int) -> None:
        """Refresh follow-ups of a fresh backend probe after an install/uninstall, without a restart.

        The precision combo lost its ``float16`` entry when no backend was available at launch; restore
        it when the next probe reports half precision support, and update both GPU-id rows and the
        quality preset applicability from the same report.
        """
        precision = self.page_handles.render_settings.precision
        has_half = precision.findText("float16") >= 0
        if half_precision_support and not has_half:
            precision.insertItem(1, "float16")
        elif not half_precision_support and has_half:
            index = precision.findText("float16")
            if index >= 0:
                precision.removeItem(index)
        self._render_settings_page().apply_gpu_counts(
            ncnn_gpu_count=ncnn_gpu_count,
            pytorch_gpu_count=pytorch_gpu_count,
        )
        self._refresh_quality_preset_applicability()

    def _refresh_quality_preset_applicability(self, *_args) -> None:
        apply_quality_preset_applicability(self.parent, self.settings)

    def _schedule_quality_preset_refresh(self, *_args) -> None:
        """Coalesce a burst of model/backend/tiling signals into one layout/repaint pass."""
        if getattr(self, "_quality_preset_refresh_pending", False):
            return
        self._quality_preset_refresh_pending = True
        QTimer.singleShot(0, self._run_quality_preset_refresh)

    def _run_quality_preset_refresh(self) -> None:
        self._quality_preset_refresh_pending = False
        self._refresh_quality_preset_applicability()

    def connectWriteSettings(self):
        """Wire the rows' BEHAVIOUR only - no row writes the store any more.

        Every write lambda that used to live here (`writeSetting(key, widget.read())` per signal) is gone: the widget
        holds the pending value and `applySettings` harvests it. What remains is the work that depends on a row:
        the cel box following its parent, the speed ladder following the codec, the derived command line, and user
        ownership of the two text fields. `_bind_apply` adds the single Apply-state refresh to every row.
        """
        # Measured 2026-12-02: the output-folder row is gone. The next export goes to the LAST export folder,
        # recorded by `src/ui/files/output_path.py::record_export`. `textEdited`, not `textChanged`: only a real user edit
        # makes the path theirs. A programmatic `setText` (a derived default, a restore, the reset button) must never
        # claim ownership - the same distinction the encoder command line makes, for the same reason.
        self.page_handles.general.outputFileText.textEdited.connect(self.onOutputPathEdited)

        self.page_handles.settings.resetSettingsBtn.clicked.connect(self.resetSettings)

        applyQualityPresetTooltip(self.page_handles.general.qualityPresetComboBox)
        self._refresh_quality_preset_applicability()
        general = self.page_handles.general
        general.upscaleModelComboBox.currentTextChanged.connect(
            self._schedule_quality_preset_refresh)
        general.backendComboBox.currentTextChanged.connect(
            self._schedule_quality_preset_refresh)
        advanced = getattr(self.page_handles, "advanced", None)
        tiling = getattr(advanced, "tilingCheckBox", None)
        if tiling is not None:
            tiling.stateChanged.connect(self._schedule_quality_preset_refresh)
        self._apply_encoder_applicability()
        # The two boxes' stored values are restored by `connectSettingText` (one restore, one owner); here they get
        # their behaviour.
        self.page_handles.general.frameReuse.setToolTip(i18n.translate(FRAME_REUSE_TOOLTIP_KEY))
        self.page_handles.general.frameReuse.stateChanged.connect(self.onFrameReuseToggled)
        self.page_handles.general.celReuse.setToolTip(i18n.translate(CEL_REUSE_TOOLTIP_KEY))
        # A MODE inside reuse: the box is disabled while the parent is off, and its value is pending like every other
        # row. The parent's return is not a request for the cel mode (`apply_reuse_child_gate` owns the widget rule).
        self.page_handles.general.inputFileText.textChanged.connect(
            self.updateFFMpegCommand
        )
        # The speed row belongs to the codec: repopulate it for the encoder now selected, land on a value that
        # encoder accepts (the widget holds it). Connected before the command builder below, so the builder reads
        # the value this switch settled on.
        self.page_handles.encoder.encoder.currentIndexChanged.connect(
            self.onVideoEncoderChanged
        )
        self.page_handles.encoder.encoder.currentIndexChanged.connect(
            self.regenerateEncoderCommand
        )
        self.page_handles.encoder.video_pixel_format.currentIndexChanged.connect(
            self.onPixelFormatRowChanged
        )
        self.page_handles.render_settings.auto_hdr_mode.stateChanged.connect(
            self.regenerateEncoderCommand
        )
        # The depth-warning switch restates the warning at once (pending, like every row: the
        # frame follows the checkbox the user just moved, Apply only persists it).
        depth_warning_switch = getattr(
            self.page_handles.app_settings, "pixel_format_depth_warning", None)
        if depth_warning_switch is not None:
            depth_warning_switch.stateChanged.connect(self.regenerateEncoderCommand)
        self.page_handles.encoder.video_quality.currentIndexChanged.connect(
            self.regenerateEncoderCommand
        )
        self.page_handles.encoder.video_encoder_speed.currentIndexChanged.connect(
            self.regenerateEncoderCommand
        )
        tune_combo = getattr(self.page_handles.encoder, "video_tune", None)
        if tune_combo is not None:
            tune_combo.currentIndexChanged.connect(self.regenerateEncoderCommand)
        # `textEdited`, not `textChanged`: the latter also fires for the programmatic `setText` above, which would mark
        # the field as user-owned the moment the app generated it.
        self.page_handles.encoder.EncoderCommand.textEdited.connect(self.onEncoderCommandEdited)
        # The parent/child pair: the child's enablement is derived from the parent, and after a restore (which runs
        # before these handlers exist) this is the pass that makes the widget match the stored pair.
        self.apply_reuse_child_gate()

    def onFrameReuseToggled(self) -> None:
        """The Reuse switch changed: the widget holds the pending value; make the 'by cel' box follow it."""
        self.apply_reuse_child_gate()

    def apply_reuse_child_gate(self, *, normalize: bool = False) -> None:
        """Keep 'by cel' under its parent: a MODE of reuse is not a setting that stands on its own.

        `celReuse` stores `temporal_reuse_statistic`, and the command builder only sends it on the reuse branch
        ('src/ui/render/render_command.py': the statistic is an `elif` of the `--no_temporal_reuse` branch). So a checked
        box under an OFF parent showed a mode nothing would run - and, worse, the stored `coarse` was consumed the
        next time the parent was switched on: the user re-enabled reuse and silently got the cel mode back without
        asking for it again. The box therefore follows the parent (disabled while it is off), and its coarseness is
        WITHDRAWN when the parent goes off - coming back on means `mean_abs` until the user checks the box again
        (2026-12-08).

        This is only the WIDGET rule: `PipelineFacts.reuse/by_cel` (the ribbon's hover) stays a display of the
        stored pair and is never a gate.
        """
        parent = self.page_handles.general.frameReuse
        child = self.page_handles.general.celReuse
        enabled = bool(parent.isChecked())
        child.setEnabled(enabled)
        if enabled:
            return
        if child.isChecked():
            # A widget change, not a store write: Apply harvests `mean_abs` like any other pending value.
            child.setChecked(False)
        if normalize and str(self.settings.settings.get("temporal_reuse_statistic", "mean_abs")) != "mean_abs":
            # The STARTUP correction, not a user edit: a stored `coarse` under an off parent is a pair the app
            # refuses to open with. Committed once, before the tab starts watching the widgets.
            self.settings.writeSetting("temporal_reuse_statistic", "mean_abs")

    def onOutputPathEdited(self, text: str) -> None:
        """The user typed in the path field: from now on it is a pending edit held by the field.

        Clearing the field hands the name back to the derivation - the next option change fills it from the
        directory default again, and Apply writes the empty record.
        """
        # Owned even when cleared: clearing a stored choice is an edit that Apply must persist as the empty record.
        self.output_path_owned = True
        self._refresh_apply_state()

    def _restore_output_path(self) -> None:
        """Put the field back to the store's own answer (Discard/Reset), without touching the store."""
        chosen = output_path.chosen_for(
            self.settings, self.page_handles.general.inputFileText.text()
        )
        output_path.show_path(self.page_handles.general, chosen)
        self.output_path_owned = False

    def resetSettings(self):
        """Reset once, in one defined order: the file, then the dict, then the controls.

        This used to be a `for i in range(10)` loop whose own comment admitted why ("settings wont fully reset until
        like 5 button presses"): a restore that cannot reach a row left that row's handler to write its stale value
        back on the NEXT pass, so passes were added until the visible row happened to settle. Ten passes also meant ten
        whole-file rewrites and ten rounds of every write handler (settings audit 2026-11-27, F6 - and the restore's
        silence is F4).

        One pass now suffices because `connectSettingText` restores with the controls' signals blocked: the file and
        the dict are the defaults and the controls are pushed to them, without any control writing back. What could
        not be reached is returned by the mirror report instead of being retried blindly.
        """
        # Pending widget edits are simply dropped: they were never in the store, so nothing has to be undone there.
        self.settings.writeDefaultSettings()   # 1. the file holds the defaults (and so does the dict), ONE write
        self.connectSettingText()              # 2. the controls are what the dict says (signals off)
        self._refresh_quality_preset_applicability()
        # The reset dropped the stored path; the field must drop it too, or the page keeps showing a choice the
        # settings file no longer has and the next option change would be refused by a path nobody chose.
        self._restore_output_path()
        # The command line is a stored setting too. It used to survive a reset in the FIELD only: the file held "",
        # `encoder_command_user` stayed True and the field kept the old command, so the reset left a third answer.
        self.encoder_command_user = False
        self.encoder_command_cleared = False
        self.updateFFMpegCommand()
        # The interface scale, the face, the look and the language are pending effects now: re-apply the defaults
        # through the same entries Apply uses (measured 2026-12-04: without this the window stayed scaled).
        for _name, apply_effect in self._effect_handlers():
            apply_effect()
        self._refresh_apply_state()
        self.parent.switchToSettingsPage()
        return self.report_setting_mirror("reset")

    def _control_facts(self) -> list[ControlFact]:
        """Every row `connectSettingText` restores, paired with the read its own write handler uses.

        `encoder_command` is conditional on purpose: while the app generates the command line the field is a
        DERIVED value (the command the settings imply), not a copy of the stored key - it becomes the stored fact
        only once the user owns it (`onEncoderCommandEdited`).
        """
        ph = self.page_handles
        facts = [
            ControlFact("precision", ph.render_settings.precision, _text),
            ControlFact("encoder", ph.encoder.encoder, _data_or_text),
            ControlFact("preview_enabled", ph.app_settings.preview_enabled, _checked),
            ControlFact("discord_rich_presence", ph.app_settings.discord_rich_presence, _checked),
            ControlFact("language", ph.app_settings.language, _data),
            ControlFact("scene_change_detection_enabled", ph.output.scene_change_detection_enabled, _checked),
            ControlFact("scene_change_detection_method", ph.output.scene_change_detection_method, _text),
            ControlFact("scene_change_detection_threshold", ph.output.scene_change_detection_threshold, _number),
            ControlFact("video_quality", ph.encoder.video_quality, _data),
            ControlFact("uhd_mode", ph.render_settings.uhd_mode, _checked),
            ControlFact("ncnn_gpu_id", ph.render_settings.ncnn_gpu_id, _number),
            ControlFact("pytorch_gpu_id", ph.render_settings.pytorch_gpu_id, _number),
            ControlFact("auto_border_cropping", ph.output.auto_border_cropping, _checked),
            ControlFact("video_container", ph.encoder.video_container, _text),
            ControlFact("video_pixel_format", ph.encoder.video_pixel_format, _text),
            ControlFact("dynamic_tensorrt_engine", ph.render_settings.dynamic_tensorrt_engine, _checked),
            ControlFact("preflight", ph.render_settings.preflight, _data),
            ControlFact("auto_hdr_mode", ph.render_settings.auto_hdr_mode, _checked),
            ControlFact("video_encoder_speed", ph.encoder.video_encoder_speed, _data),
            ControlFact("video_tune", ph.encoder.video_tune, _data),
            ControlFact("quality_preset", ph.general.qualityPresetComboBox, _quality_preset),
            ControlFact("gpu_yield_percent", ph.advanced.gpuYieldComboBox, _data),
            ControlFact("temporal_reuse", ph.general.frameReuse, _checked),
            ControlFact("temporal_reuse_statistic", ph.general.celReuse, _coarse),
        ]
        depth_warning_switch = getattr(ph.app_settings, "pixel_format_depth_warning", None)
        if depth_warning_switch is not None:
            facts.append(ControlFact(
                "pixel_format_depth_warning", depth_warning_switch, _checked))
        # The three RVE Settings rows the shell builds (face, scale, look). They are settings like every other row:
        # pending until Apply, applied by the effects there. They live on the page object, not `page_handles`.
        tab = self._app_settings_tab()
        facts.extend([
            ControlFact("theme", tab.theme, _data),
            ControlFact("font_family", tab.font_family, _data),
            ControlFact("ui_scale", tab.ui_scale, _scale_factor),
        ])
        if self.encoder_command_user:
            facts.append(ControlFact("encoder_command", ph.encoder.EncoderCommand, _field_text))
        return facts

    def setting_mirror_mismatches(self) -> list[tuple[str, str, str]]:
        """Every restored row where the control does not report the stored value.

        Each entry is `(key, value in `settings`, value the control reports)`. This is the assertion the settings
        layer never had (settings audit 2026-11-27, F4): a combo without the stored item, a spin box with a lower
        maximum, a check box whose state has no counterpart - each used to keep its own value in silence, so the
        file, the dict a render obeys and the widget a user sees could disagree for a whole session.

        A non-empty result is NOT repaired here: forcing the widget would show a value the control cannot express,
        and rewriting the file from the widget would drop what the user chose. The caller decides; `resetSettings`
        and `__init__` log it.
        """
        mismatches = []
        for fact in self._control_facts():
            stored = str(self.settings.settings.get(fact.key, ""))
            shown = fact.read(fact.control)
            if not _same_value(stored, shown):
                mismatches.append((fact.key, stored, shown))
        return mismatches

    def report_setting_mirror(self, when: str) -> list[tuple[str, str, str]]:
        """Log one named warning per disagreement and return the list (`setting_mirror_mismatches`)."""
        mismatches = self.setting_mirror_mismatches()
        for key, stored, shown in mismatches:
            log(f"settings mirror mismatch after {when}: {key} is {stored!r} in settings.txt but its control "
                f"reports {shown!r}; neither the file nor the control was changed")
        return mismatches

    def connectSettingText(self, *, normalize: bool = False):
        """Push the stored values into the controls, once, with the controls' signals BLOCKED.

        A restore is not a user edit: every `setCurrentText`/`setChecked` used to emit the row's write handler, which
        wrote the widget's value straight back into the dict and the file - so a row the restore could not reach was
        "corrected" back to the widget's stale value (that is why Reset needed ten passes). Blocking keeps one restore
        enough - and under the harvest model it is also Discard: nothing is written, the widgets simply show the
        store again. `normalize=True` additionally commits the app's own startup corrections (`apply_reuse_child_gate`).
        """
        if PLATFORM == "darwin":
            encoder_combo = self.page_handles.encoder.encoder
            index = encoder_combo.findData("av1")
            if index < 0:
                index = encoder_combo.findText("libsvtav1")
            if index >= 0:
                encoder_combo.removeItem(index)

        blocked = [(fact.control, fact.control.signalsBlocked()) for fact in self._control_facts()]
        for control, _was_blocked in blocked:
            control.blockSignals(True)
        try:
            self._restore_settings_into_controls(normalize=normalize)
        finally:
            for control, was_blocked in blocked:
                control.blockSignals(was_blocked)
        self._report_scale_readout()
        # Restore is also Discard: the derived warning must follow the restored rows, not the
        # pending edits they replaced (updateFFMpegCommand does not run on the discard path).
        self._sync_pixel_format_depth_warning()
        self.report_setting_mirror("restore")

    def _restore_settings_into_controls(self, *, normalize: bool = False) -> None:
        """The restore's body: one statement per row, exactly the rows `_control_facts` compares."""
        self.page_handles.render_settings.precision.setCurrentText(self.settings.settings["precision"])
        # By data, not text: the row shows ffmpeg names, the store carries catalog tokens.
        _encoder_combo = self.page_handles.encoder.encoder
        _encoder_index = _encoder_combo.findData(self.settings.settings["encoder"])
        if _encoder_index >= 0:
            _encoder_combo.setCurrentIndex(_encoder_index)
        else:
            _encoder_combo.setCurrentText(self.settings.settings["encoder"])
        self.page_handles.app_settings.preview_enabled.setChecked(
            self.settings.settings["preview_enabled"] == "True"
        )
        self.page_handles.app_settings.discord_rich_presence.setChecked(
            self.settings.settings["discord_rich_presence"] == "True"
        )
        # The language row shows the language actually in force (the validator already turned an unknown stored value
        # into English, `src/ui/settings/settings_store.py::validate_language`).
        self.page_handles.app_settings.language.setCurrentIndex(
            max(0, self.page_handles.app_settings.language.findData(i18n.current_language()))
        )
        self.page_handles.output.scene_change_detection_enabled.setChecked(
            self.settings.settings["scene_change_detection_enabled"] == "True"
        )
        self.page_handles.output.scene_change_detection_method.setCurrentText(
            self.settings.settings["scene_change_detection_method"]
        )
        self.page_handles.output.scene_change_detection_threshold.setValue(
            float(self.settings.settings["scene_change_detection_threshold"])
        )
        self.page_handles.encoder.video_quality.setCurrentIndex(
            max(0, self.page_handles.encoder.video_quality.findData(self.settings.settings["video_quality"]))
        )
        self.page_handles.render_settings.uhd_mode.setChecked(self.settings.settings["uhd_mode"] == "True")
        self.page_handles.render_settings.ncnn_gpu_id.setValue(int(self.settings.settings["ncnn_gpu_id"]))
        self.page_handles.render_settings.pytorch_gpu_id.setValue(
            int(self.settings.settings["pytorch_gpu_id"])
        )
        self.page_handles.output.auto_border_cropping.setChecked(
            self.settings.settings["auto_border_cropping"] == "True"
        )
        self.page_handles.encoder.video_container.setCurrentText(
            self.settings.settings["video_container"]
        )
        self.page_handles.encoder.video_pixel_format.setCurrentText(
            self.settings.settings["video_pixel_format"]
        )
        depth_warning_switch = getattr(
            self.page_handles.app_settings, "pixel_format_depth_warning", None)
        if depth_warning_switch is not None:
            depth_warning_switch.setChecked(
                str(self.settings.settings.get("pixel_format_depth_warning", "True")) == "True")
        self.page_handles.render_settings.dynamic_tensorrt_engine.setChecked(
            self.settings.settings["dynamic_tensorrt_engine"] == "True"
        )
        self.page_handles.render_settings.preflight.setCurrentIndex(
            max(0, self.page_handles.render_settings.preflight.findData(
                self.settings.settings.get("preflight", "auto")))
        )
        self.page_handles.render_settings.auto_hdr_mode.setChecked(
            self.settings.settings["auto_hdr_mode"] == "True"
        )
        # The row is per codec: rebuild it for the encoder restored above, then land on the stored value
        # COERCED to a rung this codec runs. `findData("medium")` alone returns -1 for NVENC and the old
        # `max(0, …)` silently selected the fastest rung instead of the one the file meant.
        populate_video_encoder_speed(
            self.page_handles.encoder.video_encoder_speed,
            self.page_handles.encoder.encoder,
            self.settings.settings["video_encoder_speed"],
        )
        populate_video_tune(
            self.page_handles.encoder.video_tune,
            self.page_handles.encoder.encoder,
            self.settings.settings.get("video_tune", ""),
        )
        self.page_handles.general.qualityPresetComboBox.setCurrentIndex(
            max(0, self.page_handles.general.qualityPresetComboBox.findData(
                self.settings.settings["quality_preset"]))
        )
        self.page_handles.advanced.gpuYieldComboBox.setCurrentIndex(
            max(0, self.page_handles.advanced.gpuYieldComboBox.findData(
                self.settings.settings.get("gpu_yield_percent", "0")))
        )
        # The two reuse switches are settings rows too, restored here (they used to be set in `connectWriteSettings`,
        # which a Reset does not re-run - so a reset left them showing the previous session's values).
        self.page_handles.general.frameReuse.setChecked(
            self.settings.settings.get("temporal_reuse", "True") == "True")
        self.page_handles.general.celReuse.setChecked(
            self.settings.settings.get("temporal_reuse_statistic", "mean_abs") == "coarse")
        # The three RVE Settings rows (face, scale, look). The shell seeds them at build; Discard and Reset re-seed
        # them here from the store, with the signals blocked, so the widgets and the file agree again.
        tab = self._app_settings_tab()
        tab.theme.setCurrentIndex(max(0, tab.theme.findData(
            str(self.settings.settings.get("theme", "dark")))))
        tab.font_family.setCurrentIndex(max(0, tab.font_family.findData(
            str(self.settings.settings.get("font_family", "")))))
        tab.ui_scale.setValue(int(round(float(validate_ui_scale(
            self.settings.settings.get("ui_scale"))) * 100)))
        # The restore can hand us an OFF parent beside a stored `coarse`. The signals are blocked here, so the
        # child's own handler cannot withdraw it: the gate does (and, at startup, commits `mean_abs`).
        self.apply_reuse_child_gate(normalize=normalize)

    def _report_scale_readout(self) -> None:
        """State the factor beside the track after a re-seed (the readout is not a signal-driven copy)."""
        shell = getattr(self.parent, "shell", None)
        readout = getattr(shell, "_ui_scale_readout", None)
        if callable(readout):
            readout(self.parent)
            return
        tab = self._app_settings_tab()
        tab.uiScaleValue.setText(_scale_factor(tab.ui_scale))
