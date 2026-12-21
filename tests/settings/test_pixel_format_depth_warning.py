"""The pixel-format field warns only when the chosen depth is BELOW the source's.

2026-12-13: the resolver stopped upgrading an 8-bit combo choice behind the user's back (the
combo's value is the delivery format), so a shallow choice now needs a visible warning instead of
a silent correction - a red frame on the field, a light-blue wash on the format that matches the
source in the list, and a tooltip on each. A choice DEEPER than the source stays silent: it loses
nothing.

The warning is drawn by a host-side overlay (`src/ui/widgets/combo_depth_warning.py`), the same
shape as the sibling app's Find Action pulse - the toolkit's ComboBox painting is untouched.
"""

from __future__ import annotations

import sys
import types

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")

from src.media.encode_plan import PIXEL_FORMAT_ITEMS, SourceFacts  # noqa: E402
from src.ui.widgets.combo_depth_warning import ComboDepthWarning, depth_warning_state  # noqa: E402

LABELS = list(PIXEL_FORMAT_ITEMS)


def test_below_source_warns_and_recommends_the_matching_format() -> None:
    state = depth_warning_state(
        source_format="yuv420p10le", chosen_depth=8, item_labels=LABELS)
    assert state.active is True
    assert state.recommended_index == LABELS.index("yuv420p (10 bit)")


def test_equal_or_deeper_does_not_warn_but_still_recommends() -> None:
    equal = depth_warning_state(
        source_format="yuv420p10le", chosen_depth=10, item_labels=LABELS)
    assert equal.active is False
    assert equal.recommended_index == LABELS.index("yuv420p (10 bit)")

    deeper = depth_warning_state(
        source_format="yuv420p", chosen_depth=10, item_labels=LABELS)
    assert deeper.active is False, "a higher delivery depth loses no colour depth"
    assert deeper.recommended_index == LABELS.index("yuv420p")


def test_the_recommendation_follows_the_source_chroma() -> None:
    state = depth_warning_state(
        source_format="yuv422p10le", chosen_depth=8, item_labels=LABELS)
    assert state.recommended_index == LABELS.index("yuv422p (10 bit)")

    hardware = depth_warning_state(
        source_format="p010le", chosen_depth=8, item_labels=LABELS)
    assert hardware.recommended_index == LABELS.index("yuv420p (10 bit)"), hardware


def test_a_source_deeper_than_any_item_recommends_the_deepest_match() -> None:
    state = depth_warning_state(
        source_format="yuv420p16le", chosen_depth=10, item_labels=LABELS)
    assert state.active is True
    assert state.recommended_index == LABELS.index("yuv420p (10 bit)")


def test_disabled_or_unknown_source_is_silent() -> None:
    off = depth_warning_state(
        source_format="yuv420p10le", chosen_depth=8, item_labels=LABELS, enabled=False)
    assert off.active is False and off.recommended_index == -1

    unknown = depth_warning_state(source_format="", chosen_depth=8, item_labels=LABELS)
    assert unknown.active is False and unknown.recommended_index == -1


@pytest.fixture()
def combo(qapp):
    from src.ui.theme import toolkit_boot, toolkit_theme
    from sli_ui_toolkit.widgets import ComboBox

    toolkit_boot.ensure()
    toolkit_theme.install(qapp)
    box = ComboBox()
    for label in LABELS:
        box.addItem(label)
    box.resize(240, 36)
    box.show()
    for _ in range(6):
        qapp.processEvents()
    yield box
    box.hide()
    box.deleteLater()
    qapp.processEvents()


def _state(**overrides):
    values = dict(source_format="yuv420p10le", chosen_depth=8, item_labels=LABELS, enabled=True)
    values.update(overrides)
    return depth_warning_state(**values)


def test_the_frame_and_warning_tooltip_follow_the_state(combo, qapp) -> None:
    from PySide6.QtWidgets import QWidget

    combo.setToolTip("Base help")
    helper = ComboDepthWarning(combo)
    frame = combo.findChild(QWidget, "PixelFormatDepthWarningFrame")
    assert frame is not None and not frame.isVisible()

    helper.refresh(_state())
    assert helper.warning_active is True
    assert frame.isVisible(), "the warning frame did not show on the field"
    assert frame.geometry() == combo.field_rect()
    tooltip = combo.toolTip()
    assert "Base help" in tooltip and "below the source" in tooltip, tooltip

    # The frame really paints a red border on the field's edge.
    image = combo.grab().toImage()
    top = image.pixelColor(image.width() // 2, 1)
    assert top.red() > top.green() and top.red() > top.blue(), (top.red(), top.green(), top.blue())

    helper.refresh(_state(chosen_depth=10))
    assert helper.warning_active is False
    assert not frame.isVisible()
    assert combo.toolTip() == "Base help", "the base tooltip was not restored"


def test_the_recommended_row_is_washed_and_tooltipped_while_open(combo, qapp) -> None:
    from PySide6.QtWidgets import QWidget

    helper = ComboDepthWarning(combo)
    helper.refresh(_state())
    combo.showDropdown()
    for _ in range(4):
        qapp.processEvents()
    helper.refresh(_state())

    slot = combo.dropdown_row_widget(LABELS.index("yuv420p (10 bit)"))
    assert slot is not None, "the recommended row is not in the open list"
    assert slot.toolTip() == "This is the recommended setting"

    wash = combo.window().findChild(QWidget, "PixelFormatRecommendedRowWash")
    assert wash is not None and wash.isVisible(), "no wash over the recommended row"

    # The wash really paints its light-blue fill over the recommended row.
    wash_image = wash.grab().toImage()
    centre = wash_image.pixelColor(wash._target_rect.center())
    assert centre.alpha() > 0 and centre.blue() > centre.red(), (
        centre.red(), centre.green(), centre.blue(), centre.alpha())

    combo.hideDropdown()
    helper._tick()
    assert slot.toolTip() != "This is the recommended setting", (
        "the tooltip stayed on the pooled slot after the list closed")


_ROOTS: list[object] = []


def _glue(qapp, tmp_path, monkeypatch, stored):
    """The shipped pages + the real SettingsTab glue on a windowless owner (the takeover stand)."""
    from src.ui.theme import toolkit_boot, toolkit_theme
    from sli_ui_toolkit.managers import UiScale
    from src.ui.pages.download_page import DownloadPagePage
    from src.ui.pages.general_settings import GeneralSettingsPage
    from src.ui.pages.settings_page import SettingsPagePage
    from src.ui.pages.encoder_options import EncoderOptionsPage
    import src.ui.system.GPUDetect as GPUDetect
    from src.ui.settings.settings_store import Settings

    monkeypatch.setattr(GPUDetect, "int8_body_available", lambda: (True, "the test card"))
    UiScale.get_instance().set_factor(1.0)
    toolkit_boot.ensure()
    toolkit_theme.install(qapp)

    general = GeneralSettingsPage()
    _ROOTS.append(general.build())
    settings_page = SettingsPagePage()
    _ROOTS.append(settings_page.build())
    tab6 = EncoderOptionsPage()
    _ROOTS.append(tab6.build())
    download = DownloadPagePage()
    _ROOTS.append(download.build())
    handles = types.SimpleNamespace(
        general=general._handles,
        settings=settings_page._handles,
        output=settings_page.output_settings_page._handles,
        render_settings=settings_page.render_settings_page._handles,
        app_settings=settings_page.rve_settings_page._handles,
        advanced=settings_page.advancedSettings_page._handles,
        encoder=tab6._handles,
        download=download._handles,
    )
    handles.download.pytorch_version.addItems(["2.9.0", "2.8.0", "2.6.0"])
    handles.download.pytorch_backend.addItems(["CUDA", "ROCm", "xpu"])
    store = Settings(settings_file=str(tmp_path / "settings.txt"), default_output_folder="/fixed/Videos")
    for key, value in stored.items():
        store.writeSetting(key, value)

    class _FakeWindow:
        def __init__(self):
            self.page_handles = handles
            self.settings = store
            self.shell = types.SimpleNamespace(
                settingsPage_page=settings_page,
                procPage_page=types.SimpleNamespace(generalSettings_page=general),
            )

        def updateVideoGUIText(self):
            pass

        def switchToSettingsPage(self):
            pass

    from src.ui.tabs.SettingsTab import SettingsTab

    return SettingsTab(_FakeWindow(), halfPrecisionSupport=True,
                         pytorch_gpu_count=1, ncnn_gpu_count=1), store


def test_the_settings_page_warns_below_the_source_and_the_switch_silences_it(
        tmp_path, monkeypatch, qapp) -> None:
    tab, store = _glue(qapp, tmp_path, monkeypatch, {})
    combo = tab.page_handles.encoder.video_pixel_format
    helper = getattr(combo, "_pixel_format_depth_warning", None)
    assert helper is not None, "the settings glue never attached the depth warning"

    tab._source_facts = SourceFacts(pixel_format="yuv420p10le", color_space="bt709",
                                     color_primaries="bt709", color_transfer="bt709")
    combo.setCurrentText("yuv420p")
    tab.updateFFMpegCommand()
    assert helper.warning_active is True
    assert "below the source" in combo.toolTip()
    assert store.settings["pixel_format_depth_warning"] == "True"

    tab.page_handles.app_settings.pixel_format_depth_warning.setChecked(False)
    assert helper.warning_active is False
    assert tab.pending_changes().get("pixel_format_depth_warning") == "False"


def test_a_new_ten_bit_source_auto_selects_the_matching_delivery_format(
        tmp_path, monkeypatch, qapp) -> None:
    """Probing a 10-bit source proposes 10-bit delivery once; the warning is for a user's later 8-bit pick."""
    import types as _types
    tab, store = _glue(qapp, tmp_path, monkeypatch, {})
    combo = tab.page_handles.encoder.video_pixel_format
    assert combo.currentText() == "yuv420p"
    # The window's probe result for the loaded input (the shipped path `updateFFMpegCommand` reuses).
    window = tab.parent
    window.page_handles.general.inputFileText.setText("/fixed/ten-bit.mov")
    window.videoProbePath = "/fixed/ten-bit.mov"
    window.videoProbe = _types.SimpleNamespace(
        pixel_format="yuv420p10le", color_space="bt709", color_primaries="bt709",
        color_transfer="bt709", fps=24.0, duration=1.0, frame_count=24, width=1920, height=1080,
        is_hdr=False, bit_depth=10, video_codec="hevc", container="mov",
    )

    tab.updateFFMpegCommand()

    assert combo.currentText() == "yuv420p (10 bit)", (
        "a 10-bit source left the stored 8-bit default as the delivery format")
    assert "-pix_fmt yuv420p10le" in tab.page_handles.encoder.EncoderCommand.text()
    assert tab.pending_changes().get("video_pixel_format") == "yuv420p (10 bit)"

    # A codec change re-runs regenerateEncoderCommand -> updateFFMpegCommand; it must not undo the auto-selection.
    encoder = tab.page_handles.encoder.encoder
    encoder.setCurrentIndex(encoder.findData("x265_nvenc"))
    assert combo.currentText() == "yuv420p (10 bit)", (
        "changing the codec reverted the source-matching 10-bit selection back to yuv420p")
    assert "-pix_fmt yuv420p10le" in tab.page_handles.encoder.EncoderCommand.text()

    # A deliberate 8-bit pick after the probe is the user's call: warning, not a silent re-selection.
    combo.setCurrentText("yuv420p")
    assert combo.currentText() == "yuv420p"
    tab.updateFFMpegCommand()
    assert combo.currentText() == "yuv420p", "the auto-pick overrode the user's later 8-bit choice"
    assert tab.page_handles.encoder.video_pixel_format._pixel_format_depth_warning.warning_active is True
