"""A row the command is built from must win over a line typed in an older session.

`encoder_command` exists so a hand-edited line survives a restart. It could outlive its reason: once the stored value
was non-empty at launch, `encoder_command_user` stayed True and `updateFFMpegCommand` refused to write the field. Every
later change of Video Encoder / Speed / Quality / Pixel Format rebuilt a command it then threw away, so the rows moved
and the command - which is what the render actually runs - did not. Measured 2026-12-08 on a live instance: the rows
read x265_nvenc / p7 / Medium while the field (and the render) still carried `-c:v hevc_nvenc -cq:v 10 -preset p1` from
an older build, which is the "the combos change nothing" report.

The construction below mirrors `test_settings_three_answers._glue` on purpose: the shipped pages, the real `SettingsTab`
glue and a windowless owner. It is a copy rather than an import because it pins a different fact and must keep working
if that module's fixtures are reshaped.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")

from src.ui.settings.settings_store import Settings  # noqa: E402

#: A line only a person could have typed: it names an encoder the row does not, at a quality the rows do not show.
MANUAL = "-c:v hevc_nvenc -cq:v 10 -preset p1 -pix_fmt yuv420p10le -c:a copy -c:s copy"

_ROOTS: list[object] = []


def _glue(qapp, tmp_path, monkeypatch, stored: dict[str, str]):
    from src.ui.theme import toolkit_boot
    from src.ui.theme import toolkit_theme
    from sli_ui_toolkit.managers import UiScale
    from src.ui.pages.download_page import DownloadPagePage
    from src.ui.pages.general_settings import GeneralSettingsPage
    from src.ui.pages.settings_page import SettingsPagePage
    from src.ui.pages.encoder_options import EncoderOptionsPage
    import src.ui.system.GPUDetect as GPUDetect

    monkeypatch.setattr(GPUDetect, "int8_body_available", lambda: (True, "the test card runs int8"))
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
            self.refreshes = 0

        def updateVideoGUIText(self):
            self.refreshes += 1

        def switchToSettingsPage(self):
            pass

    from src.ui.tabs.SettingsTab import SettingsTab

    window = _FakeWindow()
    tab = SettingsTab(window, halfPrecisionSupport=True, pytorch_gpu_count=1, ncnn_gpu_count=1)
    return tab, store


def _field(tab) -> str:
    return tab.page_handles.encoder.EncoderCommand.text()


def _frozen(tmp_path, monkeypatch, qapp):
    """The state the report came from: a manual line in the file, and the rows on their own values."""
    return _glue(qapp, tmp_path, monkeypatch, {
        "encoder": "x265_nvenc",
        "video_encoder_speed": "p7",
        "video_quality": "Medium",
        "video_pixel_format": "yuv420p (10 bit)",
        "encoder_command": MANUAL,
    })


def test_a_manual_command_is_shown_and_kept_when_no_row_is_touched(tmp_path, monkeypatch, qapp):
    """The setting's own reason: a typed line survives a restart, so a launch alone must not drop it."""
    tab, store = _frozen(tmp_path, monkeypatch, qapp)
    assert tab.encoder_command_user is True
    assert _field(tab) == MANUAL
    assert store.settings["encoder_command"] == MANUAL


def test_the_speed_row_takes_the_command_back(tmp_path, monkeypatch, qapp):
    tab, store = _frozen(tmp_path, monkeypatch, qapp)
    speed = tab.page_handles.encoder.video_encoder_speed
    assert speed.currentText() == "p7"

    speed.setCurrentText("p3")

    assert tab.encoder_command_user is False, "the row changed and the field is still frozen on the manual line"
    command = _field(tab)
    assert "-preset p3" in command, command
    assert MANUAL not in command
    assert store.settings["encoder_command"] == MANUAL, (
        "the removal is pending: a row handler wrote the store before Apply")
    tab.applySettings()
    assert store.settings["encoder_command"] == "", "Apply kept the manual line in the dict"


def test_the_quality_row_takes_the_command_back(tmp_path, monkeypatch, qapp):
    tab, store = _frozen(tmp_path, monkeypatch, qapp)
    quality = tab.page_handles.encoder.video_quality

    quality.setCurrentText("Low")

    command = _field(tab)
    assert "-cq:v 28" in command or "-crf 28" in command, f"Low did not reach the command: {command}"
    assert store.settings["encoder_command"] == MANUAL, "a row handler wrote the store before Apply"
    tab.applySettings()
    assert store.settings["encoder_command"] == ""


def test_the_pixel_format_row_takes_the_command_back(tmp_path, monkeypatch, qapp):
    tab, store = _frozen(tmp_path, monkeypatch, qapp)

    tab.page_handles.encoder.video_pixel_format.setCurrentText("yuv420p")

    command = _field(tab)
    assert "-pix_fmt yuv420p" in command and "yuv420p10le" not in command, command
    assert store.settings["encoder_command"] == MANUAL, "a row handler wrote the store before Apply"
    tab.applySettings()
    assert store.settings["encoder_command"] == ""


def test_the_encoder_row_takes_the_command_back_and_rebuilds_from_the_new_codec(tmp_path, monkeypatch, qapp):
    tab, store = _frozen(tmp_path, monkeypatch, qapp)

    tab.page_handles.encoder.encoder.setCurrentText("libx264")

    command = _field(tab)
    assert "-c:v libx264" in command and "hevc_nvenc" not in command, command
    assert store.settings["encoder_command"] == MANUAL, "a row handler wrote the store before Apply"
    tab.applySettings()
    assert store.settings["encoder_command"] == ""


def test_changing_the_encoder_keeps_the_manual_lines_bit_depth(tmp_path, monkeypatch, qapp):
    """Rows take the manual line back, but its pixel format (10-bit) must not drop to the combo's 8-bit default."""
    tab, store = _glue(qapp, tmp_path, monkeypatch, {
        "encoder": "x265_nvenc",
        "video_encoder_speed": "p7",
        "video_quality": "Medium",
        "video_pixel_format": "yuv420p",          # the row says 8-bit; the typed line says 10-bit
        "encoder_command": MANUAL,
    })
    handles = tab.page_handles.encoder
    assert handles.video_pixel_format.currentText() == "yuv420p"
    assert "-pix_fmt yuv420p10le" in _field(tab)

    handles.encoder.setCurrentText("libx264")

    assert handles.video_pixel_format.currentText() == "yuv420p (10 bit)", (
        "the encoder change reset the bit depth to the combo's stored 8-bit default")
    command = _field(tab)
    assert "-c:v libx264" in command and "-pix_fmt yuv420p10le" in command, command
    assert "yuv420p10le" in command and " yuv420p " not in command, command
    assert tab.pending_changes().get("video_pixel_format") == "yuv420p (10 bit)"
    assert store.settings["video_pixel_format"] == "yuv420p", "the carry-over is pending until Apply"


def test_changing_the_pixel_format_row_keeps_the_users_new_choice(tmp_path, monkeypatch, qapp):
    """The row's OWN change is the new bit depth: inheriting the old line here would undo the pick."""
    tab, store = _glue(qapp, tmp_path, monkeypatch, {
        "encoder": "x265_nvenc",
        "video_encoder_speed": "p7",
        "video_quality": "Medium",
        "video_pixel_format": "yuv420p (10 bit)",
        "encoder_command": MANUAL,
    })
    handles = tab.page_handles.encoder
    handles.video_pixel_format.setCurrentText("yuv420p")
    assert handles.video_pixel_format.currentText() == "yuv420p"
    assert "-pix_fmt yuv420p " in _field(tab) and "10le" not in _field(tab)


def test_loading_an_input_clip_does_not_take_the_command_back(tmp_path, monkeypatch, qapp):
    """The command is encoder settings, not a property of the clip: opening a file must not drop a typed line."""
    tab, store = _frozen(tmp_path, monkeypatch, qapp)

    tab.page_handles.general.inputFileText.setText("/fixed/clip.mkv")

    assert tab.encoder_command_user is True
    assert _field(tab) == MANUAL
    assert store.settings["encoder_command"] == MANUAL


def test_the_encoder_fields_go_pale_while_the_command_is_the_users(tmp_path, monkeypatch, qapp):
    """Per row: a field pales only when ITS value is not the one the manual line runs.

    The manual line below already encodes with the row's own codec, so the encoder row
    stays bright while speed/quality/pixel (absent from the line) go pale. The combos
    still work - a pick takes the line back and the ink returns.
    """
    tab, _store = _glue(qapp, tmp_path, monkeypatch, {"encoder": "libx264"})
    handles = tab.page_handles.encoder
    combos = [handles.encoder, handles.video_encoder_speed, handles.video_quality,
              handles.video_pixel_format]

    def pale(combo) -> bool:
        # Paling is the app's token override on the field's own tokens, not a widget flag.
        return "input.background" in combo.token_overrides()

    assert [pale(combo) for combo in combos] == [False, False, False, False], (
        "a generated command must keep the fields at full ink")
    quality_combo = handles.video_quality
    quality_combo.resize(220, 36)
    qapp.processEvents()
    live_plate = quality_combo.grab().toImage().pixelColor(quality_combo.width() // 2, 6)

    tab.page_handles.encoder.EncoderCommand.setText("ffmpeg -i in.mkv -c:v libx264 out.mkv")
    tab.onEncoderCommandEdited()
    assert [pale(combo) for combo in combos] == [False, True, True, True], (
        "the encoder row matches the line's codec and stays bright; the other rows go pale")
    # The veil must be visible, not just present: the disabled plate colour equals the
    # enabled one in these palettes, so the override colour is blended toward the page.
    quality_combo.resize(220, 36)
    qapp.processEvents()
    pale_plate = quality_combo.grab().toImage().pixelColor(quality_combo.width() // 2, 6)
    assert abs(pale_plate.lightness() - live_plate.lightness()) >= 6, (
        f"the paled plate {pale_plate.name()} is indistinguishable from the live {live_plate.name()}")
    assert [combo.chevron_muted() for combo in combos] == [False, False, False, False], (
        "the arrow keeps its own flag at rest - the fill carries the signal now")

    tab.takeBackEncoderCommand()
    assert [pale(combo) for combo in combos] == [False, False, False, False], (
        "a row taking the line back must restore the fields")


def test_a_saved_manual_command_opens_with_the_fields_pale(tmp_path, monkeypatch, qapp):
    """The state survives a restart: the stored line is shown AND matching rows stay bright.

    The frozen manual line encodes `hevc_nvenc -preset p1 ... yuv420p10le` while the rows
    store x265_nvenc / p7 / yuv420p (10 bit): encoder and pixel match the line, speed and
    quality (stored High vs the line's `-cq:v 10`) do not.
    """
    tab, _store = _frozen(tmp_path, monkeypatch, qapp)
    handles = tab.page_handles.encoder
    combos = [handles.encoder, handles.video_encoder_speed, handles.video_quality,
              handles.video_pixel_format]
    assert _field(tab) == MANUAL, "the saved manual line is not shown"
    assert ["input.background" in combo.token_overrides() for combo in combos] == [
        False, True, True, False]
    # The row shows the ffmpeg name; the stored setting keeps its catalog token as data.
    assert combos[0].currentText() == "hevc_nvenc", combos[0].currentText()
    assert combos[0].currentData() == "x265_nvenc", combos[0].currentData()
