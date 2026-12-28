"""Encoder presets changed on the Process page's Encoder Options tab survive closing the window.

The Encoder Options rows (Video Encoder, Video Encoder Speed, Video Tune, Quality Preset) live on the Process page
while the one Apply button lives on the Settings page. The job uses the pending widget values immediately, but
`settings.txt` was written only by Apply; closing the window discarded them silently. The exit path now writes the
same harvest Apply writes, without live effects.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

from src.core.settings_store import Settings  # noqa: E402
from test_settings_harvest import _glue  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def test_pending_encoder_presets_are_persisted_on_exit_without_apply(qapp, tmp_path, monkeypatch):
    tab, store, page, window = _glue(qapp, tmp_path, monkeypatch)
    h = tab.page_handles
    # Fast is the shipped default now; start from an explicit Best so choosing Fast is still a pending edit.
    store.writeSetting("quality_preset", "best")
    tab.connectSettingText()
    h.encoder.encoder.setCurrentIndex(h.encoder.encoder.findData("x265_nvenc"))
    h.encoder.video_encoder_speed.setCurrentIndex(h.encoder.video_encoder_speed.findData("p1"))
    h.encoder.video_tune.setCurrentIndex(h.encoder.video_tune.findData("uhq"))
    h.general.qualityPresetComboBox.setCurrentIndex(h.general.qualityPresetComboBox.findData("fast"))

    pending = tab.pending_changes()
    assert pending == {"encoder": "x265_nvenc", "video_encoder_speed": "p1", "video_tune": "uhq",
                       "quality_preset": "fast"}, pending
    # Nothing reached the file before the exit path; Apply was never pressed.
    before = (tmp_path / "settings.txt").read_text(encoding="utf-8")
    assert "quality_preset,best" in before, "the row handler wrote the store before Apply/exit"

    written = tab.persist_pending_settings()
    assert written == pending

    text = (tmp_path / "settings.txt").read_text(encoding="utf-8")
    for line in ("encoder,x265_nvenc", "video_encoder_speed,p1", "video_tune,uhq", "quality_preset,fast"):
        assert line in text, f"{line!r} missing from settings.txt after exit:\n{text}"
    reread = Settings(settings_file=str(tmp_path / "settings.txt"), default_output_folder="/fixed/Videos")
    assert reread.settings["encoder"] == "x265_nvenc"
    assert reread.settings["video_encoder_speed"] == "p1"
    assert reread.settings["video_tune"] == "uhq"
    assert reread.settings["quality_preset"] == "fast"
    assert tab.pending_changes() == {}, "the exit write leaves nothing pending"
    assert tab.persist_pending_settings() == {}, "a second exit call is a no-op"


def test_the_window_exit_paths_call_persist_pending_settings():
    """Source pin: both closeEvent and shutdown (aboutToQuit) must reach the exit write."""
    source = (ROOT / "REAL-Video-Enhancer.py").read_text(encoding="utf-8")
    shutdown = source.split("def shutdown(self)", 1)[1].split("\n    def ", 1)[0]
    close = source.split("def closeEvent(self, event)", 1)[1].split("\n\n\n", 1)[0]
    assert "persist_pending_settings" in shutdown, "shutdown (aboutToQuit) does not save pending settings"
    assert "persist_pending_settings" in close, "closeEvent does not save pending settings"


def test_exit_harvest_keeps_stage_model_keys_and_reuse_selector(qapp, tmp_path, monkeypatch):
    """Stage-card model saves and the SettingsTab exit harvest coexist in the same settings.txt."""
    tab, store, page, window = _glue(qapp, tmp_path, monkeypatch)
    h = tab.page_handles
    # Fast is the shipped default now; start from an explicit Best so choosing Fast is still a pending edit.
    store.writeSetting("quality_preset", "best")
    tab.connectSettingText()
    h.general.qualityPresetComboBox.setCurrentIndex(h.general.qualityPresetComboBox.findData("fast"))
    h.general.reuseMode.setCurrentIndex(h.general.reuseMode.findData("coarse"))
    # The stage-card combos save on change, before Apply or exit:
    for attr, key, model in (
        ("interpolateModelComboBox", "last_interpolate_model", "RIFE 4.26"),
        ("upscaleModelComboBox", "last_upscale_model", "4x_NVIDIA_SR"),
        ("deblurModelComboBox", "last_deblur_model", "Deblur 2"),
        ("denoiseModelComboBox", "last_denoise_model", "Denoise 3"),
        ("decompressModelComboBox", "last_decompress_model", "Decompress 1"),
    ):
        store.writeSetting(key, model)

    assert tab.persist_pending_settings() == {"quality_preset": "fast", "temporal_reuse_statistic": "coarse"}

    reread = Settings(settings_file=str(tmp_path / "settings.txt"), default_output_folder="/fixed/Videos")
    assert reread.settings["quality_preset"] == "fast"
    assert reread.settings["temporal_reuse_statistic"] == "coarse"
    for key, model in (
        ("last_interpolate_model", "RIFE 4.26"),
        ("last_upscale_model", "4x_NVIDIA_SR"),
        ("last_deblur_model", "Deblur 2"),
        ("last_denoise_model", "Denoise 3"),
        ("last_decompress_model", "Decompress 1"),
    ):
        assert reread.settings[key] == model
