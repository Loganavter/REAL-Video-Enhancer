"""`settings.txt`: one writer, pinned to the bytes the pre-move class produced.

P3 of the seam plan moved the file's owner out of `SettingsTab` into `src/core/settings_store.py`. The tab must keep
writing the same file, or every existing `settings.txt` starts being rewritten with a different layout (and a
hand-edited `encoder_command` is the user's most-reported casualty). The golden below is a capture of the OLD class's
file, taken before the first edit by executing the source at commit eb966ae1
(`git show HEAD:src/ui/tabs/SettingsTab.py`, the `Settings` class) with `currentDirectory()` and the default output folder
fixed. It was not produced by the new module.

Both parameters of the new constructor exist for this file: the app calls `Settings()` and the store resolves
`currentDirectory()/settings.txt` and the platform's Videos folder exactly as before, but a test states the path and
the default instead of inheriting the machine's.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# The repo root is on `sys.path` through `tests/conftest.py`; a test that needs
# `src.*` or `backend.rve_backend.*` does not build its own path any more.

from src.core.settings_store import Settings


#: The file the pre-move class wrote for `default_output_folder="/fixed/Videos"` and nothing else.
#:
#: Two lines were added deliberately, and both are APPENDED rather than prepended so an existing `settings.txt` keeps
#: its layout and gains them at the end instead of every line a user ever hand-edited moving one position down:
#:
#: * `language,en` (2026-11-24) - the interface language (`src/core/settings_store.py`);
#: * `output_file_path,` (2026-11-27) - the output path the USER chose, empty when nothing was chosen
#:   (`src/core/output_path.py`). The 30 lines above are the pre-move bytes, unchanged and in the pre-move order.
#:
#: Five more, appended the same way (2026-11-28): the window's saved NORMAL geometry and its maximized flag
#: (`src/ui/shell/window.py` restores them, the window's owner writes them on close). Empty coordinates mean "never
#: saved" - a first launch still opens at the design size. The 32 lines above stay byte-identical.
#: `font_family,` follows the same rule (2026-11-28): empty means "the application's own face", the default the app
#: has always opened in (`src/core/settings_store.py::validate_font_family`).
#:
#: Two more, appended the same way (2026-11-28): the preview splitter's per-mode splits, in DESIGN px
#: (`src/ui/pages/proc_page.py` writes them on a drag, `preview_split` validates them). Empty means "never dragged" -
#: the page then applies the design split: the policy's column in `side`, the 16:9 band above the column in `stack`.
#: W3B (approved contract change #1): the retired `pytorch_version` and `pytorch_backend` lines are removed from
#: the defaults (the old lines sat between `video_pixel_format` and `auto_hdr_mode`); an old file still loads them
#: as ignored keys, pinned by `test_retired_pytorch_selector_keys_are_gone_and_old_files_load_and_ignore_them`.
#: One more, appended the same way (2026-12-25): `show_reuse_selector,True` - the RVE Settings checkbox
#: that shows/hides the temporal reuse mode selector; hidden only hides the control, the stored mode still runs.
#:
#: Four more, appended the same way (2026-12-27): the raw English model label remembered by each stage card's model
#: combo beside the existing `last_upscale_model`. Empty means "nothing chosen yet", so a fresh file keeps the
#: card's prior default selection.
#: One value changed intentionally (2026-12-28): `quality_preset` now defaults to `fast` instead of `best` - Fast is
#: the default where the quality-preset row applies (Compact model, PyTorch/TensorRT, tiling off, int8-capable
#: card); configurations where it does not apply clamp it to `best` on the applicability pass, and an existing
#: file holding an explicit `quality_preset,best` is preserved unchanged (new/default settings only).
SETTINGS_BYTES = ('precision,auto\n'
 'tensorrt_optimization_level,auto\n'
 'dynamic_tensorrt_engine,False\n'
 'encoder,libx264\n'
 'video_encoder_speed,medium\n'
 'audio_encoder,copy_audio\n'
 'subtitle_encoder,copy_subtitle\n'
 'audio_bitrate,192k\n'
 'preview_enabled,True\n'
 'last_upscale_model,\n'
 'scene_change_detection_method,sudo_scene_detect\n'
 'scene_change_detection_enabled,True\n'
 'scene_change_detection_threshold,3.5\n'
 'discord_rich_presence,False\n'
 'ui_scale,1.00\n'
 'theme,dark\n'
 'video_quality,High\n'
 'output_folder_location,/fixed/Videos\n'
 'last_input_folder_location,/fixed/Videos\n'
 'uhd_mode,True\n'
 'ncnn_gpu_id,0\n'
 'pytorch_gpu_id,0\n'
 'auto_border_cropping,False\n'
 'video_container,mkv\n'
 'video_pixel_format,yuv420p\n'
 'auto_hdr_mode,True\n'
 'quality_preset,fast\n'
 'gpu_yield_percent,5\n'
 'encoder_command,\n'
 'temporal_reuse,True\n'
 'temporal_reuse_statistic,auto\n'
 'language,en\n'
 'output_file_path,\n'
 'window_x,\n'
 'window_y,\n'
 'window_width,\n'
 'window_height,\n'
 'window_was_maximized,False\n'
 'font_family,\n'
 'preview_split_side,\n'
 'preview_split_stack,\n'
 'preview_split_side_share,\n'
 'queue_col_share_a,\n'
 'queue_col_share_b,\n'
 'pixel_format_depth_warning,True\n'
 'video_tune,\n'
 'preflight,auto\n'
 'show_reuse_selector,True\n'
 'last_interpolate_model,\n'
 'last_decompress_model,\n'
 'last_denoise_model,\n'
 'last_deblur_model,\n')


def make(tmp_path):
    return Settings(
        settings_file=str(tmp_path / "settings.txt"),
        default_output_folder="/fixed/Videos",
    )


def read(tmp_path):
    return (tmp_path / "settings.txt").read_text(encoding="utf-8")


def test_the_default_file_is_byte_identical(tmp_path):
    """First launch: no file, so the defaults are written - in this exact order, with these exact separators."""
    make(tmp_path)
    assert read(tmp_path) == SETTINGS_BYTES


def test_fresh_settings_default_to_fast_and_preserve_explicit_best(tmp_path):
    """Fast is the default where applicable; a missing key inherits it, an explicit Best is never migrated."""
    settings = make(tmp_path)
    assert settings.defaultSettings["quality_preset"] == "fast"
    assert settings.settings["quality_preset"] == "fast"

    missing_key = tmp_path / "missing_key.txt"
    missing_key.write_text("precision,float16\n", encoding="utf-8")
    loaded = Settings(settings_file=str(missing_key), default_output_folder="/fixed/Videos")
    assert loaded.settings["quality_preset"] == "fast"

    explicit_best = tmp_path / "explicit_best.txt"
    explicit_best.write_text("quality_preset,best\n", encoding="utf-8")
    kept = Settings(settings_file=str(explicit_best), default_output_folder="/fixed/Videos")
    assert kept.settings["quality_preset"] == "best"
    assert explicit_best.read_text(encoding="utf-8") == "quality_preset,best\n", "reading must not rewrite the file"
    kept.writeOutCurrentSettings()
    assert "quality_preset,best\n" in explicit_best.read_text(encoding="utf-8")


def test_a_missing_file_is_created_once(tmp_path):
    """The second construction reads the file it found instead of rewriting it."""
    make(tmp_path)
    make(tmp_path)
    assert read(tmp_path) == SETTINGS_BYTES


def test_a_comma_in_a_value_is_not_a_separator(tmp_path):
    """`encoder_command` is an ffmpeg line with commas (`-vf "scale=1,2"`); the file must round-trip it whole."""
    settings = make(tmp_path)
    command = 'ffmpeg -i in.mkv -vf "scale=1280,720" out.mkv'
    settings.writeSetting("encoder_command", command)
    assert f"encoder_command,{command}\n" in read(tmp_path)

    reread = make(tmp_path)
    assert reread.settings["encoder_command"] == command


def test_an_unknown_key_in_the_file_is_ignored_and_the_file_is_left_alone(tmp_path):
    """An older/newer build's extra line must not cost the configuration.

    The store used to answer it with the length check: thirty-three keys against thirty-two defaults read as
    corruption, replaced every value with its default and rewrote the file (settings audit 2026-11-27 measured five
    custom values - precision, encoder, preset, language, output path - lost to one `from_the_future,1` line).
    """
    make(tmp_path)
    path = tmp_path / "settings.txt"
    path.write_text(read(tmp_path) + "from_the_future,1\n", encoding="utf-8")

    reread = make(tmp_path)
    assert "from_the_future" not in reread.settings
    assert reread.ignoredKeys == {"from_the_future"}
    assert "from_the_future,1" in read(tmp_path), "the file belongs to whoever wrote it, not to this key list"


def test_one_foreign_line_keeps_every_value_the_user_chose(tmp_path):
    settings = make(tmp_path)
    settings.writeSetting("precision", "float32")
    settings.writeSetting("quality_preset", "fast")
    settings.writeSetting("encoder", "libx265")
    path = tmp_path / "settings.txt"
    path.write_text(read(tmp_path) + "from_the_future,1\n", encoding="utf-8")

    reread = make(tmp_path)

    assert reread.settings["precision"] == "float32"
    assert reread.settings["quality_preset"] == "fast"
    assert reread.settings["encoder"] == "libx265"


def test_a_foreign_line_mid_session_does_not_split_memory_from_disk(tmp_path):
    """The re-read happens at four places while the app runs; the next ordinary write must not reset the dict."""
    settings = make(tmp_path)
    settings.writeSetting("precision", "float32")
    path = tmp_path / "settings.txt"
    path.write_text(read(tmp_path) + "from_the_future,1\n", encoding="utf-8")

    settings.readSettings()
    settings.writeSetting("video_quality", "High")

    assert settings.settings["precision"] == "float32"
    assert "precision,float32" in read(tmp_path)


def test_a_value_outside_the_allowed_set_is_kept_in_memory_but_never_written(tmp_path):
    """The write filter is the file's: an out-of-range value cannot reach the next launch.

    The line is skipped, not written as-is - so the next read falls back to the default for that key (it is absent
    from the file). That is what the pre-move class did, quirk included.
    """
    settings = make(tmp_path)
    settings.writeSetting("precision", "int4")
    assert settings.settings["precision"] == "int4"
    assert "int4" not in read(tmp_path)
    assert "precision," not in read(tmp_path)
    assert make(tmp_path).settings["precision"] == "auto"


def test_a_suffixed_av1_nvenc_value_reads_as_the_plain_token(tmp_path):
    """The retired "(40 series and up)" label must not fall back to the default encoder.

    Files written while the label was the stored value carry the suffix; applicability
    filtering replaced the hint, so the load normalizes it to the plain token instead of
    treating a valid choice as outside the allowed set.
    """
    path = tmp_path / "settings.txt"
    path.write_text("encoder,av1_nvenc (40 series and up)\n", encoding="utf-8")
    settings = Settings(settings_file=str(path), default_output_folder="/fixed/Videos")
    assert settings.settings["encoder"] == "av1_nvenc"


def test_the_defaults_are_what_the_settings_page_expects(tmp_path):
    """The keys the window reads by name; a rename here is a `KeyError` at launch, so it fails in the suite."""
    settings = make(tmp_path)
    for key in (
        "precision", "tensorrt_optimization_level", "encoder_command", "quality_preset",
        "preflight", "temporal_reuse", "temporal_reuse_statistic", "output_folder_location",
        "last_input_folder_location", "auto_border_cropping", "uhd_mode",
        "preview_enabled", "scene_change_detection_method", "ncnn_gpu_id", "pytorch_gpu_id",
    ):
        assert key in settings.settings
        assert key in settings.allowedSettings


def test_retired_pytorch_selector_keys_are_gone_and_old_files_load_and_ignore_them(tmp_path):
    """W3B contract #1: the selector keys leave the store; an old settings.txt still opens cleanly.

    The old file carried `pytorch_version`/`pytorch_backend` next to the known rows. They are ignored
    (never merged into `settings`, never written back) while every known value loads unchanged.
    """
    settings = make(tmp_path)
    assert "pytorch_version" not in settings.defaultSettings
    assert "pytorch_backend" not in settings.defaultSettings
    assert "pytorch_version" not in settings.allowedSettings
    assert "pytorch_backend" not in settings.allowedSettings

    legacy_path = tmp_path / "legacy_settings.txt"
    legacy_path.write_text(
        "precision,float16\n"
        "video_container,mp4\n"
        "pytorch_version,2.9.0\n"
        "pytorch_backend,CUDA\n"
        "language,ru\n",
        encoding="utf-8",
    )
    loaded = Settings(settings_file=str(legacy_path), default_output_folder="/fixed/Videos")
    assert loaded.readError is None
    assert loaded.invalidValues == set()
    assert loaded.settings["precision"] == "float16"
    assert loaded.settings["video_container"] == "mp4"
    assert loaded.settings["language"] == "ru"
    assert "pytorch_version" not in loaded.settings
    assert "pytorch_backend" not in loaded.settings
    assert {"pytorch_version", "pytorch_backend"} <= loaded.ignoredKeys

    # Writing the file back omits the retired keys and keeps the loaded known values.
    loaded.writeOutCurrentSettings()
    rewritten = legacy_path.read_text(encoding="utf-8")
    assert "pytorch_version" not in rewritten
    assert "pytorch_backend" not in rewritten
    assert "precision,float16\n" in rewritten
    assert "video_container,mp4\n" in rewritten
    assert "language,ru\n" in rewritten


# --- W2: the four-state reuse selector's stored pair and old-settings migration ----------------------------


def test_default_reuse_pair_is_on_and_auto(tmp_path):
    """D2 product default: reuse on, statistic auto; explicit mean_abs/coarse stay allowed."""
    settings = make(tmp_path)
    assert settings.settings["temporal_reuse"] == "True"
    assert settings.settings["temporal_reuse_statistic"] == "auto"
    assert set(settings.allowedSettings["temporal_reuse_statistic"]) == {"auto", "mean_abs", "coarse"}


@pytest.mark.parametrize("pair,expected", [
    (("True", "mean_abs"), ("True", "mean_abs")),
    (("True", "coarse"), ("True", "coarse")),
    (("True", "auto"), ("True", "auto")),
    (("False", "mean_abs"), ("False", "mean_abs")),
    (("False", "coarse"), ("False", "mean_abs")),
    (("False", "auto"), ("False", "mean_abs")),
])
def test_old_settings_pairs_map_and_off_normalizes_to_mean_abs(tmp_path, pair, expected):
    """An existing settings.txt keeps its explicit statistic; an Off + coarse/auto pair normalizes on load."""
    path = tmp_path / "settings.txt"
    path.write_text(f"temporal_reuse,{pair[0]}\ntemporal_reuse_statistic,{pair[1]}\n", encoding="utf-8")
    loaded = Settings(settings_file=str(path), default_output_folder="/fixed/Videos")
    assert (loaded.settings["temporal_reuse"], loaded.settings["temporal_reuse_statistic"]) == expected


def test_settings_without_reuse_keys_get_the_auto_default(tmp_path):
    """A file written before the reuse keys appeared gets the shipped (True, auto) pair."""
    path = tmp_path / "settings.txt"
    path.write_text("precision,float16\nlanguage,en\n", encoding="utf-8")
    loaded = Settings(settings_file=str(path), default_output_folder="/fixed/Videos")
    assert (loaded.settings["temporal_reuse"], loaded.settings["temporal_reuse_statistic"]) == ("True", "auto")


def test_an_unknown_statistic_reads_as_auto(tmp_path):
    path = tmp_path / "settings.txt"
    path.write_text("temporal_reuse,True\ntemporal_reuse_statistic,median\n", encoding="utf-8")
    loaded = Settings(settings_file=str(path), default_output_folder="/fixed/Videos")
    assert loaded.settings["temporal_reuse_statistic"] == "auto"
    assert "temporal_reuse_statistic" in loaded.invalidValues


def test_show_reuse_selector_defaults_visible_and_old_files_inherit_it(tmp_path):
    """The visibility checkbox defaults on; a settings.txt written before the key still shows the selector."""
    settings = make(tmp_path)
    assert settings.settings["show_reuse_selector"] == "True"
    assert settings.allowedSettings["show_reuse_selector"] == ("True", "False")

    legacy = tmp_path / "legacy.txt"
    legacy.write_text("temporal_reuse,True\ntemporal_reuse_statistic,auto\n", encoding="utf-8")
    loaded = Settings(settings_file=str(legacy), default_output_folder="/fixed/Videos")
    assert loaded.settings["show_reuse_selector"] == "True"
    assert loaded.invalidValues == set()


# --- stage-card model keys ----------------------------------------------------------------------------------------


def test_stage_model_keys_default_empty_and_accept_any_model_label(tmp_path):
    """The four new keys sit at the end of the defaults beside `last_upscale_model` and mirror its `ANY` domain."""
    settings = make(tmp_path)
    for key in ("last_upscale_model", "last_interpolate_model", "last_decompress_model",
                "last_denoise_model", "last_deblur_model"):
        assert settings.defaultSettings[key] == ""
        assert settings.allowedSettings[key] == "ANY"
    assert list(settings.defaultSettings)[-4:] == [
        "last_interpolate_model", "last_decompress_model", "last_denoise_model", "last_deblur_model",
    ]

    for key in ("last_interpolate_model", "last_decompress_model", "last_denoise_model", "last_deblur_model"):
        settings.writeSetting(key, "Custom 4x (RU: модель)")
    reread = make(tmp_path)
    for key in ("last_interpolate_model", "last_decompress_model", "last_denoise_model", "last_deblur_model"):
        assert reread.settings[key] == "Custom 4x (RU: модель)"
