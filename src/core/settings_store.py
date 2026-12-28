"""The settings file's owner: `settings.txt`, its defaults, its format and its migration.

Moved out of `src/ui/tabs/SettingsTab.py` (P3 of the seam plan) so the tab keeps the widgets and the signals and stops
knowing the file: the tab asks this object for a value and writes one back, and every byte of `settings.txt` is
produced here. The class name, the attribute names (`settingsFile`, `defaultSettings`, `allowedSettings`, `settings`)
and the four methods are unchanged - `SettingsTab`, `ProcessTab` and the window's entry point build and drive it
exactly as before, and `src.ui.tabs.SettingsTab.Settings` re-exports it for the callers that import it there.

The file format is what it was: one `key,value` line per setting, in `defaultSettings` order, written only for a key
the defaults know and a value `allowedSettings` accepts (`"ANY"` accepts everything). A value may contain commas
(`encoder_command` is an ffmpeg command line), so reading partitions on the FIRST comma and never splits.

Python-only on purpose: this module imports the standard library at module scope. The two app values it needs
(`currentDirectory()` and the default output folder) are resolved inside `__init__` - and can be passed in instead -
so the store can be exercised without PySide6, `src.Util` or a window. `tests/settings/test_settings_store.py` pins
the written bytes against a capture of the pre-move class.
"""

from __future__ import annotations

import math
import os
import sys

#: The interface languages the app ships: English and ONE translated language. The tuple lives here because this
#: module is the settings owner and must stay importable without PySide6; `src.ui.text.i18n` re-exports it as its language
#: list, and the validator below is the single answer to "is this a language we can render".
SUPPORTED_LANGUAGES: tuple[str, ...] = ("en", "ru")

#: What an absent, empty or unknown value means. English is the source language of every string in the tree, so it is
#: also the fallback that costs nothing.
DEFAULT_LANGUAGE: str = "en"


def validate_language(value: str | None) -> str:
    """`value` when it is a supported language, `DEFAULT_LANGUAGE` otherwise.

    Unknown values are not an error to raise on: a `settings.txt` written by another build (or hand-edited) must open
    in a language the app can render, not fail to start.
    """
    language = (value or "").strip()
    return language if language in SUPPORTED_LANGUAGES else DEFAULT_LANGUAGE


#: The interface face the app opens in when nothing else is chosen: EMPTY means the Default entry, which links to the
#: bundled ``Fira Mono Medium`` face (`src/ui/text/bundled_fonts.py`); if that bundle fails to register, Default
#: falls back to the application's own face. The explicit "System" entry uses ``SYSTEM_FONT_FAMILY`` and clears the
#: override so `UiFont` follows `QApplication.font()`.
#: The interface scale the app opens at: 1.00 is the design size every layout in this tree was measured against.
DEFAULT_UI_SCALE: str = "1.00"
#: The clamp `UiScale.set_factor` enforces; the Settings slider spans exactly this range (the sibling app's 50..250).
UI_SCALE_MIN: float = 0.5
UI_SCALE_MAX: float = 2.5


def validate_ui_scale(value: str | None) -> str:
    """`value` as a two-decimal factor inside the clamp, :data:`DEFAULT_UI_SCALE` when it is unusable.

    A free factor, like the sibling app's slider: any step in 0.50..2.50 is a real choice. A `settings.txt` from another
    build (or a hand edit) must open at a size the toolkit accepts - never at 10x, which would build a window taller
    than the screen - so an unreadable or out-of-range value falls back to the design size and says so in the log by
    being replaced, not by raising.
    """
    text = (value or "").strip()
    try:
        number = float(text)
    except ValueError:
        return DEFAULT_UI_SCALE
    if not UI_SCALE_MIN <= number <= UI_SCALE_MAX:
        return DEFAULT_UI_SCALE
    return f"{number:.2f}"


#: The looks the app ships (measured 2026-12-04). `dark` is the original; `light` is the
#: warm-paper one in `src/ui/theme/toolkit_theme.py`.
SUPPORTED_THEMES: tuple[str, ...] = ("dark", "light")
DEFAULT_THEME: str = "dark"


def validate_theme(value: str | None) -> str:
    """`value` when it names a look the app can paint, :data:`DEFAULT_THEME` otherwise."""
    text = (value or "").strip().lower()
    return text if text in SUPPORTED_THEMES else DEFAULT_THEME


DEFAULT_FONT_FAMILY: str = ""
#: The explicit System entry: clears the UiFont override and follows QApplication.font() (the old meaning of Default).
SYSTEM_FONT_FAMILY: str = "__system__"


def validate_font_family(value: str | None, available=None) -> str:
    """`value` when it names a usable family or the System sentinel, :data:`DEFAULT_FONT_FAMILY` otherwise.

    `available` is the collection of family names the machine reports
    (``src/ui/text/typography.py::available_families``). ``None`` means the caller cannot enumerate them yet - the value is
    only trimmed then, because "is this face installed" is a question about the host, and this module is the settings
    owner, not a font registry. A value that is present but not in `available` is REFUSED and logged by name, then
    replaced by the default (the bundled ``Fira Mono Medium`` face, or the application face when the bundle is absent):
    a `settings.txt` from another machine, or a hand edit, must not ask Qt for a face nobody has and must never cost the
    window.
    """
    family = (value or "").strip()
    if not family:
        return DEFAULT_FONT_FAMILY
    if family == SYSTEM_FONT_FAMILY:
        return SYSTEM_FONT_FAMILY
    if available is not None and family not in available:
        log(f"font family: {family!r} is not installed; keeping the default face")
        return DEFAULT_FONT_FAMILY
    return family


#: The four keys of the window's saved NORMAL rect, in the order the writer emits them. Empty means "never saved":
#: a first launch keeps today's behaviour (the design size, placed by the window manager) instead of inheriting a
#: made-up position. The maximized flag is separate (`MAXIMIZED_KEY`) because a window that is closed maximized must
#: keep the rect it had before, not the screen-sized one it shows - writing the maximized geometry as "normal" is how
#: an app forgets the size the user chose.
WINDOW_RECT_KEYS: tuple[str, str, str, str] = ("window_x", "window_y", "window_width", "window_height")

#: The window state key: "True" when the last close happened maximized/fullscreen.
MAXIMIZED_KEY: str = "window_was_maximized"


def window_rect(settings) -> tuple[int, int, int, int] | None:
    """The saved normal rect `(x, y, width, height)`, or `None` when nothing usable is stored.

    A mapping in, a plain tuple out: this module stays importable without PySide6, and the window owner applies the
    clamp (`src/ui/shell/window.py`). A completely blank block is "never saved" and stays quiet - the normal first
    launch. A block that is present but not four integers (a hand edit, another build's line) is reported and reads
    as `None`, so the window opens at its default size instead of raising at start.
    """
    values = {key: str(settings.get(key, "")).strip() for key in WINDOW_RECT_KEYS}
    if not any(values.values()):
        return None
    try:
        x, y, width, height = (int(values[key]) for key in WINDOW_RECT_KEYS)
    except (TypeError, ValueError):
        log(f"window geometry: {values} is not four integers; using the default window size")
        return None
    if width <= 0 or height <= 0:
        log(f"window geometry: {values} is not a usable size; using the default window size")
        return None
    return x, y, width, height


def window_was_maximized(settings) -> bool:
    """Whether the last close happened maximized (or fullscreen). Anything but "True" reads as a normal window."""
    return str(settings.get(MAXIMIZED_KEY, "")).strip() == "True"


#: The preview splitter's two saved splits, one per layout mode (`src/ui/pages/proc_page.py` writes them and reads them
#: back). The value is a DESIGN length - the extent of the pane the mode anchors: the process column's width in `side`
#: (the boundary's distance from the body's left edge) and the preview band pane's height in `stack` (its distance from
#: the top edge). Storing screen px would make one drag mean a different split at the next UI factor; every read goes
#: through `scaled_px`, like the column's own 500 design px.
PREVIEW_SPLIT_SIDE_KEY: str = "preview_split_side"

#: The SIDE split as a SHARE of the splitter's extent (0..1), preferred over the pixel key above when present. A share
#: is what keeps the column the same FRACTION of the window: a pixel width dragged on a wide window reads as a
#: different layout on a narrow one (measured 2026-12-09). It must be declared HERE, not merely written into the file:
#: `readSettings` keeps only the keys the store knows, so an undeclared key is ignored on the next launch.
PREVIEW_SPLIT_SIDE_SHARE_KEY: str = "preview_split_side_share"
PREVIEW_SPLIT_STACK_KEY: str = "preview_split_stack"
PREVIEW_SPLIT_KEYS: tuple[str, str] = (PREVIEW_SPLIT_SIDE_KEY, PREVIEW_SPLIT_STACK_KEY)


def preview_split(value, key: str = "") -> int | None:
    """The saved split in ``value`` as DESIGN px, or ``None`` when it is not a usable length (the default split).

    Empty is the normal "never dragged" state and stays quiet - the first launch has no choice to restore. Anything
    else must be a positive whole number of design px: a hand edit, another build's line or a locale's decimal
    separator is reported by name and reads as "nothing saved", so a settings file can never cost the page its
    boundary or an exception at build. The mode's floors are the page's business (they depend on the factor and the
    viewport), so this validator answers only "is this a length at all".
    """
    text = str("" if value is None else value).strip()
    if not text:
        return None
    try:
        split = int(text)
    except (TypeError, ValueError):
        log(f"preview split: {key or 'value'} {text!r} is not a number of pixels; keeping the default split")
        return None
    if split <= 0:
        log(f"preview split: {key or 'value'} {split} is not a usable length; keeping the default split")
        return None
    return split


#: The Render Queue table's two saved column boundaries, as SHARES of the row's width (0..1). `a` is the
#: Exports/Properties boundary, `b` the Properties/Status boundary. Shares, not pixels: the same fraction means the
#: same layout at any UI factor or window width. Empty means "never dragged", i.e. today's arithmetic in
#: `queue_row_columns()`, so the default is unchanged. Declared here (defaults AND the reader's known-key list, which
#: in this store is `defaultSettings`) because an undeclared key is dropped on the next launch.
QUEUE_COL_SHARE_A_KEY: str = "queue_col_share_a"
QUEUE_COL_SHARE_B_KEY: str = "queue_col_share_b"
QUEUE_COL_SHARE_KEYS: tuple[str, str] = (QUEUE_COL_SHARE_A_KEY, QUEUE_COL_SHARE_B_KEY)


def queue_col_share(value, key: str = "") -> float | None:
    """The saved column boundary as a share in 0..1, or ``None`` when nothing usable is stored.

    The `preview_split` pattern: empty is the quiet "never dragged" state, and junk is reported by name once and read as
    "no saved share", never raised on. A share is a float here (a length is an int in `preview_split`); the two clamps
    that make 0.0 and 1.0 harmless live in `queue_row_columns()`, so a hand edit within 0..1 is honoured exactly.
    """
    text = str("" if value is None else value).strip()
    if not text:
        return None
    try:
        share = float(text.replace(",", "."))
    except (TypeError, ValueError):
        log(f"queue column split: {key or 'value'} {text!r} is not a share; keeping the default columns")
        return None
    if not math.isfinite(share) or not 0.0 <= share <= 1.0:
        log(f"queue column split: {key or 'value'} {text!r} is not a share in 0..1; keeping the default columns")
        return None
    return share


def log(message: str) -> None:
    """Write one diagnostic line through the app's logger, resolved lazily.

    This module is the store and is exercised without a window, so it imports the standard library only. The app's
    logger (`src.Util.log`) opens and ROTATES `log.txt` at import time, so importing it here would make a test that
    constructs a `Settings` truncate the developer's log; by the time a failed read happens in the app the module
    is already loaded (`src.ui.tabs.SettingsTab` imports it first), and the lookup below finds the real writer. Without
    it the line goes to stderr - visible either way, which is the point of a failure report.
    """
    util = sys.modules.get("src.Util") or sys.modules.get("Util")
    writer = getattr(util, "log", None)
    if writer is None:
        print(message, file=sys.stderr)
        return
    writer(message)


class Settings:
    def __init__(self, settings_file: str | None = None, default_output_folder: str | None = None):
        """Read `settings.txt`, writing the defaults first when there is no file.

        A file that exists but cannot be read is not touched: the defaults stay in memory (or the last good values,
        when a `<settingsFile>.bak` copy exists) and `readError` names the exception class (settings audit 2026-11-27,
        F9). A missing file with such a copy is damage too, not a first run: the values are recovered and nothing is
        written. `settings_file` and `default_output_folder` are for tests: the app calls `Settings()` with neither,
        and both then come from the same places as before (`currentDirectory()/settings.txt` and the platform's
        Videos folder).
        """
        if settings_file is None:
            from ..Util import currentDirectory

            settings_file = os.path.join(currentDirectory(), "settings.txt")
        self.settingsFile = settings_file

        # The speed row's domain is the codec table's own union of tokens (class names, NVENC `p1..p7`, SVT-AV1
        # `0..13`, libx264's `veryfast`...), imported here rather than at module scope so this store keeps importing
        # the standard library alone: `src/models/VideoEncoderCatalog.py` is pure Python too, and a store test that only
        # needs a file must not pull in the app.
        from ..models.VideoEncoderCatalog import stored_values as stored_encoder_speeds

        encoder_speeds = tuple(stored_encoder_speeds())

        # The defaults are stated here and every key the file carries overwrites its own entry in `readSettings`; a
        # key the file does NOT carry keeps the default. An unknown key is ignored rather than treated as damage.
        if default_output_folder is None:
            from ..Util import FileHandler

            default_output_folder = FileHandler.getDefaultOutputFolder()
        output_folder_default = default_output_folder
        self.defaultSettings = {
            "precision": "auto",
            "tensorrt_optimization_level": "auto",
            "dynamic_tensorrt_engine": "False",
            "encoder": "libx264",
            "video_encoder_speed": "medium",
            "audio_encoder": "copy_audio",
            "subtitle_encoder": "copy_subtitle",
            "audio_bitrate": "192k",
            "preview_enabled": "True",
            # The upscale model the last job ran with: the list's first entry is an accident of the file listing (a 4x
            # model on top, which ran a 4x forward pass for a 2x request until 2026-11-23), and the choice should stick.
            "last_upscale_model": "",
            "scene_change_detection_method": "sudo_scene_detect",
            "scene_change_detection_enabled": "True",
            "scene_change_detection_threshold": "3.5",
            "discord_rich_presence": "False",
            "ui_scale": DEFAULT_UI_SCALE,
            "theme": DEFAULT_THEME,
            "video_quality": "High",
            "output_folder_location": output_folder_default,
            "last_input_folder_location": output_folder_default,
            "uhd_mode": "True",
            "ncnn_gpu_id": "0",
            "pytorch_gpu_id": "0",
            "auto_border_cropping": "False",
            "video_container": "mkv",
            "video_pixel_format": "yuv420p",
            "auto_hdr_mode": "True",
            # Fast is the default where the quality-preset row applies; `apply_quality_preset_applicability`
            # clamps it to best on a configuration that cannot run the int8 body. Existing files keep their
            # stored choice.
            "quality_preset": "fast",
            # GPU air: pause after each frame for this share of its processing time (0 = off). Backend-side
            # `RVE_GPU_YIELD_PERCENT`; the render_job hands it to the child. ON at 5 % by default (owner,
            # 2026-12-07: "Ну поставь по умолчанию"): a ~5 % slower render for a desktop that stays usable.
            "gpu_yield_percent": "5",
            # The generated ffmpeg command line, persisted so a hand-edited one survives a restart. Empty = "generate
            # from the settings above", which is the state the app starts in.
            "encoder_command": "",
            # reuse of unchanged frames: on by default since 2026-11-20 (the gate refuses material it
            # cannot certify, so the default is safe; this switch is for people who want it off entirely)
            "temporal_reuse": "True",
            # what the gate compares, paired with `temporal_reuse` to form the four-state reuse selector.
            # "auto" (the product default) calibrates on the first rendered frames and selects between
            # "mean_abs" and "coarse"; "mean_abs" is the pixel-preserving statistic; "coarse" decides on a
            # 3 px low-pass with the translation compensated, i.e. on the drawing rather than on the film's
            # grain, dust and scan wobble (harness/docs/wsp/verified/reuse-structural-gate.txt).
            "temporal_reuse_statistic": "auto",
            # The interface language (`src.ui.text.i18n`). English is the source language of every UI string; `ru` is the
            # one translated language the app ships. Appended, not prepended: an existing `settings.txt` keeps its
            # first 30 lines and gains this one at the end on the next write, so nothing a user hand-edited moves.
            "language": DEFAULT_LANGUAGE,
            # The output path the USER chose (`src/core/output_path.py` owns reading and writing it). Empty means
            # "nothing chosen": the General page then shows a path derived from the input file and the options, and a
            # derived path is never written here. `output_folder_location` above is the LAST EXPORT FOLDER
            # (`output_path.record_export` writes it when a job ends; no control maintains it).
            "output_file_path": "",
            # The window's last NORMAL geometry (`src/ui/shell/window.py` reads it at build, the window's owner writes
            # it on close). Empty = never saved, i.e. the pre-2026-11-28 behaviour: the design size, placed by the
            # window manager. Appended like `language` and `output_file_path` so an existing file gains them at the
            # end and no line the user hand-edited moves.
            "window_x": "",
            "window_y": "",
            "window_width": "",
            "window_height": "",
            "window_was_maximized": "False",
            # The interface face (`src/ui/shell/window.py` applies it at build, the RVE Settings row switches it live).
            # Appended like `language` and the window block so an existing `settings.txt` gains it at the end and no
            # line the user hand-edited moves. Empty = the application's own face, the default the app has always
            # opened in; `validate_font_family` turns a blank or unknown stored value into it.
            "font_family": DEFAULT_FONT_FAMILY,
            # The preview splitter's two saved splits, one per layout mode (`src/ui/pages/proc_page.py`). Empty = the
            # design split: the policy's column in `side`, the 16:9 band above the column in `stack`. Appended like the
            # window block so an existing `settings.txt` gains them at the end and no line the user hand-edited moves.
            PREVIEW_SPLIT_SIDE_KEY: "",
            PREVIEW_SPLIT_STACK_KEY: "",

            PREVIEW_SPLIT_SIDE_SHARE_KEY: "",
            # The Render Queue column boundaries. Empty = the unchanged design geometry; a pair of shares is written
            # on a header drag's RELEASE, never during its motion (one file write per gesture).
            QUEUE_COL_SHARE_A_KEY: "",
            QUEUE_COL_SHARE_B_KEY: "",
            # Warn when the Video Pixel Format choice is shallower than the source (the red field
            # frame, the highlighted matching format and their tooltips). Appended like the rows
            # above so an existing `settings.txt` gains it at the end on the next write.
            "pixel_format_depth_warning": "True",
            # The encoder tune ("" = the encoder's own default, no flag). Appended like the
            # rows above so an existing `settings.txt` gains it at the end on the next write.
            "video_tune": "",
            # Engine preflight policy: auto (rough build-wait vs render-time estimate), fast (TensorRT-RTX
            # quick build, usually slightly slower per frame) or best (full TensorRT build, fastest per
            # frame but can take minutes to hours on large models). Appended like the rows above.
            "preflight": "auto",
            # Show the temporal reuse mode selector (Off / Reuse / Reuse cel / Auto) in the upscale card.
            # Appended like the rows above so an existing settings.txt gains it at the end and keeps the
            # selector visible by default; hiding it only hides the control, the stored mode still applies.
            "show_reuse_selector": "True",
            # The model remembered in each stage card's model combo, stored as the raw English catalogue label so
            # a language switch or a repopulated catalogue restores the same model. Appended like the rows above so
            # an existing settings.txt gains them at the end and no line the user hand-edited moves.
            "last_interpolate_model": "",
            "last_decompress_model": "",
            "last_denoise_model": "",
            "last_deblur_model": "",
        }
        self.allowedSettings = {
            "encoder_command": "ANY",
            "precision": ("auto", "float32", "float16"),
            "tensorrt_optimization_level": ("auto",),
            "dynamic_tensorrt_engine": ("True", "False"),
            "encoder": (
                "libx264",
                "libx265",
                "vp9",
                "av1",
                "prores",
                "ffv1",
                "utvideo",
                "x264_nvenc",
                "x265_nvenc",
                "av1_nvenc",
                "x264_vaapi",
                "x265_vaapi",
                "av1_vaapi",
                "h264_qsv",
                "hevc_qsv",
                "av1_qsv",
                "h264_amf",
                "hevc_amf",
                "av1_amf",
            ),
            "video_encoder_speed": encoder_speeds,
            "audio_encoder": ("aac", "libmp3lame", "opus", "copy_audio"),
            "audio_bitrate": "ANY",
            "subtitle_encoder": ("copy_subtitle","srt","ass","webvtt"),
            "preview_enabled": ("True", "False"),
            "last_upscale_model": "ANY",
            "scene_change_detection_method": (
                "mean",
                "mean_segmented",
                "pyscenedetect",
                "sudo_scene_detect",
            ),
            "scene_change_detection_enabled": ("True", "False"),
            # The control's own range, 1.0-10.0, and nothing else: the domain used to be 0.1-9.9, so the spinbox
            # offered 10.0 (silently dropped by the writer) and the file could hold 0.5 (unreachable on screen).
            "scene_change_detection_threshold": [
                str(num / 10) for num in range(10, 101)
            ],
            "discord_rich_presence": ("True", "False"),
            "ui_scale": "ANY",
            "theme": SUPPORTED_THEMES,
            "video_quality": ("Low", "Medium", "High", "Very_High", "Ultra", "Lossless"),
            "output_folder_location": "ANY",
            "last_input_folder_location": "ANY",
            "uhd_mode": ("True", "False"),
            "ncnn_gpu_id": "ANY",
            "pytorch_gpu_id": "ANY",
            "auto_border_cropping": ("True", "False"),
            "video_container": ("mkv", "mp4", "mov", "webm", "avi"),
            "video_pixel_format": "ANY",
            "auto_hdr_mode": ("True", "False"),
            "quality_preset": ("best", "fast"),
            "gpu_yield_percent": ("0", "5", "10", "20"),
            "temporal_reuse": ("True", "False"),
            "temporal_reuse_statistic": ("auto", "mean_abs", "coarse"),
            "language": SUPPORTED_LANGUAGES,
            "output_file_path": "ANY",
            # Screen coordinates may be negative (a monitor left of the primary one) and the size is whatever the
            # user chose, so the file accepts any string here; `window_rect()` is the validator that turns a stored
            # value into four integers or reports it and falls back.
            "window_x": "ANY",
            "window_y": "ANY",
            "window_width": "ANY",
            "window_height": "ANY",
            "window_was_maximized": ("True", "False"),
            # A family name is whatever the host has: the file cannot enumerate families, so any string is accepted
            # here and `validate_font_family` (against `typography.available_families`) is the gate that turns an
            # unknown one into the default face. Writing out-of-list values back would block a family the user chose
            # on this machine, which is the one thing this row exists for.
            "font_family": "ANY",
            # The splitter's saved split is a design length (`preview_split` is the validator that turns a stored value
            # into a positive int or reports it and falls back); a mode's floors are the page's, so the file accepts any
            # string here and never blocks a split the user chose.
            PREVIEW_SPLIT_SIDE_KEY: "ANY",
            PREVIEW_SPLIT_STACK_KEY: "ANY",
            # A share is a fraction (0..1) written by the page; the file accepts any string and the page ignores what it
            # cannot parse, exactly like the lengths above.
            PREVIEW_SPLIT_SIDE_SHARE_KEY: "ANY",
            # Shares are fractions written by the table; the file accepts any string and `queue_col_share` blanks one
            # it cannot use, exactly like the splitter's lengths and shares above.
            QUEUE_COL_SHARE_A_KEY: "ANY",
            QUEUE_COL_SHARE_B_KEY: "ANY",
            "pixel_format_depth_warning": ("True", "False"),
            "video_tune": "ANY",
            "preflight": ("auto", "fast", "best"),
            "show_reuse_selector": ("True", "False"),
            "last_interpolate_model": "ANY",
            "last_decompress_model": "ANY",
            "last_denoise_model": "ANY",
            "last_deblur_model": "ANY",
        }
        self.settings = self.defaultSettings.copy()
        #: Keys the file carries that this build does not know (a newer build's line, a hand edit). A diagnostic, never
        #: merged into `settings`: the old length check treated one of them as corruption and replaced every value.
        self.ignoredKeys: set[str] = set()
        #: The exception class name of the last read that could not produce values (a file that is not UTF-8, a
        #: directory, a permission failure), or None when the last read succeeded. The app keeps its in-memory values
        #: and does not rewrite the file - the same convention as `ignoredKeys`, a fact the caller can inspect instead
        #: of an exception at launch (settings audit 2026-11-27, F9: the recovery handler caught `ValueError` around
        #: `partition`, which cannot raise, while the failures that do happen took `Settings.__init__` down).
        self.readError: str | None = None
        #: Keys whose stored value this build could not use: a value outside `allowedSettings`, a blank value for an
        #: enumerated key, or a line the row's validator refused. The value in `settings` is that key's default, so
        #: memory and the next write agree; this set is how the caller can still see what the file asked for.
        self.invalidValues: set[str] = set()
        #: The `<settingsFile>.bak` path the values were recovered from after damage (a missing, zero-length or
        #: unreadable file), or None. The copy is read, never written: the next ordinary write is what restores the
        #: file, and a file the store could not read is still not rewritten (F9).
        self.recoveredFromBackup: str | None = None
        if not os.path.exists(self.settingsFile):
            # A missing file with a previous copy is damage, not a first run: recover the values and leave the disk
            # alone. With no copy at all this is the genuine first launch and the defaults are written as before.
            if not self._recoverFromBackup():
                self.writeDefaultSettings()
        else:
            self.readSettings()
        # The file is ours to extend, not to police. A key this build does not know is ignored and the known ones keep
        # what the user chose; only a key MISSING from the file falls back to its default (settings audit 2026-11-27:
        # `len(defaults) != len(settings)` wiped five custom values because of one foreign line).
        for key in self.defaultSettings:
            self.settings.setdefault(key, self.defaultSettings[key])
        self._normalize_reuse_pair()

    def _normalize_reuse_pair(self) -> None:
        """`Off` has one statistic: a stored `False` beside `coarse`/`auto` reads as `False` + `mean_abs`.

        The four-state selector maps Off onto ("False", "mean_abs"); the older two-checkbox UI could
        leave `temporal_reuse_statistic=coarse` under an OFF parent. Normalizing on load keeps the file,
        the store, the selector and the command bytes in agreement.
        """
        if (str(self.settings.get("temporal_reuse", "True")) == "False"
                and str(self.settings.get("temporal_reuse_statistic", "auto")) != "mean_abs"):
            self.settings["temporal_reuse_statistic"] = "mean_abs"

    def readSettings(self):
        """
        Reads the settings from the 'settings.txt' file and stores them in the 'settings' dictionary.

        A file that cannot be READ keeps the values already in memory and is left exactly as it is. Two failures are
        real, and the old handler caught neither: `open()` raises `OSError` (the path is a directory, or the process
        may not read it) and iteration raises `UnicodeDecodeError` (the bytes are not UTF-8). The `except ValueError`
        it had could only ever catch the decode error - and it answered that by calling `writeDefaultSettings()`,
        i.e. by replacing the user's only copy of the file. Nothing is written on this path now; the path and the
        exception class are logged and `readError` records the class for a caller that wants to ask. When a
        `<settingsFile>.bak` copy exists it is READ into memory (never written back) so the user's last good values
        survive the damage.

        Every value a known key carries is validated on the way in (`_normalizedValue`): a value outside the key's
        domain, or a blank value for an enumerated key, becomes that key's default and is named in `invalidValues`.
        That is what keeps memory and the file in agreement - `writeOutCurrentSettings` never writes a value the
        domain refuses, so a value kept here would be dropped by the next write and read as a default the launch
        after that. A zero-length file is not "a file with no values": it is the crash signature of a lost temporary,
        so the previous copy is recovered too.

        Returns:
            None
        """
        before = dict(self.settings)
        self.invalidValues = set()
        seen = 0
        try:
            with open(self.settingsFile, "r") as file:
                for line in file:
                    # `partition`, not `split(",")`: the encoder command is free text and legitimately contains commas
                    # (`-vf "scale=…,…"`), and a bare split raised ValueError and rewrote ALL defaults (measured
                    # 2026-11-22: the encoder line reset after any little thing).
                    stripped = line.strip()
                    if not stripped:
                        continue
                    seen += 1
                    key, _, value = stripped.partition(",")
                    if not key:
                        continue
                    if key not in self.defaultSettings:
                        # Ignored, not fatal - and NOT written back: dropping the line would also drop whatever the
                        # build that wrote it needs. The writer decides the file's shape and never writes an unknown key.
                        self.ignoredKeys.add(key)
                        continue
                    normalized = self._normalizedValue(key, value)
                    if normalized != value and normalized != value.strip():
                        # A substitution for anything but stray whitespace is a fact worth naming; the row validators
                        # log their own details where they have them.
                        self.invalidValues.add(key)
                    self.settings[key] = normalized
        except (OSError, UnicodeDecodeError) as error:
            # A partially read file would leave a half-restored configuration; the values from before the read are
            # the honest state (the defaults at construction, the session's dict mid-run).
            self.settings = before
            self.readError = type(error).__name__
            log(f"settings: cannot read {self.settingsFile} ({type(error).__name__}: {error}); "
                f"keeping the values already in memory and leaving the file untouched")
            self._recoverFromBackup()
            return
        self.readError = None
        self._normalize_reuse_pair()
        if seen == 0:
            # A zero-length file reads as no values at all, which is indistinguishable from damage; the previous copy
            # is the only honest source. With no copy this stays the old behaviour: defaults in memory, no rewrite.
            self._recoverFromBackup()

    def _normalizedValue(self, key: str, value: str) -> str:
        """`value` as this build can use it for `key`: the row's own validator, then the file's domain.

        An unknown key is not this method's business (`readSettings` ignores it before asking). The domain check is
        the one that stops a value from living in memory while the writer refuses to store it: a blank value for an
        enumerated key is outside its domain like any other misfit, so it reads as that key's default here (a line
        with no comma used to leave `encoder` empty and the command then carried `-c:v ""`).
        """
        if key == "encoder":
            # The suffixed AV1 NVENC label retired with applicability filtering: a stored
            # suffixed value reads as the plain token instead of falling back to the default.
            value = {"av1_nvenc (40 series and up)": "av1_nvenc"}.get(value.strip(), value)
        elif key == "language":
            # An unknown language is not a value the UI can render; it reads as English instead of being kept.
            value = validate_language(value)
        elif key == "font_family":
            # A blank `font_family` is "nothing chosen" and reads as the default face now; a non-blank unknown one is
            # judged at build time, where the installed families are known (`src/ui/shell/window.py`).
            value = validate_font_family(value)
        elif key in PREVIEW_SPLIT_KEYS and preview_split(value, key) is None:
            # A garbage split is reported once, here, and reads as "never dragged": the page then applies the design
            # split instead of parsing a bad number on every layout pass.
            value = ""
        elif key in QUEUE_COL_SHARE_KEYS and queue_col_share(value, key) is None:
            # A garbage column share is reported once by the validator and reads as "never dragged", so the table
            # keeps today's geometry instead of parsing a bad number on every rebuild.
            value = ""
        allowed = self.allowedSettings.get(key)
        if allowed is not None and allowed != "ANY" and value not in allowed:
            self.invalidValues.add(key)
            return self.defaultSettings[key]
        return value

    def _recoverFromBackup(self) -> bool:
        """Read `<settingsFile>.bak` over the current values after damage; True when the copy had usable values.

        The copy is only ever READ: a file the store could not read is not rewritten (settings audit 2026-11-27, F9),
        and the same caution covers the zero-length file a crash leaves behind. The next ordinary write is what puts
        the values back, and `_keepPreviousCopy` will not copy the damaged live file over this good copy.
        """
        backup = f"{self.settingsFile}.bak"
        try:
            with open(backup, "r") as file:
                lines = file.read().splitlines()
        except (OSError, UnicodeDecodeError):
            return False
        recovered: dict[str, str] = {}
        for line in lines:
            key, _, value = line.strip().partition(",")
            if not key or key not in self.defaultSettings:
                continue
            recovered[key] = self._normalizedValue(key, value)
        if not recovered:
            return False
        self.settings.update(recovered)
        self._normalize_reuse_pair()
        self.recoveredFromBackup = backup
        log(f"settings: {self.settingsFile} is unusable; read {len(recovered)} values from {backup}")
        return True

    def writeSetting(self, setting: str, value: str, *, save: bool = True):
        """
        Writes the specified setting with the given value to the settings dictionary.

        Parameters:
        - setting (str): The name of the setting to be written, this will be equal to the widget name in the settings tab if set correctly.
        - value (str): The value to be assigned to the setting.
        - save (bool): write the whole file now (the ordinary single-key path). `save=False` updates memory only;
          the settings page's Apply harvest sets several keys and then writes the file ONCE with
          `writeOutCurrentSettings()`. A row edit never calls this at all - the widgets hold the pending value.

        Returns:
            None
        """
        self.settings[setting] = value
        if save:
            self.writeOutCurrentSettings()

    def writeWindowGeometry(self, rect, maximized: bool) -> None:
        """Persist the window's NORMAL rect and state in ONE write.

        `rect` is `(x, y, width, height)` for a window closed in its normal state, or `None` when it was closed
        maximized/fullscreen - then the previously saved rect is left exactly as it is and only the flag changes (the
        window "remembers" the size it returns to when unmaximized). One `writeOutCurrentSettings()` call, not one per
        key: `writeSetting()` rewrites the whole file, and the close path must not write it five times.
        """
        if rect is not None:
            x, y, width, height = (int(value) for value in rect)
            for key, value in zip(WINDOW_RECT_KEYS, (x, y, width, height)):
                self.settings[key] = str(value)
        self.settings[MAXIMIZED_KEY] = "True" if maximized else "False"
        self.writeOutCurrentSettings()

    def writeDefaultSettings(self):
        """
        Writes the default settings to the settings file if it doesn't exist.

        Parameters:
            None

        Returns:
            None
        """
        self.settings = self.defaultSettings.copy()
        self.writeOutCurrentSettings()

    def writeOutCurrentSettings(self):
        """Write the current settings, atomically, and only for keys the defaults know.

        Two guards, both learned the hard way (settings audit, 2026-11-27): the file is written through a temporary and
        replaced, so no reader sees half a file; and an unknown key is SKIPPED instead of calling
        `writeDefaultSettings()` from inside the write loop, which used to leave memory at the defaults and the file at
        the user's values.

        Durability is the other half of "atomic": the temporary is flushed and fsynced before the replace, the
        directory is fsynced after it, and the live file is COPIED to `<settingsFile>.bak` while it still exists -
        copied, not renamed, because a crash between a rename and the replace would leave no settings file at all.
        Without these, a crash that loses the temporary's data leaves a zero-length file, which the next launch reads
        as every default.
        """
        lines = []
        for key, value in self.settings.items():
            if key not in self.defaultSettings:
                continue
            allowed = self.allowedSettings[key]
            if allowed == "ANY" or value in allowed:
                lines.append(f"{key},{value}\n")
        temporary = f"{self.settingsFile}.tmp"
        with open(temporary, "w") as file:
            file.writelines(lines)
            file.flush()
            os.fsync(file.fileno())
        self._keepPreviousCopy()
        os.replace(temporary, self.settingsFile)
        self._fsyncSettingsDirectory()

    def _keepPreviousCopy(self) -> None:
        """Copy the live file to `<settingsFile>.bak`, while it exists and looks like a settings file.

        The copy is taken before the replace and only from a file this build can read: a zero-length or foreign live
        file is never written over a good copy - that damage is exactly what the copy is for. The copy itself goes
        through a temporary and a replace, so a crash cannot leave half a backup.
        """
        try:
            with open(self.settingsFile, "r") as file:
                text = file.read()
        except (OSError, UnicodeDecodeError):
            return
        if not any(
            line.strip().partition(",")[0] in self.defaultSettings
            for line in text.splitlines()
            if line.strip()
        ):
            return
        backup = f"{self.settingsFile}.bak"
        temporary = f"{backup}.tmp"
        try:
            with open(temporary, "w") as file:
                file.write(text)
                file.flush()
                os.fsync(file.fileno())
            os.replace(temporary, backup)
        except OSError as error:
            # The backup is a safety net, not the write: failing to refresh it must not fail the user's save.
            log(f"settings: could not refresh {backup} ({type(error).__name__}: {error}); the write itself continues")

    def _fsyncSettingsDirectory(self) -> None:
        """Make the replace durable: the directory entry is the other half of `os.replace`."""
        directory = os.path.dirname(os.path.abspath(self.settingsFile)) or "."
        try:
            descriptor = os.open(directory, os.O_RDONLY)
        except OSError:
            return
        try:
            os.fsync(descriptor)
        except OSError:
            pass
        finally:
            os.close(descriptor)
