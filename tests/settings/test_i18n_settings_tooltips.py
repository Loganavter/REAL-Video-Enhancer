"""The settings tabs' tooltips follow a live language switch, on the same page objects.

The measured defect (2026-11-28): the process page's preview chrome and the General tab had their `setToolTip(...)`
calls moved into `retranslate()` in the previous slice, but the five settings tabs still built every tooltip once,
inside `build()`. After a switch the labels turned Russian while the tooltip beside them stayed English - a user read
two languages in one row.

Before this slice, measured on the real built window (`tests` offscreen, `QT_QPA_PLATFORM=offscreen`):
20 catalogue-document tooltips were still the language the page was built in. Two plain-text tooltips already
followed (the encoder command's help, rebuilt through `_encoder_command_tooltip.set_help`, and the toolkit combo's
own elision tooltip, which mirrors the current item's text), so the honest remainder was 20 of 20, and the tab total
is 22 of 22 after the fix.

The mapping below is the guard the task asked for: each page names every tooltip it carries and the English title it
must show, so a future page that adds a tooltip in `build()` (or renames one) fails here with the widget named,
instead of silently staying English. The count is explicit for the same reason.

Runs offscreen only: opening a tooltip on a real pointer and switching while it is open is `LIVE-PROOF WANTED` in
`DONE.md`.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

_HERE = Path(__file__).resolve()

#: The catalogue-document tooltip on each settings page, by the widget's object name, with the English title it
#: carries. 4 (Output Settings) + 7 (Render Settings) + 2 (RVE Settings, incl. the pixel-format
#: depth-warning switch) + 5 (Advanced) on the settings page, 5 (Encoder Options) on the process
#: page = 23 documents; plus the two plain-text tooltips asserted below = 25.
CATALOGUE_TOOLTIPS = {
    "outputSettings": {
        "scene_change_detection_enabled": "Scene Change Detection Enabled:",
        "scene_change_detection_method": "Scene Change Detection Method",
        "scene_change_detection_threshold": "Scene Change Detection Threshold",
        "auto_border_cropping": "Auto Border Cropping:",
    },
    "renderSettings": {
        "precision": "Inference Precision:",
        "auto_hdr_mode": "Auto HDR Mode",
        "dynamic_tensorrt_engine": "Dynamic TensorRT Engine:",
        "preflight": "TensorRT Engine Prebuild:",
        "uhd_mode": "Saves VRAM and speeds up inference",
        "ncnn_gpu_id": "NCNN GPU Device -",
        "pytorch_gpu_id": "PyTorch GPU Device -",
    },
    "rveSettings": {
        "discord_rich_presence": "Show REAL Video Enhancer in discord.",
        "pixel_format_depth_warning": "Pixel Format Depth Warning:",
    },
    "encoderOptions": {
        "encoder": "Encoder:",
        "video_encoder_speed": "Encoder Speed:",
        "video_container": "Video Container",
        "video_pixel_format": "Pixel Format",
        "video_tune": "Video Tune:",
    },
    "advancedSettings": {
        "benchmarkModeCheckBox": "Perform processing without outputting a new video.",
        "tilingCheckBox": "Split up processing upscaled frames into chunks.",
        "dynamicScaledOpticalFlowCheckBox": "Scales optical flow based on the difference between frames.",
        "ensembleCheckBox": "Averages forward and backward optical-flow estimates; can produce better results.",
        "gpuYieldComboBox": "Pause after each frame for this share of its processing time",
    },
}

#: Every tooltip this file expects on the five pages, including the two plain-text ones.
EXPECTED_TOTAL = 25


@pytest.fixture()
def language(qapp):
    """The real i18n module, configured in English, restored to the language it found afterwards."""
    from src.ui.text import i18n

    before = i18n.current_language()
    i18n.configure_i18n("en")
    yield i18n
    i18n.emit_language_changed(before)


def _build_shell(qapp):
    """The real shell in a bare `QMainWindow`, `resources_rc` stubbed (offscreen, no icons)."""
    if "resources_rc" not in sys.modules:
        sys.modules["resources_rc"] = types.ModuleType("resources_rc")
    from PySide6.QtWidgets import QMainWindow

    from src.ui.theme import toolkit_boot
    from src.ui.theme import toolkit_theme
    from src.ui.shell.window import MainWindowShell

    toolkit_boot.ensure()
    toolkit_theme.install(qapp)
    window = QMainWindow()
    shell = MainWindowShell()
    shell.build(window)
    return shell, window


def _pages(shell):
    """The five page objects (the builders, captured by identity) and their widget roots."""
    proc = shell.procPage_page
    settings = shell.settingsPage_page
    builders = {
        "outputSettings": settings.output_settings_page,
        "renderSettings": settings.render_settings_page,
        "rveSettings": settings.rve_settings_page,
        "encoderOptions": proc.encoder_options_page,
        "advancedSettings": settings.advancedSettings_page,
    }
    roots = {
        "outputSettings": settings.outputSettings,
        "renderSettings": settings.renderSettings,
        "rveSettings": settings.rveSettings,
        "encoderOptions": proc.encoderOptions,
        "advancedSettings": settings.advancedSettings,
    }
    return builders, roots


def _catalogue_tooltips(roots):
    """Every `i18n.tooltip(...)` document under the roots, as `{page: {objectName: text}}`."""
    from PySide6.QtWidgets import QWidget

    found: dict[str, dict[str, str]] = {}
    for page, root in roots.items():
        documents = {}
        for widget in root.findChildren(QWidget):
            text = widget.toolTip()
            # `src/ui/text/i18n.py::tooltip` is the one builder of these documents; the fixed prologue is its shape.
            if text.startswith("<html><head/><body>"):
                documents[widget.objectName()] = text
        found[page] = documents
    return found


def test_every_catalogue_tooltip_on_the_settings_tabs_follows_the_switch(language, qapp):
    """Build in English, switch to `ru`, and read the real widgets - no restart, no rebuild."""
    shell, window = _build_shell(qapp)
    try:
        builders, roots = _pages(shell)
        before = _catalogue_tooltips(roots)

        # The measured shape, page by page: a page that adds a tooltip in `build()` or renames a widget fails here
        # with the page and the widget named, rather than passing while one row stays in the old language.
        assert {page: sorted(documents) for page, documents in before.items()} == {
            page: sorted(expected) for page, expected in CATALOGUE_TOOLTIPS.items()
        }
        assert sum(len(documents) for documents in before.values()) == 23, (
            "expected 23 catalogue-document tooltips on the five settings pages")
        for page, expected in CATALOGUE_TOOLTIPS.items():
            for name, english in expected.items():
                assert english in before[page][name], (
                    f"{page}.{name} does not carry its English source in the tooltip: {before[page][name]!r}")

        language.emit_language_changed("ru")

        after = _catalogue_tooltips(roots)
        unchanged = [
            f"{page}.{name}"
            for page, documents in before.items()
            for name, text in documents.items()
            if after[page].get(name) == text
        ]
        assert not unchanged, (
            "these tooltips kept the language the page was built in - move their `setToolTip(i18n.tooltip(...))` "
            f"call from build() into retranslate(): {unchanged}")
        # A sample in the target language, so a table edit that blanks an entry cannot pass as "changed".
        assert "Определение смены сцен:" in after["outputSettings"]["scene_change_detection_enabled"]
        assert "Формат пикселей" in after["encoderOptions"]["video_pixel_format"]

        # The seam repaints the live pages; a switch that rebuilt them would hand the user new widget identities.
        builders_after, roots_after = _pages(shell)
        assert builders_after == builders and roots_after == roots, (
            "the switch must repaint the live pages, not rebuild them")

        language.emit_language_changed("en")
        restored = _catalogue_tooltips(roots)
        assert restored == before, "switching back must restate the English source, byte for byte"
    finally:
        language.emit_language_changed("en")
        window.close()


def test_the_plain_text_tooltips_on_the_settings_tabs_follow_the_switch(language, qapp):
    """The two tooltips that are not `i18n.tooltip(...)` documents; together with the 22 above that is 24."""
    from PySide6.QtWidgets import QWidget

    shell, window = _build_shell(qapp)
    try:
        builders, roots = _pages(shell)
        command_field = roots["encoderOptions"].findChild(QWidget, "EncoderCommand")
        assert command_field is not None, "EncoderOptionsPage no longer names its command field `EncoderCommand`"
        quality = builders["encoderOptions"].video_quality

        english_command = command_field.toolTip()
        english_quality = quality.toolTip()
        assert english_command.startswith("Encoder command: ")
        # The toolkit combo shows its current item's text as a tooltip when the field elides it; that text is a
        # catalogue value (`Lossless`).
        assert english_quality == "Lossless"

        language.emit_language_changed("ru")

        assert command_field.toolTip() != english_command
        assert "Команда кодека" in command_field.toolTip()
        assert quality.toolTip() == "Без потерь"
        assert english_command not in command_field.toolTip()

        documents = _catalogue_tooltips(roots)
        # 22 catalogue documents (the test above) + these two = the 24 tooltips measured on the settings tabs.
        assert sum(len(page) for page in documents.values()) + 2 == EXPECTED_TOTAL
    finally:
        language.emit_language_changed("en")
        window.close()


def test_a_gpu_row_keeps_its_reason_across_a_switch(language, qapp):
    """The GPU-id tooltip is state, not a fixed document: the switch re-words it without replacing the reason.

    `apply_gpu_counts` writes a different line for 0 / 1 / 2+ devices. `retranslate()` remembers the counts, so after
    a switch the row still says "no GPU was detected" (in Russian), not the generic "sets what GPU is used".
    """
    shell, window = _build_shell(qapp)
    try:
        builders, _roots = _pages(shell)
        page = builders["renderSettings"]
        page.apply_gpu_counts(ncnn_gpu_count=0, pytorch_gpu_count=1)
        assert "no GPU" in page.ncnn_gpu_id.toolTip()
        assert "one GPU" in page.pytorch_gpu_id.toolTip()

        language.emit_language_changed("ru")

        ncnn = page.ncnn_gpu_id.toolTip()
        pytorch = page.pytorch_gpu_id.toolTip()
        assert "GPU NCNN —" in ncnn and "GPU PyTorch —" in pytorch
        assert "Этот бэкенд не сообщает о GPU" in ncnn, (
            "the reason line must survive the switch (it is state, not a label)")
        assert "Этот бэкенд сообщает об одном GPU (индекс 0)" in pytorch
        # The labels carry the same document once the glue has reported counts.
        assert page.label_45.toolTip() == ncnn
        assert page.label_43.toolTip() == pytorch
    finally:
        language.emit_language_changed("en")
        window.close()


def test_the_preflight_tooltip_states_stack_availability_fallback_and_pin(language, qapp):
    """Availability is page state (like the GPU counts), and it follows the language switch."""
    shell, window = _build_shell(qapp)
    try:
        builders, _roots = _pages(shell)
        page = builders["renderSettings"]

        page.apply_tensorrt_flavors(available_flavors=("rtx",))
        english = page.preflight.toolTip()
        assert "TensorRT Engine Prebuild:" in english
        assert "Only TensorRT-RTX is installed" in english
        assert "Best (standard TensorRT) falls back to TensorRT-RTX" in english

        language.emit_language_changed("ru")
        russian = page.preflight.toolTip()
        assert "Предварительная сборка движка TensorRT:" in russian
        assert "Установлен только TensorRT-RTX" in russian
        assert "переключается на TensorRT-RTX" in russian

        page.apply_tensorrt_flavors(available_flavors=("standard", "rtx"), pinned_flavor="standard")
        pinned = page.preflight.toolTip()
        assert "RVE_TRT_FLAVOR=standard закреплён" in pinned

        page.apply_tensorrt_flavors(available_flavors=())
        none = page.preflight.toolTip()
        assert "Ни один стек TensorRT ещё не установлен" in none
    finally:
        language.emit_language_changed("en")
        window.close()
