"""Wave O surface tests: encoder options, render/general settings, SettingsTab tooltips, preview bars.

Every test builds the real widget/page offscreen, switches the real language through the toolkit signal and
checks the rendered words, the restored English and widget/data identity. No GPU, no window, no network.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

_ROOT = str(Path(__file__).resolve().parents[2])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
for _name, _attrs in (("cpuinfo", {"get_cpu_info": lambda *a, **k: {}}),
                      ("pypresence", {"Presence": object})):
    try:  # pragma: no cover - branch depends on interpreter
        __import__(_name)
    except ModuleNotFoundError:  # pragma: no cover
        _module = types.ModuleType(_name)
        for _attr, _value in _attrs.items():
            setattr(_module, _attr, _value)
        sys.modules[_name] = _module
if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")

from PySide6.QtGui import QColor, QImage  # noqa: E402
from PySide6.QtWidgets import QApplication, QWidget  # noqa: E402

from src.ui.text import i18n  # noqa: E402

_ROOTS: list[object] = []


def _settle(app: QApplication | None = None, rounds: int = 5) -> None:
    app = app or QApplication.instance()
    if app is not None:
        for _ in range(rounds):
            app.processEvents()


@pytest.fixture(autouse=True)
def _scale(qapp):
    from sli_ui_toolkit.managers import UiScale

    scale = UiScale.get_instance()
    before = scale.factor()
    scale.set_factor(1.0)
    try:
        yield scale
    finally:
        scale.set_factor(before)


@pytest.fixture()
def language(qapp):
    """The real i18n module configured in English, restored to the language it found afterwards."""
    from src.ui.theme import toolkit_boot, toolkit_theme

    before = i18n.current_language()
    toolkit_boot.ensure()
    toolkit_theme.install(qapp)
    i18n.configure_i18n("en")
    try:
        yield i18n
    finally:
        i18n.emit_language_changed(before)
        i18n.configure_i18n(before)


# --- encoder options: speed/tune labels, data and tooltip notes ------------------------------------------------


def _encoder_page(qapp):
    from src.ui.pages.encoder_options import EncoderOptionsPage

    page = EncoderOptionsPage()
    root = page.build()
    i18n.install(root)
    _ROOTS.append((page, root))
    return page


def _select_encoder(page, codec: str) -> None:
    combo = page.encoder
    index = combo.findData(codec)
    assert index >= 0, f"encoder {codec!r} is missing from {[combo.itemData(i) for i in range(combo.count())]}"
    combo.setCurrentIndex(index)


def _combo_rows(combo) -> list[tuple[str, object]]:
    return [(combo.itemText(i), combo.itemData(i)) for i in range(combo.count())]


def _button_text(button) -> str:
    """The toolkit Button's current caption (it paints it, so `_text` is the read)."""
    return str(getattr(button, "_text", "") or "")


def test_encoder_speed_and_tune_labels_and_notes_follow_the_switch(language, qapp):
    from src.models import VideoEncoderCatalog as catalog
    from src.ui.pages.encoder_options import populate_video_encoder_speed, populate_video_tune

    page = _encoder_page(qapp)
    _select_encoder(page, "libx264")
    page.populate_video_encoder_speed("medium")
    page.populate_video_tune("film")
    _settle(qapp)

    speed = page.video_encoder_speed
    tune = page.video_tune
    speed_id, tune_id = id(speed), id(tune)
    speed_before = _combo_rows(speed)
    tune_before = _combo_rows(tune)
    assert speed.currentData() == "medium"
    assert tune.currentData() == "film"
    assert [value for _label, value in speed_before] == list(catalog.spec("libx264").rungs)
    assert [value for _label, value in tune_before] == ["", "film", "animation", "grain", "stillimage",
                                                         "psnr", "ssim", "fastdecode", "zerolatency"]
    assert ("medium", "medium") in speed_before and ("ultrafast", "ultrafast") in speed_before
    assert ("film", "film") in tune_before and ("default", "") in tune_before

    language.emit_language_changed("ru")
    _settle(qapp)

    assert id(speed) == speed_id and id(tune) == tune_id, "a language switch rebuilt the controls"
    speed_after = _combo_rows(speed)
    tune_after = _combo_rows(tune)
    assert [value for _label, value in speed_after] == [value for _label, value in speed_before]
    assert [value for _label, value in tune_after] == [value for _label, value in tune_before]
    assert speed.currentData() == "medium"
    assert tune.currentData() == "film"
    assert tune_after[0] == ("по умолчанию", "")
    assert ("кино", "film") in tune_after
    labels_by_value = {value: label for label, value in speed_after}
    assert labels_by_value["ultrafast"] == "предельно быстрая"
    assert labels_by_value["medium"] == "средняя"
    assert labels_by_value["veryslow"] == "очень медленная"
    assert "Скорость кодека:" in speed.toolTip()
    assert "Параметр tune:" in tune.toolTip()

    # Codec-specific notes are translated too (no speed, VP9 -cpu-used, no tune).
    _select_encoder(page, "prores")
    populate_video_encoder_speed(speed, page.encoder, "medium")
    populate_video_tune(tune, page.encoder, None)
    assert speed.isEnabled() is False and tune.isEnabled() is False
    assert "Этот кодировщик не имеет управления скоростью" in speed.toolTip()
    assert "This encoder has no speed control" not in speed.toolTip()
    assert "Этот кодировщик не имеет параметра tune" in tune.toolTip()
    assert "This encoder has no tune option" not in tune.toolTip()

    _select_encoder(page, "vp9")
    populate_video_encoder_speed(speed, page.encoder, "8")
    populate_video_tune(tune, page.encoder, "screen")
    vp9_speed = _combo_rows(speed)
    vp9_tune = _combo_rows(tune)
    assert "У libvpx-vp9 нет -preset" in speed.toolTip() and "-cpu-used" in speed.toolTip()
    assert [value for _label, value in vp9_speed] == [str(value) for value in range(8, -1, -1)]
    assert vp9_tune[0] == ("по умолчанию", "")
    assert [value for _label, value in vp9_tune] == ["", "default", "screen", "film"]
    assert ("экран", "screen") in vp9_tune

    language.emit_language_changed("en")
    _settle(qapp)
    assert [label for label, _value in _combo_rows(tune)] == ["default", "default", "screen", "film"]
    assert id(speed) == speed_id and id(tune) == tune_id


# --- render settings: GPU ID tooltip templates ---------------------------------------------------------------


def test_gpu_tooltip_template_lines_translate_and_keep_their_reason(language, qapp):
    from src.ui.pages.render_settings import RenderSettingsPage

    page = RenderSettingsPage()
    root = page.build()
    i18n.install(root)
    _ROOTS.append((page, root))
    _settle(qapp)

    page.apply_gpu_counts(ncnn_gpu_count=0, pytorch_gpu_count=1)
    ncnn_en = page.ncnn_gpu_id.toolTip()
    torch_en = page.pytorch_gpu_id.toolTip()
    assert "NCNN GPU ID -" in ncnn_en and "no GPU" in ncnn_en
    assert "PyTorch GPU ID -" in torch_en and "one GPU" in torch_en

    language.emit_language_changed("ru")
    _settle(qapp)
    ncnn_ru = page.ncnn_gpu_id.toolTip()
    torch_ru = page.pytorch_gpu_id.toolTip()
    assert "GPU NCNN —" in ncnn_ru
    assert "Этот бэкенд не сообщает о GPU: NCNN не обнаружен" in ncnn_ru
    assert "GPU PyTorch —" in torch_ru
    assert "Этот бэкенд сообщает об одном GPU (id 0)" in torch_ru
    assert "NCNN GPU ID -" not in ncnn_ru and "no GPU" not in ncnn_ru
    assert page.label_45.toolTip() == ncnn_ru
    assert page.label_43.toolTip() == torch_ru

    page.apply_gpu_counts(ncnn_gpu_count=2, pytorch_gpu_count=3)
    assert "Задаёт GPU для NCNN" in page.ncnn_gpu_id.toolTip()
    assert "Задаёт GPU для PyTorch" in page.pytorch_gpu_id.toolTip()
    language.emit_language_changed("en")
    _settle(qapp)
    assert "Sets what GPU is used for NCNN" in page.ncnn_gpu_id.toolTip()
    assert "NCNN GPU ID -" in page.ncnn_gpu_id.toolTip()


# --- SettingsTab: quality preset and reuse tooltips -----------------------------------------------------------


@pytest.fixture()
def settings_glue(language, qapp, tmp_path, monkeypatch):
    from sli_ui_toolkit.managers import UiScale

    from src.ui.pages.download_page import DownloadPagePage
    from src.ui.pages.encoder_options import EncoderOptionsPage
    from src.ui.pages.general_settings import GeneralSettingsPage
    from src.ui.pages.settings_page import SettingsPagePage
    from src.core.settings_store import Settings
    import src.system.gpu_detect as GPUDetect

    monkeypatch.setattr(GPUDetect, "int8_body_available", lambda: (True, "the test card runs int8"))

    UiScale.get_instance().set_factor(1.0)
    general = GeneralSettingsPage()
    root = general.build()
    i18n.install(root)
    _ROOTS.append(root)
    settings_page = SettingsPagePage()
    _ROOTS.append(settings_page.build())
    encoder = EncoderOptionsPage()
    _ROOTS.append(encoder.build())
    download = DownloadPagePage()
    _ROOTS.append(download.build())
    handles = types.SimpleNamespace(
        general=general._handles,
        settings=settings_page._handles,
        output=settings_page.output_settings_page._handles,
        render_settings=settings_page.render_settings_page._handles,
        app_settings=settings_page.rve_settings_page._handles,
        advanced=settings_page.advancedSettings_page._handles,
        encoder=encoder._handles,
        download=download._handles,
    )
    store = Settings(settings_file=str(tmp_path / "settings.txt"), default_output_folder="/fixed/Videos")

    class _FakeWindow:
        def __init__(self):
            self.page_handles = handles
            self.settings = store
            self.shell = types.SimpleNamespace(
                settingsPage_page=settings_page,
                procPage_page=types.SimpleNamespace(generalSettings_page=general),
            )

        def updateVideoGUIText(self):
            self.settings.readSettings()

        def switchToSettingsPage(self):
            pass

    from src.ui.tabs.SettingsTab import SettingsTab

    window = _FakeWindow()
    tab = SettingsTab(window, halfPrecisionSupport=True, pytorch_gpu_count=1, ncnn_gpu_count=1)
    return tab, window, general


def test_settings_tooltips_translate_and_refresh_in_place(language, qapp, settings_glue):
    from src.ui.tabs import SettingsTab as settings_tab_module

    tab, window, general = settings_glue
    reuse = general.reuseMode
    quality = general.qualityPresetComboBox
    widget_ids = (id(reuse), id(quality))

    assert "Frame Reuse:" in reuse.toolTip()
    assert "Reuses the previous upscaled frame" in reuse.toolTip()
    assert "Reuse cel compares the drawing" in reuse.toolTip()
    assert "Auto chooses between Reuse and Reuse cel" in reuse.toolTip()
    assert "1.9" not in reuse.toolTip()
    assert [reuse.itemText(i) for i in range(reuse.count())] == [
        "Off", "Reuse", "Reuse cel", "Auto (calibrate)"]
    assert "Speed or fidelity." in quality.toolTip()

    # Card unavailable: the Triton extra is part of the translated tooltip document.
    window._int8_card_availability = (False, "Triton missing in backend")
    settings_tab_module.apply_quality_preset_applicability(window, window.settings)
    assert "Not offered: the Fast preset needs Triton" in quality.toolTip()

    language.emit_language_changed("ru")
    _settle(qapp)
    assert (id(reuse), id(quality)) == widget_ids, "language pass rebuilt the settings rows"
    assert "Переиспользование кадров:" in reuse.toolTip()
    assert "Reuses the previous upscaled frame" not in reuse.toolTip()
    assert "Переиспользует предыдущий увеличенный кадр" in reuse.toolTip()
    assert "«По целлу» сравнивает рисунок" in reuse.toolTip()
    assert "Reuse cel compares" not in reuse.toolTip()
    assert "«Авто» выбирает между" in reuse.toolTip()
    assert "1,9" not in reuse.toolTip()
    assert [reuse.itemText(i) for i in range(reuse.count())] == [
        "Выкл", "Переиспользование", "По целлу", "Авто (калибровка)"]
    assert "Скорость или точность." in quality.toolTip()
    assert "Лучшее качество: полная точность" in quality.toolTip()
    assert "Не предлагается: для быстрого пресета нужен Triton" in quality.toolTip()
    assert "Not offered" not in quality.toolTip()

    # The same state re-issued keeps the tooltip byte-identical (no churn).
    settings_tab_module.apply_quality_preset_applicability(window, window.settings)
    assert "Не предлагается: для быстрого пресета нужен Triton" in quality.toolTip()

    # Non-Triton card reason branch.
    window._int8_card_availability = (False, "AMD GPU lacks int8 tensor cores")
    settings_tab_module.apply_quality_preset_applicability(window, window.settings)
    assert "Не предлагается на этой карте:" in quality.toolTip()
    assert "нужна видеокарта NVIDIA" in quality.toolTip()

    # Card available but context-unavailable branch uses the template and keeps the reason.
    window._int8_card_availability = (True, "card ok")
    backend = general.backendComboBox
    backend.clear()
    backend.addItem("ncnn (vulkan)")
    available, reason = settings_tab_module.apply_quality_preset_applicability(window, window.settings)
    assert available is False
    assert "Не предлагается: " in quality.toolTip() and reason in quality.toolTip()

    language.emit_language_changed("en")
    _settle(qapp)
    assert "Frame Reuse:" in reuse.toolTip()
    assert "Reuse cel compares the drawing" in reuse.toolTip()
    assert [reuse.itemText(i) for i in range(reuse.count())] == [
        "Off", "Reuse", "Reuse cel", "Auto (calibrate)"]
    assert "Speed or fidelity." in quality.toolTip()
    assert "Not offered: " in quality.toolTip()


# --- General settings: queue pin tooltip and the cross-wave model seam ---------------------------------------


def test_general_settings_queue_tooltip_and_retranslate_models_hook(language, qapp):
    from src.ui.pages.general_settings import INFO_QUEUE_PIN_TOOLTIP_KEY, GeneralSettingsPage

    page = GeneralSettingsPage()
    root = page.build()
    i18n.install(root)
    _ROOTS.append((page, root))
    _settle(qapp)

    assert "Open the Render Queue tab" in page.infoQueuePin.toolTip()
    calls: list[bool] = []
    page._retranslate_models = lambda: calls.append(True)

    language.emit_language_changed("ru")
    _settle(qapp)
    assert "Открыть вкладку очереди рендера" in page.infoQueuePin.toolTip()
    assert "Open the Render Queue tab" not in page.infoQueuePin.toolTip()
    assert calls, "general_settings.retranslate did not invoke the _retranslate_models hook"

    calls.clear()
    language.emit_language_changed("en")
    _settle(qapp)
    assert calls, "the hook must fire on the return switch too"
    assert "Open the Render Queue tab" in page.infoQueuePin.toolTip()
    assert language.translate(INFO_QUEUE_PIN_TOOLTIP_KEY, "ru") == "Открыть вкладку очереди рендера"
    assert not hasattr(i18n, "TRANSLATIONS")


# --- Preview actions / controls / timeline -------------------------------------------------------------------


def _controls(qapp):
    from src.preview.widgets.controls import PreviewControls
    from src.preview.state import PreviewPhase, PreviewState

    pane = QWidget()
    pane.resize(900, 700)
    pane.show()
    controls = PreviewControls(pane, pane=pane)
    controls.set_state(PreviewState(
        phase=PreviewPhase.READY, duration=20.0, produced=10.0, playhead=4.0,
        has_pair=True, picture=True, zoom_fit=True,
    ))
    _settle(qapp)
    _ROOTS.append((pane, controls))
    return pane, controls


def test_preview_action_labels_descriptions_and_tooltips_refresh_in_place(language, qapp):
    from src.preview.widgets.controls import (
        CONTROL_DESCRIPTION,
        CONTROL_DESCRIPTION_KEY,
        OVERFLOW_DESCRIPTION,
        OVERFLOW_DESCRIPTION_KEY,
        OVERFLOW_TOOLTIP_PACK_KEY,
        PANE_DESCRIPTION,
        PANE_DESCRIPTION_KEY,
    )
    from src.preview.widgets.timeline import SCRUBBER_DESCRIPTION, SCRUBBER_DESCRIPTION_KEY

    pane, controls = _controls(qapp)
    fit = controls.button("zoom_fit")
    one = controls.button("zoom_one")
    play = controls.button("play")
    sbs = controls.button("mode_sbs")
    overflow = controls.overflow_button
    timeline = controls.timeline
    fit_id, play_id, overflow_id, timeline_id = id(fit), id(play), id(overflow), id(timeline)
    assert _button_text(fit) == "Fit"
    assert fit.toolTip() == "Fit the picture to the pane (0)"
    assert _button_text(one) == "1:1"
    assert play.toolTip() == "Play / pause"
    assert sbs.toolTip() == "Side by side: source | result (2)"
    assert fit.isChecked() is True
    assert overflow.toolTip() == "More preview tools"
    assert i18n.translate(CONTROL_DESCRIPTION_KEY, "en") == CONTROL_DESCRIPTION
    assert i18n.translate(OVERFLOW_DESCRIPTION_KEY, "en") == OVERFLOW_DESCRIPTION
    assert i18n.translate(PANE_DESCRIPTION_KEY, "en") == PANE_DESCRIPTION
    assert i18n.translate(SCRUBBER_DESCRIPTION_KEY, "en") == SCRUBBER_DESCRIPTION
    assert controls.button("zoom_in").accessibleDescription() == i18n.translate(CONTROL_DESCRIPTION_KEY, "en")
    assert overflow.accessibleDescription() == i18n.translate(OVERFLOW_DESCRIPTION_KEY, "en")
    assert pane.accessibleDescription() == i18n.translate(PANE_DESCRIPTION_KEY, "en")
    assert timeline.accessibleDescription() == i18n.translate(SCRUBBER_DESCRIPTION_KEY, "en")

    language.emit_language_changed("ru")
    _settle(qapp)
    assert (id(controls.button("zoom_fit")), id(controls.button("play")),
            id(controls.overflow_button), id(controls.timeline)) == (fit_id, play_id, overflow_id, timeline_id)
    assert _button_text(fit) == "Вписать"
    assert fit.toolTip() == "Вписать изображение в панель (0)"
    assert _button_text(one) == "1:1", "the ratio stays the ratio (not a catalogue key)"
    assert play.toolTip() == "Воспроизведение / пауза"
    assert sbs.toolTip() == "Рядом: исходник | результат (2)"
    assert fit.isChecked() is True, "the language pass reset the button's state"
    assert overflow.toolTip() == i18n.translate(OVERFLOW_TOOLTIP_PACK_KEY, "ru")
    assert controls.button("zoom_in").accessibleDescription() == i18n.translate(CONTROL_DESCRIPTION_KEY, "ru")
    assert overflow.accessibleDescription() == i18n.translate(OVERFLOW_DESCRIPTION_KEY, "ru")
    assert pane.accessibleDescription() == i18n.translate(PANE_DESCRIPTION_KEY, "ru")
    assert timeline.accessibleDescription() == i18n.translate(SCRUBBER_DESCRIPTION_KEY, "ru")

    language.emit_language_changed("en")
    _settle(qapp)
    assert _button_text(fit) == "Fit"
    assert fit.toolTip() == "Fit the picture to the pane (0)"
    assert play.toolTip() == "Play / pause"
    assert overflow.toolTip() == "More preview tools"
    assert timeline.accessibleDescription() == i18n.translate(SCRUBBER_DESCRIPTION_KEY, "en")
    assert pane.accessibleDescription() == i18n.translate(PANE_DESCRIPTION_KEY, "en")


def test_preview_unprocessed_and_failed_notes_follow_the_switch(language, qapp):
    from src.preview.widgets.controls import (
        FAILED_NOTE,
        FAILED_NOTE_KEY,
        UNPROCESSED_NOTE,
        UNPROCESSED_NOTE_KEY,
    )
    from src.preview.state import PreviewPhase, PreviewState

    _pane, controls = _controls(qapp)
    unfinished = PreviewState(phase=PreviewPhase.READY, duration=20.0, produced=0.0, playhead=0.0)
    failed = PreviewState(phase=PreviewPhase.READY, duration=20.0, produced=0.0, playhead=0.0, failed=True)
    controls.set_state(unfinished)
    assert controls.unprocessed_text.text() == UNPROCESSED_NOTE

    language.emit_language_changed("ru")
    _settle(qapp)
    assert controls.unprocessed_text.text() == i18n.translate(UNPROCESSED_NOTE_KEY, "ru")
    assert controls.unprocessed_text.text() != UNPROCESSED_NOTE
    controls.set_state(failed)
    assert controls.unprocessed_text.text() == i18n.translate(FAILED_NOTE_KEY, "ru")
    assert controls.unprocessed_note.isVisibleTo(controls)

    language.emit_language_changed("en")
    _settle(qapp)
    assert controls.unprocessed_text.text() == FAILED_NOTE
    controls.set_state(unfinished)
    assert controls.unprocessed_text.text() == UNPROCESSED_NOTE


# --- Video preview: the ORIGINAL badge ------------------------------------------------------------------------


def test_original_badge_updates_on_language_switch(language, qapp):
    from src.preview.widgets.video_preview import VideoPreviewSurface

    pane = VideoPreviewSurface()
    pane.resize(320, 240)
    _ROOTS.append(pane)
    pane._original = QImage(8, 8, QImage.Format.Format_RGBA8888)
    pane._original.fill(QColor("#204060"))
    pane._showing_original = True
    pane._shown_time = 1.25
    pane._update_original_badge(1.25)
    badge = pane._original_badge
    assert badge.isHidden() is False
    assert badge.text() == "ORIGINAL"

    language.emit_language_changed("ru")
    _settle(qapp)
    assert pane._original_badge is badge, "the language pass rebuilt the badge"
    assert badge.isHidden() is False
    assert badge.text() == i18n.translate("ui.preview.badge.original", "ru")
    assert "ORIGINAL" not in badge.text()

    language.emit_language_changed("en")
    _settle(qapp)
    assert badge.text() == "ORIGINAL"

    # A hidden badge stays hidden across the switch (no plate without a held source).
    pane._showing_original = False
    pane._update_original_badge()
    assert badge.isHidden() is True
    language.emit_language_changed("ru")
    assert badge.isHidden() is True
    language.emit_language_changed("en")
    assert badge.isHidden() is True


def test_reuse_mode_row_has_label_left_of_combo_and_translates(language, qapp, settings_glue):
    """The upscale card's reuse selector carries a left label naming frame reuse, following the language."""
    _tab, _window, general = settings_glue
    label = general.reuseModeLabel
    layout = general.reuseModeRowLayout
    assert label.text() == "Frame Reuse"
    assert layout.indexOf(label) < layout.indexOf(general.reuseMode), (
        "the reuse selector label must sit to the left of its combo box")
    assert layout.itemAt(layout.indexOf(label)).widget() is label

    language.emit_language_changed("ru")
    _settle(qapp)
    assert label.text() == "Переиспользование кадров"
    assert [general.reuseMode.itemText(i) for i in range(general.reuseMode.count())] == [
        "Выкл", "Переиспользование", "По целлу", "Авто (калибровка)"]

    language.emit_language_changed("en")
    _settle(qapp)
    assert label.text() == "Frame Reuse"
