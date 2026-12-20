"""The speed row offers the selected encoder's real ladder, and the value it stores is one that encoder can run.

The defect this file pins (measured 2026-12-08): `encoderOptions.retranslate` wrote ONE fixed five-item list
(`fastest`, `fast`, `medium`, `slow`, `placebo`) into `video_encoder_speed` for every codec, and nothing
repopulated it on `encoder.currentIndexChanged`. The row therefore named presets the selected encoder does
not have and hid the ones it does: on NVENC it showed `placebo` where the option is `-preset p7`, on SVT-AV1
it showed `medium` where the option is an integer, and on libvpx-vp9 it offered a `-preset` that encoder
does not define (measured on the bundled ffmpeg: `-preset nonsense` exits 0 because the flag is ignored).

`src/VideoEncoderCatalog.py` (committed c8ae8f0b) is the one table. This file reads the row through the
real settings glue, so a row populated apart from the table, a codec switch that keeps a value the codec
cannot run, or a rebuild that writes once per item fails here instead of in a user's settings file.

Runs offscreen only: a live window is `LIVE-PROOF WANTED` in `DONE.md`, never claimed as tested.
"""

from __future__ import annotations

import sys
import types

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

from PySide6.QtWidgets import QApplication  # noqa: E402

if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")

from src.models import VideoEncoderCatalog as catalog  # noqa: E402

#: The encoders the row offers when no applicability predicate is set (the test glue
#: sets none), in catalog order.
ENCODERS = (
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
)

X264_RUNGS = (
    "ultrafast", "superfast", "veryfast", "faster", "fast",
    "medium", "slow", "slower", "veryslow", "placebo",
)
NVENC_RUNGS = ("p1", "p2", "p3", "p4", "p5", "p6", "p7")
SVT_AV1_RUNGS = tuple(str(value) for value in range(13, -1, -1))
VP9_RUNGS = tuple(str(value) for value in range(8, -1, -1))
VAAPI_RUNGS = ("7", "6", "5", "4", "3", "2", "1")
QSV_RUNGS = ("veryfast", "faster", "fast", "medium", "slow", "slower", "veryslow")
AMF_RUNGS = ("speed", "balanced", "quality", "high_quality")

LADDERS = {
    "libx264": X264_RUNGS,
    "libx265": X264_RUNGS,
    "vp9": VP9_RUNGS,
    "av1": SVT_AV1_RUNGS,
    "x264_nvenc": NVENC_RUNGS,
    "x265_nvenc": NVENC_RUNGS,
    "av1_nvenc": NVENC_RUNGS,
    "x264_vaapi": VAAPI_RUNGS,
    "x265_vaapi": VAAPI_RUNGS,
    "av1_vaapi": VAAPI_RUNGS,
    "h264_qsv": QSV_RUNGS,
    "hevc_qsv": QSV_RUNGS,
    "av1_qsv": QSV_RUNGS,
    "h264_amf": AMF_RUNGS,
    "hevc_amf": AMF_RUNGS,
    "av1_amf": AMF_RUNGS,
}
NO_SPEED = ("prores", "ffv1", "utvideo")

#: Page roots are windowless here; keeping them alive for the process keeps Qt's C++ side from outliving
#: its Python owner (the same reason `test_settings_three_answers.py` parks its roots).
_ROOTS: list[object] = []


def _settle(app: QApplication, turns: int = 4) -> None:
    for _ in range(turns):
        app.processEvents()


@pytest.fixture()
def glue(qapp, tmp_path, monkeypatch):
    """The real settings glue over the real pages, offscreen, with a windowless owner.

    The pages are the shipped ones; the fake window supplies exactly what `SettingsTab` reads from its
    parent (the handle surface, the one settings object, the pane refresh and the page switch), the same
    shape `test_settings_three_answers.py::_glue` builds.
    """
    from src.ui.text import i18n
    from src.ui.theme import toolkit_boot
    from src.ui.theme import toolkit_theme
    from sli_ui_toolkit.managers import UiScale
    from src.ui.pages.download_page import DownloadPagePage
    from src.ui.pages.general_settings import GeneralSettingsPage
    from src.ui.pages.settings_page import SettingsPagePage
    from src.ui.pages.encoder_options import EncoderOptionsPage
    from src.ui.settings.settings_store import Settings
    import src.ui.system.GPUDetect as GPUDetect

    # The card's int8 policy is not this file's subject; the real probe shells out to nvidia-smi / torch.
    monkeypatch.setattr(GPUDetect, "int8_body_available", lambda: (True, "the test card runs int8"))
    UiScale.get_instance().set_factor(1.0)
    toolkit_boot.ensure()
    toolkit_theme.install(qapp)
    i18n.configure_i18n("en")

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
    # `DownloadTab` (outside this cell) fills these two from the build list; the page builds them empty.
    handles.download.pytorch_version.addItems(["2.9.0", "2.8.0", "2.6.0"])
    handles.download.pytorch_backend.addItems(["CUDA", "ROCm", "xpu"])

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

    tab = SettingsTab(
        _FakeWindow(),
        halfPrecisionSupport=True,
        pytorch_gpu_count=1,
        ncnn_gpu_count=1,
    )
    try:
        yield types.SimpleNamespace(tab=tab, store=store, page=tab6, handles=handles)
    finally:
        i18n.configure_i18n("en")


def _select_encoder(glue, name: str) -> None:
    combo = glue.handles.encoder.encoder
    index = combo.findData(name)
    if index < 0:
        index = combo.findText(name)
    assert index >= 0, f"the encoder row does not offer {name!r}"
    combo.setCurrentIndex(index)
    _settle(QApplication.instance())


def _row(combo):
    """`[(visible label, stored token)]` for every item the speed combo carries."""
    return [(combo.itemText(i), combo.itemData(i)) for i in range(combo.count())]


def _speed_writes(writes, key: str = "video_encoder_speed"):
    return [entry for entry in writes if entry[0] == key]


def _spy_writes(monkeypatch, store):
    writes: list[tuple[str, str]] = []
    original = store.writeSetting

    def spy(setting, value, **options):
        writes.append((setting, value))
        return original(setting, value, **options)

    monkeypatch.setattr(store, "writeSetting", spy)
    return writes


def test_each_encoder_shows_its_own_ladder(glue):
    """NVENC exactly p1..p7, x26x the ten names, SVT-AV1 13..0, VP9 8..0, and the three intra-only codecs
    disabled with no preset to pick."""
    speed = glue.handles.encoder.video_encoder_speed

    for name in ENCODERS:
        _select_encoder(glue, name)
        rows = _row(speed)

        if name in NO_SPEED:
            assert catalog.has_speed(name) is False, name
            assert speed.isEnabled() is False, f"{name}: a codec with no speed option must disable its row"
            assert len(rows) == 1, f"{name} offers {len(rows)} speed entries: {rows}"
            assert rows[0][1] in ("", None), f"{name} carries a selectable preset: {rows}"
            continue

        assert speed.isEnabled() is True, f"{name}: the row is disabled although the codec has a speed option"
        expected = LADDERS[name]
        assert tuple(value for _label, value in rows) == expected, (
            f"{name} shows {[value for _label, value in rows]}, not its own ladder {list(expected)}")
        # The tooltip follows the codec: VP9's option is `-cpu-used`, not `-preset`.
        if name == "vp9":
            assert "-cpu-used" in speed.toolTip(), (
                f"the VP9 tooltip does not name the option that carries its speed: {speed.toolTip()!r}")

        # The selected value round-trips through the table: it is a token this codec accepts unchanged.
        chosen = speed.currentData()
        assert chosen in expected, f"{name} selected {chosen!r}, which is outside its ladder"
        assert catalog.coerce(name, chosen) == chosen, (
            f"{name} selected {chosen!r}, which `catalog.coerce` rewrites to "
            f"{catalog.coerce(name, chosen)!r}")


def test_switching_codec_coerces_the_stored_value_and_writes_it_once(glue, monkeypatch, tmp_path):
    """libx264/medium -> x265_nvenc selects p4, and the rebuild itself writes nothing: one value, one write."""
    handles = glue.handles
    speed = handles.encoder.video_encoder_speed
    _select_encoder(glue, "libx264")
    speed.setCurrentIndex(speed.findData("medium"))
    _settle(QApplication.instance())
    assert speed.currentData() == "medium"

    # The switch is a PENDING edit (the widget is the record): nothing is written until Apply writes the one token.
    # Both halves are asserted, because either alone is a lie - a write per rebuilt item and a write that never
    # reaches disk look the same from one side.
    writes = _spy_writes(monkeypatch, glue.store)
    _select_encoder(glue, "x265_nvenc")

    assert speed.currentData() == "p4", (
        f"after switching libx264/medium to x265_nvenc the row selects {speed.currentData()!r}, not the "
        f"coerced p4")
    speed_writes = _speed_writes(writes)
    assert speed_writes == [], f"the switch wrote {speed_writes} before Apply"
    assert glue.store.settings["video_encoder_speed"] == "medium", "a row handler reached the store's memory"
    settings_file = tmp_path / "settings.txt"
    assert "video_encoder_speed,p4" not in settings_file.read_text(encoding="utf-8"), (
        "a pending edit reached the file without Apply")
    glue.tab.applySettings()
    speed_writes = _speed_writes(writes)
    assert speed_writes == [("video_encoder_speed", "p4")], (
        f"Apply wrote {speed_writes}; exactly one speed write is expected, never one per rebuilt item")
    assert "video_encoder_speed,p4" in settings_file.read_text(encoding="utf-8"), (
        "Apply did not write the chosen token")


def test_a_codec_without_speed_never_stores_a_value_for_it(glue, monkeypatch, tmp_path):
    """prores has no speed option: the row is disabled, and neither the switch nor the row writes a value."""
    handles = glue.handles
    speed = handles.encoder.video_encoder_speed
    _select_encoder(glue, "libx264")
    speed.setCurrentIndex(speed.findData("slow"))
    _settle(QApplication.instance())
    glue.tab.applySettings()
    assert glue.store.settings["video_encoder_speed"] == "slow"

    writes = _spy_writes(monkeypatch, glue.store)
    _select_encoder(glue, "prores")

    assert speed.isEnabled() is False
    assert len(_row(speed)) == 1 and _row(speed)[0][1] in ("", None)
    assert _speed_writes(writes) == [], f"switching to prores wrote a speed: {_speed_writes(writes)}"
    glue.tab.applySettings()
    assert _speed_writes(writes) == [], f"Apply wrote a speed for a codec that has none: {_speed_writes(writes)}"
    assert glue.store.settings["video_encoder_speed"] == "slow", (
        "a codec without a speed control replaced a value another codec can still run")
    settings_file = tmp_path / "settings.txt"
    assert "video_encoder_speed,slow" in settings_file.read_text(encoding="utf-8"), (
        "the value another codec can still run did not survive Apply")


def test_retranslate_rebuilds_the_same_ladder_in_the_new_language(glue):
    """A language pass restates the rungs (translated labels) and keeps the user's current one."""
    from src.ui.text import i18n

    speed = glue.handles.encoder.video_encoder_speed
    _select_encoder(glue, "libx264")
    speed.setCurrentIndex(speed.findData("medium"))
    _settle(QApplication.instance())
    before = _row(speed)
    assert [value for _label, value in before] == list(X264_RUNGS)

    try:
        i18n.configure_i18n("ru")
        glue.page.retranslate("ru")
        _settle(QApplication.instance())
        after = _row(speed)

        assert [value for _label, value in after] == [value for _label, value in before], (
            "the language pass changed the stored tokens instead of only their labels")
        labels = [label for label, _value in after]
        assert "средняя" in labels, f"the translated label of `medium` is missing: {labels}"
        assert "placebo (самая медленная)" in labels, f"the translated label of `placebo` is missing: {labels}"
        assert speed.currentData() == "medium", "the language pass moved the user's rung"
    finally:
        i18n.configure_i18n("en")
        glue.page.retranslate("en")


def test_a_retranslate_with_nothing_to_say_leaves_an_open_list_open(glue):
    """The row is rebuilt from `retranslate`, and the toolkit fans that out while the list is OPEN.

    Measured 2026-12-08 on a live instance: showing the dropdown's overlay triggers the toolkit's late-cover
    pass, which reaches this page's `retranslate` in the same event cycle. A blind `clear()` there called
    `hideDropdown()` and the field darkened with no list ever appearing - on every open, for this row only.
    A rebuild that would produce the same items must therefore change nothing.
    """
    _select_encoder(glue, "x265_nvenc")
    speed = glue.handles.encoder.video_encoder_speed
    speed.showDropdown()
    _settle(QApplication.instance())
    assert speed._expanded is True, "the list did not open - the rest of this test would prove nothing"

    glue.page.retranslate("en")

    assert speed._expanded is True, "a retranslate closed the open list"
    # `isVisible()` needs a shown ancestor and these pages are windowless: the overlay's own show/hide state is
    # `isHidden()`, and a no-op rebuild must leave it shown. The live instance proves the painted card.
    assert speed._overlay is not None and speed._overlay.isHidden() is False, "the card was hidden by a no-op rebuild"
    assert [value for _label, value in _row(speed)] == ["p1", "p2", "p3", "p4", "p5", "p6", "p7"]
    speed.hideDropdown()


def test_inapplicable_encoders_are_not_offered(glue):
    """The row filters by machine applicability instead of carrying hint labels.

    Setup: an NVIDIA card below Ada (CC 8.0) plus an Intel render node - NVENC H.264/HEVC
    and VAAPI/QSV stay, AV1 NVENC (needs 8.9) and AMF (no AMD node) go.
    """
    encoder = glue.handles.encoder.encoder
    _select_encoder(glue, "x265_nvenc")

    glue.page.set_encoder_applicability(lambda name: catalog.encoder_applicable(
        name, compute_capability=(8, 0), vendors={"nvidia", "intel"}, platform="linux"))

    offered = [encoder.itemData(i) for i in range(encoder.count())]
    assert "x265_nvenc" in offered and "av1_nvenc" not in offered, offered
    assert "x264_vaapi" in offered and "h264_qsv" in offered, offered
    assert "h264_amf" not in offered, offered
    assert "libx264" in offered, "software encoders always stay"
    assert encoder.currentData() == "x265_nvenc", "filtering moved the user's selection"
    assert encoder.currentText() == "hevc_nvenc", "the row shows the ffmpeg name"

    glue.page.set_encoder_applicability(None)
    assert [encoder.itemText(i) for i in range(encoder.count())] == [
        spec.ffmpeg_name for spec in catalog.ENCODERS.values()]


def test_the_tune_row_follows_the_codec_and_reaches_the_command(glue):
    """Tune is a real per-codec knob: NVENC offers uhq, tuneless codecs disable the row.

    The chosen tune lands on the generated line (`-tune uhq`), and switching to a codec
    that cannot take it coerces it back to the default (no flag).
    """
    handles = glue.handles
    tune = handles.encoder.video_tune

    _select_encoder(glue, "x265_nvenc")
    _settle(QApplication.instance())
    assert tune.isEnabled() is True
    assert [tune.itemData(i) for i in range(tune.count())] == [
        "", "hq", "uhq", "ll", "ull", "lossless"]

    tune.setCurrentIndex(tune.findData("uhq"))
    _settle(QApplication.instance())
    assert "-tune uhq" in handles.encoder.EncoderCommand.text(), (
        handles.encoder.EncoderCommand.text())

    _select_encoder(glue, "prores")
    _settle(QApplication.instance())
    assert tune.isEnabled() is False, "a tuneless codec must not offer a tune knob"
    assert tune.currentData() == ""

    _select_encoder(glue, "libx264")
    _settle(QApplication.instance())
    assert tune.isEnabled() is True
    assert "grain" in [tune.itemData(i) for i in range(tune.count())]
    assert tune.currentData() == "", "uhq coerced to the default for a codec that has no uhq"


def test_the_tune_row_aligns_with_the_encoder_rows(glue):
    """The tune row is a bare layout in the same stack: its insets must match the wrapper rows'.

    Measured live 2026-12-13: with no stated margins the tune label sat flush left and its
    combo ended past the other rows' right edge, and the row sat tighter vertically.
    """
    from PySide6.QtCore import QPoint
    from PySide6.QtWidgets import QHBoxLayout, QWidget

    page = glue.page
    host = QWidget()
    layout = QHBoxLayout(host)
    layout.addWidget(page.encoderOptions)
    host.resize(900, 700)
    host.show()
    _settle(QApplication.instance(), turns=8)

    def global_x(widget):
        return widget.mapToGlobal(QPoint(0, 0)).x()

    def global_right(widget):
        return global_x(widget) + widget.width()

    assert global_x(page.encoderLabelTune) == global_x(page.encoderLabel), (
        "the tune label does not start where the other row labels start")
    assert global_right(page.video_tune) == global_right(page.encoder), (
        "the tune combo does not end where the other combos end")
    assert global_right(page.video_tune) == global_right(page.video_quality)
    host.hide()
    page.encoderOptions.setParent(None)
    host.deleteLater()


def test_settings_glue_passes_the_host_vendor_probe_to_the_encoder_row(monkeypatch):
    """The row's predicate must come from the host probe, not from a bare platform guess."""
    from types import SimpleNamespace
    from src.ui.tabs.SettingsTab import SettingsTab
    import src.ui.system.GPUDetect as GD

    seen = {}

    class _Page:
        def set_encoder_applicability(self, predicate):
            seen["predicate"] = predicate

    tab = object.__new__(SettingsTab)
    tab.parent = SimpleNamespace(shell=SimpleNamespace(
        procPage_page=SimpleNamespace(encoder_options_page=_Page())))
    monkeypatch.setattr(GD, "compute_capability", lambda: (8, 9))
    monkeypatch.setattr(GD, "host_gpu_vendors", lambda: {"nvidia"})
    tab._apply_encoder_applicability()
    predicate = seen["predicate"]
    assert predicate("x265_nvenc") is True
    assert predicate("av1_nvenc") is True
    assert predicate("x264_vaapi") is False, "an NVIDIA-only host has no VAAPI encoders"
    assert predicate("hevc_qsv") is False
    assert predicate("hevc_amf") is False
    assert predicate("libx264") is True
