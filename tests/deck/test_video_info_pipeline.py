"""The video-info pane's pipeline ribbon (variant A): the PLAN the pane used to know nothing about.

The owner's report (2026-11-28): the General tab has a dozen render options and the pane knew exactly one of them (the
`2x upscale` tag). The chosen mockup states the pipeline as a left-to-right chain - Interpolate, Decompress, Denoise,
Deblur, Upscale - each stage carrying its own switch and its own parameter, plus a footer naming the backend;
the preset/reuse facts were retired from the card in 2026-12-01 and remain in settings and the command.

The contracts pinned here, and why each one is a behaviour rather than a shape:

* `GeneralSettingsPage.set_pipeline(facts)` paints the ribbon the facts describe - the enabled stages in render order
  with their parameters, the rest muted as `off` so the reader sees the whole path. Nothing here parses a label.
* switching a stage off removes its parameter from the screen in the same call. A stage that keeps its old model under
  `off` is the bug this test exists for: it is how a plan starts lying about what the render will do.
* the footer is the SETTINGS' answer for the BACKEND only - preset/reuse are no longer painted here; the
  values still come from the store `build_command` reads; a fact that is not
  on/selected is not painted at all.
* the idle state (no clip loaded) still shows the plan: it is a configuration, not a measurement. The three filled
  blocks stay hidden exactly as before, so the owner's "no labelled skeleton" rule is intact.
* a language switch repaints the stage names and the footer labels from the catalogue, while the values (model names,
  multipliers, the backend token) stay byte-identical.

`ProcessTab` is the one feeder: `pipeline_facts()` reads the widgets `getCurrentRenderOptions` reads and the `Settings`
`build_command` reads, and the tab's own 100 ms tick hands the result over (`_update_pipeline_ribbon`). `set_pipeline`
is asserted directly in most cases so a widget-level regression and a wiring-level one fail apart.

This file could not even be imported against the pre-change tree: `PipelineFacts`/`PipelineStage`/`set_pipeline` did not
exist, and neither did `ProcessTab.pipeline_facts`. Runs offscreen only; the look at 1.5/2.0 and the live switch on a
real window are `LIVE-PROOF WANTED` in `DONE.md`.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
from PySide6.QtGui import QColor
pytest.importorskip("sli_ui_toolkit")

if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")

#: The app checkout root: `ProcessTab` pulls `src.constants`, and the suite's conftest puts the backend's `src` first
#: (the same seam `test_general_settings_info.py` resolves). The app's optional runtime imports are stubbed only when
#: this interpreter lacks them.
_ROOT = str(Path(__file__).resolve().parents[2])
for _name, _attrs in (("cpuinfo", {"get_cpu_info": lambda *a, **k: {}}),
                      ("pypresence", {"Presence": object})):
    try:  # pragma: no cover - the branch depends on the interpreter
        __import__(_name)
    except ModuleNotFoundError:  # pragma: no cover
        _module = types.ModuleType(_name)
        for _attr, _value in _attrs.items():
            setattr(_module, _attr, _value)
        sys.modules[_name] = _module

from sli_ui_toolkit.ui.managers.ui_scale import scaled_px  # noqa: E402
from src.ui.text import i18n
from src.ui.pages.general_settings import (  # noqa: E402
    INFO_STAGE_ORDER,
    INFO_STAGE_TILE_IDS,
    STAGE_ACCENTS,
    GeneralSettingsPage,
    PipelineFacts,
    PipelineStage,
    ribbon_columns_for,
)

#: A configured pipeline: interpolation, denoise and a 2x upscale model, with decompress and deblur off. The model
#: names are the combo's own selections - the pane never invents a file name from them.
CONFIGURED = PipelineFacts(
    stages=(
        PipelineStage("Interpolate", True, "", 2),
        PipelineStage("Decompress", False),
        PipelineStage("Denoise", True, "drunet_color.pth"),
        PipelineStage("Deblur", False),
        PipelineStage("Upscale", True, "2x-Futsuu-Anime(1).pth", 2),
    ),
    backend="tensorrt",
    preset="fast",
    reuse=True,
    by_cel=True,
)


@pytest.fixture()
def language(qapp):
    """The real i18n module, configured in English and restored afterwards."""
    before = i18n.current_language()
    i18n.configure_i18n("en")
    yield i18n
    i18n.emit_language_changed(before)
    i18n.configure_i18n(before)


def _page(qapp) -> GeneralSettingsPage:
    """A real General Settings page, shown at factor 1.0 with the translator installed on its root."""
    from src.ui.theme import toolkit_boot
    from src.ui.theme import toolkit_theme
    from sli_ui_toolkit.ui.managers.ui_scale import UiScale

    UiScale.get_instance().set_factor(1.0)
    toolkit_boot.ensure()
    toolkit_theme.install(qapp)
    page = GeneralSettingsPage()
    root = page.build()
    i18n.install(root)
    root.resize(900, 1200)
    root.show()
    _settle(qapp)
    page._test_root = root  # keep the root alive for the duration of the test
    return page


def _settle(qapp, rounds: int = 8) -> None:
    for _ in range(rounds):
        qapp.processEvents()


def _text(widget) -> str:
    """A row's stored string.

    Kept as a one-argument helper so the assertions below read like the old label reads: the caller passes the
    `ButtonRow`, not a widget.
    """
    return getattr(widget, "text", "") or ""


def _rail(page, key: str):
    """The stage cell's on/off line as painted: the `rail` region's exact colour.

    The rail is a REGION of the stage's one Button now (2026-12-02: the whole cell is one control), so it
    carries a QColor rather than a `SurfacePanel`'s token - `_render_pipeline` re-resolves it from the theme.
    """
    return page.infoStages[key]["button"].region("accent").override_bg_color


def _token(name: str):
    """The theme colour a token resolves to right now - what the rail must be showing."""
    from sli_ui_toolkit.theme import ThemeManager

    return ThemeManager.get_instance().try_get_color(name)


def _ribbon(page) -> dict[str, tuple[str, str, str]]:
    """`{stage key: (name, value, sub)}` as painted - the ribbon's whole visible statement per stage."""
    return {key: tuple(_text(row) for row in rows[:3]) for key, rows in page.infoStageRows.items()}


# --- 1. the stages, in render order, with their parameters ---------------------------------------


def test_the_ribbon_names_the_enabled_stages_in_render_order(language, qapp):
    page = _page(qapp)
    page.set_pipeline(CONFIGURED)
    _settle(qapp)

    assert list(page.infoStages) == [key for key, _share in INFO_STAGE_ORDER]
    assert _ribbon(page) == {
        "Interpolate": ("Interpolate", "×2", ""),
        "Decompress": ("Decompress", "off", ""),
        "Denoise": ("Denoise", "drunet_color.pth", ""),
        "Deblur": ("Deblur", "off", ""),
        "Upscale": ("Upscale", "2x-Futsuu-Anime(1).pth", "scale ×2"),
    }
    # The accent region is the frame chain's on/off statement: the stage's own accent for one that runs, the hairline
    # token for one that does not; the rail line itself stays neutral. Every stage carries a 3-region Button
    # (rows + neutral line + accent ring/dot/underline) and no chevron region.
    assert _rail(page, "Interpolate") == QColor(STAGE_ACCENTS[INFO_STAGE_TILE_IDS["Interpolate"]])
    assert _rail(page, "Deblur") == _token("separator.color")
    for key, _share in INFO_STAGE_ORDER:
        button = page.infoStages[key]["button"]
        assert [region.id for region in button.regions()] == ["main", "rail", "accent"], key
        assert button.region("rail").path_fn is not None, f"{key}'s track is not an explicit path"
        assert button.region("accent").path_fn is not None, f"{key}'s accent ring/dot is not an explicit path"
        assert button.region("rail").override_bg_color == _token("separator.color"), (
            f"{key}'s neutral track line is tinted")
    assert page.infoStageRows["Denoise"][1].color == QColor(STAGE_ACCENTS[INFO_STAGE_TILE_IDS["Denoise"]]), (
        "the enabled stage's value row wears its own accent")
    assert page.infoStageRows["Deblur"][1].color == _token("label.text.muted")


def test_the_frame_anchor_states_the_output_frame_count_and_icons(language, qapp):
    """The left anchor's count is the clip's OUTPUT frame total; no clip -> no fabricated count.

    The chain's frame-loop notation is data, not a sentence: `×N` under the film/loop glyph. The media-value stream
    hands `Frame Count:` as `(input, output)`, so the loop count is the output side (the pictures the renderer walks).
    """
    page = _page(qapp)
    page.set_pipeline(CONFIGURED)
    _settle(qapp)
    assert page.infoRibbonFrameCount.text() == "", "idle plan must not fabricate a frame count"
    assert (page.infoRibbonInIcon.kind, page.infoRibbonOutIcon.kind) == ("in", "out")
    assert page.infoRibbonInIcon.isVisible() and page.infoRibbonOutIcon.isVisible()
    assert page.infoRibbonStrip.background_token() == "dialog.background"

    page.set_video_info({"Frame Count:": ("9752", "9752")})
    _settle(qapp)
    assert page.infoRibbonFrameCount.text() == "×9,752", page.infoRibbonFrameCount.text()
    page.set_video_info({"Frame Count:": ("493", "986")})
    _settle(qapp)
    assert page.infoRibbonFrameCount.text() == "×986", "the output side is the chain's loop count"
    page.set_video_info(None)
    _settle(qapp)
    assert page.infoRibbonFrameCount.text() == ""



def test_the_anchor_glyphs_paint_vector_at_device_ratio_two(language, qapp):
    """The film/loop and film/check glyphs are vector widgets: at 2x device ratio they still cover their whole box.

    Regression for the first implementation, which rasterized a QPixmap tagged with the ratio and then scaled the
    painter by the ratio again: the glyph painted at 2x its box and was clipped to its top-left quarter on HiDPI.
    Painting the widget into a DPR-tagged image must place ink near the far corner (the loop/check badge), not stop
    at half the logical box.
    """
    from PySide6.QtCore import QPoint, QRect, Qt
    from PySide6.QtGui import QImage, QPainter

    page = _page(qapp)
    page.set_pipeline(CONFIGURED)
    _settle(qapp)
    for glyph, corner in ((page.infoRibbonInIcon, (24, 4)), (page.infoRibbonOutIcon, (19, 18))):
        size = glyph.width()
        image = QImage(size * 2, size * 2, QImage.Format.Format_ARGB32_Premultiplied)
        image.setDevicePixelRatio(2.0)
        image.fill(Qt.GlobalColor.transparent)
        painter = QPainter(image)
        try:
            glyph.render(painter, QPoint(0, 0), QRect(0, 0, size, size))
        finally:
            painter.end()
        # Sample the design's badge corner in logical px -> device px 2x: with the old double-scaled raster the
        # bottom-right quadrant was empty because the content stopped at the top-left quarter.
        x, y = int(corner[0] * size / (26.0 if glyph.kind == "in" else 24.0)), int(corner[1] * size / (26.0 if glyph.kind == "in" else 24.0))
        found = any(image.pixelColor(int(x * 2 + dx), int(y * 2 + dy)).alpha() > 0
                    for dx in range(-4, 5) for dy in range(-4, 5))
        assert found, f"the {glyph.kind} anchor glyph has no ink at its badge corner at DPR 2"


def test_the_ribbon_anchor_geometry_follows_a_live_scale_change(language, qapp):
    """The strip radius and glyph boxes follow `UiScale.scale_changed`, like every other design number here."""
    from sli_ui_toolkit.ui.managers.ui_scale import UiScale

    from src.ui.pages.general_settings import (INFO_RIBBON_ANCHOR_ICON_IN_PX, INFO_RIBBON_ANCHOR_ICON_OUT_PX,
                                               INFO_RIBBON_STRIP_RADIUS_PX)

    scale = UiScale.get_instance()
    before = scale.factor()
    try:
        UiScale.get_instance().set_factor(1.0)
        page = _page(qapp)
        _settle(qapp)
        scale.set_factor(1.5)
        _settle(qapp)
        assert page.infoRibbonStrip.radius() == scaled_px(INFO_RIBBON_STRIP_RADIUS_PX)
        assert page.infoRibbonInIcon.width() == scaled_px(INFO_RIBBON_ANCHOR_ICON_IN_PX)
        assert page.infoRibbonOutIcon.height() == scaled_px(INFO_RIBBON_ANCHOR_ICON_OUT_PX)
        # The reflow decision still agrees with the live layout after the factor moved every design number.
        assert page._ribbon_columns == ribbon_columns_for(
            page._ribbon_available_px(page._ribbon_width_px()), page._ribbon_minimum_px(), 0, len(INFO_STAGE_ORDER))
    finally:
        scale.set_factor(before)
        _settle(qapp)

def test_switching_a_stage_off_drops_its_parameter(language, qapp):
    """Turn deblur and upscale off: their models and the upscale factor must leave the ribbon with them."""
    page = _page(qapp)
    page.set_pipeline(PipelineFacts(
        stages=(
            PipelineStage("Interpolate", False),
            PipelineStage("Decompress", False),
            PipelineStage("Denoise", False),
            PipelineStage("Deblur", True, "nafnet_gopro1x.pth"),
            PipelineStage("Upscale", True, "2x-Futsuu-Anime(1).pth", 4),
        ),
        backend="pytorch", preset="best", reuse=False, by_cel=False,
    ))
    _settle(qapp)
    assert _ribbon(page)["Deblur"] == ("Deblur", "nafnet_gopro1x.pth", "")
    assert _ribbon(page)["Upscale"] == ("Upscale", "2x-Futsuu-Anime(1).pth", "scale ×4")

    page.set_pipeline(PipelineFacts(
        stages=(
            PipelineStage("Interpolate", False),
            PipelineStage("Decompress", False),
            PipelineStage("Denoise", False),
            PipelineStage("Deblur", False),
            PipelineStage("Upscale", False),
        ),
        backend="pytorch", preset="best", reuse=False, by_cel=False,
    ))
    _settle(qapp)
    # no model, no factor, no stale sub line: the stage is simply off
    assert _ribbon(page)["Deblur"] == ("Deblur", "off", "")
    assert _ribbon(page)["Upscale"] == ("Upscale", "off", "")
    assert page.infoStageRows["Upscale"][2].text == ""
    assert "scale" not in page.infoStageRows["Upscale"][2].text
    assert _rail(page, "Upscale") == _token("separator.color")


# --- 2. one card: plan + result + facts, and no second backend line (2026-12-02) -------------


def test_the_plan_and_the_facts_are_one_card_with_no_footer(language, qapp):
    """`infoPipelineCard` holds the ribbon AND the clip block; the Backend footer is gone.

    The footer printed `Backend: tensorrt` two rows under the Backend settings control that already says the same
    thing - a duplicate inside the widget that exists to summarise the plan. The facts block is now the card's lower
    half (a plain widget: a second `SurfacePanel` there would draw a second plate inside the first).
    """
    page = _page(qapp)
    page.set_pipeline(CONFIGURED)
    _settle(qapp)

    assert not hasattr(page, "infoFooterValues"), "the footer is gone, not merely empty"
    assert page.infoPipelineCard.isAncestorOf(page.infoFactsCard), "the facts are inside the plan card"
    assert not isinstance(page.infoFactsCard, type(page.infoPipelineCard)), "no plate inside a plate"
    # The backend is stated where it belongs - the settings row - and nowhere twice. The combo is empty in this fixture
    # (the page is built without a backend list), so the assertion is about the card, not about the widget's text.
    assert not hasattr(page, "infoFooterLayout"), "no footer row was left behind"


# --- 3. idle: the plan is the page, the measurement is not ----------------------------------------


def test_the_idle_pane_shows_the_plan_and_no_sentence_about_it(language, qapp):
    """No clip loaded: the plan card is the whole answer, and none of the three filled blocks.

    2026-12-04 (screenshot of the empty pipeline card): *"убери пояснение для дебилов"* - the muted sentence
    under the plan (`No video loaded. Nothing will run until a stage is on and an input file is chosen.`) is gone, and
    so is the row it painted in: the pane stays exactly the plan.
    """
    page = _page(qapp)
    assert not page.infoPipelineCard.isVisible(), "nothing states a plan before the feeder has run"
    assert not page.infoFilled.isVisible()

    page.set_pipeline(CONFIGURED)
    _settle(qapp)

    assert page.infoPipelineCard.isVisible()
    assert page.infoPipelineCard.height() > 0
    assert not hasattr(page, "infoIdleNote"), "the idle sentence is gone, not merely hidden"
    # The owner's rule stands: a clip-less pane is not a labelled skeleton - only the plan is painted.
    assert not page.infoFilled.isVisible()
    assert page.video_info_text() == "", "the plan must not become a tenth row of the probe's record"

    # A loaded clip brings the filled blocks back, with the plan still above them.
    page.set_video_info({"FPS:": ("24.0", "48.0"), "Resolution:": ("1440x1080", "2880x2160"),
                         "Frame Count:": ("493", "986")})
    _settle(qapp)
    assert page.infoFilled.isVisible()
    assert page.infoPipelineCard.isVisible()
    assert page.videoInfoPane.height() == page.videoInfoPane.sizeHint().height()


# --- 4. a language switch repaints the plan, not its values ---------------------------------------


def test_a_language_switch_repaints_the_ribbon(language, qapp):
    page = _page(qapp)
    page.set_pipeline(CONFIGURED)
    page.set_video_info({"FPS:": ("24.0", "48.0"), "Resolution:": ("1440x1080", "2880x2160"),
                         "Frame Count:": ("493", "986")})
    _settle(qapp)
    probe_before = page.video_info_text()

    language.emit_language_changed("ru")
    _settle(qapp)

    ribbon = _ribbon(page)
    assert ribbon["Interpolate"][0] == "Интерполяция"
    assert ribbon["Decompress"][0] == "Декомпрессия"
    assert ribbon["Denoise"][0] == "Шумоподавление"
    assert ribbon["Upscale"][0] == "Увеличение"
    assert ribbon["Deblur"][1] == "выкл"
    assert ribbon["Upscale"][2] == "масштаб ×2"

    # The pipeline itself did not move: a parameter is a DATA value (a model file name, a multiplier), so it survives
    # the switch byte-identical; only the catalogue words - the stage names, the `off`/`on` state, `scale` - turn.
    assert ribbon["Interpolate"][1] == "×2"
    assert ribbon["Denoise"][1] == "drunet_color.pth"
    assert ribbon["Upscale"][1] == "2x-Futsuu-Anime(1).pth"
    assert page.video_info_text() == probe_before

    language.emit_language_changed("en")
    _settle(qapp)
    assert _ribbon(page)["Interpolate"][0] == "Interpolate"


# --- 4b. the hover mirrors the LIVE settings, not a snapshot taken at build time --------------------


def test_stage_hovers_follow_a_pipeline_change(language, qapp):
    """A changed preset / reuse / scale restates the stage's tooltip on the same tick as the ribbon."""
    page = _page(qapp)
    page.set_pipeline(CONFIGURED)
    _settle(qapp)
    before = page.infoStages["Upscale"]["button"].toolTip()
    assert "Quality Preset: Fast \u00b7 int8 body" in before
    assert "Reuse: by cel" in before
    assert "Scale" not in before, "requested == native, so the cell's scale is not repeated"
    # The ONE button carries the hover, so no painted line can hold a stale copy of it.
    assert page.infoStages["Upscale"]["button"].toolTip() == before

    page.set_pipeline(PipelineFacts(
        stages=(PipelineStage("Upscale", True, "2x-Futsuu-Anime(1).pth", 3, 2),),
        backend="pytorch", preset="best", reuse=False, by_cel=False,
    ))
    _settle(qapp)
    after = page.infoStages["Upscale"]["button"].toolTip()
    assert "Quality Preset: Best quality \u00b7 fp16 body" in after and "Fast" not in after
    assert "Reuse: off" in after and "by cel" not in after
    assert "Scale: \u00d73" in after, "3 differs from the model's native 2, so the row appears"
    assert "Backend" not in after, "the backend is a settings row, not a stage fact"
    # A stage missing from the new facts is off: it has no hover at all.
    assert page.infoStages["Denoise"]["button"].toolTip() == ""


# --- 5. the feed: ProcessTab reads the settings the command reads ---------------------------------


class _Switch:
    """A checkbox stand-in: `isChecked()` is the only read the feed makes of a stage switch."""

    def __init__(self, checked: bool = False) -> None:
        self.checked = checked

    def isChecked(self) -> bool:
        return self.checked


class _Choice:
    """A combo stand-in: `currentText()` is the selection (a model name, "None", or the backend token)."""

    def __init__(self, text: str = "") -> None:
        self.text = text

    def currentText(self) -> str:
        return self.text


class _Spin:
    """A spin-box stand-in."""

    def __init__(self, value: float = 0) -> None:
        self.value_ = value

    def value(self) -> float:
        return self.value_


def _general(**overrides):
    """The General tab's widget surface as the feed reads it: switches, selections and the two multipliers."""
    surface = types.SimpleNamespace(
        interpolateCheckBox=_Switch(True), interpolateModelComboBox=_Choice("rife-v4.6.pth"),
        decompressCheckBox=_Switch(False), decompressModelComboBox=_Choice("deH264_RTMoSR.pth"),
        denoiseCheckBox=_Switch(True), denoiseModelComboBox=_Choice("drunet_color.pth"),
        deblurCheckBox=_Switch(False), deblurModelComboBox=_Choice("nafnet_gopro1x.pth"),
        upscaleCheckBox=_Switch(True), upscaleModelComboBox=_Choice("2x-Futsuu-Anime(1).pth"),
        interpolationMultiplierSpinBox=_Spin(3), upscaleScaleSpinBox=_Spin(2),
        backendComboBox=_Choice("tensorrt"),
    )
    for name, value in overrides.items():
        setattr(surface, name, value)
    return surface


def _settings(**values):
    stored = {"quality_preset": "fast", "temporal_reuse": "True", "temporal_reuse_statistic": "coarse"}
    stored.update(values)
    return types.SimpleNamespace(
        settings=stored,
        allowedSettings={"quality_preset": ("best", "fast"),
                         "temporal_reuse": ("True", "False"),
                         "temporal_reuse_statistic": ("mean_abs", "coarse")},
    )


def test_the_feed_reads_the_same_settings_the_command_reads():
    _path_before = list(sys.path)
    if _ROOT in sys.path:
        sys.path.remove(_ROOT)
    sys.path.insert(0, _ROOT)
    sys.modules.pop("src.constants", None)
    try:
        from src.ui.tabs.ProcessTab import ProcessTab
    finally:
        sys.path[:] = _path_before

    tab = object.__new__(ProcessTab)
    facts = tab.pipeline_facts(general=_general(), settings=_settings())

    assert [stage.key for stage in facts.stages] == ["Interpolate", "Decompress", "Denoise", "Deblur", "Upscale"]
    by_key = {stage.key: stage for stage in facts.stages}
    assert (by_key["Interpolate"].enabled, by_key["Interpolate"].factor) == (True, 3)
    assert (by_key["Denoise"].enabled, by_key["Denoise"].model) == (True, "drunet_color.pth")
    assert by_key["Deblur"].enabled is False and by_key["Deblur"].model == ""
    assert (by_key["Upscale"].enabled, by_key["Upscale"].model, by_key["Upscale"].factor) == (
        True, "2x-Futsuu-Anime(1).pth", 2)
    assert (facts.backend, facts.preset, facts.reuse, facts.by_cel) == ("tensorrt", "fast", True, True)

    # The switches are the truth: an unchecked stage is off AND carries no parameter, whatever its combo still shows.
    off = tab.pipeline_facts(general=_general(deblurCheckBox=_Switch(True), upscaleCheckBox=_Switch(False)),
                             settings=_settings())
    off_by_key = {stage.key: stage for stage in off.stages}
    assert (off_by_key["Deblur"].enabled, off_by_key["Deblur"].model) == (True, "nafnet_gopro1x.pth")
    assert (off_by_key["Upscale"].enabled, off_by_key["Upscale"].model, off_by_key["Upscale"].factor) == (
        False, "", None)

    # The store's own rules, the same ones `build_command` applies: an unknown preset is "best", and `by cel` is the
    # coarse statistic only while reuse is on (reuse off means the command passes no statistic at all).
    odd = tab.pipeline_facts(general=_general(), settings=_settings(quality_preset="placebo"))
    assert odd.preset == "best"
    no_reuse = tab.pipeline_facts(general=_general(),
                                  settings=_settings(temporal_reuse="False", temporal_reuse_statistic="coarse"))
    assert (no_reuse.reuse, no_reuse.by_cel) == (False, False)


# --- 6. the tick hands the plan over (the seam, not a hand-picked setter) --------------------------


def test_the_tick_hands_the_plan_to_the_pane(language, qapp):
    """`updateProcessTab` is the app's own 100 ms clock; the plan must ride it, not a test-only setter."""
    _path_before = list(sys.path)
    if _ROOT in sys.path:
        sys.path.remove(_ROOT)
    sys.path.insert(0, _ROOT)
    sys.modules.pop("src.constants", None)
    try:
        from src.ui.tabs.ProcessTab import ProcessTab
    finally:
        sys.path[:] = _path_before

    page = _page(qapp)
    tab = object.__new__(ProcessTab)
    tab.parent = types.SimpleNamespace(shell=types.SimpleNamespace(
        procPage_page=types.SimpleNamespace(generalSettings_page=page)))
    tab.page_handles = types.SimpleNamespace(general=_general())
    tab.settings = _settings()
    tab._pipeline_state = None
    tab._pipeline_refresh_pending = False
    tab._run_card_state = None
    tab._render_started_mono = None
    for name in ("_ensure_live_tail", "_tick_press_deadline",
                 "_sync_preview_transport", "_refresh_held_progress", "_push_preview_state",
                 "_ensure_picture_timer"):
        setattr(tab, name, lambda: None)
    tab.renderTextOutputList = None

    tab.updateProcessTab()
    _settle(qapp)

    ribbon = _ribbon(page)
    assert ribbon["Interpolate"] == ("Interpolate", "×3", "")
    assert ribbon["Denoise"] == ("Denoise", "drunet_color.pth", "")
    assert ribbon["Upscale"] == ("Upscale", "2x-Futsuu-Anime(1).pth", "scale ×2")
    assert page.infoPipelineCard.isAncestorOf(page.infoFactsCard)

    # The gate: an unchanged configuration repaints nothing (the pane's setter is not called a second time).
    calls = []
    page.set_pipeline = lambda facts: calls.append(facts)
    tab.updateProcessTab()
    assert calls == [], f"an unchanged plan was repainted: {calls}"

    # A changed switch does reach the pane on the next tick.
    tab.page_handles.general.upscaleCheckBox.checked = False
    tab.updateProcessTab()
    assert calls and calls[-1].stages[-1].enabled is False


def test_a_custom_upscale_model_states_no_native_factor():
    """A user-imported model is tabled with a hard-coded scale of 4, which is a placeholder - not a fact.

    Measured live 2026-12-02: `2x-Futsuu-Anime(1).pth` (a custom 2x file) read "4x native" in the hover while the
    renderer reads the true factor from the file and refuses a disagreement. A hover must not repeat a placeholder.
    """
    from src.ui.tabs.ProcessTab import ProcessTab

    tab = object.__new__(ProcessTab)
    assert tab._model_native_scale("tensorrt", "2x-Futsuu-Anime(1).pth") is None, "a custom entry claims no factor"
    assert tab._model_native_scale("tensorrt", "") is None
    # An unknown backend answers None WITHOUT reaching `getModels`: that function's fallthrough opens a MODAL
    # `RegularQTPopup`, which on a hover path blocks the UI thread forever (a hung test run, 2026-12-02).
    assert tab._model_native_scale("nonsense-backend", "x.pth") is None, "an unknown backend must not pop a dialog"
    # A table entry that DOES declare a factor still answers it.
    from src.models.ModelHandler import getModels

    _interp, upscale_models, *_ = getModels("tensorrt")
    declared = next((name for name, entry in upscale_models.items() if entry[3] != "custom"), None)
    assert declared is not None
    assert tab._model_native_scale("tensorrt", declared) == int(upscale_models[declared][2])
