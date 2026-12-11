"""What a file name may advertise: the stages the RENDER runs, never the state of a widget that will not run.

Owner report (2026-12-02, a crop of the General tab): the output field read

    native1440_20s_drunet_2x-futsuu-anime(6).pth_24.0fps_2880x2160.mkv

with Interpolate / Decompress / Denoise off and Upscale on: *"никакой drunet не включен, а он пишет что мол оно
включено"*. `_output_path_tags` names a stage from its CHECKBOX, and the two ways a checked-but-not-shown stage can
exist in this tree were read before touching the code:

* **an unchecked stage's combo** cannot contribute - the tag loop is gated on `isChecked()` on every entry, so the
  tag proves the switch was on when the name was derived, not that the combo has a model;
* **a checked stage with no visible row** is real, and it is Deblur: `MainWindow.__init__` hides
  `deblurCheckBoxContainer` at startup (`REAL-Video-Enhancer.py:359`) and never shows it again, while
  `getCurrentRenderOptions` turns a stage off by its CHECKBOX alone - so a checked Deblur RUNS with no row on screen.
  The Denoise row is visible (its hide line is commented out), so the reported `drunet` was not a hidden Denoise.

That leaves the name: Deblur was missing from the tag list entirely (a stage that runs and is never named), a checked
stage whose combo reads `None` was named `_none` (a stage that cannot run and is named), and a name derived in a
session with Denoise on was frozen in the field by the storing rule (`test_output_path_owner.py` §3). This file pins
the rule the tags follow - `_active_stages`: the switch is checked AND the combo names a model, visibility irrelevant,
Deblur included - and the owner's own screen as a derivation, never against a live window.

Red-before (`harness/docs/CODE_PATTERNS.md` §9): dropping the `isChecked()` test makes the first test green with a
`_drunet` tag again; dropping the `"None"`/`""` test names a stage the backend cannot run; dropping Deblur from
`_output_stages` loses `_nafnet-gopro`; taking the model from the raw combo without the switch reads the owner's name
straight off his screenshot. Runs offscreen only (`qapp` is not needed: the fixture is data).
"""

from __future__ import annotations

import ast
import os
from pathlib import Path

from test_output_path_owner import _Check, _Field, _page, _settings, _window

ROOT = Path(__file__).resolve().parents[2]


def _owner_screen(tmp_path, *, field: str = "", settings=None, denoise: bool = False):
    """The owner's crop as data: `native1440_20s`, Upscale on with his custom 2x model, no restoration stage.

    The models are the ones his name carries: the upscale combo is a CUSTOM file (`2x-Futsuu-Anime(6).pth`, which
    `getModelDisplayName` lower-cases verbatim - it has no " (" to cut), and the denoise combo is the DRUNET entry a
    previous session left selected. Whether the name carries `_drunet` is the switch, not the combo.
    """
    general = _page(field, upscale=True)
    general.inputFileText = _Field("/videos/native1440_20s.mkv")
    general.interpolateCheckBox = _Check(False)
    general.decompressCheckBox = _Check(False)
    general.denoiseCheckBox = _Check(denoise)
    general.deblurCheckBox = _Check(False)
    general.upscaleCheckBox = _Check(True)
    general.denoiseModelComboBox = _ComboText("DRUNET (Slow)")
    general.upscaleModelComboBox = _ComboText("2x-Futsuu-Anime(6).pth")
    settings = _settings(tmp_path) if settings is None else settings
    window = _window(tmp_path, field=field, settings=settings)
    window.page_handles.general = general
    return window


class _ComboText:
    """A combo by its displayed text only (the whole surface the derivation reads)."""

    def __init__(self, text: str) -> None:
        self._text = text

    def currentText(self) -> str:  # noqa: N802 - Qt spelling
        return self._text


# --- 1. a stage the render will not run is not in the name ------------------------------------------------------


def test_an_unchecked_stage_contributes_no_tag(tmp_path):
    """The owner's screenshot: Denoise's combo still says DRUNET, the switch is off, and the name must not care."""
    window = _owner_screen(tmp_path, denoise=False)

    assert window._output_path_tags() == ("_2x-futsuu-anime(6).pth",), window._output_path_tags()

    shown = window.setDefaultOutputFile("/videos/native1440_20s.mkv", str(tmp_path))
    assert "_drunet" not in os.path.basename(shown), shown
    assert os.path.basename(shown) == "native1440_20s_2x-futsuu-anime(6).pth_24.0fps_2880x2160.mkv", shown


def test_the_same_combo_names_the_stage_when_the_switch_is_on(tmp_path):
    """The other side of the same fact: it is the switch that decides, not the combo's text - here it IS on."""
    window = _owner_screen(tmp_path, denoise=True)

    assert window._output_path_tags() == ("_drunet", "_2x-futsuu-anime(6).pth"), window._output_path_tags()


def test_a_checked_stage_whose_combo_names_no_model_is_not_named(tmp_path):
    """The combo's `None`/"" entry is the absence of a model (`ProcessTab.pipeline_facts.chosen` reads it so).

    `getCurrentRenderOptions` hands that text to the backend as the model, so such a stage cannot run; naming it was
    the mirror image of the owner's complaint - a stage in the name that no render would perform.
    """
    window = _owner_screen(tmp_path)
    general = window.page_handles.general

    for absent in ("None", "", "  "):
        general.denoiseCheckBox = _Check(True)
        general.denoiseModelComboBox = _ComboText(absent)
        assert window._output_path_tags() == ("_2x-futsuu-anime(6).pth",), (
            f"a stage with no model ({absent!r}) was named: {window._output_path_tags()}"
        )


# --- 2. a checked stage with no visible row RUNS, so the name says so ------------------------------------------


def test_a_checked_hidden_stage_is_named_because_the_render_runs_it(tmp_path):
    """Deblur's check row is hidden at startup and never shown again; a checked one still renders.

    The decision the mandate asks for is the backend's own: `getCurrentRenderOptions` reads the CHECKBOX and nothing
    else, so the hidden stage runs - and the name must agree instead of dropping it (it used to: Deblur had no tag at
    all, so an enabled deblur was invisible in the name while a disabled denoise was visible).
    """
    window = _owner_screen(tmp_path)
    general = window.page_handles.general
    general.deblurCheckBox = _Check(True)

    tags = window._output_path_tags()
    assert tags == ("_nafnet-gopro", "_2x-futsuu-anime(6).pth"), tags

    shown = window.setDefaultOutputFile("/videos/native1440_20s.mkv", str(tmp_path))
    assert "_nafnet-gopro" in shown, shown


def test_the_hidden_row_is_a_real_row_of_this_tree():
    """The premise of the test above, read off the shipped source: Deblur's row is hidden, Denoise's is not."""
    source = (ROOT / "REAL-Video-Enhancer.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    window = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MainWindow")
    init = ast.get_source_segment(source, next(
        node for node in window.body if isinstance(node, ast.FunctionDef) and node.name == "__init__"))

    lines = {line.strip() for line in init.splitlines()}
    assert "self.page_handles.general.deblurCheckBoxContainer.setVisible(False)" in lines
    assert "self.page_handles.general.denoiseCheckBoxContainer.setVisible(False)" not in lines


def test_the_render_options_gate_a_stage_on_its_switch():
    """The backend's own option set: a stage is off when its checkbox is off - visibility never enters it."""
    source = (ROOT / "REAL-Video-Enhancer.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    window = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MainWindow")
    body = ast.get_source_segment(source, next(
        node for node in window.body if isinstance(node, ast.FunctionDef) and node.name == "getCurrentRenderOptions"))

    for stage in ("interpolate", "upscale", "deblur", "denoise", "decompress"):
        assert f"if not self.page_handles.general.{stage}CheckBox.isChecked():" in body, stage
        assert f"{stage} = None" in body, stage


# --- 3. the order, and the owner's name as a derivation --------------------------------------------------------


def test_every_running_stage_is_named_in_the_file_name_s_own_order(tmp_path):
    """Interpolate, Decompress, Denoise, Deblur, Upscale - a configuration without Deblur keeps its old name."""
    window = _owner_screen(tmp_path)
    general = window.page_handles.general
    general.interpolateCheckBox = _Check(True)
    general.interpolateModelComboBox = _ComboText("RIFE 4.25")
    general.decompressCheckBox = _Check(True)
    general.decompressModelComboBox = _ComboText("Real-ESRGAN 1x")
    general.denoiseCheckBox = _Check(True)
    general.deblurCheckBox = _Check(True)

    assert window._output_path_tags() == (
        "_rife-4.25", "_real-esrgan-1x", "_drunet", "_nafnet-gopro", "_2x-futsuu-anime(6).pth",
    ), window._output_path_tags()


def test_an_existing_file_moves_the_suffix_and_never_the_base_name(tmp_path):
    """The folder's file is an answer to the collision, not the name: the base stays the one the options derive.

    This is the second half of the owner's sentence - *"имя он почему-то всегда берет то которое существует в папке,
    вместо нового"*: the name a render already wrote must come back one counter higher, with the current stage tags.
    """
    window = _owner_screen(tmp_path)
    directory = tmp_path / "out"
    directory.mkdir()
    fresh = window.derivedOutputFile("/videos/native1440_20s.mkv", str(directory))
    base = os.path.basename(fresh)[: -len(".mkv")]
    Path(fresh).write_bytes(b"\0")
    Path(str(directory / f"{base}_(4).mkv")).write_bytes(b"\0")

    shown = window.setDefaultOutputFile("/videos/native1440_20s.mkv", str(directory))

    assert os.path.basename(shown) == f"{base}_(5).mkv", shown
    assert "_drunet" not in os.path.basename(shown), shown


def test_a_stage_that_runs_but_is_not_in_the_name_is_the_reported_defect(tmp_path):
    """A guard against the fix drifting back: the tags and the stage set are the SAME object, stage by stage.

    If a future edit adds a stage to `_output_stages` but not to the render options (or the reverse), this fails with
    the pair named - the seam that produced both halves of the report.
    """
    source = (ROOT / "REAL-Video-Enhancer.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    window = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MainWindow")
    methods = {node.name: ast.get_source_segment(source, node) or ""
               for node in window.body if isinstance(node, ast.FunctionDef)}

    named = set()
    for line in methods["_output_stages"].splitlines():
        line = line.strip()
        if line.startswith("(general."):
            named.add(line.split("CheckBox,")[0].removeprefix("(general."))
    gated = {stage for stage in ("interpolate", "decompress", "denoise", "deblur", "upscale")
             if f"general.{stage}CheckBox.isChecked()" in methods["getCurrentRenderOptions"]}

    assert named == gated, f"named but not run: {named - gated}; run but not named: {gated - named}"
