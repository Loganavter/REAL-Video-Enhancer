"""The theme-contrast gate: every painted control measured on the rendered frame, in BOTH themes.

`harness/scripts/theme_contrast_audit.py` is the instrument and this file is its pin. Three things are asserted here,
all of them through the REAL shell (`MainWindowShell` in a bare `QMainWindow`), never through a stand-in widget:

* **the two tab strips are measured, and their ink clears the text bar.** The strips are the owner's report of
  2026-12-04 ("the Settings strip paints its four chips with no label"): the chip's word is painted from a TOKEN
  (`dialog.text` at rest, `accent` when selected), so a palette move can paint it the colour of the chip under it. A
  strip chip whose ink equals its plate is a label nobody can read, and it used to be invisible to this gate because
  the strip was not in the set (`0 offenders` on a set that omits a broken control is not a pass).
* **the gate SEES such a chip.** The second test forces the ink to the chip's own plate colour and requires an
  offender - so a future palette that collides with the chip fails here instead of passing quietly.
* **the ink is re-resolved from the live palette.** The host states a strip's ink itself (`TabStripHost`), so a theme
  switch restates it in the same pass that restates the plate; a host that froze one ink (a `QColor` captured under
  the other theme) would paint the other theme's word on this theme's chip.

The rest of the audit's set - the rail's four icon buttons, the transport row's phase word, the queue's caption strip,
the pipeline ribbon's five cells - is pinned by its own verdict, so a control that goes back to a FLUENT default (the
light theme's muted grey was 3.49:1 on the run card, below AA) fails here rather than in a screenshot review.

Runs offscreen: the live window walk is the supervisor's (`LIVE-PROOF WANTED` in `DONE.md`).
"""

from __future__ import annotations

import sys
import types

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")

for _name, _attrs in (("cpuinfo", {"get_cpu_info": lambda *a, **k: {"brand_raw": "unknown"}}),
                      ("pypresence", {"Presence": object})):
    try:  # pragma: no cover - the branch depends on the interpreter
        __import__(_name)
    except ModuleNotFoundError:  # pragma: no cover
        _module = types.ModuleType(_name)
        for _attr, _value in _attrs.items():
            setattr(_module, _attr, _value)
        sys.modules[_name] = _module

from harness.scripts import theme_contrast_audit as audit_mod  # noqa: E402

#: WCAG AA for body text - the bar a chip's word is judged against.
TEXT_BAR = 4.5

THEMES = ("light", "dark")


@pytest.fixture(autouse=True)
def _restore_session_palette():
    """Put the session's palette back after a test that deliberately registered a colliding one.

    Two of the pins below move `accent`/`dialog.text` onto the chips' plate colours to prove the gate sees a collision.
    That is a global `ThemeManager` edit, so it is undone here rather than left for the next test file to inherit.
    """
    from sli_ui_toolkit.theme import ThemeManager

    manager = ThemeManager.get_instance()
    previous = (dict(getattr(manager, "_light_palette", {})), dict(getattr(manager, "_dark_palette", {})),
                manager.get_current_theme())
    yield
    if previous[0]:
        manager._light_palette = previous[0]
    if previous[1]:
        manager._dark_palette = previous[1]
    if previous[2] and manager.get_current_theme() != previous[2]:
        from PySide6.QtWidgets import QApplication

        manager.set_theme(previous[2], QApplication.instance(), await_ripples=False)


#: ONE build per (kind, theme, palette variant) for the whole module.
#:
#: `strip_cases` / `chrome_cases` build the real shell (about 1.4 s) and render its controls (about 2.5 s), so a file whose
#: seventeen cases each called them spent 58 s doing seventeen identical builds - the slowest file in the suite, and the
#: reason BlinkTable's suite feels faster: there every expensive fixture is session-scoped and only the assertion is per
#: test. `prepare` is part of the key because a test that edits the palette needs its own render.
_CASES: dict[tuple, list] = {}


@pytest.fixture(scope="module")
def cases_for(qapp, tmp_path_factory):
    def cases(theme: str, kind: str = "strips", prepare=None) -> list:
        key = (kind, theme, getattr(prepare, "__name__", ""))
        if key not in _CASES:
            build = audit_mod.strip_cases if kind == "strips" else audit_mod.chrome_cases
            _CASES[key] = build(theme, artifacts=tmp_path_factory.mktemp(f"{kind}-{theme}"), prepare=prepare) \
                if kind == "strips" else build(theme, artifacts=tmp_path_factory.mktemp(f"{kind}-{theme}"))
        return _CASES[key]

    yield cases
    _CASES.clear()


@pytest.mark.parametrize("theme", THEMES)
def test_the_gate_measures_both_strips(qapp, theme, tmp_path, cases_for):
    """Every chip state of BOTH strips is a case: selected, resting, hovered, and the plate's own edge."""
    cases = cases_for(theme)
    names = {case.name for case in cases}
    missing = set(audit_mod.STRIP_NAMES) - names
    assert not missing, f"{theme}: the gate does not see {sorted(missing)}"
    assert all(case.kind in ("text", "edge") for case in cases)


@pytest.mark.parametrize("theme", THEMES)
def test_every_strip_chip_clears_the_text_bar(qapp, theme, tmp_path, cases_for):
    """A chip's word is readable against the chip it sits on - in both themes, on both pages."""
    cases = [case for case in cases_for(theme) if case.kind == "text"]
    assert cases, f"{theme}: no strip chip was measured"
    for case in cases:
        assert case.plate != case.ink, f"{theme}: {case.name} paints its word in its own plate ({case.ink})"
        assert case.passed, case.line()


@pytest.mark.parametrize("theme", THEMES)
def test_the_gate_fails_a_strip_whose_ink_is_its_plate(qapp, theme, tmp_path, cases_for):
    """Pin the instrument: a palette whose TEXT tokens are the chip colours must be reported, not passed.

    The state is the one the owner reported on the Settings strip, restated as a palette move - the ink and the plate
    resolve the SAME colour. A gate that answers "0 offenders" here is measuring the wrong pixels, and it is how a
    strip painted in its own surface colour stayed invisible in the audit's set.
    """
    from PySide6.QtWidgets import QApplication
    from sli_ui_toolkit.theme import ThemeManager

    from src.ui.theme import toolkit_theme

    def collide(shell):
        manager = ThemeManager.get_instance()
        light = toolkit_theme.palette("light")
        dark = toolkit_theme.palette("dark")
        for table in (light, dark):
            table["dialog.text"] = table["button.dialog.default.background"]
            table["label.text.muted"] = table["button.dialog.default.background"]
            table["accent"] = table["button.dialog.default.background.pressed"]
        manager.register_palettes(light, dark)
        manager.set_theme(manager.get_current_theme(), QApplication.instance(), await_ripples=False)
        for page in (shell.procPage_page, shell.settingsPage_page):
            strip = getattr(page, "_tab_strip", None)
            if strip is not None:
                strip.refresh()

    cases = [case for case in cases_for(theme, "strips", collide)
             if case.name.startswith("strip_settings") and not case.name.endswith("_edge")]
    assert cases, f"{theme}: the collided strip was not measured"
    assert [case for case in cases if not case.passed], (
        f"{theme}: a chip painted in its own plate passed the gate: "
        + "; ".join(case.line() for case in cases))


def test_the_selected_word_keeps_off_its_plate():
    """The guard: `accent` is a FILL token, so a chip's word only borrows it while it still reads.

    `readable_ink` is the pure half; the strip-level half is that a palette whose `accent` equals the selected chip's
    plate leaves every chip readable - the host falls back to the theme's text ink instead of painting the chip's own
    colour.
    """
    from src.ui.widgets.tab_strip import TAB_TEXT_BAR, contrast_ratio, readable_ink

    plate = (221, 213, 196)   # `button.dialog.default.background.pressed`, light
    accent = (19, 75, 143)    # `accent`, light
    ink = (27, 29, 33)        # `dialog.text`, light
    assert contrast_ratio(plate, accent) >= TAB_TEXT_BAR
    assert readable_ink(plate, accent, ink) == accent
    # The collision: the accent IS the plate. The word moves to the text ink rather than disappearing.
    chosen = readable_ink(plate, plate, ink)
    assert chosen == ink
    assert contrast_ratio(plate, chosen) >= TAB_TEXT_BAR


@pytest.mark.parametrize("theme", THEMES)
def test_a_colliding_accent_leaves_every_chip_readable(qapp, theme, tmp_path, cases_for):
    """End to end: move `accent` onto the selected chip's plate and the strip is still legible."""
    from PySide6.QtWidgets import QApplication
    from sli_ui_toolkit.theme import ThemeManager

    from src.ui.theme import toolkit_theme

    def collide_accent(shell):
        manager = ThemeManager.get_instance()
        light = toolkit_theme.palette("light")
        dark = toolkit_theme.palette("dark")
        for table in (light, dark):
            table["accent"] = table["button.dialog.default.background.pressed"]
        manager.register_palettes(light, dark)
        manager.set_theme(manager.get_current_theme(), QApplication.instance(), await_ripples=False)
        for page in (shell.procPage_page, shell.settingsPage_page):
            strip = getattr(page, "_tab_strip", None)
            if strip is not None:
                strip.refresh()

    cases = cases_for(theme, "strips", collide_accent)
    assert cases
    for case in cases:
        assert case.passed, case.line()
        assert case.plate != case.ink


@pytest.mark.parametrize("theme", THEMES)
def test_the_strip_ink_is_a_theme_token(qapp, theme, tmp_path, cases_for):
    """The strip's words come from the palette, not from a frozen colour: a switch restates them."""
    from sli_ui_toolkit.theme import ThemeManager

    cases = {case.name: case for case in cases_for(theme)}
    manager = ThemeManager.get_instance()
    for page in ("proc", "settings"):
        resting = cases[f"strip_{page}_rest"]
        selected = cases[f"strip_{page}_selected"]
        assert selected.ink != selected.plate
        assert resting.ink != resting.plate

    # One factory, one style, one host: the two strips paint the SAME plates (the label lengths differ, so the
    # antialiased ink shades differ by a hair - the plate is the contract, and both must be a real plate, not the page).
    for state in ("selected", "rest", "hover"):
        left = cases[f"strip_proc_{state}"]
        right = cases[f"strip_settings_{state}"]
        assert left.plate == right.plate, f"{state}: {left.plate} vs {right.plate}"
        assert left.kind == right.kind == "text"
        assert left.passed and right.passed


@pytest.mark.parametrize("theme", THEMES)
def test_a_strip_answers_for_its_tabs_and_not_for_replaced_ones(qapp, theme, tmp_path, cases_for):
    """The Settings strip inserts a tab at the front, and the bar rebuilds its row: the host must answer for the LIVE
    buttons only.

    `insertTab(0, ...)` leaves three discarded `' '` buttons in the factory (measured 2026-12-04: 7 buttons for 4 tabs,
    27 px each), so a host that indexed that raw list put the selected plate on a DEAD widget, stripped the selected
    chip of its accent word, locked hover on a hidden button and answered `strip_fit()` 480 px for a 399 px strip.
    The inference strip has no `insertTab`, which is why only the Settings strip was wrong.
    """
    from src.ui.pages.settings_page import SettingsPagePage
    from src.ui.pages.proc_page import ProcPagePage

    from PySide6.QtWidgets import QWidget

    for builder, attr in ((SettingsPagePage, "tabWidget"), (ProcPagePage, "processSettingsContainer")):
        page = builder()
        root = page.build()
        root.resize(1000, 700)
        root.show()
        from PySide6.QtWidgets import QApplication
        for _ in range(10):
            QApplication.processEvents()
        try:
            host = getattr(page, attr)
            strip = page._tab_strip
            bar = host.tab_bar
            assert bar.painted_tabs, f"{type(page).__name__}: the strip must use the painted-tab path"
            live = [w for w in bar.findChildren(QWidget) if type(w).__name__ == "Button"]
            assert live == [], (
                f"{type(page).__name__}: {len(live)} per-tab child Button widgets remain on the painted strip")
            fit = strip.strip_fit()
            expected = sum(bar.tabSizeHint(index).width() for index in range(host.count())) + fit.gap
            assert fit.needed == expected == bar.required_width(), (
                f"{type(page).__name__}: the strip answers {fit.needed} px for {host.count()} tabs "
                f"(expected {expected}, bar {bar.required_width()})")
            assert len(fit.widths) == host.count()
        finally:
            root.close()


@pytest.mark.parametrize("theme", THEMES)
def test_the_phase_word_and_the_queue_captions_clear_their_bar(qapp, theme, tmp_path, cases_for):
    """`label.text.muted` is RVE's, not FLUENT's: 3.49:1 on the light card is not a muted caption, it is a bug."""
    cases = {case.name: case for case in cases_for(theme, "chrome")}
    assert "proc_phase_word" in cases, f"{theme}: the transport's phase word is not in the set"
    for name in ("proc_phase_word", "queue_caption_exports", "queue_caption_properties",
                 "queue_caption_status"):
        case = cases.get(name)
        assert case is not None, f"{theme}: {name} is not measured"
        assert case.passed, case.line()


@pytest.mark.parametrize("theme", THEMES)
def test_the_rail_and_the_ribbon_are_in_the_set(qapp, theme, tmp_path, cases_for):
    """The four rail buttons and the ribbon's five cells are measured, and every one is readable."""
    cases = {case.name: case for case in cases_for(theme, "chrome")}
    for name in ("rail_home", "rail_process", "rail_settings", "rail_download"):
        assert name in cases, f"{theme}: {name} is not measured"
        assert cases[name].passed, cases[name].line()
    for stage in audit_mod.RIBBON_STAGES:
        for suffix in ("", "_hover"):
            name = f"ribbon_{stage.lower()}{suffix}"
            assert name in cases, f"{theme}: {name} is not measured"
            assert cases[name].passed, cases[name].line()
