"""RVE's own `bare` button variant: no background plate in ANY state.

Owner, 2026-12-02: "займись вопросом того как у госта сделать ховеры тоже прозрачными" and then "а нельзя сделать свою
кастомную версию режима?" - the ghost's idle fill is transparent but its hover/pressed tint is not, and a cell that is
already drawn on a card must not get a plate painted under the pointer.

What this module pins, and why each one is here:

* `bare` paints NOTHING in any state. Every state is checked by name because the toolkit's own composition has three
  separate paths that can add a layer (`_variant_standard_hover`, `_variant_standard_pressed`, and the CHECKED branch
  that returns the resolver's plate before `hover_color` is consulted) - a shortcut fix passes one and fails another.
* the toolkit's `ghost` still paints on hover. This is not nostalgia: `menustrip` triggers and the title bar's window
  controls are ghost buttons whose ONLY feedback is that tint, and the toolkit pins it
  (`tests/test_button_bg_resolve.py::test_ghost_idle_has_no_opaque_base`). An app-level variant is what keeps that
  contract intact while RVE gets a flat control.
* a real `Button(variant=BARE_VARIANT)` resolves to the bare spec, so the constant cannot drift from the string.

Runs offscreen only; the look at 1.5/2.0 on a real window is the supervisor's live proof.
"""

from __future__ import annotations

import pytest

pytest.importorskip("PySide6")


def _theme(qapp):
    """RVE's palette installed on the one ThemeManager - the same call both entry points make at boot."""
    from src.ui import toolkit_boot, toolkit_theme

    toolkit_boot.ensure()
    toolkit_theme.install(qapp)
    return toolkit_theme


def _layers(states, variant, tm):
    from sli_ui_toolkit.ui.widgets.buttons.layers.background import (
        BgResolveParams,
        resolve_button_background,
    )

    return resolve_button_background(
        BgResolveParams(states=frozenset(states), variant=variant), tm
    )


def test_bare_paints_no_plate_in_any_state(qapp):
    """Idle, hover, pressed, checked, checked+hover, disabled: no fill and no border.

    The six states are not padding. `resolve_button_background` answers a CHECKED control through its OWN branch (the
    resolver's full-state plate, before `hover_color` is looked at), and PRESSED through a third - so a variant that
    only returns transparent for the bare state leaves two ways for a plate to reappear.
    """
    toolkit_theme = _theme(qapp)
    from sli_ui_toolkit.theme import ThemeManager
    from sli_ui_toolkit.ui.widgets.buttons.state import ButtonState
    from sli_ui_toolkit.ui.widgets.buttons.variants import get_variant

    tm = ThemeManager.get_instance()
    bare = get_variant(toolkit_theme.BARE_VARIANT)
    assert bare.name == toolkit_theme.BARE_VARIANT

    states = [
        frozenset(),
        frozenset({ButtonState.HOVERED}),
        frozenset({ButtonState.PRESSED}),
        frozenset({ButtonState.CHECKED}),
        frozenset({ButtonState.CHECKED, ButtonState.HOVERED}),
        frozenset({ButtonState.DISABLED}),
    ]
    for state in states:
        layers, border = _layers(state, bare, tm)
        assert layers == [], f"a bare control painted a plate in {sorted(s.name for s in state)}: {layers}"
        assert border is None, f"a bare control painted a border in {sorted(s.name for s in state)}: {border}"


def test_the_toolkit_ghost_keeps_its_hover_tint(qapp):
    """The app's variant must not be a second answer to the TOOLKIT's ghost.

    A menustrip trigger and the title bar's mini/max/close are ghost buttons; if registering an app variant had
    overridden that name, they would lose the only feedback they have. This is also the red-before: the same
    assertion against `bare` fails (the test above).
    """
    _theme(qapp)
    from sli_ui_toolkit.theme import ThemeManager
    from sli_ui_toolkit.ui.widgets.buttons.state import ButtonState
    from sli_ui_toolkit.ui.widgets.buttons.variants import get_variant

    tm = ThemeManager.get_instance()
    ghost = get_variant("ghost")
    idle, _ = _layers(frozenset(), ghost, tm)
    assert idle == [], "ghost at rest is already flat - do not reintroduce the toggle.normal fallback"

    hovered, _ = _layers(frozenset({ButtonState.HOVERED}), ghost, tm)
    assert hovered and hovered[0].alpha() > 0, "the toolkit's ghost must keep its hover feedback"


def test_a_built_button_resolves_the_bare_spec(qapp):
    """The variant name a page passes reaches the registry - the constant and the button agree."""
    toolkit_theme = _theme(qapp)
    from sli_ui_toolkit.ui.widgets.buttons import Button
    from sli_ui_toolkit.ui.widgets.buttons.variants import get_variant

    button = Button(variant=toolkit_theme.BARE_VARIANT, size=(40, 24))
    try:
        assert button._variant == toolkit_theme.BARE_VARIANT
        assert get_variant(button._variant).name == toolkit_theme.BARE_VARIANT
    finally:
        button.deleteLater()
