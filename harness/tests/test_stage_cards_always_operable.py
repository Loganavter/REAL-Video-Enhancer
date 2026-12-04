"""A stage's `on` switch says whether that stage RUNS - it never gates what the user can see or touch.

Owner, 2026-12-04: "убери у любых контроллов отключение при невключенной стадии. Вот этот on должен только означать что
апскейл/денойз и т.д. вообще применяется в обработке, а не то будут ли контроллы показаны".

Live measurement that prompted it: with `Upscale` off, the entry point hid five of the seven stage cards and disabled
the upscale reuse block, so a stage looked absent and a disabled zone had no visible reason. The flag is already
consumed where the work is built (`getCurrentRenderOptions` drops the model of an unchecked stage), so the controls can
stay operable.
"""

from __future__ import annotations

import ast
import sys
import types
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")

from src.ui.stage_cards import STAGE_CARDS, keep_stage_cards_operable  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


class _Card:
    """Records what the rule asked it to do; starts hidden and disabled, like a freshly built page."""

    def __init__(self) -> None:
        self.visible = False
        self.enabled = False

    def setVisible(self, value: bool) -> None:  # noqa: N802 - Qt spelling
        self.visible = bool(value)

    def setEnabled(self, value: bool) -> None:  # noqa: N802 - Qt spelling
        self.enabled = bool(value)


def _page_handles():
    pages: dict[str, types.SimpleNamespace] = {}
    cards: dict[str, _Card] = {}
    for page_name, attribute in STAGE_CARDS:
        page = pages.setdefault(page_name, types.SimpleNamespace())
        card = _Card()
        setattr(page, attribute, card)
        cards[attribute] = card
    return types.SimpleNamespace(**pages), cards


def test_every_stage_card_is_shown_and_enabled_whatever_the_stage_switches_say():
    handles, cards = _page_handles()
    assert all(not card.visible and not card.enabled for card in cards.values())

    touched = keep_stage_cards_operable(handles)

    assert set(touched) == {attribute for _page, attribute in STAGE_CARDS}
    for name, card in cards.items():
        assert card.visible, f"{name} is hidden while its stage is off"
        assert card.enabled, f"{name} is disabled while its stage is off"


def test_a_renamed_card_fails_loudly():
    """Skipping a missing card would leave that one gated and the rule silently half-applied."""
    handles, _cards = _page_handles()
    delattr(handles.general, "qualityPresetContainer")
    with pytest.raises(AttributeError):
        keep_stage_cards_operable(handles)


def test_no_control_is_gated_by_another_controls_checked_state():
    """The rule as code, not prose: `setVisible(...isChecked())` / `setEnabled(...isChecked())` cannot come back.

    Scanned where it happened - the entry point and the settings handlers. A state read from a checkbox (`isChecked`)
    or a switch (`isToggled`) may still decide what an ENGINE does; it may not decide whether a control is reachable.
    """
    gated: list[str] = []
    for path in (ROOT / "REAL-Video-Enhancer.py", ROOT / "src" / "ui" / "SettingsTab.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            method = getattr(node.func, "attr", "")
            if method not in ("setVisible", "setEnabled"):
                continue
            for argument in node.args:
                inner = getattr(argument, "func", None)
                if inner is not None and getattr(inner, "attr", "") in ("isChecked", "isToggled"):
                    gated.append(f"{path.name}:{node.lineno} {method}(...{inner.attr}())")
    assert gated == [], "a control is gated by another control's state: " + "; ".join(gated)
