"""One stepper shape app-wide: the Render Settings GPU rows build the SAME vertical-gutter field the deck rows do.

Owner report, 2026-12-04: "почему-то по всей аппе используются два разных их варианта". The app built the wide
two-button HORIZONTAL `Stepper` on the two Advanced rows (`ncnn_gpu_id`, `pytorch_gpu_id`) while every other stepped
value - the pipeline deck's interpolation multiplier and upscale scale - builds `DoubleSpinBox(show_step_buttons=True)`,
the narrow VERTICAL column Qt's own `QSpinBox` has. The toolkit keeps both layouts as documented API; the app may not.

This file pins the app's choice on real widgets:

* both rows are the deck's widget family (a CLASS assertion, never an object name), and the deck row is measured in
  the same run so "same family" is not a claim about a stand-in;
* the value/clamp/range/single-step/text behaviour is identical to the `Stepper` these rows replaced, value by value;
* the text the settings glue stores (it writes `textChanged` -> `text()`) is the same text;
* PageUp/PageDown and one wheel notch step by the same amount as the replaced control;
* Up/Down are navigation keys and leave the value alone;
* no app source constructs the horizontal `Stepper` any more.

Runs offscreen only. The two rows on a real one-GPU window (disabled with a readable reason) are `LIVE-PROOF WANTED`
in `DONE.md`.
"""

from __future__ import annotations

import ast
import sys
import types
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")

from PySide6.QtCore import QEvent, QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QKeyEvent, QWheelEvent  # noqa: E402
from sli_ui_toolkit.widgets import DoubleSpinBox, Stepper  # noqa: E402

from src.ui.pages.render_settings import RenderSettingsPage  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
ROWS = ("ncnn_gpu_id", "pytorch_gpu_id")
#: What `apply_gpu_counts` is given: enough devices for both rows to be live over `0 .. count - 1`.
COUNTS = {"ncnn_gpu_count": 5, "pytorch_gpu_count": 4}


def _settle(qapp, rounds: int = 8) -> None:
    for _ in range(rounds):
        qapp.processEvents()


@pytest.fixture()
def pages(qapp):
    """The real Render Settings page plus the real General page the deck field lives on."""
    from src.ui.theme import toolkit_boot
    from src.ui.theme import toolkit_theme
    from src.ui.pages.general_settings import GeneralSettingsPage
    from sli_ui_toolkit.ui.managers.ui_scale import UiScale

    UiScale.get_instance().set_factor(1.0)
    toolkit_boot.ensure()
    toolkit_theme.install(qapp)

    render = RenderSettingsPage()
    render_root = render.build()
    render.apply_gpu_counts(**COUNTS)
    render_root.resize(900, 700)
    render_root.show()

    general = GeneralSettingsPage()
    general_root = general.build()
    general_root.resize(900, 1200)
    general_root.show()

    _settle(qapp)
    render._test_root = render_root  # keep the roots alive for the duration of the test
    general._test_root = general_root
    return render, general


def _previous_widget(field) -> Stepper:
    """The control these rows built before: same range, same alignment, the toolkit's own documented class."""
    reference = Stepper(None, alignment=Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
    # The page hands the ids' MAXIMUM as a count-derived int; `field.maximum()` is the float a `DoubleSpinBox` reports.
    reference.setMaximum(int(field.maximum()))
    return reference


def _key(widget, key) -> QKeyEvent:
    event = QKeyEvent(QEvent.Type.KeyPress, key, Qt.KeyboardModifier.NoModifier)
    widget.keyPressEvent(event)
    return event


def _wheel(delta: int) -> QWheelEvent:
    """One wheel notch (120 = up, -120 = down), the angle Delta a real wheel event carries."""
    point = QPointF(5.0, 5.0)
    return QWheelEvent(
        point, point, QPoint(0, 0), QPoint(0, delta),
        Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase, False,
    )


# --- 1. one shape: the deck's vertical gutter ------------------------------------------------------


def test_both_gpu_rows_build_the_deck_widget_family(pages):
    """A class assertion against the page's own deck field - never the object name, never a look-alike stand-in."""
    render, general = pages
    deck = general.upscaleScaleSpinBox
    assert isinstance(deck, DoubleSpinBox), "the deck row this parity is measured against changed class"
    assert deck.STEP_LAYOUT == "vertical", "the deck field stopped being the vertical-column gutter"

    for name in ROWS:
        field = getattr(render, name)
        assert isinstance(field, DoubleSpinBox), (
            f"{name} builds {type(field).__name__}, not the deck's DoubleSpinBox(show_step_buttons=True)")
        assert type(field).STEP_LAYOUT == "vertical", f"{name} is not the vertical-gutter shape"
        assert not isinstance(field, Stepper), f"{name} still builds the wide horizontal Stepper"
        # `show_step_buttons=True` is what makes the gutter exist at all; the vertical layout is ONE column wide.
        assert field._step_gutter_width() == field.STEP_BUTTON_WIDTH, f"{name}'s gutter is not the single column"


def test_no_app_source_constructs_the_horizontal_stepper():
    """The app may not pick the second shape again: no `Stepper(...)` call anywhere under `src/`."""
    offenders = []
    for path in sorted((ROOT / "src").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            called = node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, "attr", "")
            if called == "Stepper":
                offenders.append(f"{path.relative_to(ROOT)}:{node.lineno}")
    assert not offenders, "the horizontal Stepper is built again at " + ", ".join(offenders)


# --- 2. the value the render reads: same range, clamp, step and text --------------------------------


@pytest.mark.parametrize("name", ROWS)
def test_value_range_clamp_and_step_match_the_replaced_widget(pages, name):
    render, _general = pages
    field = getattr(render, name)
    reference = _previous_widget(field)

    assert field.minimum() == reference.minimum() == 0
    assert field.maximum() == reference.maximum()
    assert field.singleStep() == reference.singleStep() == 1
    # 9 is above the range, -5 below it: both controls clamp, neither shows an id the backend cannot use.
    for value in (-5, 0, 1, 4, 9):
        field.setValue(value)
        reference.setValue(value)
        assert field.text() == reference.text(), f"{name}: value {value} reads differently"
        assert field.value() == reference.value(), f"{name}: value {value} is {field.value()} vs {reference.value()}"
        assert int(field.value()) == int(reference.value())


@pytest.mark.parametrize("name", ROWS)
def test_the_settings_glue_receives_the_same_text(pages, name):
    """`SettingsTab` stores the row's `text()` on `textChanged`; the stored option must not change shape."""
    render, _general = pages
    field = getattr(render, name)
    reference = _previous_widget(field)

    seen: list[str] = []
    field.textChanged.connect(seen.append)
    for value in (0, 1, 4, 9, -2):
        seen.clear()
        field.setValue(value)
        reference.setValue(value)
        assert field.text() == reference.text()
        if seen:
            assert seen[-1] == field.text(), f"{name}: the glue would store {seen[-1]!r}, the field shows {field.text()!r}"
        assert field.text() == str(int(field.value())), f"{name}: an integer id is still shown as an integer"


# --- 3. the keyboard and wheel contracts ------------------------------------------------------------


@pytest.mark.parametrize("name", ROWS)
def test_page_keys_step_by_the_same_amount_as_the_replaced_widget(pages, name):
    render, _general = pages
    field = getattr(render, name)
    reference = _previous_widget(field)

    field.setValue(1)
    reference.setValue(1)
    assert _key(field, Qt.Key.Key_PageUp).isAccepted()
    assert _key(reference, Qt.Key.Key_PageUp).isAccepted()
    assert field.value() == reference.value() == 2

    assert _key(field, Qt.Key.Key_PageDown).isAccepted()
    assert _key(reference, Qt.Key.Key_PageDown).isAccepted()
    assert field.value() == reference.value() == 1

    # At the bound the key is still accepted (the toolkit contract) and the value clamps.
    field.setValue(0)
    reference.setValue(0)
    _key(field, Qt.Key.Key_PageDown)
    _key(reference, Qt.Key.Key_PageDown)
    assert field.value() == reference.value() == 0


@pytest.mark.parametrize("name", ROWS)
def test_up_and_down_stay_navigation_keys(pages, name):
    """A typed field never steals Up/Down: they leave the event for row navigation and do not move the value."""
    render, _general = pages
    field = getattr(render, name)
    field.setValue(2)
    for key in (Qt.Key.Key_Up, Qt.Key.Key_Down):
        event = _key(field, key)
        assert not event.isAccepted(), f"{name}: {key} was swallowed instead of left for navigation"
        assert field.value() == 2, f"{name}: {key} changed the value"


@pytest.mark.parametrize("name", ROWS)
def test_one_wheel_notch_steps_like_the_replaced_widget(pages, name):
    render, _general = pages
    field = getattr(render, name)
    reference = _previous_widget(field)
    # The app's window policy makes every value-stepping control ignore the wheel until it has focus (`showing a page`
    # scrolls it instead - 2026-11-22). That gate lives on the widget, so it is switched off here to measure the
    # STEP the toolkit contract states; `tests/test_window_policies.py` owns the policy itself.
    field.setWheelRequiresFocus(False)
    reference.setWheelRequiresFocus(False)

    field.setValue(1)
    reference.setValue(1)
    field.wheelEvent(_wheel(120))
    reference.wheelEvent(_wheel(120))
    assert field.value() == reference.value() == 2, f"{name}: one notch up is not one step"

    field.wheelEvent(_wheel(-120))
    reference.wheelEvent(_wheel(-120))
    assert field.value() == reference.value() == 1, f"{name}: one notch down is not one step"

    field.setValue(field.maximum())
    field.wheelEvent(_wheel(120))
    assert field.value() == field.maximum(), f"{name}: the wheel ran past the backend's maximum id"
