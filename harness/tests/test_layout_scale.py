"""Gutters follow the UI scale — both the ones a page states and the ones it leaves to Qt.

Owner, 2026-12-04: "нормально что у нас расстояние между контроллами не скейлится? Вррде у blinktable нигде подобной
проблемы нет." It was not normal, and it was measurable on the running app: at 160 % the RVE Settings rows grew
33 -> 53 px while the gap between them stayed 6 px, because a layout that never states a spacing asks the STYLE for one
and a style metric is a constant.

The first attempt was a `QProxyStyle` over the six layout metrics. It fixed the gaps and broke the shell: the proxy also
rescaled the INSIDE of toolkit controls (whose padding is already `scaled_px()`-driven), so the rail buttons came out
59 px where the window contract pins 54 and four `test_window_scale` cases went red. The mechanism is therefore scoped to
this app's own tree: `capture_layout_scale(window)` records what each layout answers at build (its own number, or the
style's default where it states none) and `scale_layouts` re-applies them through the factor.

This file pins that: the capture, the live re-apply, a stated design number, and the rule that a zero stays a zero.

Red-before: no capture existed, so `PM_LayoutVerticalSpacing`'s 6 px was used at every factor, and an explicit
`setSpacing(10)` was a literal nothing re-applied on a live change.
"""

from __future__ import annotations

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication, QVBoxLayout, QWidget

from sli_ui_toolkit.ui.managers.ui_scale import UiScale

from src.ui import layout_metrics


@pytest.fixture(autouse=True)
def restore_factor():
    before = UiScale.get_instance().factor()
    yield
    UiScale.get_instance().set_factor(before)


@pytest.fixture(autouse=True)
def walk_connected(qapp):
    return layout_metrics.install()


@pytest.fixture()
def page(qapp):
    """A window-shaped tree with one column whose spacing nobody states: the settings rows' situation."""
    root = QWidget()
    root.setObjectName("probeRoot")
    column = QVBoxLayout(root)
    column.setContentsMargins(0, 0, 0, 0)
    for _ in range(3):
        child = QWidget(root)
        column.addWidget(child)
    root.resize(240, 240)
    root.show()
    qapp.processEvents()
    yield root, column
    root.close()
    root.deleteLater()
    qapp.processEvents()


def _style_spacing() -> int:
    from PySide6.QtWidgets import QStyle

    return int(QApplication.style().pixelMetric(QStyle.PixelMetric.PM_LayoutVerticalSpacing))


def test_a_captured_default_gutter_follows_the_factor(page):
    root, column = page
    UiScale.get_instance().set_factor(1.0)
    layout_metrics.capture_layout_scale(root)
    design = int(column.property("designSpacing"))
    assert design == _style_spacing() > 0, "the capture must record the default the layout was built with"

    UiScale.get_instance().set_factor(1.6)
    assert column.spacing() == pytest.approx(design * 1.6, abs=2), (
        f"the captured gutter did not scale: design {design} -> {column.spacing()}")


def test_a_live_change_reaches_a_layout_that_already_existed(page):
    """Pages are built once: a factor picked in Settings must reach the gutters without a rebuild."""
    root, column = page
    UiScale.get_instance().set_factor(1.0)
    layout_metrics.capture_layout_scale(root)
    before = column.spacing()

    UiScale.get_instance().set_factor(1.5)          # the slider's apply path, no explicit invalidate here
    QApplication.processEvents()
    after = column.spacing()

    assert before > 0
    assert after == pytest.approx(before * 1.5, abs=2), f"a live change left the gutter at {after}"


def test_a_stated_design_number_wins_and_scales(page):
    root, column = page
    layout_metrics.scale_layout(column, spacing=10, margins=(0, 4, 0, 4))
    layout_metrics.capture_layout_scale(root)        # already stated: the capture must not overwrite it

    UiScale.get_instance().set_factor(1.0)
    layout_metrics.apply_layout_scale(column)
    assert column.spacing() == pytest.approx(10, abs=1)

    UiScale.get_instance().set_factor(1.6)
    layout_metrics.apply_layout_scale(column)
    assert column.spacing() == pytest.approx(16, abs=1), "a stated design number did not scale"


def test_zero_stays_zero(page):
    """`scaled_px(0)` answers 1; a gutter of zero is a statement, not a length to grow."""
    root, column = page
    layout_metrics.scale_layout(column, spacing=0, margins=(0, 0, 0, 0))
    UiScale.get_instance().set_factor(2.0)
    layout_metrics.apply_layout_scale(column)

    assert column.spacing() == 0, "a zero gutter grew"
    assert column.contentsMargins().left() == 0, "a zero margin grew"
