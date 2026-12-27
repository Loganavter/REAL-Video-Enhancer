"""A page is laid out for the box it gets, before its first frame.

The shell insets its page stack (`PAGE_INSET_H`/`PAGE_INSET_V`, the number the deleted window stylesheet's
`QStackedWidget{padding:5px 10px}` used to supply), and the fit pass exists so a page is laid out for its real size
even while a `QStackedLayout` in StackOne mode only lays out the page it shows.

The pass used the stack's OUTER rect: 2*PAGE_INSET_H wider and 2*PAGE_INSET_V taller than the box a page actually
gets. Every page was therefore laid out for a box it never has, Qt's own layout pass corrected it afterwards, and the
correction showed as content moving by the inset the first time the page was touched (measured 2026-11-23).

These pins state the invariant instead: after a show and after a resize, every page's geometry IS the stack's
contents rect, and no later event-loop turn changes it.
"""

from __future__ import annotations

import sys
import types

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication, QMainWindow, QWidget  # noqa: E402


def _shell():
    if "resources_rc" not in sys.modules:
        sys.modules["resources_rc"] = types.ModuleType("resources_rc")
    from src.ui.theme import toolkit_boot
    from src.ui.theme import toolkit_theme
    from src.ui.shell.window import MainWindowShell

    app = QApplication.instance() or QApplication([])
    toolkit_boot.ensure()
    toolkit_theme.install(app)
    window = QMainWindow()
    MainWindowShell().build(window)
    window.resize(1163, 900)
    window.show()
    for _ in range(5):
        app.processEvents()
    return app, window


def _assert_pages_fill_the_contents_rect(window) -> None:
    stack = window.page_handles.menu.stackedWidget
    box = stack.contentsRect()
    assert box != stack.rect(), "the stack must keep its page inset, or this pin measures nothing"
    for index in range(stack.count()):
        page = stack.widget(index)
        assert page.geometry() == box, (
            f"page {index} ({type(page).__name__}) is laid out for {page.geometry().getRect()}, but the box it gets is "
            f"{box.getRect()} - the first frame is laid out for a size the page never has and the correction moves it"
        )


def test_every_page_keeps_the_box_it_gets_after_show():
    _app, window = _shell()
    _assert_pages_fill_the_contents_rect(window)
    window.close()


def test_a_resize_does_not_leave_a_correction_for_the_next_turn():
    """The fit pass must land the final geometry itself; a value that still changes on the next turn is a visible move."""
    app, window = _shell()
    stack = window.page_handles.menu.stackedWidget
    window.resize(980, 760)
    before = [stack.widget(index).geometry().getRect() for index in range(stack.count())]
    for _ in range(6):
        app.processEvents()
    after = [stack.widget(index).geometry().getRect() for index in range(stack.count())]
    assert before == after, "a page's geometry changed after the resize settled - that is the jump the user sees"
    _assert_pages_fill_the_contents_rect(window)
    window.close()


def test_a_page_switch_leaves_nothing_to_correct_on_the_next_turn():
    """Switching pages is a layout pass of its own: the shown page's geometry is right immediately, but the queued
    LayoutRequest that would lay its contents out for that geometry is not - one frame of the previous box, which reads
    as content moving by the page inset the moment the page is touched. The shell settles the shown page in the same
    turn, deeply, because the scroll area's content widget can already be the final size and then never re-runs its own
    layout (measured on the settings page: a top tab host 1000x766 -> 1008x777 on the next turn).
    """
    app, window = _shell()
    stack = window.page_handles.menu.stackedWidget

    def snapshot(page):
        return [(type(child).__name__, child.objectName(), child.geometry().getRect())
                for child in page.findChildren(QWidget)]

    for index in range(stack.count()):
        stack.setCurrentIndex(index)
        page = stack.widget(index)
        before = snapshot(page)
        for _ in range(4):
            app.processEvents()
        after = snapshot(page)
        assert before == after, (
            f"page {index} ({type(page).__name__}) still changed its contents after the switch settled - that is the "
            "one-frame geometry the user sees as content moving"
        )
    window.close()


def _spy_fit(monkeypatch, window):
    """Count fit() passes and deep settle_layout calls without touching C++ widget methods."""
    from sli_ui_toolkit.managers import settle_layout as real_settle

    stack = window.page_handles.menu.stackedWidget
    counts = {"fit": 0, "settle": 0}

    def counting_settle(*args, **kwargs):
        # Only the shell's page settle is one page with deep=True; pages like Settings settle their own scroll
        # areas with a different call shape and are not what this spy is counting.
        if len(args) == 1 and kwargs.get("deep") is True:
            counts["settle"] += 1
        return real_settle(*args, **kwargs)

    monkeypatch.setattr("sli_ui_toolkit.managers.settle_layout", counting_settle)
    fit_object = window._page_stack_fit
    original_fit = fit_object.fit

    def counting_fit(only=None, force_settle=False):
        counts["fit"] += 1
        return original_fit(only=only, force_settle=force_settle)

    monkeypatch.setattr(fit_object, "fit", counting_fit)
    return counts, stack


class _RecordingPage(QWidget):
    """A page whose own setGeometry writes are counted (a Python subclass, so the counter is its method)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.geometry_writes = 0

    def setGeometry(self, *args):
        self.geometry_writes += 1
        return super().setGeometry(*args)


def _page_snapshot(page):
    return [(type(child).__name__, child.objectName(), child.geometry().getRect())
            for child in page.findChildren(QWidget)]


def test_a_repeated_fit_with_the_same_box_does_no_geometry_work(monkeypatch):
    """A fit that finds every page already at the stack contents rect must not rewrite or re-settle anything."""
    app, window = _shell()
    counts, stack = _spy_fit(monkeypatch, window)
    probe = _RecordingPage()
    stack.addWidget(probe)
    for _ in range(4):
        app.processEvents()
    box = stack.contentsRect()
    for index in range(stack.count()):
        stack.widget(index).setGeometry(box)
    probe.geometry_writes = 0
    counts["fit"] = 0
    counts["settle"] = 0

    fit = window._page_stack_fit.fit
    fit()
    fit()

    assert counts["fit"] == 2
    assert probe.geometry_writes == 0, "a no-op fit rewrote page geometry"
    assert counts["settle"] == 0, "a no-op fit re-ran the deep settle_layout walk"
    window.close()


def test_a_resize_updates_all_pages_without_resettling_the_qt_laid_out_current_page(monkeypatch):
    """Normal window resize: Qt lays the visible page out synchronously; the fit pass only corrects the hidden
    pages, and the second pass on the same box is a no-op."""
    app, window = _shell()
    counts, stack = _spy_fit(monkeypatch, window)
    probe = _RecordingPage()
    stack.addWidget(probe)
    for _ in range(4):
        app.processEvents()
    page = stack.currentWidget()
    before = _page_snapshot(page)
    probe.geometry_writes = 0
    counts["fit"] = 0
    counts["settle"] = 0

    window.resize(1010, 830)

    box = stack.contentsRect()
    for index in range(stack.count()):
        assert stack.widget(index).geometry() == box, (
            f"page {index} was left on {stack.widget(index).geometry().getRect()} after resize, expected {box.getRect()}")
    assert counts["settle"] == 0, (
        "a resize re-ran the deep settle on a page Qt had already laid out for the new box - the redundant walk the "
        "fit pass used to do on every resize")
    assert probe.geometry_writes == 1, "the hidden probe page was not given the new box exactly once"
    for _ in range(4):
        app.processEvents()
    assert before != _page_snapshot(page), "the resize did not change the visible page's child layout at all"
    after_resize = _page_snapshot(page)
    probe.geometry_writes = 0
    counts["fit"] = 0
    counts["settle"] = 0
    window._page_stack_fit.fit()
    assert counts == {"fit": 1, "settle": 0}, "a repeat fit on the same box did work again"
    assert probe.geometry_writes == 0, "a repeat fit rewrote geometry already at the box"
    assert _page_snapshot(page) == after_resize, "a repeat fit changed the settled page"
    window.close()


def test_a_hidden_scale_cycle_settles_page_children_on_reshow(monkeypatch):
    """Hide -> factor cycle -> show must leave no page child one event-loop turn stale.

    While the window is hidden, scale_changed still reaches page-local geometry hooks (e.g. the encoder log row's
    fixed height). The stack's Show can be delivered before the window is visible, so its deep settle runs against
    children whose scroll-area viewport is still sized for a hidden factor and only corrects on the next turn. The
    window's own Show re-settles after Qt's show pass (measured 2026-12-27: encoder_options.scrollArea_6 viewport
    66x73 -> 66x48, 3 stale children on the settings encoder page).
    """
    from sli_ui_toolkit.managers import UiScale

    app, window = _shell()
    counts, stack = _spy_fit(monkeypatch, window)
    scale = UiScale.get_instance()
    try:
        # Settle every page once before hiding, so the snapshots below are canonical; leave the process page current,
        # because its encoder sub-tab's scroll area is the child whose viewport goes stale on a hidden scale cycle.
        proc_index = 2
        for index in range(stack.count()):
            stack.setCurrentIndex(index)
            for _ in range(4):
                app.processEvents()
        stack.setCurrentIndex(proc_index)
        for _ in range(4):
            app.processEvents()
        encoder_area = [c for c in stack.widget(proc_index).findChildren(QWidget)
                        if c.objectName() == "scrollArea_6"][0]
        canonical_viewport = encoder_area.viewport().geometry().getRect()

        counts["fit"] = 0
        counts["settle"] = 0
        window.hide()
        for _ in range(3):
            app.processEvents()
        for factor in (1.5, 2.0, 0.75, 1.0):
            scale.set_factor(factor)
            for _ in range(2):
                app.processEvents()
        assert counts["settle"] == 0, "a hidden scale cycle must not deep-settle the hidden pages"

        counts["fit"] = 0
        counts["settle"] = 0
        window.show()
        for _ in range(4):
            app.processEvents()
        assert counts["settle"] >= 1, "re-show did not re-settle the current page after Qt's show pass"
        assert encoder_area.viewport().geometry().getRect() == canonical_viewport, (
            f"the encoder scroll viewport stayed at {encoder_area.viewport().geometry().getRect()} after re-show, "
            f"instead of {canonical_viewport} - one event-loop turn stale")

        # Switching away and back must not uncover a sub-layout that was still stale after re-show.
        other = 0 if proc_index != 0 else 1
        stack.setCurrentIndex(other)
        for _ in range(3):
            app.processEvents()
        stack.setCurrentIndex(proc_index)
        switched_snapshot = _page_snapshot(stack.widget(proc_index))
        for _ in range(4):
            app.processEvents()
        assert switched_snapshot == _page_snapshot(stack.widget(proc_index)), (
            "a page still changed its children on the turn after the re-show + switch")

        # The visible resize gain from PR #120 is unchanged: no deep settle on resize.
        counts["fit"] = 0
        counts["settle"] = 0
        for size in ((1010, 830), (980, 760), (1163, 900)):
            window.resize(*size)
        assert counts["settle"] == 0, "re-show reintroduced the deep settle on visible resize"
    finally:
        scale.set_factor(1.0)
        window.close()


def test_a_page_switch_settles_exactly_once_and_leaves_geometry_stable(monkeypatch):
    app, window = _shell()
    counts, stack = _spy_fit(monkeypatch, window)
    start = stack.currentIndex()
    for offset in range(1, stack.count()):
        target = (start + offset) % stack.count()
        counts["fit"] = 0
        counts["settle"] = 0
        stack.setCurrentIndex(target)
        page = stack.widget(target)
        assert counts["settle"] == 1, (
            f"switching to page {target} ran {counts['settle']} settle passes, expected exactly one")
        assert counts["fit"] >= 1, "page switch did not run the fit pass"
        box = stack.contentsRect()
        assert page.geometry() == box
        before = _page_snapshot(page)
        for _ in range(4):
            app.processEvents()
        assert before == _page_snapshot(page), "switched page still moved after the switch turn"
        counts["fit"] = 0
        counts["settle"] = 0
        window._page_stack_fit.fit(only=page)
        assert counts == {"fit": 1, "settle": 1}, "an explicit switch fit did not settle its target once"
    window.close()


def _geometry_by_type_and_name(widget):
    """Grouped child geometry/visibility so two shells can be compared without depending on QObject ids."""
    grouped = {}
    for child in widget.findChildren(QWidget):
        key = (type(child).__name__, child.objectName())
        grouped.setdefault(key, []).append((child.geometry().getRect(), child.isVisible()))
    return {key: sorted(values) for key, values in grouped.items()}


def _visit_every_page(app, window):
    stack = window.page_handles.menu.stackedWidget
    for index in range(stack.count()):
        stack.setCurrentIndex(index)
        for _ in range(4):
            app.processEvents()
    stack.setCurrentIndex(2)
    for _ in range(4):
        app.processEvents()


def test_a_hidden_scale_cycle_settles_collapsed_pane_children_like_a_fresh_shell():
    """After hide -> scale cycle -> show -> 0.75 every page child matches a fresh shell at 0.75.

    The hidden video-info pipeline card (collapsed while no plan states it) grew to the 2.0 minimum (220 px at 0.75
    instead of the fresh shell's factor box) and kept that box when the factor dropped: Qt layouts skip hidden items,
    so its own minimum shrinking never resized it, and its ribbon cells kept the taller box's rows. The compact queue
    pin kept another factor's fixed width, and hidden pages carried residual children until visited. Fresh and dirty
    trees must agree after the cycle, including repeated cycles.
    """
    from sli_ui_toolkit.managers import UiScale

    scale = UiScale.get_instance()
    before = scale.factor()
    try:
        scale.set_factor(1.0)
        app, fresh_window = _shell()
        _visit_every_page(app, fresh_window)
        scale.set_factor(0.75)
        for _ in range(4):
            app.processEvents()
        _visit_every_page(app, fresh_window)
        fresh_stack = fresh_window.page_handles.menu.stackedWidget
        fresh_pages = {
            index: _geometry_by_type_and_name(fresh_stack.widget(index))
            for index in range(fresh_stack.count())
        }
        fresh_card = [child for child in fresh_stack.widget(2).findChildren(QWidget)
                      if child.objectName() == "videoInfoPipelineCard"][0]
        canonical_card = fresh_card.geometry().getRect()
        fresh_window.close()
        for _ in range(3):
            app.processEvents()

        scale.set_factor(1.0)
        for _ in range(2):
            app.processEvents()
        app, window = _shell()
        _visit_every_page(app, window)
        for _ in range(2):
            window.hide()
            for _ in range(3):
                app.processEvents()
            for factor in (1.5, 2.0, 0.75, 1.0):
                scale.set_factor(factor)
                for _ in range(2):
                    app.processEvents()
            window.show()
            for _ in range(4):
                app.processEvents()
        scale.set_factor(0.75)
        for _ in range(4):
            app.processEvents()
        _visit_every_page(app, window)
        stack = window.page_handles.menu.stackedWidget
        dirty_card = [child for child in stack.widget(2).findChildren(QWidget)
                      if child.objectName() == "videoInfoPipelineCard"][0]
        assert dirty_card.geometry().getRect() == canonical_card, (
            f"the collapsed video-info card is {dirty_card.geometry().getRect()} after the hidden scale cycles, "
            f"not the fresh shell's {canonical_card} at 0.75")
        for index in range(stack.count()):
            page = stack.widget(index)
            assert _geometry_by_type_and_name(page) == fresh_pages[index], (
                f"page {index} ({type(page).__name__}) still differs from a fresh shell at 0.75 after the hidden "
                "scale cycle and visiting every page")
        window.close()
    finally:
        scale.set_factor(before)


def test_collapsed_preview_children_match_a_fresh_shell_after_hidden_scale_cycles():
    """The collapsed preview pane's hidden subtree follows the factor too, across repeated hide/scale/show cycles.

    `processInfoContainer` is hidden when the band is collapsed; its preview surface and controls otherwise keep the
    geometry of the factor they had before collapsing and never see the scale changes (measured 2026-12-27 at 0.75:
    previewSubContainer 1048x667 vs 1048x131, VideoPreview 1048x333 vs 1048x63).
    """
    from sli_ui_toolkit.managers import UiScale

    scale = UiScale.get_instance()
    before = scale.factor()
    try:
        scale.set_factor(1.0)
        app, fresh_window = _shell()
        fresh_shell = fresh_window._page_stack_fit._shell
        _visit_every_page(app, fresh_window)
        scale.set_factor(0.75)
        for _ in range(4):
            app.processEvents()
        _visit_every_page(app, fresh_window)
        fresh_shell.procPage_page.set_preview_collapsed(True)
        for _ in range(4):
            app.processEvents()
        fresh_pane = [child for child in fresh_window.page_handles.menu.stackedWidget.widget(2).findChildren(QWidget)
                      if child.objectName() == "processInfoContainer"][0]
        fresh_children = _geometry_by_type_and_name(fresh_pane)
        fresh_window.close()
        for _ in range(3):
            app.processEvents()

        scale.set_factor(1.0)
        for _ in range(2):
            app.processEvents()
        app, window = _shell()
        shell = window._page_stack_fit._shell
        _visit_every_page(app, window)
        shell.procPage_page.set_preview_collapsed(True)
        for _ in range(4):
            app.processEvents()
        for _ in range(2):
            window.hide()
            for _ in range(3):
                app.processEvents()
            for factor in (1.5, 2.0, 0.75, 1.0):
                scale.set_factor(factor)
                for _ in range(2):
                    app.processEvents()
            window.show()
            for _ in range(4):
                app.processEvents()
        scale.set_factor(0.75)
        for _ in range(4):
            app.processEvents()
        _visit_every_page(app, window)
        pane = [child for child in window.page_handles.menu.stackedWidget.widget(2).findChildren(QWidget)
                if child.objectName() == "processInfoContainer"][0]
        assert _geometry_by_type_and_name(pane) == fresh_children, (
            "the collapsed preview pane's children still differ from a fresh shell at 0.75 after repeated hidden "
            "scale cycles")
        window.close()
    finally:
        scale.set_factor(before)
