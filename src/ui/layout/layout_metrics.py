"""Layout gutters follow the UI scale, including Qt's OWN defaults.

Why this exists (measured 2026-12-04). A layout that never
calls `setSpacing()` gets the style's `PM_LayoutVerticalSpacing` - 6 px on this host - and a style metric is a
CONSTANT. So at 160 % every control grew (33 -> 53 px measured on the RVE Settings rows) and the gutters between them
stayed 6 px: the page gets tighter the bigger the scale, which is the opposite of what a scale is for.

A `QProxyStyle` over the six layout metrics was the first attempt and it was too broad: it also rescaled the INSIDE of
toolkit controls, whose own padding is already `scaled_px()`-driven, so the shell's rail buttons grew past the design box
the window contract pins (59 px where the contract says 54, four `test_window_scale` cases red). The fix is scoped to
THIS APP's layouts instead: `capture_layout_scale()` records what every layout under a built window currently answers -
its own `spacing()`/`contentsMargins()`, or the style's metric when the layout leaves them to the default - and
`scale_layouts()` re-applies those design numbers through the factor. Toolkit-internal layouts are untouched, because
the walk starts at the window's own tree and a control's internal layout is not part of it until the control is built
with a stated number.

Cost: one walk of the window's layouts at build and one per scale change (the slider applies on release), so a drag is
one walk per pick.
"""

from __future__ import annotations

from PySide6.QtCore import QEvent, QObject
from PySide6.QtWidgets import QApplication, QLayout, QStyle, QWidget

#: Qt's "this layout left the value to the style" answer, for both spacing and margins.
#: The corner radius of a content plate - the frame around a page's content (the render queue's table, the log's
#: console). These tables read as the same object on two tabs, so they take ONE number: the queue derived its plate
#: from the card's 6 px and the console carried a 10 px literal, and the two corners disagreed by eye (2026-12-10).
#: A queue ROW keeps its own card radius; the plate's corners sit outside the row inset, so nesting is unaffected.
CONTENT_PLATE_RADIUS_PX = 10


def _style_metric(orientation_horizontal: bool) -> int:
    from PySide6.QtWidgets import QApplication

    style = QApplication.style()
    metric = (QStyle.PixelMetric.PM_LayoutHorizontalSpacing if orientation_horizontal
              else QStyle.PixelMetric.PM_LayoutVerticalSpacing)
    return int(style.pixelMetric(metric))


def _design_margins(layout: QLayout, style: QStyle | None = None) -> tuple[int, int, int, int]:
    """A layout's margins as DESIGN numbers: what it states, or the style's metric where it states nothing."""
    from PySide6.QtWidgets import QApplication

    style = style or QApplication.style()
    margins = layout.contentsMargins()
    values = (margins.left(), margins.top(), margins.right(), margins.bottom())
    metrics = (QStyle.PixelMetric.PM_LayoutLeftMargin, QStyle.PixelMetric.PM_LayoutTopMargin,
               QStyle.PixelMetric.PM_LayoutRightMargin, QStyle.PixelMetric.PM_LayoutBottomMargin)
    return tuple(int(value) if value >= 0 else int(style.pixelMetric(metric))
                 for value, metric in zip(values, metrics))


def capture_layout_scale(root: QWidget) -> int:
    """Record every layout under `root` at the size it answers NOW (the design size) and return how many were new.

    Call it once, on a window freshly built at factor 1.0. A layout that already carries a design number (one stated
    through `scale_layout`) keeps it. Idempotent: a second call after a rescale does not record the SCALED numbers,
    because the property is already there.
    """
    captured = 0
    layouts = list(root.findChildren(QLayout))
    if root.layout() is not None:
        layouts.append(root.layout())
    for layout in layouts:
        if layout.property("designSpacing") is None:
            spacing = int(layout.spacing())
            layout.setProperty("designSpacing", spacing if spacing >= 0 else _style_metric(False))
            captured += 1
        if layout.property("designMargins") is None:
            layout.setProperty("designMargins", list(_design_margins(layout)))
        # APPLY AFTER RECORDING: the number just captured is the design one, and the window may have been built while
        # the stored factor was already 1.6 - without this the pages keep the default 6 px until somebody drags the
        # slider (measured 2026-12-04: the live restart at 160 % still showed a 6 px gap).
        apply_layout_scale(layout)
    return captured


def _design_px(value: int) -> int:
    """A design length through the factor - but ZERO stays zero.

    `scaled_px(0)` answers 1 (the toolkit clamps to a minimum of one px), which is right for a width and wrong for a
    gutter: `setContentsMargins(0, 0, 0, 0)` means "no inset", not "one pixel". Routing the zeros through the clamp
    shrank every card by 2 px and cost three ribbon tests and two splitter tests before it was caught (2026-12-04).
    """
    from sli_ui_toolkit.managers import scaled_px

    return 0 if int(value) == 0 else int(scaled_px(int(value)))


def scale_layout(layout: QLayout, *, spacing: int | None = None,
                 margins: tuple[int, int, int, int] | None = None) -> QLayout:
    """State a layout's spacing/margins in DESIGN px, now and after every scale change.

    The design value is kept on the layout as a Qt property, so `apply_layout_scale` re-applies it without the caller
    holding a closure, and `capture_layout_scale` leaves it alone (a stated number beats the captured default).
    """
    if spacing is not None:
        layout.setProperty("designSpacing", int(spacing))
    if margins is not None:
        layout.setProperty("designMargins", [int(value) for value in margins])
    if spacing is not None:
        layout.setSpacing(_design_px(int(spacing)))
    if margins is not None:
        layout.setContentsMargins(*(_design_px(int(value)) for value in margins))
    return layout


def apply_layout_scale(layout: QLayout) -> None:
    """Re-apply the design numbers a layout carries (no-op for a layout nobody captured or stated)."""
    spacing = layout.property("designSpacing")
    if spacing is not None:
        layout.setSpacing(_design_px(int(spacing)))
    margins = layout.property("designMargins")
    if margins:
        layout.setContentsMargins(*(_design_px(int(value)) for value in margins))


def scale_layouts(root: QWidget) -> None:
    """Re-apply every design number under `root` (a page-local stand-in for the app-wide walk)."""
    for layout in root.findChildren(QLayout):
        apply_layout_scale(layout)


def _relayout_everything() -> None:
    """Re-apply every captured design number and re-activate the layout that carries it.

    Each layout is applied and invalidated ONCE: `QWidget.findChildren(QLayout)` returns a widget's descendant
    layouts too, so walking every widget and all its descendants applied the same layouts dozens of times
    (measured 2026-12-27 on the built shell: 3010 apply/invalidate visits over 212 real layouts). The order of the
    existing walk is kept, together with the per-widget `updateGeometry()`, so the final geometry and size hints are
    unchanged; only the duplicate layout writes and their invalidations are dropped.
    """
    try:
        from shiboken6 import getCppPointer

        def layout_key(layout):
            return getCppPointer(layout)[0]
    except Exception:                      # pragma: no cover - a host without shiboken
        def layout_key(layout):
            return id(layout)
    seen: set[int] = set()
    for widget in QApplication.allWidgets():
        layout = widget.layout()
        if layout is not None:
            key = layout_key(layout)
            if key not in seen:
                seen.add(key)
                apply_layout_scale(layout)
                layout.invalidate()
        for nested in widget.findChildren(QLayout):
            key = layout_key(nested)
            if key in seen:
                continue
            seen.add(key)
            apply_layout_scale(nested)
            nested.invalidate()
        widget.updateGeometry()


class _RelayoutOnScale(QObject):
    """One connection for the whole app: `UiScale.scale_changed` -> every captured layout."""

    def __init__(self) -> None:
        super().__init__()
        # LAZY on purpose: this module is imported from a DIALOG module, and the app must import before `toolkit_boot`
        # has put the toolkit on `sys.path` - a module-level import here stopped `python3 REAL-Video-Enhancer.py` from
        # starting at all (measured 2026-12-04: `ModuleNotFoundError: sli_ui_toolkit` at `QTcustom` import time).
        from sli_ui_toolkit.managers import UiScale

        UiScale.get_instance().scale_changed.connect(self._on_scale_changed)

    def _on_scale_changed(self, _factor: float) -> None:
        _relayout_everything()
        QApplication.sendPostedEvents(None, QEvent.Type.LayoutRequest)


_STATE: dict[str, object] = {}


def install(app=None):
    """Connect the scale walk once (idempotent). Returns the object that holds the connection."""
    holder = _STATE.get("relayout")
    if holder is None:
        holder = _RelayoutOnScale()
        _STATE["relayout"] = holder
    return holder
