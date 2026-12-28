"""Combobox layout policy: one design height and a pane-aware width cap.

Both rules are layout policy, not widget code. Their tests and call sites import this module.

Height (measured 2026-11-28): the built shell carried two combobox heights - fourteen at 33 px (their own hint,
untouched) and six at 30 px capped by the General page's settings-row literal, which is BELOW the toolkit's
``minimumSizeHint().height()`` of 33. A field shorter than its own minimum is the squashed chevron the window showed.
The number is stated once here as the toolkit's design height, ``ComboBox.BASE_HEIGHT`` - the control's contract (the
plate stroke, the vertical padding and the 12 pt line all live inside it). The app does not invent a second one and
does not lower the toolkit's from a page. A page that sizes a combo resolves this through ``scaled_px`` at apply
time, never at import. ``ScrollableComboBox`` is the toolkit's second combo family and states the same 33 in its
constructor; the app does not build one today (measured 2026-11-28: zero instances in the shell), so this module only
carries the design number.

Width: the field's width is its longest item (a field that elides its own selected text is a bug), and a long item -
a model name, an encoder string - would otherwise push the row past the pane. The cap is the space the row can
actually give the field: the nearer of the pane's content width and the row's own width, less the layout margins,
the other items' hints and the spacing between them.

The PANE is an input and not only the row (measured 2026-11-24): a `Maximum` combo is clamped into the row's
minimum hint, so the row's width is partly the cap's own output and reading it back is circular. The loop had two
visible ends in the process column at 1.0:

* enabling upscale makes the vertical scrollbar appear, the viewport drops 478 -> 470, and the row - laid out at the
  wider pre-scrollbar pass - kept its 438 px: the content settled at 478 against a 470 viewport, so every field in the
  General tab was clipped at the column's edge;
* a return from Settings re-laid the row at a transiently wider width, the cap took it as a new floor (+8), and the
  content grew to 486. It never came back, because nothing recomputed the cap once the row stopped resizing.

The pane's viewport is not derived from the cap, so it is the stable input: the cap follows it, and a viewport resize
(the scrollbar appearing is one) re-applies. Where a row has no enclosing scroll area (a dialog, a test stand) the
row's own width stays the only statement available.
"""

from __future__ import annotations

from PySide6.QtCore import QEvent, QObject
from PySide6.QtWidgets import QAbstractScrollArea, QSizePolicy, QWidget

from sli_ui_toolkit.managers import scaled_px
from sli_ui_toolkit.widgets import ComboBox

#: The one combobox height, in DESIGN px: the toolkit's own minimum, so no host row can squeeze a field below it.
COMBO_HEIGHT_PX = ComboBox.BASE_HEIGHT


def apply_combo_height(combo) -> None:
    """Give ``combo`` exactly the one design height at the factor in force now.

    Both bounds, not a hint: a combo lays out with ``Fixed`` vertical policy and a layout would otherwise hand it the
    row's spare height, or - the 2026-11-28 defect - a shorter row's maximum and clip it. This is re-run on every
    scale change by the page's ``ScaleFollower``, so the height follows the factor like the rest of the row.
    """
    height = scaled_px(COMBO_HEIGHT_PX)
    combo.setMinimumHeight(height)
    combo.setMaximumHeight(height)


def _pane_anchor(row: QWidget) -> QWidget | None:
    """The scroll viewport `row` is laid out inside, or None when the row lives outside a scroll area."""
    widget = row.parentWidget()
    while widget is not None:
        ancestor = widget.parentWidget()
        if isinstance(ancestor, QAbstractScrollArea):
            return ancestor.viewport()
        if ancestor is None:
            return None
        widget = ancestor
    return None


def _pane_content_width(row: QWidget) -> int | None:
    """The width the pane gives `row`'s row: the enclosing viewport less every layout margin above the row.

    The row's own layout margins are NOT included - the caller subtracts them once, so the two answers (row width and
    pane width) are compared on the same terms. None means "no scroll area above this row".
    """
    insets = 0
    widget = row.parentWidget()
    while widget is not None:
        layout = widget.layout()
        if layout is not None:
            margins = layout.contentsMargins()
            insets += margins.left() + margins.right()
        ancestor = widget.parentWidget()
        if isinstance(ancestor, QAbstractScrollArea):
            return max(0, ancestor.viewport().width() - insets)
        if ancestor is None:
            return None
        widget = ancestor
    return None


class _RowWidthCap(QObject):
    def __init__(self, combo) -> None:
        super().__init__(combo)
        self._combo = combo
        parent = combo.parentWidget()
        if parent is not None:
            parent.installEventFilter(self)
        # The pane's viewport changes when a scrollbar appears or the window resizes without the row changing width;
        # without this subscription the cap would keep the pre-scrollbar answer (the 478 -> 470 case above).
        anchor = _pane_anchor(parent) if parent is not None else None
        if anchor is not None:
            anchor.installEventFilter(self)
        # The combo's own hint changes with its items; a `Maximum` policy alone let the row hand it spare space
        # (measured 231 px for a 139 px hint), so the cap is computed here, not delegated to the policy.
        combo.installEventFilter(self)
        changed = getattr(combo, "itemsChanged", None)
        if changed is not None:
            changed.connect(self.apply)
        self._activating_layout = False
        self.apply()

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 - Qt API
        if event.type() in (QEvent.Type.Resize, QEvent.Type.Show, QEvent.Type.LayoutRequest):
            self.apply()
        return False

    def available_width(self) -> int:
        """The width the combo may take: the tighter of its row and the pane the row sits in."""
        parent = self._combo.parentWidget()
        layout = parent.layout() if parent is not None else None
        if parent is None or layout is None:
            return 0
        margins = layout.contentsMargins()
        occupied = 0
        others = 0
        for index in range(layout.count()):
            item = layout.itemAt(index)
            widget = item.widget() if item is not None else None
            if widget is self._combo or widget is None:
                continue
            others += 1
            if (
                bool(widget.property("sliYieldsToCombo"))
                or widget.sizePolicy().horizontalPolicy() == QSizePolicy.Policy.Ignored
            ):
                # A yielding label (the stage-card model captions) keeps its own floor and lets the combo take its
                # content width first: count the floor, not the full label hint that used to squeeze the field.
                occupied += max(0, widget.minimumWidth())
            else:
                occupied += item.sizeHint().width()
        spacing = layout.spacing() * max(0, others)
        frame = margins.left() + margins.right() + occupied + spacing
        row_room = parent.width() - frame
        pane = _pane_content_width(parent)
        pane_room = pane - frame if pane is not None else row_room
        # `min`, never the pane alone: a combo can share its row with widgets the loop above does not count (a sibling
        # OF the row, not an item in it), and the pane knows nothing about them. Tightening only, never widening.
        if row_room > 0 and pane_room > 0:
            return min(row_room, pane_room)
        return max(row_room, pane_room)

    def apply(self) -> None:
        available = self.available_width()
        # The toolkit's sizeHint is the longest item + left padding + arrow area; no fixed
        # pixel floor here either, so a short list ("mkv", "mp4") gets a short field instead
        # of a hardcoded 96/100 px button.
        wanted = max(1, self._combo.sizeHint().width())
        if available <= 0:
            # Not laid out yet (or a standalone widget): do not keep the stale cap from the
            # empty-item construction pass; let the content hint stand until the row has room.
            cap = wanted
        else:
            cap = min(available, wanted)
        changed = self._combo.maximumWidth() != cap
        if changed:
            self._combo.setMaximumWidth(cap)
            self._activate_row_layout()

    def _activate_row_layout(self) -> None:
        """Re-run the row's layout now that its combo cap changed.

        `setMaximumWidth` only posts a LayoutRequest: a synchronous reader in the same event turn (a panel
        snapshot taken while a stage opens, measured 2026-12-28) still sees the combo at the old, narrower
        width and paints its text as an ellipsis until the next event-loop pass. Activating the row's layout
        places the combo and its yielding label at the new cap immediately. The guard stops the Resize event
        this causes from re-entering the activation.
        """
        if self._activating_layout:
            return
        parent = self._combo.parentWidget()
        # A hidden row is not laid out by Qt yet (its geometry is the placeholder box); forcing its layout here
        # would assign the combo that placeholder width on a page switch/scale and move it one turn later.
        if parent is None or not parent.isVisible():
            return
        layout = parent.layout()
        if layout is None or layout.indexOf(self._combo) < 0:
            return
        self._activating_layout = True
        try:
            layout.activate()
        finally:
            self._activating_layout = False


def cap_combo_to_row(combo) -> None:
    """Cap `combo` at the width its row can give it; idempotent."""
    if combo is None or getattr(combo, "_row_width_cap", None) is not None:
        return
    combo.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
    combo._row_width_cap = _RowWidthCap(combo)


__all__ = ["COMBO_HEIGHT_PX", "apply_combo_height", "cap_combo_to_row"]
