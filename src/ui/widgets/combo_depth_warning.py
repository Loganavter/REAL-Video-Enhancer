"""Warn when a combo's chosen bit depth is below the source's, without touching the toolkit.

The pixel-format combo is a toolkit `ComboBox`; its field painting and its pooled dropdown rows
belong to the toolkit, so this host-side helper draws OVER them instead of inside them - the same
shape the sibling app uses for its Find Action highlight (`ui/actions/widget_pulse.py`: a transparent
overlay widget parented above the target, and `combo_reveal.py` pulses a dropdown row exactly this
way). Two overlays, both mouse-transparent:

* a frame child of the combo itself, stroked on the field's own rect - it follows the field through
  moves, resizes and scrolling with no tick at all, because a child shares its parent's geometry;
* a wash over the recommended row, parented to the dropdown flyout (the rows' flyout ancestor, as in
  the sibling app). Rows are pooled slots that rebind on scroll, so while the dropdown is open a short
  timer re-derives the recommended row's rect and tooltip from `dropdown_row_widget()` - the tooltip
  must follow the ITEM, a pooled slot bound to another item must not keep it.

The decision itself is pure (`depth_warning_state`) so the rule is testable without a window: the
warning fires only when the chosen depth is BELOW the source's (a higher delivery depth does not
lose colour depth; a lower one does), and the recommended row is the source's own chroma at the
source's depth - or the closest depth that chroma offers when the source is deeper than any item.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass

from PySide6.QtCore import QCoreApplication, QEvent, QObject, QPoint, QRect, QTimer, Qt
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QWidget

from sli_ui_toolkit.theme import ThemeManager
from sli_ui_toolkit.managers import scaled_px

from ...media.encode_plan import PIXEL_FORMAT_ITEMS
from ...media.video_probe import source_bit_depth

#: How often the open dropdown's recommended row is re-derived. The pulse overlay in the sibling app
#: recomputes its rect on a timer for the same reason (a scrolling list moves the row under it).
ROW_TICK_MS = 40

#: The recommended row's wash: this blue at this alpha - a light blue tint on a dark row and a pale
#: blue on a light one. Fixed, not the `accent` token: RVE's accent is the monochrome white of its
#: looks, and the wash's job is to read as blue. Under the row's own text (the overlay is
#: mouse-transparent and paints no text).
RECOMMENDED_ALPHA = 56
RECOMMENDED_BLUE = "#4a9eda"

#: Fallback when the palette carries no error token (both shipped palettes define `progress.error`,
#: the toolkit's own semantic error colour: pastel red on dark, a strong red on light).
WARNING_FALLBACK = "#e57373"

_WARNING_KEY = (
    "Warning: the selected bit depth ({chosen} bit) is below the source video's ({depth} bit). "
    "This can shift colours in the output. In most cases we recommend using the source bit depth. "
    "If you know what you are doing, you can turn this warning off in the Settings."
)
_RECOMMENDED_KEY = "This is the recommended setting"


@dataclass(frozen=True)
class DepthWarningState:
    """One refresh's decision: whether to warn, and which row (if any) is the recommended one."""

    active: bool
    source_depth: int
    chosen_depth: int | None
    recommended_index: int  # -1 = none
    enabled: bool


def _item_depth(label: str) -> int:
    return source_bit_depth(PIXEL_FORMAT_ITEMS.get(label, label))


def _chroma_of(text: str) -> str | None:
    """The 420/422/444 a format name (or combo label) speaks, or None when it speaks none."""
    lowered = str(text or "").lower()
    match = re.search(r"(420|422|444)p", lowered)
    if match:
        return match.group(1)
    # The hardware spellings of a 4:2:0 frame: P010 is 10-bit 420, NV12 its 8-bit sibling.
    if "p010" in lowered or "nv12" in lowered:
        return "420"
    return None


def depth_warning_state(
    *,
    source_format: str,
    chosen_depth: int | None,
    item_labels: list[str],
    enabled: bool = True,
) -> DepthWarningState:
    """Decide the warning and the recommended row from the source format and the combo's items.

    `active` is strictly "chosen below source" (2026-12-13: a higher delivery depth is harmless,
    a lower one throws colour depth away). The recommended row exists whenever the feature is on
    and a source is known - also when the choice already matches it, so the row can say "this
    one" instead of silently agreeing.
    """
    source_depth = source_bit_depth(source_format)
    active = bool(
        enabled
        and source_format
        and chosen_depth is not None
        and int(chosen_depth) < source_depth
    )
    recommended = -1
    if enabled and source_format and item_labels:
        chroma = _chroma_of(source_format)
        candidates = [
            index
            for index, label in enumerate(item_labels)
            if chroma is None or _chroma_of(label) == chroma
        ] or list(range(len(item_labels)))
        depths = {index: _item_depth(item_labels[index]) for index in candidates}
        exact = [index for index in candidates if depths[index] == source_depth]
        if exact:
            recommended = exact[0]
        else:
            below = [index for index in candidates if depths[index] < source_depth]
            recommended = (
                max(below, key=lambda index: depths[index])
                if below
                else min(candidates, key=lambda index: depths[index])
            )
    return DepthWarningState(
        active=active,
        source_depth=source_depth,
        chosen_depth=chosen_depth,
        recommended_index=recommended,
        enabled=bool(enabled),
    )


def _alive(obj) -> bool:
    if obj is None:
        return False
    try:
        import shiboken6

        return bool(shiboken6.isValid(obj))
    except Exception:
        return True


def _theme_color(tokens: tuple[str, ...], fallback: str) -> QColor:
    try:
        manager = ThemeManager.get_instance()
    except Exception:
        return QColor(fallback)
    for token in tokens:
        try:
            color = manager.try_get_color(token)
        except Exception:
            color = None
        if color is not None and color.isValid():
            return QColor(color)
    return QColor(fallback)


class _WarningFrame(QWidget):
    """The pastel-red border on the field: a child of the combo, stroked on its field rect."""

    def __init__(self, combo) -> None:
        super().__init__(combo)
        self.setObjectName("PixelFormatDepthWarningFrame")
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.hide()

    def paintEvent(self, _event) -> None:  # noqa: ARG002 - Qt API
        combo = self.parentWidget()
        color = _theme_color(("progress.error", "state.error", "error"), WARNING_FALLBACK)
        width = max(1.0, float(scaled_px(2)))
        half = width * 0.5
        rect = self.rect()
        radius_method = getattr(combo, "field_corner_radius", None)
        try:
            radius = scaled_px(radius_method()) if callable(radius_method) else scaled_px(6)
        except Exception:
            radius = scaled_px(6)
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.setPen(QPen(color, width))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(
                rect.adjusted(int(half), int(half), -int(half), -int(half)), radius, radius
            )
        finally:
            painter.end()


class _RowWash(QWidget):
    """The light-blue fill over the recommended dropdown row, parented to the flyout."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setObjectName("PixelFormatRecommendedRowWash")
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self._target_rect = QRect()
        self.hide()

    def set_target(self, rect: QRect) -> None:
        self._target_rect = QRect(rect)
        parent = self.parentWidget()
        self.setGeometry(parent.rect() if parent is not None else rect)
        self.show()
        self.raise_()
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: ARG002 - Qt API
        if self._target_rect.isNull() or not self._target_rect.isValid():
            return
        color = QColor(RECOMMENDED_BLUE)
        color.setAlpha(RECOMMENDED_ALPHA)
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(color)
            painter.drawRoundedRect(self._target_rect, scaled_px(6), scaled_px(6))
        finally:
            painter.end()


class ComboDepthWarning(QObject):
    """Own the two overlays and the field tooltip for one combo. Parent: the combo itself."""

    def __init__(self, combo, base_tooltip: str | None = None) -> None:
        super().__init__(combo)
        self._combo = combo
        self._base_tooltip = combo.toolTip() if base_tooltip is None else base_tooltip
        self._state = DepthWarningState(False, 8, None, -1, True)
        self._applied_tooltip: str | None = None
        self._frame = _WarningFrame(combo)
        self._row_wash: _RowWash | None = None
        self._tip_slot = None
        self._timer = QTimer(self)
        self._timer.setInterval(ROW_TICK_MS)
        self._timer.timeout.connect(self._tick)
        combo.installEventFilter(self)
        clicked = getattr(combo, "clicked", None)
        if clicked is not None:
            clicked.connect(self._on_clicked)
        self._sync_frame()

    # -- the host's entry points ---------------------------------------------------------------

    @property
    def warning_active(self) -> bool:
        return self._state.active

    @property
    def recommended_index(self) -> int:
        return self._state.recommended_index

    def set_base_tooltip(self, text: str) -> None:
        """A retranslate restated the field's own tooltip: keep it as the base and re-apply ours."""
        self._base_tooltip = text or ""
        self._applied_tooltip = None
        self._apply_field_tooltip()

    def refresh(self, state: DepthWarningState) -> None:
        """Restate the frame, the tooltip and (while the list is open) the recommended row."""
        self._state = state
        self._sync_frame()
        self._apply_field_tooltip()
        if state.enabled and state.recommended_index >= 0 and self._is_expanded():
            self._timer.start()
            self._tick()
        else:
            self._hide_row()

    # -- field frame + tooltip ---------------------------------------------------------------

    def _sync_frame(self) -> None:
        if not self._state.active or not _alive(self._combo):
            self._frame.hide()
            return
        field_rect = getattr(self._combo, "field_rect", None)
        self._frame.setGeometry(field_rect() if callable(field_rect) else self._combo.rect())
        self._frame.show()
        self._frame.raise_()

    def _warning_text(self) -> str:
        return QCoreApplication.translate("MainWindow", _WARNING_KEY, None).format(
            chosen=self._state.chosen_depth, depth=self._state.source_depth
        )

    def _recommended_text(self) -> str:
        return QCoreApplication.translate("MainWindow", _RECOMMENDED_KEY, None)

    def _apply_field_tooltip(self) -> None:
        if not _alive(self._combo):
            return
        if self._state.active:
            warning = self._warning_text()
            base = self._base_tooltip
            if "</body></html>" in base:
                text = base.replace(
                    "</body></html>", f"<p><b>{html.escape(warning)}</b></p></body></html>"
                )
            elif base:
                text = f"{base}\n\n{warning}"
            else:
                text = warning
            if self._combo.toolTip() != text:
                self._combo.setToolTip(text)
            self._applied_tooltip = text
            return
        # Inactive: hand the field back to its base tooltip - but only touch a tooltip that is
        # OURS (the combined warning), never one the combo or the page set since.
        if self._applied_tooltip is not None and self._combo.toolTip() == self._applied_tooltip:
            self._combo.setToolTip(self._base_tooltip)
            if not self._base_tooltip:
                # The combo's own elided-label tooltip may now apply again.
                sync = getattr(self._combo, "_sync_field_tooltip", None)
                if callable(sync):
                    try:
                        sync()
                    except Exception:
                        # Best-effort toolkit sync: a combo without its own tooltip path keeps the base text.
                        pass
        self._applied_tooltip = None

    # -- dropdown row wash + tooltip ----------------------------------------------------------

    def _is_expanded(self) -> bool:
        is_editing = getattr(self._combo, "is_editing", None)
        if callable(is_editing):
            try:
                return bool(is_editing())
            except Exception:
                # The fallback below reads the combo's own flag; a raising toolkit probe must not break the refresh.
                pass
        return bool(getattr(self._combo, "_expanded", False))

    def _on_clicked(self, *_args: object) -> None:
        QTimer.singleShot(0, self._maybe_start)

    def _maybe_start(self) -> None:
        if (
            _alive(self._combo)
            and self._state.enabled
            and self._state.recommended_index >= 0
            and self._is_expanded()
        ):
            self._timer.start()
            self._tick()

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 - Qt API
        if watched is self._combo:
            kind = event.type()
            if kind in (QEvent.Type.Resize, QEvent.Type.Show):
                self._sync_frame()
            elif kind in (QEvent.Type.PaletteChange, QEvent.Type.StyleChange):
                # Both overlays read their colours at paint time; a look change repainting only
                # the combo would leave the persistent frame in the old look's colours.
                self._frame.update()
                if self._row_wash is not None and _alive(self._row_wash):
                    self._row_wash.update()
            elif kind in (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease,
                          QEvent.Type.KeyPress):
                # The combo opens on the press/Enter itself, AFTER this filter ran; the deferred
                # check sees the settled state.
                QTimer.singleShot(0, self._maybe_start)
        return False

    def _flyout_for(self, slot) -> QWidget | None:
        """The dropdown flyout that owns the row: the nearest flyout ancestor (the sibling app's walk)."""
        node = slot
        while node is not None:
            if getattr(type(node), "flyout_group", None):
                return node
            node = node.parentWidget() if hasattr(node, "parentWidget") else None
        overlay = getattr(self._combo, "_overlay", None)
        return overlay if _alive(overlay) else None

    def _clear_tip_slot(self) -> None:
        slot, self._tip_slot = self._tip_slot, None
        if slot is None or not _alive(slot):
            return
        try:
            if slot.toolTip() == self._recommended_text():
                slot.setToolTip("")
                sync = getattr(slot, "_sync_elided_tooltip", None)
                if callable(sync):
                    sync()
        except Exception:
            # The slot may already be pooled or deleted; clearing its tip is best-effort by design.
            pass

    def _hide_row(self) -> None:
        self._clear_tip_slot()
        if self._row_wash is not None and _alive(self._row_wash):
            self._row_wash.hide()
        self._row_wash = None

    def _tick(self) -> None:
        if not _alive(self._combo):
            self._timer.stop()
            return
        if not self._is_expanded() or self._state.recommended_index < 0 or not self._state.enabled:
            self._hide_row()
            self._timer.stop()
            return
        getter = getattr(self._combo, "dropdown_row_widget", None)
        slot = getter(self._state.recommended_index) if callable(getter) else None
        if slot is None or not _alive(slot) or not slot.isVisible():
            self._clear_tip_slot()
            if self._row_wash is not None and _alive(self._row_wash):
                self._row_wash.hide()
            return
        flyout = self._flyout_for(slot)
        if flyout is None or not _alive(flyout):
            return
        if (
            self._row_wash is None
            or not _alive(self._row_wash)
            or self._row_wash.parentWidget() is not flyout
        ):
            if self._row_wash is not None and _alive(self._row_wash):
                self._row_wash.deleteLater()
            self._row_wash = _RowWash(flyout)
        rect = slot.rect().translated(slot.mapTo(flyout, QPoint(0, 0)))
        self._row_wash.set_target(rect)
        # The tooltip follows the item, not the pooled slot: move it when the slot changes.
        if self._tip_slot is not slot:
            self._clear_tip_slot()
            self._tip_slot = slot
        try:
            if slot.toolTip() != self._recommended_text():
                slot.setToolTip(self._recommended_text())
        except Exception:
            # The wash already marks the row; a toolkit slot that refuses a tooltip must not stop the refresh.
            pass
