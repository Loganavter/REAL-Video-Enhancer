"""What the arrows actually do, on screen and in the log.

The sibling app shows its keyboard routing as a readable stream (`[nav-card] Down card[0] → card[1]`, gated by
`UI_NAV_DEBUG`). RVE had the toolkit's technical trace only (`row_idx=11/19 col_idx=0/4`) behind a logger nobody sees
without `--debug`, so "why did Down go there" needed a harness run.

Owner, 2026-12-04: "да не инспектор, там буквально показывает что происходит по стрелочной навигации".

`install(window)` adds a small click-through HUD in the window's top-right corner and one line per key:

    Down   Button#backendComboBox  ->  ComboBox#upscaleModelComboBox   [page-proc 11 -> 12]            OK
    Down   StepButton              ->  CheckBox#celReuse               [stage:upscale 7 -> 8]          OFF-SCREEN(window)
    Escape -> panel closed, focus back on DeckTile#deckTile_upscale

The `OFF-SCREEN` marker is the part a matrix cannot show: the focus DID move, but the landing control sits outside the
window or outside its nearest scroll viewport, so a person sees nothing change and the zone is unreachable in practice
(measured 2026-12-04: the deck's 359 px stage panel on a shorter window hides Quality Preset and the reuse switches).

Controls:

* `RVE_NAV_DEBUG=1` starts with the HUD visible;
* **Ctrl+Shift+M** toggles it at any time (armed always - a diagnosis tool behind an env var is a tool that silently
  answers nothing, the same rule `debug_keys` follows);
* every line also goes to the app log at WARNING, so the trace is copyable without a screenshot.
"""

from __future__ import annotations

import logging
import os
from collections import deque

from PySide6.QtCore import QEvent, QObject, QPoint, Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import QApplication, QLabel, QVBoxLayout, QWidget

logger = logging.getLogger("rve.nav")

#: Environment variable that starts with the HUD visible.
ENV_FLAG = "RVE_NAV_DEBUG"

#: The toggle. Anatomically far from the debug keys' Ctrl+Shift+R/H/D/P and from any app shortcut.
TOGGLE = "Ctrl+Shift+M"
#: Function-key fallback: an input method (ibus here) swallows `Ctrl+Shift+<letter>` before the app sees it - the owner's
#: log shows `Ctrl+Shift+<` for a press of Ctrl+Shift+M (measured 2026-12-04). Same fallback debug_keys carries.
FUNCTION_TOGGLE = "F8"

#: Keys worth a line. Arrows are the ring; Tab/Backtab are the order; Escape is the way out of a surface.
TRACKED_KEYS = {
    Qt.Key.Key_Down: "Down",
    Qt.Key.Key_Up: "Up",
    Qt.Key.Key_Left: "Left",
    Qt.Key.Key_Right: "Right",
    Qt.Key.Key_Tab: "Tab",
    Qt.Key.Key_Backtab: "Backtab",
    Qt.Key.Key_Escape: "Escape",
}

ARROWS = {Qt.Key.Key_Down, Qt.Key.Key_Up, Qt.Key.Key_Left, Qt.Key.Key_Right}

#: How many lines the HUD keeps (the log keeps everything).
LINES = 10


def enabled() -> bool:
    """True when the host asked for the HUD to start visible (`RVE_NAV_DEBUG=1`)."""
    return str(os.environ.get(ENV_FLAG, "")).strip().lower() not in ("", "0", "false", "no", "off")


def _name(widget) -> str:
    if widget is None:
        return "<none>"
    try:
        stem = type(widget).__name__
        name = widget.objectName()
        return f"{stem}#{name}" if name else stem
    except RuntimeError:
        return "<dead>"


def off_screen(window, widget) -> str:
    """`"window"` / `"viewport"` when the control cannot be SEEN, `""` when it is fully visible.

    Same pair of boundaries the harness checks (`nav_scenarios._screen_state`): the app window's rect and the nearest
    scroll viewport's rect. A focused control outside either is a move the user cannot follow.
    """
    if widget is None or window is None:
        return ""
    try:
        pos = widget.mapTo(window, QPoint(0, 0))
        width, height = widget.width(), widget.height()
    except RuntimeError:
        return "dead"
    if pos.x() < 0 or pos.y() < 0 or pos.x() + width > window.width() or pos.y() + height > window.height():
        return "window"
    # Only a pane that HOLDS the control in its own content can hide it: the deck's close button is drawn beside the
    # card's scroll area, so measuring it against that pane's viewport reported a visible button as clipped (measured
    # 2026-12-04). A pane with a different content is skipped, not used.
    area = widget.parentWidget()
    while area is not None:
        if callable(getattr(area, "viewport", None)):
            content = area.widget() if callable(getattr(area, "widget", None)) else None
            if content is not None and (content is widget or content.isAncestorOf(widget)):
                break
        area = area.parentWidget()
    if area is not None:
        viewport = area.viewport()
        try:
            vpos = widget.mapTo(viewport, QPoint(0, 0))
        except RuntimeError:
            return "dead"
        if (vpos.x() < 0 or vpos.y() < 0 or vpos.x() + width > viewport.width()
                or vpos.y() + height > viewport.height()):
            return "viewport"
    return ""


def _route(widget) -> str:
    """`[section row]` for the focused control, from the DEEPEST section that owns it.

    The page owns every control inside its nested islands too, so taking the first matching section named the page's
    deck row for a control that lives three levels inside the card (`[page-proc 11]` on the quality combo). The island
    is the section that actually routes the key - it must win.
    """
    if widget is None:
        return ""
    try:
        from sli_ui_toolkit.managers import NavigationManager

        def depth(owner) -> int:
            distance, node = 0, widget
            while node is not None:
                if node is owner:
                    return distance
                node = node.parentWidget()
                distance += 1
            return -1

        best = None
        for owner, spec in NavigationManager.get_instance()._sections:
            candidates = [(owner, spec)]
            try:
                for _row, sub in spec._walk():
                    island = getattr(sub, "_owner", None)
                    if island is not None:
                        candidates.append((island, sub))
            except Exception:
                pass
            for island_owner, island_spec in candidates:
                distance = depth(island_owner)
                if distance < 0:
                    continue
                if best is None or distance < best[0]:
                    best = (distance, island_spec)

        if best is None:
            return ""
        spec = best[1]
        tag = getattr(spec, "_tag", "") or "?"
        slot = None
        try:
            walk = spec._walk()
            slot_of = getattr(spec, "_slot_of", None)
            if callable(slot_of):
                slot = slot_of(walk, widget)
            if slot is None:
                slot = next((i for i, (row, _sub) in enumerate(walk)
                             if row is not None and (row is widget or row.isAncestorOf(widget))), None)
        except Exception:
            slot = None
        return f"[{tag} {slot}]" if slot is not None else f"[{tag}]"
    except Exception:
        return ""


class NavDebugHud(QObject):
    """The arrow-navigation readout: one HUD label, one log line per key, a toggle shortcut."""

    def __init__(self, app: QApplication, window: QWidget) -> None:
        super().__init__(window)
        self._app = app
        self._window = window
        self._lines: deque[str] = deque(maxlen=LINES)
        self._hud = self._build_hud()
        app.installEventFilter(self)
        window.installEventFilter(self)
        shortcuts = []
        for sequence in (TOGGLE, FUNCTION_TOGGLE):
            shortcut = QShortcut(QKeySequence(sequence), window)
            shortcut.setContext(Qt.ShortcutContext.ApplicationShortcut)
            shortcut.activated.connect(self.toggle)
            shortcuts.append(shortcut)
        #: Kept so the shortcuts are owned by this object (locals would be collected and go dead).
        self._shortcuts = shortcuts
        if enabled():
            self.show()

    # -- the readout -----------------------------------------------------------------------------------------------

    def _build_hud(self) -> QWidget:
        # AN OVERLAY INSIDE THE WINDOW, not a second top-level. A `Qt.Tool` window - even shown without activation -
        # deactivates the host under the offscreen platform (and can on a real session too), and the navigation
        # manager reads the APPLICATION's focus widget: the HUD then made every key a no-op, which is exactly the
        # failure it exists to explain (measured 2026-12-04 in its own test).
        hud = QWidget(self._window)
        hud.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        hud.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground)
        self._hud = hud
        layout = QVBoxLayout(hud)
        layout.setContentsMargins(8, 6, 8, 6)
        label = QLabel(f"Arrow navigation - {TOGGLE} / {FUNCTION_TOGGLE} to hide", hud)
        label.setObjectName("navDebugLabel")
        label.setTextFormat(Qt.TextFormat.RichText)
        label.setStyleSheet(
            "QLabel { background: rgba(18, 21, 26, 225); color: #e8eef6; border: 1px solid #3b4452;"
            " border-radius: 6px; padding: 8px; font-family: monospace; font-size: 11px; }")
        label.setWordWrap(False)
        layout.addWidget(label)
        self._label = label
        self._render()
        hud.hide()
        return hud

    def _render(self) -> None:
        header = (f"Arrow navigation - {TOGGLE} / {FUNCTION_TOGGLE} to hide"
                  if self._hud.isVisible() else "Arrow navigation")
        body = "<br>".join(self._lines) if self._lines else "<i>press an arrow</i>"
        self._label.setText(f"<b>{header}</b><br>{body}")

    def _append(self, line: str) -> None:
        self._lines.append(line)
        self.log(line)
        self._render()
        # The label grew: re-place so the box follows its content instead of clipping at the height it had when shown.
        self._place()

    def _place(self) -> None:
        """Top-right inside the window, following a resize; raised so a page switch cannot bury it."""
        if not self._hud.isVisible():
            return
        try:
            hint = self._label.sizeHint()
            width = min(max(hint.width() + 24, 320), max(320, self._window.width() - 32))
            height = min(max(hint.height() + 12, 40), max(40, self._window.height() - 32))
            self._hud.setGeometry(max(0, self._window.width() - width - 16), 16, width, height)
            self._hud.raise_()
        except RuntimeError:
            pass

    # -- the trace -------------------------------------------------------------------------------------------------

    def log(self, line: str) -> None:
        """The same readout in the app's OWN log (`src/Util.log` -> `log.txt`).

        Not `logging`: RVE's `log.txt` is written by `src.Util.log`, and a `logging.warning` has no handler that reaches
        it - the first version of this readout wrote nothing the user could look at (measured 2026-12-04: owner ran
        `RVE_NAV_DEBUG=1`, pressed keys and the log stayed empty). Level `info`: the trace was asked for, so it is not
        gated behind `RVE_LOG_DEBUG`.
        """
        text = f"[nav-debug] {_plain(line)}"
        try:
            from src.Util import log as app_log
        except Exception:
            logger.warning("%s", text)
            return
        try:
            app_log(text, "info")
        except Exception:
            logger.warning("%s", text)

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 - Qt API
        try:
            if watched is self._window and event.type() in (QEvent.Type.Move, QEvent.Type.Resize):
                self._place()
            if event.type() == QEvent.Type.KeyPress:
                key = event.key()
                if key in TRACKED_KEYS:
                    before = self._window.focusWidget()
                    # The landing is read AFTER the navigation manager has handled the same key (it runs its own
                    # application filter), so the read is deferred to the next event-loop turn.
                    QTimer.singleShot(0, lambda k=key, b=before: self._report(k, b))
        except Exception:
            pass
        return False

    def _report(self, key: int, before) -> None:
        try:
            after = self._window.focusWidget()
            name = TRACKED_KEYS.get(key, str(key))
            if after is None:
                self._append(f"{name:7s} focus lost")
                return
            boundary = off_screen(self._window, after)
            where = " ".join(part for part in (_route(after),) if part)
            marker = f"<span style='color:#ff6b6b'>{boundary.upper()}</span>" if boundary else "ok"
            if before is not None and before is after:
                self._append(f"{name:7s} stays on {_name(after)} {where} NO-MOVE")
            else:
                self._append(f"{name:7s} {_name(before)} &rarr; {_name(after)} {where} {marker}")
        except Exception:
            pass

    # -- the toggle ------------------------------------------------------------------------------------------------

    def show(self) -> None:
        self._hud.show()
        self._place()
        self._render()

    def hide(self) -> None:
        self._hud.hide()

    def toggle(self) -> None:
        self.hide() if self._hud.isVisible() else self.show()

    @property
    def visible(self) -> bool:
        return self._hud.isVisible()

    @property
    def text(self) -> str:
        return self._label.text()

    def clear(self) -> None:
        self._lines.clear()
        self._render()


def install_message() -> str:
    """The line the host logs at install: the hotkeys and WHERE the lines go.

    Factored out of the entry point because the inline version called `log_file()` unqualified, raised NameError, and the
    entry logged "nav debug failed" while the readout was installed (measured 2026-12-04 in the owner's log.txt). A
    string builder is testable; a line inside a window constructor is not.
    """
    try:
        from src.Util import log_file

        path = str(log_file())
    except Exception:
        path = "log.txt"
    suffix = " (visible: RVE_NAV_DEBUG=1)" if enabled() else ""
    return f"nav debug: {TOGGLE} or {FUNCTION_TOGGLE} toggles the arrow readout; lines -> {path}{suffix}"


def _plain(line: str) -> str:
    """The HUD line without its HTML (the log wants text)."""
    return (line.replace("&rarr;", "->").replace("<span style='color:#ff6b6b'>", "")
            .replace("</span>", ""))


_INSTALLED: dict[int, NavDebugHud] = {}


def install(window: QWidget) -> NavDebugHud | None:
    """Install the HUD on `window` and answer the controller (None when it is already installed)."""
    if id(window) in _INSTALLED:
        return None
    app = QApplication.instance()
    if app is None:
        return None
    hud = NavDebugHud(app, window)
    _INSTALLED[id(window)] = hud
    return hud
