"""Toolkit-backed bodies for the seven bespoke popups in :mod:`src.ui.dialogs.QTcustom`.

Why this module exists
----------------------
A toolkit widget is a custom painter and never
receives ``WA_StyledBackground``, so the ``styleSheet()`` the old popups shared was a silent no-op once the widgets
moved onto the toolkit. The reference host (Improve-ImgSLI) uses ``ThemedDialog``/``BaseDialog`` for windows and
``ToastManager``/``ToastAction`` for transient messages, and never styles either with QSS. These classes follow that
shape:

* every window is a ``sli_ui_toolkit.ui.dialogs.BaseDialog`` subclass (the toolkit owns the surface paint, the icon and
  the theme repaint), so modality still means the same thing: a popup that used to call ``exec()`` still calls it;
* labels are ``Text``, buttons are ``Button``, output is the painted ``ConsoleView`` (the toolkit has no rich-text
  widget, and ``Text`` deliberately renders text, not HTML), the progress track is ``ToastProgressBar``;
* the transient message is a ``ToastManager`` toast, which is the reference host's non-modal notification surface;
* no colour is written here - the toolkit's painter reads its tokens, and the ANSI -> console conversion in
  ``TextOutputPopup`` only names foreground colours from the log content itself (content, not a surface).

Import policy
-------------
``src.ui.dialogs.QTcustom`` is imported near the top of ``REAL-Video-Enhancer.py``, *before* ``toolkit_boot.ensure()`` runs.
This module therefore boots the toolkit path itself (the same resolver the app uses) and then imports the toolkit.
If neither is available the module still imports - ``tests`` imports ``UpdateGUIThread`` from ``QTcustom`` on
interpreters without the toolkit - but constructing a dialog raises a clear ``RuntimeError`` instead of an
``ImportError`` three imports deep.

What the app's glue relies on
-----------------------------
``RegularQTPopup(message)``, ``SettingUpBackendPopup(command, ...)``, ``DownloadProgressPopup(link, location, ...)``
and friends keep their names, positional arguments and blocking behaviour. The only added argument is the
keyword-only ``blocking``: it defaults to ``True`` (the app's path) and exists so ``harness/scripts/ui_dialogs_smoke.py``
can build each window without entering an event loop or starting a real download/subprocess. It changes nothing the
app passes today.
"""

from __future__ import annotations

import html
import re
import subprocess
import sys


from PySide6.QtCore import QSize, Qt, QThread, Signal
from PySide6.QtGui import QColor, QIcon
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QStyle,
    QVBoxLayout,
    QWidget,
)

from ...Util import log, subprocess_popen_without_terminal
from ..layout.layout_metrics import scale_layout

# --------------------------------------------------------------------------------------------------------------------
# Toolkit import path. Resolve the location only (`source()`): the app's entry module imports QTcustom before
# `main()` creates its QApplication, so calling `toolkit_boot.ensure()` here registers the bundled fonts too early
# and logs "bundled fonts: no QGuiApplication yet" on every launch (measured 2026-12-15). `main()` and
# `MainWindow` call `ensure()` themselves once the application exists. `source()` is the same already-importable ->
# override -> sibling-checkout order, and keeps `import src.ui.dialogs.QTcustom` working before `main()` runs.
# --------------------------------------------------------------------------------------------------------------------
_TOOLKIT_ERROR: BaseException | None = None
try:
    from ..theme.toolkit_boot import source as _resolve_toolkit_source

    _resolve_toolkit_source()
except Exception as _boot_error:  # pragma: no cover - exercised only on a machine without the toolkit
    _TOOLKIT_ERROR = _boot_error

try:
    from sli_ui_toolkit.widgets import BaseDialog
    from sli_ui_toolkit.widgets import ConsoleLine, ConsoleView
    from sli_ui_toolkit.widgets import Button, Text, ToastManager, ToastProgressBar

    TOOLKIT_AVAILABLE = True
except Exception as _import_error:  # pragma: no cover - the app cannot run without the toolkit
    TOOLKIT_AVAILABLE = False
    _TOOLKIT_ERROR = _TOOLKIT_ERROR or _import_error
    BaseDialog = QDialog
    Button = Text = ToastManager = ToastProgressBar = None  # type: ignore[assignment]
    ConsoleLine = None  # type: ignore[assignment]
    ConsoleView = QWidget  # type: ignore[assignment,misc]


def _require_toolkit() -> None:
    """Fail at construction, not at import (the harness imports this module on interpreters without Qt/toolkit)."""
    if not TOOLKIT_AVAILABLE:
        raise RuntimeError(
            "the migrated dialogs need sli-ui-toolkit, which could not be imported: "
            f"{_TOOLKIT_ERROR}"
        )


try:
    from ..text import i18n
except Exception:  # pragma: no cover - only on an interpreter without the toolkit backend
    class _EnglishOnlyI18n:
        @staticmethod
        def translate(text, language=None):
            return text

        @staticmethod
        def trf(text, **fields):
            try:
                return text.format(**fields)
            except (KeyError, IndexError, ValueError):
                return text

    i18n = _EnglishOnlyI18n()


# --------------------------------------------------------------------------------------------------------------------
# ANSI -> painted console. The old popup converted SGR to HTML for a stock QTextEdit; a toolkit surface paints lines,
# so the same codes become a per-line colour/weight. `ansi_to_html` is kept (re-exported by QTcustom) for callers that
# still want the string form, and is unchanged from the original implementation.
# --------------------------------------------------------------------------------------------------------------------
_ANSI_SGR_RE = re.compile(r"\x1b\[([0-9;]*)m")
#: ``pip install --progress-bar raw`` prints one line per throttled update (every 0.25 s):
#: ``Progress 123 of 456``. Parsing it gives a real byte-based percentage instead of counting
#: the word "satisfied" in pip's log (which filled the bar before the 612 MB torch wheel even
#: started downloading, measured 2026-12-22).
_PIP_PROGRESS_LINE = re.compile(r"^Progress\s+(?P<done>\d+)\s+of\s+(?P<total>\d+)\s*$")

_ANSI_COLORS = {
    30: "black",
    31: "red",
    32: "green",
    33: "yellow",
    34: "blue",
    35: "magenta",
    36: "cyan",
    37: "white",
    90: "gray",
}


def ansi_to_html(text: str) -> str:
    """Convert text with ANSI SGR sequences to a safe HTML string (kept for API compatibility)."""
    if not text:
        return ""

    escaped = html.escape(text)

    parts = _ANSI_SGR_RE.split(escaped)
    out = []
    open_spans = 0
    i = 0
    while i < len(parts):
        chunk = parts[i]
        out.append(chunk)
        i += 1
        if i < len(parts):
            code_chunk = parts[i]
            i += 1
            codes = [int(c) for c in code_chunk.split(";") if c != ""] if code_chunk else [0]
            if 0 in codes:
                if open_spans:
                    out.append("</span>" * open_spans)
                    open_spans = 0
                continue

            styles = []
            if 1 in codes:
                styles.append("font-weight:bold")
            for c in codes:
                if c in _ANSI_COLORS:
                    styles.append(f"color: {_ANSI_COLORS[c]}")
                elif 90 <= c <= 97:
                    color = _ANSI_COLORS.get(c - 60, None)
                    if color:
                        styles.append(f"color: {color}")

            if styles:
                out.append(f"<span style=\"{';'.join(styles)}\">")
                open_spans += 1

    if open_spans:
        out.append("</span>" * open_spans)

    return "".join(out).replace("\n", "<br>")


def ansi_to_console_lines(text: str):
    """One :class:`ConsoleLine` per source line, carrying the line's last SGR colour and bold state."""
    lines = []
    for raw in str(text).splitlines():
        color = None
        bold = False
        for match in _ANSI_SGR_RE.finditer(raw):
            codes = [int(c) for c in match.group(1).split(";") if c != ""] if match.group(1) else [0]
            for code in codes:
                if code == 0:
                    color = None
                    bold = False
                elif code == 1:
                    bold = True
                elif code in _ANSI_COLORS:
                    color = _ANSI_COLORS[code]
                elif 90 <= code <= 97:
                    color = _ANSI_COLORS.get(code - 60, color)
        plain = _ANSI_SGR_RE.sub("", raw)
        lines.append(
            ConsoleLine(plain, QColor(color) if color is not None else None, bold)
        )
    return lines


# --------------------------------------------------------------------------------------------------------------------
# Threads the dialogs own. They used to live in QTcustom; they are dialog plumbing and moving them here keeps the
# import graph one-way (`QTcustom` -> `toolkit_dialogs`). QTcustom re-exports both names.
# --------------------------------------------------------------------------------------------------------------------
class DownloadAndReportToQTThread(QThread):
    """Downloads a file while reporting the actual bytes downloaded."""

    finished = Signal()
    progress = Signal(int)

    def __init__(self, link, downloadLocation, parent=None):
        super().__init__(parent)
        self.link = link
        self.downloadLocation = downloadLocation

    def run(self):
        try:
            import requests

            response = requests.get(self.link, stream=True)
            response.raise_for_status()
            log("Downloading: " + self.link)
            header = response.headers.get("Content-Length")
            try:
                totalByteSize = int(header) if header is not None else 0
            except (TypeError, ValueError):
                totalByteSize = 0
            if not totalByteSize:
                log("Warning: missing key 'Content-Length' in request headers; progress shown as percent only when known.")

            totalSize = 0
            with open(self.downloadLocation, "wb") as f:
                for chunk in response.iter_content(chunk_size=64 * 1024):
                    if not chunk:
                        continue
                    f.write(chunk)
                    totalSize += len(chunk)
                    if totalByteSize:
                        size = min(100, int(totalSize * 100 / totalByteSize))
                        self.progress.emit(size)
        except Exception as exc:  # a dead link must close the popup, not leave it on screen forever
            log(f"Download failed: {exc}")
        finally:
            self.finished.emit()


class SubprocessThread(QThread):
    output = Signal(str)
    return_code = Signal(int)
    fullOutput = Signal(str)

    def __init__(self, command):
        super().__init__()
        self.command = command
        self.process = None

    def run(self):
        kwargs = {
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "text": True,
            "universal_newlines": True,
            "bufsize": 1,
        }

        self.process = subprocess_popen_without_terminal(self.command, **kwargs)
        totalOutput = ""
        for line in iter(self.process.stdout.readline, ""):
            totalOutput += line
            self.output.emit(line.strip())
            if not line.lstrip().startswith("Progress "):
                log(line.strip())
        self.fullOutput.emit(totalOutput)
        self.process.stdout.close()
        return_code = self.process.wait()
        self.output.emit(i18n.trf("ui.dialogs.backend_popup.return_code", code=return_code))
        self.return_code.emit(return_code)


# --------------------------------------------------------------------------------------------------------------------
# Shared toolkit window + small widget helpers.
# --------------------------------------------------------------------------------------------------------------------
def _tk_button(text: str, parent: QWidget) -> "Button":
    """A toolkit dialog button with RVE's padding/radius and no fixed 36 px control box.

    ``Button`` gives every instance a 36x36 minimum *and* maximum; clearing both lets the dialog layout size it, which
    is the same adjustment the toolkit's ``Button`` makes on the pages (``content_padding`` + corner radius).
    """
    button = Button(
        icon=None,
        text=text,
        variant="surface",
        parent=parent,
        content_padding=(10, 5, 10, 5),
        corner_radius=10,
        content_align=Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter,
    )
    button.setMinimumSize(0, 0)
    button.setMaximumSize(16777215, 16777215)
    button.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
    return button


def _action_row() -> QHBoxLayout:
    """A right-aligned row for the dialog's buttons."""
    row = QHBoxLayout()
    row.addStretch(1)
    return row


#: The four badges a stock message box carried, by the app's own words for them.
_BADGE_ICONS = {
    "question": QStyle.StandardPixmap.SP_MessageBoxQuestion,
    "information": QStyle.StandardPixmap.SP_MessageBoxInformation,
    "warning": QStyle.StandardPixmap.SP_MessageBoxWarning,
    "critical": QStyle.StandardPixmap.SP_MessageBoxCritical,
}


def _message_row(dialog: QWidget, text: str, kind: str, *, text_width: int | None = None):
    """A stock message box's layout: the kind's badge LEFT of the text, both sized to the content.

    `QMessageBox.question` drew its badge beside the message; the toolkit windows that replaced it dropped the badge,
    which left the exit prompt as a bare strip (measured 2026-12-10 against the 2.4.x capture: a 40 px badge, the text
    beside it). The badge is the STYLE's own standard icon - the same call the stock box made on this host - so it is
    the same artwork, and the window sizes itself from the text instead of a width constant.
    """
    from sli_ui_toolkit.managers import scaled_px

    badge_size = scaled_px(40)
    icon = QApplication.style().standardIcon(_BADGE_ICONS.get(kind, _BADGE_ICONS["information"]))
    badge = QLabel(dialog)
    badge.setPixmap(icon.pixmap(QSize(badge_size, badge_size)))
    badge.setFixedSize(badge_size, badge_size)

    label = Text(text, dialog, word_wrap=True)
    if text_width is not None:
        label.setFixedWidth(max(1, int(text_width) - badge_size - scaled_px(16)))
    row = QHBoxLayout()
    row.setSpacing(scaled_px(16))
    row.addWidget(badge, 0, Qt.AlignmentFlag.AlignTop)
    row.addWidget(label, 1)
    return row, label, badge


class ToolkitDialog(BaseDialog):
    """A toolkit ``BaseDialog`` with the shared content layout and an explicit modality flag."""

    def __init__(
        self,
        parent: QWidget | None = None,
        title: str = "",
        min_width: int = 0,
        min_height: int = 0,
        *,
        modal: bool = True,
    ) -> None:
        _require_toolkit()
        super().__init__(parent=parent, title=title, min_width=min_width, min_height=min_height)
        # `exec()` makes a dialog application-modal while it runs and restores the old modality afterwards. The old
        # popups were all `exec()`-driven, so the flag is stated once here and survives a non-blocking construction
        # (the smoke script reads it back with `isModal()`).
        self.setModal(bool(modal))
        self.root_layout = QVBoxLayout(self)
        scale_layout(self.root_layout, margins=(16, 16, 16, 16))
        scale_layout(self.root_layout, spacing=10)

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt API
        """The floor is the CONTENT's, capped to the screen - not a constant.

        This is the sibling app's `settings_minimum_floor` idea in a dialog: there, the floor is the widest page plus the
        shell chrome, capped to the screen, and only the height stays a design number. A dialog has no pages, so the
        same shape is the layout's own minimum. `min_width`/`min_height` remain as an OPTIONAL design floor for a
        dialog that wants one; when they are 0 the content decides, which is what the message windows pass now.
        """
        base = super().minimumSizeHint()
        layout = self.layout()
        if layout is None:
            return base
        content = layout.minimumSize()
        width = max(int(base.width()), int(content.width()))
        height = max(int(base.height()), int(content.height()))
        # The window title is not in the content layout, but the first frame must not elide
        # it: the floor carries the title text plus the caption buttons' room.
        title = self.windowTitle()
        if title:
            from PySide6.QtGui import QFontMetrics

            width = max(width, QFontMetrics(self.font()).horizontalAdvance(title) + 140)
        screen = self.screen() or QApplication.primaryScreen()
        available = screen.availableGeometry() if screen is not None else None
        if available is not None:
            width = min(width, max(240, int(available.width() * 0.9)))
            height = min(height, max(160, int(available.height() * 0.9)))
        return QSize(width, height)

    def _fit_to_text(self) -> None:
        """Give the label exactly the height its WRAPPED text needs, then let the dialog take that height.

        `adjustSize()` alone is not enough: the label's own size hint for wrapped text is a one-line guess until it is
        told the width and the height is computed from it, and the app's typography is applied in `showEvent` - AFTER
        the dialog was built - so the text grows a few points once it is shown. Both together clipped the tail of a real
        message (measured live 2026-11-27: "...): [out#0/rawvideo @" with the rest invisible on a third line).
        """
        width = max(1, int(self.label.width()) or int(self.width()) - 32)
        need = int(self.label.heightForWidth(width))
        if need > 0 and need != int(self.label.height()):
            self.label.setFixedHeight(need)
        self.adjustSize()

    def showEvent(self, event) -> None:  # noqa: N802 - Qt API
        """Give the dialog RVE's type sizes on its first show.

        A dialog is its own top level, so `typography.apply_control_fonts(window)` (the one place the app states "labels
        12 pt, controls 12 px") never reached it: its text ran at the toolkit's design size while everything else in the
        app is larger (measured 2026-11-22). Applied once, on the first show, so every dialog -
        including the ones written later - inherits the app's typography."""
        super().showEvent(event)
        if getattr(self, "_typography_applied", False):
            return
        self._typography_applied = True
        from ..text.typography import BODY_PT, apply as apply_font, apply_control_fonts

        for label in self.findChildren(Text):
            # A host that stated a variant (the dialog title is `group-title`,
            # 13 px/bold) owns its size and weight: a blanket BODY_PT pass used
            # to overwrite both, so the title rendered like ordinary body text
            # (investigation inv-toolkit-text-contract-2026-12-01, D8).
            if label.variant() != "body":
                continue
            apply_font(label, BODY_PT)
        apply_control_fonts(self)
        # First-show refit (grow only): the window was sized at exec() from the
        # pre-typography minimum, and the fonts just applied are larger - a wrapped
        # label then paints taller than the window that was sized for it and its
        # first/last lines clip (measured live 2026-12-13 on the unsaved-changes
        # prompt: text cut at both edges on the first frame).
        for label in self.findChildren(Text):
            if label.wordWrap() and label.width() > 0:
                need = int(label.heightForWidth(label.width()))
                if need > int(label.height()):
                    label.setFixedHeight(need)
        hint = self.minimumSizeHint()
        if self.width() < hint.width() or self.height() < hint.height():
            self.resize(max(self.width(), hint.width()), max(self.height(), hint.height()))


class ConsoleSurface(ConsoleView):  # type: ignore[misc,valid-type]
    """``ConsoleView`` with the stock text-edit names the old popups exposed.

    The painted console is the toolkit's read-only multi-line surface (it owns selection, copy, wrapping and the
    scrollbar). ``setPlainText`` is kept because the old classes filled a ``QPlainTextEdit``/``QTextEdit`` and callers
    that reach for those names should keep working; it rebuilds the console model instead of storing one string.
    """

    def setPlainText(self, text: str) -> None:
        self.set_lines(
            [ConsoleLine(line) for line in str(text).splitlines()]
        )

    def toPlainText(self) -> str:
        return self.text()

    def setHtml(self, markup: str) -> None:
        # One conversion owner: the toolkit flattens HTML with QTextDocument,
        # which also resolves entities. A local regex strip lost `&amp;` and
        # any formatting the markup carried (D9 in the text-contract research).
        super().setHtml(markup)

    def setAcceptRichText(self, accept: bool) -> None:  # noqa: N802 - Qt spelling kept on purpose
        del accept

    def setReadOnly(self, read_only: bool) -> None:  # noqa: N802
        del read_only                       # ConsoleView is read-only by construction


# --------------------------------------------------------------------------------------------------------------------
# 1. NotificationOverlay - non-modal transient message (toolkit toast)
# --------------------------------------------------------------------------------------------------------------------
#: The message text is three points LARGER than the app's body step (measured 2026-12-04).
#: A one-line message that appears for a few seconds is read at a glance from wherever the eye is, so it sits above the
#: body ramp the rest of the page uses.
TOAST_TEXT_EXTRA_PT = 3


def toast_text_px() -> int:
    """Design pixel size of a toast's message text (``UiScale`` multiplies it exactly once at resolve time).

    The toolkit's toast applies ``apply_ui_font`` with no size override, so its message was painted in RVE's
    *application* face - ``typography.application_font`` pins ``CONTROL_PX`` (12 design px), the control scale. A
    transient message is read at arm's length across the window, so it is re-applied at the app's body step plus
    ``TOAST_TEXT_EXTRA_PT``: ``label_px(BODY_PT + 3)`` = 20 design px (15 pt at 96 dpi), i.e. 30 px at interface
    scale 1.5.
    """
    from ..text.typography import BODY_PT, label_px

    return label_px(BODY_PT + TOAST_TEXT_EXTRA_PT)


class _ToastManager(ToastManager):
    """The host's toast stack: centred horizontally in the window, message set at body scale.

    Two user reports (2026-12-02), and both are about the stock manager's own geometry/type rather than about a
    style - the module's rule stands, nothing here writes QSS:

    * *placement* - ``ToastManager`` puts the stack at the anchor's top-left + ``spacing`` (10 px), i.e. a corner
      notice. It exposes no "centred" anchor (``set_anchor`` only chooses whose top-left is used, it never centres),
      so after the toolkit's own pass every live toast is re-placed on the window's horizontal centre. The vertical
      stack, its 10 px spacing and the anchor sizing stay the toolkit's (the app never sets an anchor, so the stack
      hangs from the window's top edge).
    * *type* - see :func:`toast_text_px`: the message label is re-applied at body scale instead of the control scale
      the application font pins.

    The bigger face changes the label metrics the toast's width was fitted from, so the content is fitted again with
    the larger face already on the label (same content/actions/duration - nothing else moves). Both a theme change and
    an interface-scale change make the toolkit re-apply its own typography; this manager listens on the same appearance
    bus with a queued connection, so its pass runs after the toolkit's reset (see ``_wire_restyle``).
    """

    def __init__(self, parent_window) -> None:
        super().__init__(parent_window)
        self._restyle_wired = False

    def show_toast(self, content, *, duration: int = 3000, actions=None, progress=None, success: bool = False) -> int:
        toast_id = super().show_toast(
            content, duration=duration, actions=actions, progress=progress, success=success
        )
        toast = self._toasts.get(toast_id)
        if toast is not None:
            self._apply_type(toast)
            toast.show_message(
                content,
                max_width=self._toast_max_width(),
                duration=duration,
                actions=actions,
                progress=progress,
            )
            self._position_toasts()
            self._wire_restyle()
        return toast_id

    @staticmethod
    def _apply_type(toast) -> None:
        """Put the body face on the toast's painted message label (the metrics fit then follows it)."""
        from sli_ui_toolkit.managers import UiFont

        label = getattr(toast, "message_label", None)
        if label is not None:
            UiFont.get_instance().apply(label, pixel_size=toast_text_px())

    def _wire_restyle(self) -> None:
        """Keep the body size on the toast when the toolkit re-applies its own typography.

        ``ToastNotification`` subscribes to the ``UiMetrics`` appearance bus (theme + scale + font, coalesced) in its
        constructor and re-applies ``apply_ui_font`` with no size override there, so a theme or interface-scale change
        would put the message back to the control size for the rest of the toast's life. The manager listens on that
        same bus with a QUEUED connection: the toolkit's reset and this pass are then ordered by the event loop
        (the reset runs inside the bus flush, this runs after it), instead of depending on which listener was
        connected first. One connection per manager - the host keeps one manager for its whole life.
        """
        if self._restyle_wired:
            return
        from sli_ui_toolkit.managers import UiMetrics

        UiMetrics.get_instance().changed.connect(
            self._restyle_toasts, Qt.ConnectionType.QueuedConnection
        )
        self._restyle_wired = True

    def _restyle_toasts(self, *_args) -> None:
        """Re-apply the body face to every live toast - after the toolkit's own typography pass, not before it."""
        for toast in list(self._toasts.values()):
            if _toast_alive(toast):
                self._apply_type(toast)
                toast.adjustSize()
        self._position_toasts()

    def _position_toasts(self) -> None:
        """The toolkit's stack, then the window's centre for every visible toast.

        Horizontal centring is the report of 2026-12-02; vertical centring is the user's ask of 2026-12-04 ("нужно
        тосты переместить в центр экрана по высоте"). The stack keeps the toolkit's 10 px spacing and its order: the
        whole BLOCK is centred, not each toast, so a second message does not stack onto the window's middle line.
        """
        super()._position_toasts()
        parent = self.parent_window
        if parent is None or not _toast_alive(parent):
            return
        width = parent.width()
        visible = [t for t in list(self._toasts.values()) if _toast_alive(t) and t.isVisible()]
        for toast in visible:
            toast.move(max(0, (width - toast.width()) // 2), toast.y())
        if not visible:
            return
        # The block's own span, from the first toast's top to the last one's bottom; the shift applies to all of them so
        # the spacing the toolkit set is untouched. A second call computes 0 and changes nothing.
        top = min(toast.y() for toast in visible)
        bottom = max(toast.y() + toast.height() for toast in visible)
        shift = (parent.height() - (bottom - top)) // 2 - top
        if shift:
            for toast in visible:
                toast.move(toast.x(), toast.y() + shift)


def _toast_alive(widget) -> bool:
    """Whether the C++ object behind ``widget`` still exists (the toolkit deletes a toast when it closes)."""
    if widget is None:
        return False
    try:
        import shiboken6

        return shiboken6.isValid(widget)
    except Exception:  # pragma: no cover - shiboken6 ships with PySide6, i.e. whenever a toast exists at all
        return True


class NotificationOverlay(QWidget):
    """A transient message surface over the host window, now a toolkit ``ToastManager`` toast.

    The old class was a transparent child widget carrying a QSS label. The toolkit toast is the same non-modal
    behaviour without QSS (stacking, duration and anchor are the manager's job). ``label`` still resolves to the
    painted message label for callers that reach for it.
    """

    def __init__(self, message, parent=None, timeout=3000):
        _require_toolkit()
        host = parent if parent is not None else QApplication.activeWindow()
        if host is None:
            raise ValueError(
                "NotificationOverlay needs a parent window: a toolkit toast is anchored inside one"
            )
        super().__init__(host)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._message = message
        self._manager = _toast_manager_for(host)
        self._toast_id = self._manager.show_toast(str(message), duration=int(timeout))
        self.hide()

    def _toast(self):
        toasts = getattr(self._manager, "_toasts", {})
        return toasts.get(self._toast_id)

    @property
    def label(self):
        """The toast's painted message label (``None`` once the toast has closed)."""
        try:
            toast = self._toast()
            return getattr(toast, "message_label", None) if toast is not None else None
        except RuntimeError:
            # the toast's C++ object was deleted between the registry lookup and the attribute read
            return None

    def close(self) -> bool:
        toast_id = getattr(self, "_toast_id", None)
        if toast_id is not None:
            self._toast_id = None
            try:
                self._manager.close_toast(toast_id)
            except Exception:
                pass
        return super().close()


def _toast_manager_for(host: QWidget) -> "ToastManager":
    """One manager per host window, stored on the host so its Python overrides outlive a one-shot overlay."""
    manager = getattr(host, "_rve_toast_manager", None)
    if manager is None:
        manager = _ToastManager(host)
        try:
            host._rve_toast_manager = manager
        except Exception:
            pass
    return manager


# --------------------------------------------------------------------------------------------------------------------
# 2. DownloadProgressPopup - modal download window
# --------------------------------------------------------------------------------------------------------------------
class DownloadProgressPopup(ToolkitDialog):
    """Downloads a file in a thread while a toolkit progress track reports it; blocks like the old `exec()` popup."""

    canceled = Signal()

    def __init__(self, link: str, downloadLocation: str, title: str = None, *, blocking: bool = True):
        dialog_title = i18n.translate(title) if title else i18n.translate("ui.dialogs.download_progress.title")
        super().__init__(title=dialog_title, min_width=300, min_height=200, modal=True)
        self.link = link
        self.title = title
        self._progress_title = dialog_title
        self.downloadLocation = downloadLocation
        self.workerThread = None
        self._canceled = False

        # The old QProgressDialog set this; without a visible main window it is what makes the app exit when the
        # download popup closes.
        self.setAttribute(Qt.WidgetAttribute.WA_QuitOnClose, True)
        self.setFixedSize(300, 200)
        self.label = Text(i18n.translate(title) if title else "", self, word_wrap=True)
        self.root_layout.addWidget(self.label, 1)

        self.progressBar = ToastProgressBar(self, height=8)
        self.progressBar.setRange(0, 100)
        self.root_layout.addWidget(self.progressBar)

        row = _action_row()
        self.cancel_button = _tk_button(i18n.translate("ui.dialogs.buttons.cancel"), self)
        self.cancel_button.clicked.connect(self.cancel_process)
        row.addWidget(self.cancel_button)
        self.root_layout.addLayout(row)

        if blocking:
            self.startDownload()
            self.exec()
            if self.workerThread is not None:
                self.workerThread.wait()

    def setup_ui(self) -> None:
        """Kept as a public name; the window is built in ``__init__`` because the toolkit widgets are its content."""
        return None

    def startDownload(self) -> None:
        self.workerThread = DownloadAndReportToQTThread(
            link=self.link, downloadLocation=self.downloadLocation
        )
        self.workerThread.progress.connect(self.setProgress)
        self.workerThread.finished.connect(self.close)
        self.workerThread.finished.connect(self.workerThread.deleteLater)
        self.workerThread.finished.connect(self.workerThread.quit)
        self.workerThread.finished.connect(self.workerThread.wait)
        self.workerThread.start()

    def cancel_process(self) -> None:
        self._canceled = True
        self.canceled.emit()
        QApplication.quit()
        sys.exit()

    def setProgress(self, value) -> None:  # noqa: N802 - public name the old class exposed
        if self.wasCanceled():
            sys.exit()
        percent = max(0, min(100, int(value)))
        self.setValue(percent)
        self.label.setText(i18n.trf("ui.dialogs.download_progress.progress", title=self._progress_title, percent=percent))

    # -- QProgressDialog-shaped surface the old class inherited --------------------------------------------------
    def setValue(self, value) -> None:  # noqa: N802
        self.progressBar.setValue(int(value))

    def value(self) -> int:
        return self.progressBar.value()

    def setRange(self, minimum: int, maximum: int) -> None:  # noqa: N802
        self.progressBar.setRange(minimum, maximum)

    def setLabelText(self, text: str) -> None:  # noqa: N802
        self.label.setText(text)

    def wasCanceled(self) -> bool:  # noqa: N802
        return self._canceled


# --------------------------------------------------------------------------------------------------------------------
# 2b. SetupDownloadPopup - one modal window for a sequence of setup downloads
# --------------------------------------------------------------------------------------------------------------------
class _SetupDownloadThread(QThread):
    progress = Signal(int)
    step = Signal(str)
    failed = Signal(str)

    def __init__(self, jobs):
        super().__init__()
        self.jobs = list(jobs)
        self._canceled = False

    def cancel(self) -> None:
        self._canceled = True

    def run(self) -> None:
        import requests

        total_jobs = len(self.jobs)
        for index, (title, link, location, finish) in enumerate(self.jobs, 1):
            if self._canceled:
                return
            self.step.emit(i18n.trf("ui.dialogs.setup_download.step", i=index, n=total_jobs, title=title))
            self.progress.emit(0)
            try:
                log("Downloading: " + str(link))
                response = requests.get(link, stream=True)
                response.raise_for_status()
                header = response.headers.get("Content-Length")
                try:
                    total = int(header) if header is not None else 0
                except (TypeError, ValueError):
                    total = 0
                done = 0
                with open(location, "wb") as handle:
                    for chunk in response.iter_content(chunk_size=64 * 1024):
                        if self._canceled:
                            return
                        if not chunk:
                            continue
                        handle.write(chunk)
                        done += len(chunk)
                        if total:
                            self.progress.emit(min(100, int(done * 100 / total)))
                if callable(finish):
                    self.step.emit(
                        i18n.trf("ui.dialogs.setup_download.step", i=index, n=total_jobs, title=title)
                        + " " + i18n.translate("ui.dialogs.setup_download.finishing")
                    )
                    finish()
                self.progress.emit(100)
            except Exception as exc:  # noqa: BLE001 - report it instead of leaving a window frozen
                log(f"Download failed: {exc}")
                self.failed.emit(i18n.trf("ui.dialogs.setup_download.step_error", title=title, error=exc))
                return


class SetupDownloadPopup(ToolkitDialog):
    """One first-run window for all missing runtime downloads, with real byte progress and step text."""

    def __init__(self, jobs, title: str = None, *, blocking: bool = True):
        dialog_title = i18n.translate(title) if title else i18n.translate("ui.dialogs.setup_download.title")
        super().__init__(title=dialog_title, min_width=420, min_height=210, modal=True)
        self.jobs = list(jobs)
        self.title = dialog_title
        self.error = ""
        self.workerThread = None
        self._canceled = False
        self.setAttribute(Qt.WidgetAttribute.WA_QuitOnClose, True)
        self.label = Text(dialog_title, self, word_wrap=True)
        self.label.setObjectName("setup-title")
        self.root_layout.addWidget(self.label)
        self.step_label = Text(i18n.translate("ui.dialogs.setup_download.preparing"), self, word_wrap=True)
        self.step_label.setObjectName("setup-step")
        self.root_layout.addWidget(self.step_label, 1)
        self.progressBar = ToastProgressBar(self, height=8)
        self.progressBar.setRange(0, 100)
        self.root_layout.addWidget(self.progressBar)
        row = _action_row()
        self.cancel_button = _tk_button(i18n.translate("ui.dialogs.buttons.cancel"), self)
        self.cancel_button.clicked.connect(self.cancel_process)
        row.addWidget(self.cancel_button)
        self.root_layout.addLayout(row)
        if blocking:
            self.startDownload()
            self.exec()
            if self.workerThread is not None:
                self.workerThread.wait()
            if self.error:
                raise RuntimeError(self.error)

    def startDownload(self) -> None:
        self.workerThread = _SetupDownloadThread(self.jobs)
        self.workerThread.progress.connect(self.progressBar.setValue)
        self.workerThread.step.connect(self.step_label.setText)
        self.workerThread.failed.connect(self._on_failed)
        self.workerThread.finished.connect(self.close)
        self.workerThread.finished.connect(self.workerThread.deleteLater)
        self.workerThread.finished.connect(self.workerThread.quit)
        self.workerThread.finished.connect(self.workerThread.wait)
        self.workerThread.start()

    def _on_failed(self, message: str) -> None:
        self.error = message
        self.step_label.setText(i18n.trf("ui.dialogs.setup_download.failed", message=message))

    def cancel_process(self) -> None:
        self._canceled = True
        thread = getattr(self, "workerThread", None)
        if thread is not None:
            thread.cancel()
        QApplication.quit()
        sys.exit()


# --------------------------------------------------------------------------------------------------------------------
# 3. SettingUpBackendPopup - modal command runner that keeps the command's output
# --------------------------------------------------------------------------------------------------------------------
class SettingUpBackendPopup(ToolkitDialog):
    """Runs a command and blocks until it finishes, keeping the output/return code the caller reads afterwards."""

    def __init__(
        self,
        command: list,
        title: str = None,
        progressBarLength: int = None,
        *,
        blocking: bool = True,
    ):
        dialog_title = i18n.translate(title) if title else i18n.translate("ui.dialogs.backend_popup.title")
        super().__init__(title=dialog_title, min_width=350, min_height=400, modal=True)
        self.command = command
        self.totalCommandOutput = ""
        self.title = dialog_title
        self.totalIters = 0
        self.progressBarLength = progressBarLength
        self.output = None
        self.return_code = None
        self.workerThread = None

        self.layout2 = self.root_layout      # the old class exposed its vertical layout under this name
        self.setFixedSize(350, 400)

        self.iconLabel = QLabel(self)
        self.iconLabel.setAlignment(Qt.AlignmentFlag.AlignCenter)
        icon = QIcon()
        icon.addFile(":/icons/icons/logo-v2.svg", QSize(), QIcon.Mode.Normal, QIcon.State.Off)
        pixmap = icon.pixmap(QSize(200, 200))
        if not pixmap.isNull():
            self.iconLabel.setPixmap(pixmap)
        self.root_layout.addWidget(self.iconLabel)

        self.label = Text(self.title, self, variant="group-title", word_wrap=True)
        self.root_layout.addWidget(self.label)
        self.root_layout.addStretch(1)

        if blocking:
            self.startThread()
            self.exec()
            if self.workerThread is not None:
                self.workerThread.wait()

    def closeEvent(self, event):  # noqa: N802 - Qt spelling
        thread = getattr(self, "workerThread", None)
        if thread is not None:
            try:
                thread.quit()
                thread.wait()
            except RuntimeError:
                pass
        super().closeEvent(event)

    def startThread(self) -> None:  # noqa: N802
        self.workerThread = SubprocessThread(command=self.command)
        self.workerThread.fullOutput.connect(self.setOutput)
        self.workerThread.return_code.connect(self.setReturnCode)
        self.workerThread.finished.connect(self.close)
        self.workerThread.finished.connect(self.workerThread.deleteLater)
        self.workerThread.finished.connect(self.workerThread.quit)
        self.workerThread.finished.connect(self.workerThread.wait)
        self.workerThread.start()

    def setReturnCode(self, return_code) -> None:  # noqa: N802
        self.return_code = return_code

    def setOutput(self, output) -> None:  # noqa: N802
        self.output = output


# --------------------------------------------------------------------------------------------------------------------
# 4. DisplayCommandOutputPopup - modal command runner with a live console
# --------------------------------------------------------------------------------------------------------------------
class DisplayCommandOutputPopup(ToolkitDialog):
    """Runs a command and shows its output in a painted console, with a toolkit cancel button and progress track."""

    def __init__(
        self,
        command: str,
        title: str = None,
        progressBarLength: int = None,
        *,
        blocking: bool = True,
    ):
        dialog_title = i18n.translate(title) if title else i18n.translate("ui.dialogs.command_output.title")
        super().__init__(title=dialog_title, min_width=700, min_height=100, modal=True)
        self.command = command
        self.totalCommandOutput = ""
        self.title = dialog_title
        self.totalIters = 0
        self.progressBarLength = progressBarLength
        self.return_code = None
        self.workerThread = None

        self.plainTextEdit = ConsoleSurface(self)
        self.root_layout.addWidget(self.plainTextEdit, 1)

        self.statusLabel = Text("", self, word_wrap=True)
        self.statusLabel.setObjectName("command-status")
        self.root_layout.addWidget(self.statusLabel)

        self.progressBar = ToastProgressBar(self, height=8)
        self.progressBar.setRange(0, 100)
        self.root_layout.addWidget(self.progressBar)

        row = _action_row()
        self.pushButton = _tk_button(i18n.translate("ui.dialogs.buttons.cancel"), self)
        self.pushButton.clicked.connect(self.close)
        row.addWidget(self.pushButton)
        self.root_layout.addLayout(row)

        if blocking:
            self.startDownload()
            self.exec()
            if self.workerThread is not None:
                self.workerThread.wait()

    def closeEvent(self, event):  # noqa: N802 - Qt spelling
        thread = getattr(self, "workerThread", None)
        if thread is not None:
            process = getattr(thread, "process", None)
            if process is not None:
                try:
                    process.terminate()
                except Exception:
                    pass
            try:
                thread.quit()
                thread.wait(2000)
            except (RuntimeError, TypeError):
                pass
        super().closeEvent(event)

    def startDownload(self) -> None:  # noqa: N802 - public name the old class exposed
        self.workerThread = SubprocessThread(command=self.command)
        self.workerThread.output.connect(self.setProgress)
        self.workerThread.return_code.connect(self.set_return_code)
        self.workerThread.finished.connect(self.close)
        self.workerThread.finished.connect(self.workerThread.deleteLater)
        self.workerThread.finished.connect(self.workerThread.quit)
        self.workerThread.finished.connect(self.workerThread.wait)
        self.workerThread.start()

    def set_return_code(self, return_code) -> None:
        self.return_code = return_code

    def get_return_code(self) -> int:
        try:
            return self.return_code
        except Exception:
            return 1

    def failure_summary(self) -> str:
        """The last pip-level ERROR line from the captured console output, or ``""``."""
        for line in reversed(self.totalCommandOutput.splitlines()):
            text = line.strip()
            if text.startswith("ERROR:"):
                return text
        return ""

    def setProgress(self, value) -> None:  # noqa: N802
        text = str(value).strip()
        progress = _PIP_PROGRESS_LINE.match(text)
        if progress is not None:
            done = int(progress.group("done"))
            total = int(progress.group("total"))
            percent = 0 if total <= 0 else max(0, min(100, int(round(done * 100 / total))))
            self.progressBar.setValue(percent)
            if total >= 1_000_000:
                self.statusLabel.setText(i18n.trf(
                    "ui.dialogs.command_output.download_mb",
                    done=f"{done / 1e6:.1f}",
                    total=f"{total / 1e6:.1f}",
                    percent=percent,
                ))
            else:
                self.statusLabel.setText(i18n.trf("ui.dialogs.command_output.download_percent", percent=percent))
            return
        if text.startswith("Installing collected packages") or text.startswith("Building wheels"):
            self.progressBar.setValue(0)
            self.statusLabel.setText(i18n.translate("ui.dialogs.command_output.installing"))
        self.totalCommandOutput += text + "\n"
        # One line at a time: rebuilding the whole accumulated log on every
        # worker signal re-wrapped the entire console and froze the GUI (the
        # render log fixed the same class incrementally in 64bcd575; D10).
        self.plainTextEdit.append(text)


# --------------------------------------------------------------------------------------------------------------------
# 5. TextOutputPopup - modal read-only text window
# --------------------------------------------------------------------------------------------------------------------
class TextOutputPopup(ToolkitDialog):
    """Shows text (ANSI colour preserved as line colour) on the toolkit's painted console."""

    def __init__(self, message: str, title: str = None, *, blocking: bool = True):
        dialog_title = i18n.translate(title) if title else i18n.translate("ui.dialogs.text_output.title")
        super().__init__(title=dialog_title, min_width=700, min_height=400, modal=True)
        self.message = message
        self.title = dialog_title

        self.textEdit = ConsoleSurface(self)
        self.textEdit.set_lines(ansi_to_console_lines(message))
        self.root_layout.addWidget(self.textEdit, 1)

        if blocking:
            self.exec()


# --------------------------------------------------------------------------------------------------------------------
# 6. RegularQTPopup - modal one-message window
# --------------------------------------------------------------------------------------------------------------------
class RegularQTPopup(ToolkitDialog):
    """The app-wide message box: one label, one OK button, blocks like the old ``exec()`` dialog."""

    #: How wide a message may make the dialog before it wraps. 400 is the old width (the one every short message was
    #: written for); 680 fits a sentence of ~110 characters on two lines.
    WIDE_AT_CHARS = 90
    MAX_WIDTH = 680

    def __init__(self, message, parent: QWidget | None = None, *, title: str = "REAL Video Enhancer",
                 kind: str = "information", blocking: bool = True):
        super().__init__(parent=parent, title=title, min_width=0, min_height=0, modal=True)
        self.message = message

        # SIZED TO ITS TEXT. This dialog used to be `setFixedSize(400, 100)`, which clipped every message longer than
        # two short lines - and that is WHY the failure text was "Rendering failed! Please check the logs tab!": a real
        # diagnosis did not fit, so the callers wrote something that did ((measured 2026-11-27)
        # system's memory killer read as a bare "Rendering failed", with the cut-off sentence visible in the dialog).
        # The width is bounded so a traceback cannot cover the screen, and the label is given that width up front so
        # `adjustSize` can compute the height from the wrapped text.
        text = str(message)
        width = 400 if len(text) <= self.WIDE_AT_CHARS else self.MAX_WIDTH

        # The width stays the sentence's, and the badge takes its share of it: the label's own width is what the
        # wrapping is computed from, so it is stated once, here.
        message_row, self.label, self.icon = _message_row(self, text, kind, text_width=width)
        self.root_layout.addLayout(message_row, 1)

        row = _action_row()
        self.ok_button = _tk_button(i18n.translate("ui.dialogs.buttons.ok"), self)
        self.ok_button.clicked.connect(self.accept)
        row.addWidget(self.ok_button)
        self.root_layout.addLayout(row)

        # The wrapped label's height is only known once it has a width, which is why the width was pinned above.
        self._fit_to_text()

        if blocking:
            self.exec()


    def showEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().showEvent(event)
        if not getattr(self, "_fitted_to_text", False):
            self._fitted_to_text = True
            self._fit_to_text()


# --------------------------------------------------------------------------------------------------------------------
# 6b. ConfirmPopup - the toolkit counterpart of `QMessageBox.question`
# --------------------------------------------------------------------------------------------------------------------
class ConfirmPopup(ToolkitDialog):
    """A Yes/No question on the toolkit's dialog chrome - the exit and install prompts.

    `QMessageBox.question` was the last stock window in the app: its own frame, its own palette, a stock question-mark
    icon and stock buttons, none of which follow the theme (measured 2026-11-22). This is the same dialog in the toolkit's clothes: painted surface, `Button`s with the app's padding and
    radius, and **No** pre-focused, which is the default the stock question had.
    """

    def __init__(
        self,
        message,
        parent: QWidget | None = None,
        *,
        title: str = "REAL Video Enhancer",
        yes_text: str | None = None,
        no_text: str | None = None,
        blocking: bool = True,
    ) -> None:
        super().__init__(parent=parent, title=title, min_width=0, min_height=0, modal=True)
        self.message = str(message)
        # The stock box drew its badge left of the text and took its size from the content; no width constant here -
        # the dialog is as wide as the question and the buttons need (the buttons are unchanged on purpose).
        message_row, self.label, self.icon = _message_row(self, self.message, "question")
        self.root_layout.addLayout(message_row, 1)
        self._fit_to_text()

        yes_label = i18n.translate(yes_text) if yes_text is not None else i18n.translate("ui.dialogs.buttons.yes")
        no_label = i18n.translate(no_text) if no_text is not None else i18n.translate("ui.dialogs.buttons.no")
        row = _action_row()
        self.no_button = _tk_button(no_label, self)
        self.no_button.clicked.connect(self.reject)
        self.yes_button = _tk_button(yes_label, self)
        self.yes_button.clicked.connect(self.accept)
        row.addWidget(self.no_button)
        row.addWidget(self.yes_button)
        self.root_layout.addLayout(row)
        # The stock question defaulted to No; keep the same safe default (focus, not Enter-on-the-wrong-button).
        self.no_button.setFocus(Qt.FocusReason.OtherFocusReason)

        if blocking:
            self.exec()

    def confirmed(self) -> bool:
        """True only when the user pressed Yes (a closed dialog is a No)."""
        return self.result() == QDialog.DialogCode.Accepted


def confirm(parent, message, *, title: str = "REAL Video Enhancer", yes_text: str | None = None,
            no_text: str | None = None) -> bool:
    """Ask a Yes/No question on the toolkit dialog; True for Yes. Replaces `QMessageBox.question`."""
    dialog = ConfirmPopup(message, parent, title=title, yes_text=yes_text, no_text=no_text, blocking=False)
    dialog.exec()
    return dialog.confirmed()


def warn(parent, message, *, title: str = "REAL Video Enhancer") -> None:
    """A one-button message on the toolkit dialog; replaces `QMessageBox.warning`."""
    dialog = RegularQTPopup(message, parent=parent, blocking=False, title=title, kind="warning")
    dialog.exec()


# --------------------------------------------------------------------------------------------------------------------
# 7. IndependentQTPopup - message window that can stand alone (used by the disabled process-based path)
# --------------------------------------------------------------------------------------------------------------------
class IndependentQTPopup(ToolkitDialog):
    """A message window that may create its own ``QApplication`` when none exists (the old class did the same)."""

    def __init__(self, message=None, *, blocking: bool = True):
        if message is None:
            super().__init__(title="REAL Video Enhancer", min_width=400, min_height=100, modal=True)
            self._built = False
            return

        app = QApplication.instance()
        created_app = False
        if app is None:
            app = QApplication(sys.argv)
            created_app = True
            try:
                from ..theme.toolkit_theme import install as _install_theme

                _install_theme(app)
            except Exception as exc:
                log(f"IndependentQTPopup: toolkit theme failed: {exc}")

        super().__init__(title="REAL Video Enhancer", min_width=0, min_height=0, modal=True)
        message_row, self.label, self.icon = _message_row(self, str(message), "information", text_width=400)
        self.root_layout.addLayout(message_row, 1)
        self._fit_to_text()

        row = _action_row()
        self.ok_button = _tk_button(i18n.translate("ui.dialogs.buttons.ok"), self)
        self.ok_button.clicked.connect(self.accept)
        row.addWidget(self.ok_button)
        self.root_layout.addLayout(row)

        if blocking:
            self.exec()
            if created_app:
                app.exec()
