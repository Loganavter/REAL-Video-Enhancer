"""UI adapter for the pure backend probe: the translated fatal-error popup.

`src.Backendhandler` owns the subprocess/cache probe and accepts a `fatal_error` callback when a
probe fails; the composition root injects this adapter, which is the only place that resolves the
translated message and opens the dialog.
"""

from __future__ import annotations

from .dialogs import QTcustom
from .text import i18n


def show_fatal_backend_error(output: str) -> None:
    """Show the translated fatal backend-setup popup for the first failing probe's raw output."""
    QTcustom.TextOutputPopup(
        i18n.trf("ui.background.backend.error_detected", output=output),
        title=i18n.tr("ui.background.backend.fatal_error"),
    )
