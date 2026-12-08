"""Read one video file off the GUI thread - the wrapper the file dialog's last step needs.

Measured 2026-12-08 on this box: `loadVideo` for a single file ran `VideoLoader` on the GUI thread, which starts a
whole `rve-backend.py` interpreter (~0.35 s), and then a SECOND one from the settings glue, because the tab probed the
same path again to learn the colour tags. The window was frozen for 1.2 s on the first selection and 0.6 s on the
next - before any inference, before the queue, with nothing on screen to say why.

The folder path already had the cure (`BatchProbeThread`): probe on a thread, keep painting. This is the same shape
for one file, and it keeps `VideoLoader` itself untouched, so the values the window and the settings tab read are
exactly the ones they read before - only the thread they are read on changed.

`VideoLoader` is plain subprocess + parsing and holds no Qt object, so running it off the GUI thread is safe; nothing
here touches a widget. The widget side is `MainWindow._inputProbed`.
"""

from __future__ import annotations

from PySide6.QtCore import QThread, Signal


class InputProbeThread(QThread):
    """Probe one path; emit the loader (ready to read) or None when the file is not a usable video.

    The finished signal carries the `VideoLoader` INSTANCE, not a summary: the window and the settings tab already
    read `color_space`, `color_primaries`, `color_transfer`, `pixel_format`, `is_hdr` and `bit_depth` from it, and
    re-deriving those into a second shape is how the two would drift apart.
    """

    probed = Signal(object)

    def __init__(self, path: str, parent=None) -> None:
        super().__init__(parent)
        self._path = str(path)

    def run(self) -> None:  # noqa: D102 - QThread
        from ..VideoInfo import VideoLoader

        try:
            loader = VideoLoader(self._path)
            loader.loadVideo()
            if not loader.isValidVideo():
                self.probed.emit(None)
                return
            loader.getData()
        except Exception:
            # A backend that would not start, a file that disappeared, a probe that returned junk: all of them mean
            # "this is not a usable input", which is what the window says about it.
            self.probed.emit(None)
            return
        self.probed.emit(loader)
