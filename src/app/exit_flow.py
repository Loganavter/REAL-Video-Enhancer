"""The last few steps after `QApplication.exec()` returns.

Why this module exists (2026-12-19, WER `APPCRASH python.exe` in `Qt6Core.dll`, `0xc0000409` at `0x26718` on main
window close): `sys.exit(app.exec())` runs CPython finalisation and C++ static destruction (on Windows ending in
`ExitProcess` -> `DLL_PROCESS_DETACH`). A `QThread` that is still running when its C++ object is destroyed hits Qt's
fatal assert (`QThread: Destroyed while thread is still running` -> abort -> `0xc0000409` in `Qt6Core.dll`). The
queue pane's decoder thread (introduced 2026-12-19) was never joined by `ProcessTab.stop_all_threads`, so closing the
window after viewing a queue item aborted in the exit path even though the window itself closed normally.

Two layers, both here so they can be tested without booting the whole window:

* `drain_deferred_deletes(app)` - give `deleteLater()` widgets (offscreen exporters, QRhi surfaces) their
  `DeferredDelete` events while Qt is still healthy, as the sibling app's `__main__` does before its hard exit;
* `hard_exit(exit_code)` - on Windows end the process with `TerminateProcess(GetCurrentProcess(), code)` instead of
  `ExitProcess`, skipping DLL detach / atexit so a still-live native helper thread can never turn a normal close into
  a Qt abort. Logs, settings and geometry are already written by `aboutToQuit`/`shutdown` before `main()` gets here.
  Fallback (and the non-Windows path when called directly) is `os._exit`; the caller keeps `sys.exit` on POSIX so
  `atexit` cleanups (the `/dev/shm` shared-memory blocks) still run there.
"""

from __future__ import annotations

import os
import sys


def drain_deferred_deletes(app=None, turns: int = 2) -> None:
    """Deliver queued `DeferredDelete` events and process events between turns; never raises."""
    try:
        from PySide6.QtCore import QCoreApplication, QEvent

        for _ in range(max(1, int(turns))):
            QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
            if app is not None:
                app.processEvents()
            else:
                QCoreApplication.processEvents()
    except Exception:
        pass


def hard_exit(exit_code: int = 0) -> None:
    """End the process immediately without Python/Qt teardown (Windows: `TerminateProcess`).

    Does not return on success. `exit_code` is passed unsigned as the OS exit code; a normal close passes 0.
    """
    try:
        code = int(exit_code)
    except (TypeError, ValueError):
        code = 0
    if sys.platform == "win32":
        try:
            import ctypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.GetCurrentProcess.restype = ctypes.c_void_p
            kernel32.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint]
            kernel32.TerminateProcess.restype = ctypes.c_int
            kernel32.TerminateProcess(kernel32.GetCurrentProcess(), ctypes.c_uint(code & 0xFFFFFFFF))
        except Exception:
            pass
        os._exit(code & 0xFFFFFFFF)
    os._exit(code & 0xFF)
