"""The settings tab's DRAFT seam: edits held in memory until the user presses Apply.

Why this module exists (measured 2026-12-10): every control on the settings page used to call
`Settings.writeSetting(key, value)`, which rewrites `settings.txt` on the same keystroke - so there was no state
the app could call "unsaved", and a warning about leaving with pending edits had nothing to ask about.

`SettingsDraft` stands in for the `Settings` instance the tab holds (`SettingsTab.settings`). It is a drop-in:

* `writeSetting(key, value)` records the pair in the real store's IN-MEMORY mapping and touches no file;
* `store_user_path(...)` delegates to `src/ui/output_path.py` with this draft as the store, so the path record is
  drafted like every other row;
* `apply()` writes `settings.txt` ONCE for the whole batch and forgets the draft;
* `discard()` puts the applied values back into the in-memory mapping (the caller pushes them into the controls);
* `is_dirty()` / `pending()` answer whether anything is pending and which keys they are;
* `dirtyChanged(bool)` is a Qt signal, so the Apply button follows the draft instead of polling it;
* every other attribute (`readSettings`, `writeDefaultSettings`, `settingsFile`, `defaultSettings`, ...) delegates
  to the real object through `__getattr__`, and `.settings` IS the real mapping - a reader in the tab, or in another
  page that shares the store, sees the pending value exactly as the file will.

**What stays LIVE, not drafted.** Two settings must take effect the moment the user picks them, or the pick is
invisible: the interface scale (the window has to resize) and the language (the strings have to change). They keep
their immediate path and are excluded from the dirty model (`LIVE_KEYS`). Everything else the settings tab writes
is a draft. The scale and theme rows are written by the shell (`src/ui/shell/window.py`) through the window's own
`Settings`, not through this tab, so they were never on this seam to begin with; the language row writes through
the tab, which is why it needs the exclusion here.
"""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import QObject, Signal

#: The settings that apply as the user picks them and are NOT part of the draft. The interface scale resizes the
#: live window; the language repaints every bound page. A draft on either would show the user a choice they cannot
#: see until they press a button that does not exist on that row.
LIVE_KEYS: frozenset[str] = frozenset({"ui_scale", "language"})


class SettingsDraft(QObject):
    """A `Settings` stand-in whose writes stay in memory until :meth:`apply`."""

    #: Emitted only on a CLEAN <-> DIRTY transition, with the new state. The Apply button binds to this.
    dirtyChanged = Signal(bool)

    def __init__(self, settings, parent: QObject | None = None) -> None:
        super().__init__(parent)
        #: The real store. Everything that is not a draft write goes here, and the in-memory mapping IS shared with it.
        self._settings = settings
        #: key -> the value the file held when this key was first drafted (None = the key was absent). `discard()`
        #: restores these.
        self._original: dict[str, str | None] = {}
        #: key -> the drafted value. Kept separately because another reader (the window's `readSettings`) may rewrite
        #: the shared mapping from the file; every access through this draft re-asserts these values first.
        self._pending: dict[str, str] = {}
        #: The state `dirtyChanged` last announced, so a no-op write does not re-emit.
        self._dirty = False
        # The store's own `readSettings` is replaced on THIS INSTANCE, not on the class: the window re-reads the file
        # after a change (`updateVideoGUIText`) through ITS settings object - the same instance - and a bare re-read
        # would put the applied value back into the shared mapping while the draft still holds the user's edit
        # (measured 2026-12-10 on the encoder speed row: the drafted 'slow' became 'medium' again). One seam, so no
        # caller has to remember to re-assert.
        self._real_read_settings = settings.readSettings
        settings.readSettings = self._read_settings_keeping_pending

    # -- the mapping the tab reads ---------------------------------------------------------------

    @property
    def settings(self) -> dict[str, str]:
        """The store's own mapping, with the draft re-asserted over it.

        The draft only defers the FILE write; the in-memory value moves immediately (that is what the page, the
        command builder and the other tabs read), and `discard()` puts the applied values back. A `readSettings()`
        from the window in between cannot silently drop a pending edit: the next read through here lays it back.
        """
        self._sync_pending()
        return self._settings.settings

    def __getattr__(self, name: str) -> Any:
        """Delegate everything else (`readSettings`, `writeDefaultSettings`, `settingsFile`, ...) to the real store."""
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._settings, name)

    # -- the write seam -------------------------------------------------------------------------

    def writeSetting(self, setting: str, value: str) -> None:
        """Record one setting in the store's memory. A live key (see `LIVE_KEYS`) keeps its immediate write instead."""
        if setting in LIVE_KEYS:
            self._settings.writeSetting(setting, value)
            return
        real = self._settings.settings
        if setting not in self._original:
            self._original[setting] = real.get(setting)
        applied = self._original[setting]
        if applied == value:
            # Written back to the applied value: this key is no longer a change, and memory agrees with the file.
            if applied is None:
                real.pop(setting, None)
            else:
                real[setting] = applied
            self._original.pop(setting, None)
            self._pending.pop(setting, None)
        else:
            real[setting] = value
            self._pending[setting] = value
        self._announce()

    def _read_settings_keeping_pending(self, *args, **kwargs):
        """Re-read the file, then put the PENDING values back into the shared mapping.

        Installed on the store INSTANCE (`SettingsDraft.__init__`), so a re-read from any caller - the window's
        `updateVideoGUIText` included - cannot roll a drafted edit back to the file's value.
        """
        result = self._real_read_settings(*args, **kwargs)
        real = self._settings.settings
        for key, value in self._pending.items():
            real[key] = value
        return result

    def readSettings(self, *args, **kwargs):
        """The draft's own re-read: same guard, through the replaced instance method."""
        return self._read_settings_keeping_pending(*args, **kwargs)

    def store_user_path(self, path: str, input_file: str = "") -> str:
        """Draft the output path the user chose, through the module that owns the path record."""
        from src.ui import output_path

        return output_path.store_user_path(self, path, input_file)

    # -- the draft's lifecycle -------------------------------------------------------------------

    def is_dirty(self) -> bool:
        """Whether any setting is pending (a key written back to its applied value is not)."""
        return bool(self._pending)

    def pending(self) -> tuple[str, ...]:
        """The pending keys, in the order they were touched."""
        return tuple(self._pending)

    def apply(self) -> tuple[str, ...]:
        """Write the whole settings file ONCE for the pending batch and forget the draft.

        The values are already in the store's memory (that is what the page and the command builder read); Apply is
        the file write. One `writeOutCurrentSettings()` call, the same shape `Settings.writeWindowGeometry` uses.
        """
        if not self._pending:
            return ()
        applied = tuple(self._pending)
        self._sync_pending()
        self._settings.writeOutCurrentSettings()
        self._original.clear()
        self._pending.clear()
        self._announce()
        return applied

    def discard(self) -> None:
        """Put the applied values back into the store's memory and forget the draft.

        The caller is responsible for pushing those values into the controls (`SettingsTab.connectSettingText`),
        with signals blocked, so the restore cannot fire the row handlers that caused the edits.
        """
        for key, applied in self._original.items():
            if applied is None:
                self._settings.settings.pop(key, None)
            else:
                self._settings.settings[key] = applied
        self._original.clear()
        self._pending.clear()
        self._announce()

    # -- the restore every caller of a reset/discard goes through --------------------------------

    def readSettings(self) -> None:
        """Re-read `settings.txt` through the real store (the reset path does this after writing defaults)."""
        self._settings.readSettings()
        self._sync_pending()
        self._announce()

    def writeDefaultSettings(self) -> None:
        """Write the defaults through the real store (Reset Settings)."""
        self._settings.writeDefaultSettings()
        self._original.clear()
        self._pending.clear()
        self._announce()

    # -- internals -------------------------------------------------------------------------------

    def _sync_pending(self) -> None:
        """Lay the drafted values back over the shared mapping after any direct rewrite (a `readSettings`)."""
        if not self._pending:
            return
        for key, value in self._pending.items():
            self._settings.settings[key] = value

    # -- signal bookkeeping ----------------------------------------------------------------------

    def _announce(self) -> None:
        dirty = bool(self._pending)
        if dirty == self._dirty:
            return
        self._dirty = dirty
        self.dirtyChanged.emit(dirty)
