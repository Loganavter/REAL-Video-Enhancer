"""The fonts RVE ships with itself, registered once per process.

Why this exists: the app's own display and monospace face is the bundled **Fira Mono Medium**
(``src/ui/text/typography.py::DISPLAY_PT``, ``src/ui/pages/home_page.py``, and the default UI face). A host that has
Fira **Code** installed but not Fira **Mono** answers ``fc-match "Fira Mono"`` with ``NotoSans-Regular``, and Qt then
paints the heading in the wrong face without a word. The user decided to bundle the Medium face rather than accept the
fallback; Regular and Bold are not shipped (Medium is the one face the app uses).

``ensure()`` is the one entry point. It is idempotent: the first call loads the bundled TTFs with
``QFontDatabase.addApplicationFont`` and caches the family names Qt reports; every later call returns the same tuple
and registers nothing. A missing or unreadable file is reported through :mod:`logging` and skipped - a broken font is
a cosmetic loss, never a reason for the window not to open.

Paths are resolved next to this module (``src/ui/text/fonts/``), never from the working directory or an absolute build
path, because a packaged app is not started from its source tree.
"""

from __future__ import annotations

import logging
import os
import threading

#: The one bundled face: Medium. The upstream file also exposes the legacy family alias ``Fira Mono``; the app
#: canonicalises it to ``Fira Mono Medium`` so the selector offers one bundled face, not two spellings of it.
FAMILY: str = "Fira Mono Medium"
ALIASES: tuple[str, ...] = ("Fira Mono",)
FONT_FILES: tuple[str, ...] = ("FiraMono-Medium.ttf",)

#: The directory the bundled files live in, next to this module.
FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")

_LOG = logging.getLogger(__name__)

_FAMILIES: tuple[str, ...] | None = None
_LOCK = threading.Lock()


def ensure() -> tuple[str, ...]:
    """Register the bundled fonts with Qt and return the family names Qt reports.

    Idempotent: the first successful call does the work, later calls return the cached tuple without touching
    ``QFontDatabase``. Calling it before a ``QGuiApplication`` exists is reported and returns ``()`` **without
    caching**, so the real startup (which always has an application by then) can still register the files.
    """
    global _FAMILIES

    with _LOCK:
        if _FAMILIES is not None:
            return _FAMILIES

        from PySide6.QtGui import QFontDatabase, QGuiApplication

        if QGuiApplication.instance() is None:
            _LOG.warning("bundled fonts: no QGuiApplication yet - skipping registration")
            return ()

        found: list[str] = []
        try:
            for name in FONT_FILES:
                path = os.path.join(FONT_DIR, name)
                if not os.path.isfile(path):
                    _LOG.warning("bundled fonts: %s is missing from %s", name, FONT_DIR)
                    continue
                font_id = QFontDatabase.addApplicationFont(path)
                if font_id < 0:
                    _LOG.warning("bundled fonts: Qt refused to load %s", path)
                    continue
                for family in QFontDatabase.applicationFontFamilies(font_id):
                    # Windows/Qt reports the font's typographic family ("Fira Mono") while Linux/fontconfig
                    # reports the full family name ("Fira Mono Medium"). Canonicalise both to FAMILY so the
                    # bundle is one face on every host and the selector/mono role resolve it.
                    canonical = FAMILY if family in ALIASES else family
                    if canonical and canonical not in found:
                        found.append(canonical)
        except Exception as exc:  # never let a font file cost the application its window
            _LOG.warning("bundled fonts: registration failed: %s", exc)
            return ()

        if FAMILY in found:
            found = [FAMILY]
        _FAMILIES = tuple(found)
        return _FAMILIES
