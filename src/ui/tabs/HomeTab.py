import os

from PySide6 import QtCore

from ...Util import openLink
from ...constants import CWD

RELEASES_URL = "https://api.github.com/repos/tntwise/real-video-enhancer/releases"
#: Not under TEMP_DOWNLOAD_PATH: the exit dialog wipes that folder, which made every start the first start.
CHANGELOG_CACHE = os.path.join(os.path.expanduser("~"), ".cache", "REAL-Video-Enhancer", "changelog_cache.md")
SHIPPED_CHANGELOG = os.path.join(CWD, "CHANGELOG.md")
#: Leave the first frame alone: the notes are a background refresh for the NEXT start, and starting the
#: request during window construction stole GIL time from the page warm-up (measured 2026-12-16).
NOTES_FETCH_DELAY_MS = 1000


def read_notes(path: str) -> str:
    try:
        with open(path, encoding="utf-8") as fh:
            return fh.read()
    except OSError:
        return ""


def fetch_release_notes(timeout: float = 10.0) -> str:
    """The five latest releases from the anonymous API, or "" when they cannot be had.

    One request, no retries, never raises: the panel always has the local changelog to
    show, so a rate limit, an offline start or a slow link must not reach the window.
    """
    try:
        import requests

        response = requests.get(RELEASES_URL, timeout=timeout)
        releases = response.json()
        if not isinstance(releases, list) or not releases:
            return ""
        notes = ""
        for release in releases[:5]:
            notes += "\n# " + release.get("tag_name", "")
            # a real CRLF, not the two-character escape the old line removed
            notes += "\n" + (release.get("body") or "").replace("\r\n", "\n")
        return notes
    except Exception:
        return ""


class NotesFetcher(QtCore.QThread):
    """The live fetch, off the UI thread: the window opens on the shipped notes."""

    fetched = QtCore.Signal(str)

    def run(self):
        notes = fetch_release_notes()
        if notes:
            self.fetched.emit(notes)


class HomeTab:
    def __init__(self, parent):
        self.parent = parent
        #: The typed page surface (`window.page_handles`); the window no longer copies page widgets onto itself.
        self.page_handles = parent.page_handles
        self._fetcher = None
        self._notes_stopped = False
        self.QConnect()

    def getChangelog(self) -> str:
        """What the panel can show without the network: the shipped changelog, then cache.

        The window used to fetch this from the GitHub API on every start, twice (a
        `networkCheck` HEAD plus the fetch), on the UI thread and with no cache: the panel
        was blank whenever the anonymous quota (60/h per address) was spent, and a slow
        network froze the window before it appeared. The repository ships the same notes in
        `CHANGELOG.md`, so the network is an optional update, never the source.
        """
        return read_notes(SHIPPED_CHANGELOG) or read_notes(CHANGELOG_CACHE)

    def applyFetchedNotes(self, notes: str) -> None:
        """Refresh the CACHE; never replace text the user is looking at.

        The fetch runs on a thread and lands a few seconds after the window opens, and replacing the pane then re-laid
        the whole notes block under the reader (owner report 2026-11-22: the left pane "unexpectedly updates"). The
        shipped changelog is what the panel shows; the fetched copy is what the NEXT start shows.
        """
        try:
            os.makedirs(os.path.dirname(CHANGELOG_CACHE), exist_ok=True)
            with open(CHANGELOG_CACHE, "w", encoding="utf-8") as fh:
                fh.write(notes)
        except OSError:
            pass
        current = self.page_handles.menu.pages.name_of()
        if current == "home":
            return
        self.page_handles.home.changeLogText.setMarkdown(notes)

    def QConnect(self):
        self.page_handles.home.githubBtn.clicked.connect(
            lambda: openLink("https://github.com/tntwise/REAL-Video-Enhancer")
        )
        self.page_handles.home.kofiBtn.clicked.connect(
            lambda: openLink("https://ko-fi.com/tntwise")
        )
        panel = self.page_handles.home.changeLogText
        panel.setVisible(True)
        panel.setMarkdown(self.getChangelog() or "_No release notes bundled._")
        QtCore.QTimer.singleShot(NOTES_FETCH_DELAY_MS, self._start_notes_fetch)

    def _start_notes_fetch(self) -> None:
        if self._notes_stopped:
            return
        self._fetcher = NotesFetcher(self.parent)
        self._fetcher.fetched.connect(self.applyFetchedNotes)
        self._fetcher.start()

    def stop_notes_fetch(self, timeout_ms: int = 3000) -> None:
        """Join the fetch thread before the app goes away.

        Owner saw `QThread: Destroyed while thread is still running` (2026-11-28): the fetch runs a 10 s network
        request in a `QThread` that nothing ever waited for, so closing the window while the request was in flight let
        the object die under its own thread. This waits for it (the request carries a timeout of its own, so the wait is
        bounded), and is safe to call when the fetch already finished or never started.
        """
        self._notes_stopped = True
        fetcher = getattr(self, "_fetcher", None)
        if fetcher is None:
            return
        try:
            if fetcher.isRunning():
                fetcher.requestInterruption()
                fetcher.wait(timeout_ms)
        except RuntimeError:
            pass
        self._fetcher = None
