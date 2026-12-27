"""Pure download job values and the UI port the integrations call.

The download integrators describe WHAT to show and WHEN to ask the user, without importing Qt or the
translation catalogue: a text is a semantic dotted key plus its formatting fields, and a job is the title
plus its URL/path/finish callback. The UI adapter (`src.ui.downloads`) resolves keys and owns the dialogs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol


@dataclass(frozen=True)
class DownloadText:
    """A user-visible download text: a semantic dotted key and the fields its template needs."""

    key: str
    fields: tuple[tuple[str, object], ...] = ()


@dataclass(frozen=True)
class DownloadJob:
    """One batch-download job: title, source, destination, completion and network policy."""

    title: DownloadText
    link: str
    download_path: str
    finish: Callable[[], None]
    requires_network: bool = True


class DownloadUI(Protocol):
    """The UI port the download integrations and the application layer share."""

    def require_network(self) -> None: ...

    def progress(self, *, link: str, download_location: str, title: DownloadText) -> None: ...

    def confirm(self, message: DownloadText, *, title: DownloadText) -> bool: ...

    def notify(self, message: DownloadText) -> None: ...

    def to_popup_job(self, job: DownloadJob) -> tuple[str, str, str, Callable[[], None]]: ...
