"""UI adapter for the pure download port: translated text, progress popups, prompts and the model wrapper.

`src.integrations.download_jobs` holds the typed values (`DownloadText`, `DownloadJob`) and the `DownloadUI`
protocol; this module is the only place that resolves those keys through the packs and opens dialogs.
"""

from __future__ import annotations

from typing import Callable

from ..integrations.DownloadModels import DownloadModel
from ..integrations.download_jobs import DownloadJob, DownloadText
from .dialogs import QTcustom
from .dialogs import toolkit_dialogs
from .text import i18n

#: Semantic pack keys used by the download jobs and dependency downloads (validated by the i18n scanner).
DOWNLOAD_TEXT_KEYS = {
    "models_downloading": "ui.downloads.models_downloading",
    "deps_downloading_backend": "ui.downloads.deps_downloading_backend",
    "deps_downloading_python": "ui.downloads.deps_downloading_python",
    "deps_python_update_question": "ui.downloads.deps_python_update_question",
    "deps_python_update_title": "ui.downloads.deps_python_update_title",
    "deps_downloading_ffmpeg": "ui.downloads.deps_downloading_ffmpeg",
    "deps_downloading_ffprobe": "ui.downloads.deps_downloading_ffprobe",
    "deps_downloading_vcredist": "ui.downloads.deps_downloading_vcredist",
    "deps_vcredist_launch_failed": "ui.downloads.deps_vcredist_launch_failed",
    "deps_vcredist_error": "ui.downloads.deps_vcredist_error",
}


def resolve_text(text: DownloadText) -> str:
    """Resolve one typed download text through the semantic JSON packs."""
    if text.fields:
        return i18n.trf(text.key, **dict(text.fields))
    return i18n.tr(text.key)


class QtDownloadUI:
    """Qt implementation of `DownloadUI`: packs, popups, confirmation and toast surfaces."""

    def require_network(self) -> None:
        QTcustom.needs_network_else_exit()

    def progress(self, *, link: str, download_location: str, title: DownloadText) -> None:
        QTcustom.DownloadProgressPopup(
            link=link,
            downloadLocation=download_location,
            title=resolve_text(title),
        )

    def confirm(self, message: DownloadText, *, title: DownloadText) -> bool:
        return toolkit_dialogs.confirm(None, resolve_text(message), title=resolve_text(title))

    def notify(self, message: DownloadText) -> None:
        QTcustom.RegularQTPopup(resolve_text(message))

    def to_popup_job(self, job: DownloadJob) -> tuple[str, str, str, Callable[[], None]]:
        return (resolve_text(job.title), job.link, job.download_path, job.finish)


class UiDownloadModel(DownloadModel):
    """The pure `DownloadModel` bound to the Qt progress surface for the app composition root."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, progress=QtDownloadUI().progress, **kwargs)
