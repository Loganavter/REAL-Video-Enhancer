"""The window's startup IO, as functions that take their instruments instead of owning a window.

P3 of the seam plan moved the launch-time work out of `MainWindow.__init__` (`REAL-Video-Enhancer.py`) into this
package. What stays in the window is policy and presentation: which branch runs when no backend is installed, what a
dialog says, which widgets get disabled. What moves here is the IO - directories, dependency downloads and update
checks (the ffmpeg/ffprobe binary is one of those dependencies), the backend probe, and the report it prints - so each
can be exercised with a fake instrument, without Qt, a display, or a network.

Two rules the functions keep:

* **no swallowing.** None of these adds a `try` the original code did not have: an instrument that raises still
  raises here, because that is how a failed dependency download behaved yesterday (the window never got past it).
* **no hidden instruments.** A caller passes the object that does the work (`create_directory`, the dependency
  classes, the backend handler, the model downloader, the download UI port). The app-level defaults are resolved
  lazily, inside the function, and only when the caller left them out - the dependency integrations are pure and
  accept an injected `DownloadUI`; only the default Qt adapter imports PySide6 when a real download needs it.
"""

from __future__ import annotations

import ast
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

from ..integrations.download_jobs import DownloadJob


@dataclass(frozen=True)
class BackendReport:
    """What the backend's `--list_backends` answer said about the machine.

    The two GPU fields are COUNTS - how many devices of that backend exist - not the highest id. The settings
    field they feed is a maximum id, so the page derives `count - 1` itself; keeping a count here means "no GPU of
    this backend" (0) and "the only GPU" (1) can never collapse into the same number again.
    """

    ncnn_gpu_count: int
    pytorch_gpu_count: int
    half_precision: bool


def prepare_temp_directory(path: str, create_directory: Callable[[str], object]) -> str:
    """Create the scratch directory the app downloads into, and return it.

    `FileHandler.createDirectory` only creates one level and does nothing when it already exists, which is exactly
    what startup wants: the folder is wiped on launch, never re-created recursively.
    """
    create_directory(path)
    return path


def _default_download_ui():
    """Resolve the Qt download UI adapter only when a real download path actually needs it."""
    from ..ui.downloads import QtDownloadUI

    return QtDownloadUI()


class _LazyDownloadUI:
    """`DownloadUI` proxy that imports the Qt adapter on its first real UI call.

    Dependency update checks take the UI port explicitly; keeping the default adapter behind this proxy means a
    portable caller or a test double that never asks the UI for anything stays Qt-free. Real dependency classes
    (`Backend`, `Python`) reach the adapter only on the branches that actually download or confirm.
    """

    def __init__(self):
        self._ui = None

    def _resolve(self):
        if self._ui is None:
            self._ui = _default_download_ui()
        return self._ui

    def require_network(self) -> None:
        self._resolve().require_network()

    def progress(self, *, link: str, download_location: str, title) -> None:
        self._resolve().progress(link=link, download_location=download_location, title=title)

    def confirm(self, message, *, title) -> bool:
        return self._resolve().confirm(message, title=title)

    def notify(self, message) -> None:
        self._resolve().notify(message)

    def to_popup_job(self, job: DownloadJob):
        return self._resolve().to_popup_job(job)


def download_missing_dependencies(dependency_types: Iterable[type] | None = None,
                                  *, batch_runner: Callable | None = None,
                                  ui=None) -> list[str]:
    """Instantiate each dependency and download only the missing ones; the class names downloaded, in order.

    The list is what makes a launch legible in the log: the dependency classes (backend, python, ffmpeg,
    ffprobe, the VC runtime), each of which may download a binary. A dependency whose ``is_installed()`` is
    true is skipped, so an upgrade that adds one artifact (ffprobe) does not re-download the runtime or reopen
    the VC runtime installer. A dependency type without the predicate is treated as missing. A downloader that
    raises propagates - installing a broken dependency is not a condition to continue past.

    Dependencies that expose ``download_job()`` run in ONE window (``SetupDownloadPopup``) with real byte
    progress instead of a new modal download window per artifact (the old first-run opened up to four). A real
    ``DownloadJob`` asks the injected ``DownloadUI`` for the network gate (when required) and converts to the
    legacy ``(title, link, path, finish)`` tuple; test doubles that still return such a tuple are passed through
    unchanged. Test doubles without the method keep the plain ``download(ui)`` path. The default Qt UI adapter
    is resolved lazily only when a real job/default path needs it, so portable fakes stay Qt-free.
    """
    types = tuple(dependency_types) if dependency_types is not None else _dependency_types()
    names: list[str] = []
    batch_jobs = []
    for dependency_type in types:
        dependency = dependency_type()
        predicate = getattr(dependency, "is_installed", None)
        if callable(predicate) and predicate():
            continue
        maker = getattr(dependency, "download_job", None)
        job = maker() if callable(maker) else None
        if isinstance(job, DownloadJob):
            if ui is None:
                ui = _default_download_ui()
            if job.requires_network:
                ui.require_network()
            batch_jobs.append(ui.to_popup_job(job))
            names.append(dependency_type.__name__)
            continue
        if job is not None:
            batch_jobs.append(job)
            names.append(dependency_type.__name__)
            continue
        dependency.download(ui)
        names.append(dependency_type.__name__)
    if batch_jobs:
        if batch_runner is None:
            from ..ui.dialogs.QTcustom import SetupDownloadPopup as batch_runner
        batch_runner(batch_jobs)
    return names


def update_available_dependencies(dependency_types: Iterable[type] | None = None,
                                  *, ui=None) -> list[str]:
    """Update every dependency that says an update is available; the class names actually updated.

    A dependency that does not update itself (`VCRedList.updatable = False`) is still asked and still answers; the
    question is the dependency's own, which is why this function does not carry a list. Update checks receive the
    injected ``DownloadUI`` port; when the caller leaves it out, a lazy proxy resolves the default Qt adapter only
    if a check or update actually asks the UI for something.
    """
    types = tuple(dependency_types) if dependency_types is not None else _dependency_types()
    active_ui = ui if ui is not None else _LazyDownloadUI()
    updated: list[str] = []
    for dependency_type in types:
        dependency = dependency_type()
        if dependency.get_if_update_available(active_ui):
            dependency.update_if_updates_available(active_ui)
            updated.append(dependency_type.__name__)
    return updated


def available_backends(handler) -> tuple[list[str], str]:
    """The backends the backend reports it can run, plus its full report text.

    `handler` is `src.BackendHandler.BackendHandler`: it owns the subprocess and the cache; the fatal-error UI
    callback is injected by the caller. This function exists so the window says "probe now" without deciding how.
    """
    return handler.getAvailableBackends()


def parse_backend_report(full_output: str) -> BackendReport:
    """Count the devices and read the fp16 flag out of the probe's own text.

    The backend prints `Half precision support: True/False` and one `NCNN GPU n: name` / `PyTorch GPU n: name` line
    per device, so the number of matching lines IS the device count. Each counter starts at 0: the old loop started
    at -1 and clamped, which read one `PyTorch GPU 0` line as 0 - a count pretending to be a maximum id. That is
    exactly what made the GPU-id steppers inert on a one-GPU machine (the field's range became `0..0`).

    Anything else - an empty report, a backend that failed before printing, a line from another module - counts as
    zero devices.
    """
    ncnn_gpu_count = 0
    pytorch_gpu_count = 0
    half_precision = False
    for line in str(full_output).lower().split("\n"):
        if "half precision support:" in line:
            half_precision = "true" in line
        if "ncnn gpu " in line:  # this grabs every device line, whatever its index
            ncnn_gpu_count += 1
        if "pytorch gpu " in line:
            pytorch_gpu_count += 1
    return BackendReport(
        ncnn_gpu_count=ncnn_gpu_count,
        pytorch_gpu_count=pytorch_gpu_count,
        half_precision=half_precision,
    )


def _split_field(line: str) -> tuple[str, str] | None:
    label, separator, value = str(line).strip().partition(":")
    if not separator or not label.strip():
        return None
    return label.strip(), value.strip()


#: Semantic JSON-pack keys for the report's lines. The registered helper functions carry no raw prose literals of
#: their own; callers pass `i18n.translate`/`i18n.trf`, while the Qt-free default resolves the English reference pack
#: so portable callers and English output stay byte-identical.
_REPORT_SYSTEM_HEADING = "ui.startup.system_heading"
_REPORT_SOFTWARE_HEADING = "ui.startup.software_heading"
_REPORT_OS_TEMPLATE = "ui.startup.line_os"
_REPORT_CPU_TEMPLATE = "ui.startup.line_cpu"
_REPORT_GPU_NONE = "ui.startup.line_gpu_none"
_REPORT_GPU_TEMPLATE = "ui.startup.line_gpu"
_REPORT_GPU_INDEXED_TEMPLATE = "ui.startup.line_gpu_indexed"
_REPORT_RAM_TEMPLATE = "ui.startup.line_ram"
_REPORT_APP_VERSION_TEMPLATE = "ui.startup.line_app_version"
_REPORT_PYTHON_TEMPLATE = "ui.startup.line_python"
_REPORT_LOCAL_BACKEND_TEMPLATE = "ui.startup.line_local_backend"
_REPORT_WORKING_DIR_TEMPLATE = "ui.startup.line_working_directory"
_REPORT_RVE_BACKEND_TEMPLATE = "ui.startup.line_rve_backend"
_REPORT_TENSORRT_TEMPLATE = "ui.startup.line_tensorrt"
_REPORT_TORCH_TENSORRT_TEMPLATE = "ui.startup.line_torch_tensorrt"
_REPORT_TENSORRT_FLAVORS_TEMPLATE = "ui.startup.line_tensorrt_flavors"
_REPORT_PYTORCH_TEMPLATE = "ui.startup.line_pytorch"
_REPORT_NCNN_TEMPLATE = "ui.startup.line_ncnn"
_REPORT_FP16_SUPPORT_TEMPLATE = "ui.startup.line_fp16_support"
_REPORT_BACKENDS_TEMPLATE = "ui.startup.line_backends"
_REPORT_YES = "ui.startup.yes"
_REPORT_NO = "ui.startup.no"

#: Compatibility map kept for `MainWindow._home_report_text`: its values are already the semantic pack keys, so the
#: lookup is an identity on the modern call path.
REPORT_PACK_KEYS: dict[str, str] = {
    _REPORT_SYSTEM_HEADING: "ui.startup.system_heading",
    _REPORT_SOFTWARE_HEADING: "ui.startup.software_heading",
    _REPORT_OS_TEMPLATE: "ui.startup.line_os",
    _REPORT_CPU_TEMPLATE: "ui.startup.line_cpu",
    _REPORT_GPU_NONE: "ui.startup.line_gpu_none",
    _REPORT_GPU_TEMPLATE: "ui.startup.line_gpu",
    _REPORT_GPU_INDEXED_TEMPLATE: "ui.startup.line_gpu_indexed",
    _REPORT_RAM_TEMPLATE: "ui.startup.line_ram",
    _REPORT_APP_VERSION_TEMPLATE: "ui.startup.line_app_version",
    _REPORT_PYTHON_TEMPLATE: "ui.startup.line_python",
    _REPORT_LOCAL_BACKEND_TEMPLATE: "ui.startup.line_local_backend",
    _REPORT_WORKING_DIR_TEMPLATE: "ui.startup.line_working_directory",
    _REPORT_RVE_BACKEND_TEMPLATE: "ui.startup.line_rve_backend",
    _REPORT_TENSORRT_TEMPLATE: "ui.startup.line_tensorrt",
    _REPORT_TORCH_TENSORRT_TEMPLATE: "ui.startup.line_torch_tensorrt",
    _REPORT_TENSORRT_FLAVORS_TEMPLATE: "ui.startup.line_tensorrt_flavors",
    _REPORT_PYTORCH_TEMPLATE: "ui.startup.line_pytorch",
    _REPORT_NCNN_TEMPLATE: "ui.startup.line_ncnn",
    _REPORT_FP16_SUPPORT_TEMPLATE: "ui.startup.line_fp16_support",
    _REPORT_BACKENDS_TEMPLATE: "ui.startup.line_backends",
    _REPORT_YES: "ui.startup.yes",
    _REPORT_NO: "ui.startup.no",
}

_REPORT_PACK_PATH = Path(__file__).resolve().parents[1] / "ui" / "text" / "i18n_packs" / "en" / "ui" / "shell.json"
_REPORT_EN_PACK: dict | None = None


def _english_report_text(key: str) -> str:
    """Resolve a semantic report key through the English JSON pack without importing Qt."""
    global _REPORT_EN_PACK
    if _REPORT_EN_PACK is None:
        try:
            parsed = json.loads(_REPORT_PACK_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            parsed = {}
        _REPORT_EN_PACK = parsed if isinstance(parsed, dict) else {}
    current = _REPORT_EN_PACK
    for part in str(key).split("."):
        if not isinstance(current, dict) or part not in current:
            return key
        current = current[part]
    return current if isinstance(current, str) else key


def _format_yes_no(value, tr: Callable[[str], str] | None = None) -> str:
    tr = tr or _english_report_text
    return tr(_REPORT_YES) if str(value).strip().lower() == "true" else tr(_REPORT_NO)


def _format_flavor_list(raw: str) -> str:
    flavors = [part.strip() for part in str(raw or "").split(",") if part.strip()]
    return ", ".join("RTX" if flavor.lower() == "rtx" else flavor.lower() for flavor in flavors)


def _format_backends(raw: str) -> str:
    try:
        parsed = ast.literal_eval(str(raw).strip())
    except (ValueError, SyntaxError):
        return str(raw).strip()
    if not isinstance(parsed, (list, tuple)):
        return str(raw).strip()
    names = []
    for item in parsed:
        text = str(item).strip()
        lowered = text.lower()
        if lowered == "tensorrt":
            names.append("TensorRT")
        elif lowered == "ncnn":
            names.append("NCNN")
        elif lowered.startswith("pytorch (") and lowered.endswith(")"):
            names.append(f"PyTorch ({text[len('pytorch ('):-1].upper()})")
        elif text:
            names.append(text)
    return ", ".join(names) if names else "None"


def _gpu_names(backend_output: str) -> list[str]:
    """Unique GPU names the backend reported under its PyTorch/NCNN device lines, in first-seen order."""
    names: list[str] = []
    for line in str(backend_output or "").splitlines():
        field = _split_field(line)
        if field is None:
            continue
        label, value = field
        lowered = label.lower()
        if not (lowered.startswith("pytorch gpu ") or lowered.startswith("ncnn gpu ")):
            continue
        if value and value not in names:
            names.append(value)
    return names


def format_system_report(
    *,
    os_info: str,
    cpu_info: str,
    ram_info: str,
    app_version: str,
    python_version: str,
    local_backend: bool,
    working_directory: str,
    backend_output: str,
    tr: Callable[[str], str] | None = None,
    trf: Callable[..., str] | None = None,
) -> str:
    """The Home page's System Information document: hardware facts first, then software/runtime.

    GPU names are collected from the backend's device lines and shown with the hardware instead of being
    repeated under Software. Disk free space is deliberately absent: it changes constantly and says nothing
    about whether this machine can run the app. Booleans read Yes/No, the backend list is humanised, and
    redundant TensorRT availability flags collapse into the selected version/flavor.

    `tr` / `trf` are the injected translation seams (`i18n.translate` / `i18n.trf` at the UI boundary). The defaults
    resolve the English reference pack so this module stays importable without Qt and produces byte-identical English
    output.
    """
    tr = tr or _english_report_text
    if trf is None:
        def trf(template: str, **fields) -> str:
            rendered = tr(template)
            return rendered.format(**fields) if fields else rendered

    lines = [
        tr(_REPORT_SYSTEM_HEADING),
        trf(_REPORT_OS_TEMPLATE, os_info=os_info),
        trf(_REPORT_CPU_TEMPLATE, cpu_info=cpu_info),
    ]
    gpus = _gpu_names(backend_output)
    if not gpus:
        lines.append(tr(_REPORT_GPU_NONE))
    elif len(gpus) == 1:
        lines.append(trf(_REPORT_GPU_TEMPLATE, gpu=gpus[0]))
    else:
        lines.extend(trf(_REPORT_GPU_INDEXED_TEMPLATE, index=index, name=name)
                     for index, name in enumerate(gpus))
    lines.append(trf(_REPORT_RAM_TEMPLATE, ram_info=ram_info))

    lines.extend([
        "",
        tr(_REPORT_SOFTWARE_HEADING),
        trf(_REPORT_APP_VERSION_TEMPLATE, app_version=app_version),
        trf(_REPORT_PYTHON_TEMPLATE, python_version=python_version),
        trf(_REPORT_LOCAL_BACKEND_TEMPLATE, value=_format_yes_no(local_backend, tr=tr)),
        trf(_REPORT_WORKING_DIR_TEMPLATE, working_directory=working_directory),
    ])

    fields: dict[str, str] = {}
    extras: list[str] = []
    for raw in str(backend_output or "").splitlines():
        field = _split_field(raw)
        if field is None:
            if str(raw).strip():
                extras.append(str(raw).strip())
            continue
        label, value = field
        lowered = label.lower()
        if lowered.startswith("pytorch gpu ") or lowered.startswith("ncnn gpu "):
            continue
        if lowered == "rve backend version":
            fields["rve_backend"] = value
        elif lowered == "tensorrt version":
            fields["tensorrt"] = value
        elif lowered == "tensorrt flavor":
            fields["tensorrt_flavor"] = value
        elif lowered == "tensorrt torch-tensorrt version":
            fields["torch_tensorrt"] = value
        elif lowered == "tensorrt flavors available":
            fields["tensorrt_flavors"] = value
        elif lowered in ("tensorrt rtx available", "tensorrt standard available"):
            continue
        elif lowered == "pytorch version":
            fields["pytorch"] = value
        elif lowered == "ncnn version":
            fields["ncnn"] = value
        elif lowered == "half precision support":
            fields["fp16"] = value
        elif lowered == "available backends":
            fields["backends"] = value
        else:
            extras.append(raw.strip())

    if fields.get("rve_backend"):
        lines.append(trf(_REPORT_RVE_BACKEND_TEMPLATE, version=fields["rve_backend"]))
    if fields.get("tensorrt"):
        tensorrt = fields["tensorrt"]
        if fields.get("tensorrt_flavor"):
            tensorrt += f" ({fields['tensorrt_flavor']})"
        lines.append(trf(_REPORT_TENSORRT_TEMPLATE, tensorrt=tensorrt))
    if fields.get("torch_tensorrt"):
        lines.append(trf(_REPORT_TORCH_TENSORRT_TEMPLATE, torch_tensorrt=fields["torch_tensorrt"]))
    if fields.get("tensorrt_flavors"):
        lines.append(trf(_REPORT_TENSORRT_FLAVORS_TEMPLATE,
                         flavors=_format_flavor_list(fields["tensorrt_flavors"])))
    if fields.get("pytorch"):
        lines.append(trf(_REPORT_PYTORCH_TEMPLATE, pytorch=fields["pytorch"]))
    if fields.get("ncnn"):
        lines.append(trf(_REPORT_NCNN_TEMPLATE, ncnn=fields["ncnn"]))
    if fields.get("fp16"):
        lines.append(trf(_REPORT_FP16_SUPPORT_TEMPLATE,
                         value=_format_yes_no(fields["fp16"], tr=tr)))
    if fields.get("backends"):
        lines.append(trf(_REPORT_BACKENDS_TEMPLATE, backends=_format_backends(fields["backends"])))
    lines.extend(f"  {line}" for line in extras)
    return "\n".join(lines)


def install_sigint_quit(app, *, window=None, interval_ms: int = 200) -> None:
    """Make Ctrl+C quit the Qt event loop cleanly instead of raising inside a Python callback.

    Python only delivers SIGINT between bytecode instructions. While Qt blocks in C++, the default handler
    waits until some Python code wakes up - often inside an eventFilter, where the resulting
    KeyboardInterrupt is printed by PySide and swallowed, so the event loop keeps running (measured
    2026-12-15). Install a handler that calls ``app.quit()`` and a short wake timer so the pending signal is
    serviced even while the event loop is otherwise idle. ``aboutToQuit`` then runs the window's shutdown.

    ``app.quit()`` closes top-level windows in Qt, which would otherwise trigger the app's "Are you sure you
    want to exit?" confirmation dialog. Marking the window ``_skip_close_confirmation`` lets Ctrl+C through
    immediately while keeping the usual confirmation for the window's X button.
    """
    import signal

    from PySide6.QtCore import QTimer

    def _quit_on_sigint(*_args) -> None:
        if window is not None:
            window._skip_close_confirmation = True
        app.quit()

    previous = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, _quit_on_sigint)
    wake = QTimer(app)
    wake.setInterval(int(interval_ms))
    wake.timeout.connect(lambda: None)
    wake.start()
    # Keep the Python wrapper alive next to its C++ parent for the life of the application.
    app._sigint_wake_timer = wake
    app._previous_sigint_handler = previous


def _dependency_types() -> Sequence[type]:
    """The app's dependency classes, in definition order - the order the window used to iterate."""
    from ..integrations.DownloadDeps import Dependency

    return tuple(Dependency.__subclasses__())
