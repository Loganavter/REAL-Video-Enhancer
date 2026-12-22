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
  classes, the backend handler, the model downloader). The app-level defaults are resolved lazily, inside the
  function, and only when the caller left them out - `src/DownloadDeps` needs PySide6 and the app's dependencies.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Callable, Iterable, Sequence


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


def download_missing_dependencies(dependency_types: Iterable[type] | None = None,
                                  *, batch_runner: Callable | None = None) -> list[str]:
    """Instantiate each dependency and download only the missing ones; the class names downloaded, in order.

    The list is what makes a launch legible in the log: the dependency classes (backend, python, ffmpeg,
    ffprobe, the VC runtime), each of which may download a binary. A dependency whose ``is_installed()`` is
    true is skipped, so an upgrade that adds one artifact (ffprobe) does not re-download the runtime or reopen
    the VC runtime installer. A dependency type without the predicate is treated as missing. A downloader that
    raises propagates - installing a broken dependency is not a condition to continue past.

    Dependencies that expose ``download_job()`` run in ONE window (``SetupDownloadPopup``) with real byte
    progress instead of a new modal download window per artifact (the old first-run opened up to four).
    Test doubles without the method keep the plain ``download()`` path.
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
        if job is not None:
            batch_jobs.append(job)
            names.append(dependency_type.__name__)
            continue
        dependency.download()
        names.append(dependency_type.__name__)
    if batch_jobs:
        if batch_runner is None:
            from ...ui.dialogs.QTcustom import SetupDownloadPopup as batch_runner
        batch_runner(batch_jobs)
    return names


def update_available_dependencies(dependency_types: Iterable[type] | None = None) -> list[str]:
    """Update every dependency that says an update is available; the class names actually updated.

    A dependency that does not update itself (`VCRedList.updatable = False`) is still asked and still answers; the
    question is the dependency's own, which is why this function does not carry a list.
    """
    types = tuple(dependency_types) if dependency_types is not None else _dependency_types()
    updated: list[str] = []
    for dependency_type in types:
        dependency = dependency_type()
        if dependency.get_if_update_available():
            dependency.update_if_updates_available()
            updated.append(dependency_type.__name__)
    return updated


def available_backends(handler) -> tuple[list[str], str]:
    """The backends the backend reports it can run, plus its full report text.

    `handler` is `src.BackendHandler.BackendHandler`: it owns the subprocess, the cache and the fatal-error popup. This
    function exists so the window says "probe now" without deciding how.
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


def _format_yes_no(value) -> str:
    return "Yes" if str(value).strip().lower() == "true" else "No"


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
) -> str:
    """The Home page's System Information document: hardware facts first, then software/runtime.

    GPU names are collected from the backend's device lines and shown with the hardware instead of being
    repeated under Software. Disk free space is deliberately absent: it changes constantly and says nothing
    about whether this machine can run the app. Booleans read Yes/No, the backend list is humanised, and
    redundant TensorRT availability flags collapse into the selected version/flavor.
    """
    lines = ["System Information:", f"  OS: {os_info}", f"  CPU: {cpu_info}"]
    gpus = _gpu_names(backend_output)
    if not gpus:
        lines.append("  GPU: Not detected")
    elif len(gpus) == 1:
        lines.append(f"  GPU: {gpus[0]}")
    else:
        lines.extend(f"  GPU {index}: {name}" for index, name in enumerate(gpus))
    lines.append(f"  RAM: {ram_info}")

    lines.extend([
        "",
        "Software Information:",
        f"  REAL Video Enhancer: {app_version}",
        f"  Python: {python_version}",
        f"  Local backend: {'Yes' if local_backend else 'No'}",
        f"  Working directory: {working_directory}",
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
        lines.append(f"  RVE Backend: {fields['rve_backend']}")
    if fields.get("tensorrt"):
        tensorrt = fields["tensorrt"]
        if fields.get("tensorrt_flavor"):
            tensorrt += f" ({fields['tensorrt_flavor']})"
        lines.append(f"  TensorRT: {tensorrt}")
    if fields.get("torch_tensorrt"):
        lines.append(f"  Torch-TensorRT: {fields['torch_tensorrt']}")
    if fields.get("tensorrt_flavors"):
        lines.append(f"  TensorRT flavors: {_format_flavor_list(fields['tensorrt_flavors'])}")
    if fields.get("pytorch"):
        lines.append(f"  PyTorch: {fields['pytorch']}")
    if fields.get("ncnn"):
        lines.append(f"  NCNN: {fields['ncnn']}")
    if fields.get("fp16"):
        lines.append(f"  FP16 support: {_format_yes_no(fields['fp16'])}")
    if fields.get("backends"):
        lines.append(f"  Backends: {_format_backends(fields['backends'])}")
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
    from ...integrations.DownloadDeps import Dependency

    return tuple(Dependency.__subclasses__())
