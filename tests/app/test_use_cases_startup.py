"""The window's startup IO: what each use case does, and what it does when its instrument fails.

P3 of the seam plan moved the launch-time work out of `MainWindow.__init__` into `src/app/`. The point of the
move is testability, so these tests are the contract: every function is driven with a fake instrument, and the failure
path is pinned per function - because the one thing none of them may do is swallow a failure the window used to stop
on. There is no Qt and no network here.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

# The repo root is on `sys.path` through `tests/conftest.py`; a test that needs
# `src.*` or `backend.rve_backend.*` does not build its own path any more.

from src.app import startup
from src.app.models import ensure_models


# --- the temp directory -----------------------------------------------------------------------------------

def test_the_temp_directory_is_created_through_the_injected_creator(tmp_path):
    created = []
    target = str(tmp_path / "temp_download")
    assert startup.prepare_temp_directory(target, created.append) == target
    assert created == [target]


def test_a_directory_that_cannot_be_created_propagates():
    """Creating the download folder failing is fatal - it did not become a warning in the move."""
    def failing(_path):
        raise PermissionError("read-only volume")

    with pytest.raises(PermissionError):
        startup.prepare_temp_directory("/somewhere/temp", failing)


# --- dependency downloads and updates ---------------------------------------------------------------------

class Recording:
    def __init__(self, update_available=False, download_error=None, update_error=None):
        self.update_available = update_available
        self.download_error = download_error
        self.update_error = update_error
        self.calls = []
        self.ui_calls = []

    def download(self, ui=None):
        self.calls.append("download")
        self.ui_calls.append(("download", ui))
        if self.download_error is not None:
            raise self.download_error

    def get_if_update_available(self, ui=None):
        self.calls.append("asked")
        self.ui_calls.append(("asked", ui))
        return self.update_available

    def update_if_updates_available(self, ui=None):
        self.calls.append("updated")
        self.ui_calls.append(("updated", ui))
        if self.update_error is not None:
            raise self.update_error


def _types(*instances):
    """Dependency classes stand-in: each call of the class hands back the next recorded instance."""
    created = []

    def make(instance):
        class Fake:
            def __new__(cls):
                created.append(instance)
                return instance
        Fake.__name__ = type(instance).__name__
        return Fake

    classes = [make(instance) for instance in instances]
    return classes, created


def test_every_dependency_downloads_in_definition_order():
    first = Recording()
    second = Recording()
    classes, created = _types(first, second)
    assert startup.download_missing_dependencies(classes) == ["Recording", "Recording"]
    assert created == [first, second]
    assert first.calls == ["download"]
    assert second.calls == ["download"]


def test_a_download_that_raises_stops_the_launch():
    """The loop had no try around it; an install that fails must not be reported as done."""
    first = Recording(download_error=OSError("connection reset"))
    second = Recording()
    classes, _ = _types(first, second)
    with pytest.raises(OSError):
        startup.download_missing_dependencies(classes)
    assert second.calls == []


class Present(Recording):
    def is_installed(self):
        self.calls.append("present")
        return True


class Missing(Recording):
    def is_installed(self):
        self.calls.append("missing")
        return False


def test_missing_dependencies_with_download_jobs_share_one_batch_window():
    events = []

    class Batched:
        def is_installed(self):
            return False

        def download(self):
            events.append("single")
            raise AssertionError("a download_job dependency must not open its own window")

        def download_job(self):
            return ("Downloading X", "https://example.invalid/x", "/tmp/x", lambda: events.append("finish"))

    def fake_batch(jobs):
        events.append(("batch", len(jobs), jobs[0][0]))

    names = startup.download_missing_dependencies([Batched], batch_runner=fake_batch)

    assert names == ["Batched"]
    assert events == [("batch", 1, "Downloading X")]


def test_only_missing_dependencies_are_downloaded():
    """An existing install missing only ffprobe must not re-download the runtime or run the VC installer."""
    present, missing = Present(), Missing()
    classes, _ = _types(present, missing)
    assert startup.download_missing_dependencies(classes) == ["Missing"]
    assert present.calls == ["present"], "a present dependency is asked once and never downloaded"
    assert missing.calls == ["missing", "download"]


def test_only_dependencies_that_offer_an_update_are_updated():
    current = Recording(update_available=False)
    stale = Recording(update_available=True)
    classes, _ = _types(current, stale)
    assert startup.update_available_dependencies(classes) == ["Recording"]
    assert current.calls == ["asked"]
    assert stale.calls == ["asked", "updated"]


def test_an_update_check_that_raises_propagates():
    broken = Recording(update_error=RuntimeError("no version metadata"))
    broken.update_available = True
    classes, _ = _types(broken)
    with pytest.raises(RuntimeError):
        startup.update_available_dependencies(classes)


def test_missing_dependency_download_and_update_checks_receive_the_injected_ui():
    class FakeUI:
        pass

    ui = FakeUI()
    missing = Missing()
    classes, _ = _types(missing)
    assert startup.download_missing_dependencies(classes, ui=ui) == ["Missing"]
    assert missing.ui_calls == [("download", ui)]

    stale = Recording(update_available=True)
    classes, _ = _types(stale)
    assert startup.update_available_dependencies(classes, ui=ui) == ["Recording"]
    assert stale.ui_calls == [("asked", ui), ("updated", ui)]


def test_real_download_jobs_check_network_then_convert_to_legacy_tuple():
    from src.integrations.download_jobs import DownloadJob, DownloadText

    for requires_network in (True, False):
        events = []

        def finish():
            events.append("finish")

        class FakeUI:
            def require_network(self):
                events.append("network")

            def to_popup_job(self, job):
                events.append(
                    (
                        "job",
                        job.title.key,
                        job.link,
                        job.download_path,
                        job.finish is finish,
                        job.requires_network,
                    )
                )
                return ("Downloading X", job.link, job.download_path, job.finish)

        class BatchedJob:
            def is_installed(self):
                return False

            def download_job(self):
                return DownloadJob(
                    DownloadText("ui.downloads.deps_downloading_backend"),
                    "https://example.invalid/x",
                    "/tmp/x",
                    finish,
                    requires_network=requires_network,
                )

        def fake_batch(jobs):
            events.append(("batch", jobs[0][0], jobs[0][3] is finish))

        names = startup.download_missing_dependencies(
            [BatchedJob], batch_runner=fake_batch, ui=FakeUI()
        )

        assert names == ["BatchedJob"]
        if requires_network:
            assert events[0] == "network", "the network gate must run before popup conversion"
        else:
            assert "network" not in events
        assert ("job", "ui.downloads.deps_downloading_backend", "https://example.invalid/x", "/tmp/x", True, requires_network) in events
        assert events[-1] == ("batch", "Downloading X", True)


def test_legacy_tuple_jobs_and_fake_dependencies_keep_the_default_ui_lazy(monkeypatch):
    def forbidden():
        raise AssertionError("the default Qt download UI must not be resolved for portable fakes")

    monkeypatch.setattr(startup, "_default_download_ui", forbidden)

    finish = lambda: None

    class Batched:
        def is_installed(self):
            return False

        def download_job(self):
            return ("Downloading X", "https://example.invalid/x", "/tmp/x", finish)

    jobs = []

    def fake_batch(batch_jobs):
        jobs.extend(batch_jobs)

    assert startup.download_missing_dependencies([Batched], batch_runner=fake_batch) == ["Batched"]
    assert jobs == [("Downloading X", "https://example.invalid/x", "/tmp/x", finish)]

    missing = Missing()
    classes, _ = _types(missing)
    assert startup.download_missing_dependencies(classes) == ["Missing"]
    assert missing.calls == ["missing", "download"]

    stale = Recording(update_available=True)
    classes, _ = _types(stale)
    assert startup.update_available_dependencies(classes) == ["Recording"]
    assert stale.calls == ["asked", "updated"]


# --- the backend probe and its report ---------------------------------------------------------------------

class Handler:
    def __init__(self, answer=None, error=None):
        self.answer = answer
        self.error = error
        self.asked = 0

    def getAvailableBackends(self):
        self.asked += 1
        if self.error is not None:
            raise self.error
        return self.answer


def test_the_backend_list_and_report_come_back_unchanged():
    handler = Handler(answer=(["ncnn Vulkan"], "listing... [ncnn Vulkan]"))
    assert startup.available_backends(handler) == (["ncnn Vulkan"], "listing... [ncnn Vulkan]")
    assert handler.asked == 1


def test_a_probe_that_fails_propagates():
    handler = Handler(error=TimeoutError("backend did not answer in 60 s"))
    with pytest.raises(TimeoutError):
        startup.available_backends(handler)


def test_the_report_counts_gpus_and_reads_the_half_precision_flag():
    """N device lines are N devices.

    The loop used to start each counter at -1 and clamp, so one line per device read as N-1: a one-GPU machine
    reported 0 and the settings page gave the stepper the range 0..0 (the user's dead "GPU ID" arrows, 2026-11-26).
    The report carries counts now, and a count of 1 means "one device", never "no devices".
    """
    report = startup.parse_backend_report(
        "System Information:\n"
        "Half precision support: True\n"
        "NCNN GPU 0\n"
        "NCNN GPU 1\n"
        "NCNN GPU 2\n"
        "Pytorch GPU 0\n"
        "Pytorch GPU 1\n"
    )
    assert report == startup.BackendReport(ncnn_gpu_count=3, pytorch_gpu_count=2, half_precision=True)


def test_one_device_line_is_one_device():
    """The regression: `PyTorch GPU 0: NVIDIA GeForce RTX 4060 Ti` is one device, not zero."""
    report = startup.parse_backend_report(
        "PyTorch GPU 0: NVIDIA GeForce RTX 4060 Ti\nHalf precision support: True\n"
    )
    assert report == startup.BackendReport(ncnn_gpu_count=0, pytorch_gpu_count=1, half_precision=True)


def test_an_empty_report_is_zero_devices_and_no_half_precision():
    """A backend that failed before printing anything must read as "no GPUs", not as a crash or as -1."""
    assert startup.parse_backend_report("") == startup.BackendReport(0, 0, False)


def test_unrelated_lines_are_not_gpus():
    """Only the probe's own device lines count; the match is case-insensitive like the backend's own output."""
    report = startup.parse_backend_report(
        "Half precision support: False\n"
        "pytorch gpu 0\n"
        "something else entirely\n"
    )
    assert report == startup.BackendReport(ncnn_gpu_count=0, pytorch_gpu_count=1, half_precision=False)


# --- the system information document ---------------------------------------------------------------

def test_system_report_puts_the_gpu_in_hardware_and_humanizes_runtime_lines():
    backend_output = (
        "RVE Backend Version: 2.4.1-dev16\n"
        "TensorRT Version: 10.12.0.36\n"
        "TensorRT Flavor: standard\n"
        "TensorRT Torch-TensorRT Version: 2.9.0+cu130\n"
        "TensorRT Flavors Available: standard\n"
        "TensorRT RTX Available: false\n"
        "TensorRT Standard Available: true\n"
        "PyTorch Version: 2.9.0+cu130\n"
        "PyTorch GPU 0: NVIDIA GeForce RTX 4060 Ti\n"
        "Half precision support: True\n"
        "Available Backends: ['tensorrt', 'pytorch (cuda)']"
    )
    report = startup.format_system_report(
        os_info="EndeavourOS rolling x86_64",
        cpu_info="AMD Ryzen 5 5600 6-Core Processor",
        ram_info="31.24 GB",
        app_version="2.4.1",
        python_version="3.12.9",
        local_backend=True,
        working_directory="/workspace/REAL-Video-Enhancer",
        backend_output=backend_output,
    )
    lines = report.splitlines()
    assert lines[0] == "System Information:"
    gpu_index = lines.index("  GPU: NVIDIA GeForce RTX 4060 Ti")
    software_index = lines.index("Software Information:")
    assert gpu_index < software_index, "GPU belongs with the hardware facts, above Software Information"
    assert not any("Available Disk Space" in line for line in lines)
    assert "  RAM: 31.24 GB" in lines
    assert "  REAL Video Enhancer: 2.4.1" in lines
    assert "  Local backend: Yes" in lines
    assert "  TensorRT: 10.12.0.36 (standard)" in lines
    assert "  TensorRT flavors: standard" in lines
    assert "  Torch-TensorRT: 2.9.0+cu130" in lines
    assert "  PyTorch: 2.9.0+cu130" in lines
    assert "  FP16 support: Yes" in lines
    assert "  Backends: TensorRT, PyTorch (CUDA)" in lines
    assert not any("PyTorch GPU 0" in line for line in lines), "the GPU line is not repeated under Software"
    assert not any("TensorRT RTX Available" in line for line in lines)


def test_system_report_dedupes_multiple_gpu_lines_and_handles_no_gpu():
    report = startup.format_system_report(
        os_info="Linux", cpu_info="CPU", ram_info="8.00 GB", app_version="1",
        python_version="3", local_backend=False, working_directory="/w",
        backend_output=(
            "PyTorch GPU 0: GPU A\nPyTorch GPU 1: GPU B\nNCNN GPU 0: GPU A\n"
        ),
    )
    assert "  GPU 0: GPU A" in report and "  GPU 1: GPU B" in report
    assert report.count("GPU A") == 1 and report.count("GPU B") == 1
    assert "  Local backend: No" in report
    none = startup.format_system_report(
        os_info="Linux", cpu_info="CPU", ram_info="8.00 GB", app_version="1",
        python_version="3", local_backend=False, working_directory="/w", backend_output="",
    )
    assert "  GPU: Not detected" in none


# --- the model download -----------------------------------------------------------------------------------

class Downloader:
    def __init__(self, modelFile, downloadModelFile, answer=True, error=None):
        self.modelFile = modelFile
        self.downloadModelFile = downloadModelFile
        self.answer = answer
        self.error = error

    def downloadModel(self):
        if self.error is not None:
            raise self.error
        return self.answer


def test_present_models_answer_true_without_downloading():
    asked = []

    def factory(**kwargs):
        asked.append(kwargs)
        return Downloader(answer=True, **kwargs)

    assert ensure_models([("a.pth", "a-dl.pth"), ("b.pth", "b-dl.pth")], factory) is True
    assert asked == [
        {"modelFile": "a.pth", "downloadModelFile": "a-dl.pth"},
        {"modelFile": "b.pth", "downloadModelFile": "b-dl.pth"},
    ]


def test_a_model_that_cannot_be_downloaded_stops_the_add():
    """False means "stop, say so" in the window; the second pair must not be attempted after it."""
    attempted = []

    def factory(**kwargs):
        attempted.append(kwargs["modelFile"])
        return Downloader(answer=kwargs["modelFile"] != "missing.pth", **kwargs)

    assert ensure_models([("ok.pth", "ok-dl.pth"), ("missing.pth", "m-dl.pth"), ("later.pth", "l-dl.pth")], factory) is False
    assert attempted == ["ok.pth", "missing.pth"]


def test_an_empty_model_list_is_satisfied():
    assert ensure_models([], Downloader) is True


def test_a_downloader_that_raises_propagates():
    def factory(**kwargs):
        return Downloader(error=OSError("disk full"), **kwargs)

    with pytest.raises(OSError):
        ensure_models([("a.pth", "a-dl.pth")], factory)


def test_the_backend_stamp_tracks_the_real_site_packages_and_vendor_roots(tmp_path, monkeypatch):
    """An uninstall edits site-packages or vendor/, not bin/python; both must invalidate the cache."""
    from src import Backendhandler

    app = tmp_path / "app"
    backend = app / "backend"
    backend.mkdir(parents=True)
    backend_file = backend / "rve-backend.py"
    backend_file.write_text("# backend\n", encoding="utf-8")
    runtime = tmp_path / "python"
    bin_dir = runtime / "bin"
    bin_dir.mkdir(parents=True)
    python = bin_dir / "python3"
    python.write_text("", encoding="utf-8")
    site_packages = runtime / "lib" / "python3.12" / "site-packages"
    site_packages.mkdir(parents=True)
    vendor = app / "vendor"
    vendor.mkdir()

    monkeypatch.setattr(Backendhandler, "PYTHON_EXECUTABLE_PATH", str(python))
    monkeypatch.setattr(Backendhandler, "BACKEND_PATH", str(backend))
    monkeypatch.setattr(Backendhandler, "CWD", str(app))
    old = (1_000_000_000_000_000_000, 1_000_000_000_000_000_000)
    for path in (backend_file, python, site_packages, vendor):
        os.utime(path, ns=old)

    first = Backendhandler.BackendHandler._backend_stamp()
    assert "1000000000000000000" in first
    os.utime(site_packages, ns=(2_000_000_000_000_000_000, 2_000_000_000_000_000_000))
    second = Backendhandler.BackendHandler._backend_stamp()
    assert second != first, "install/uninstall changes site-packages; the probe cache must miss"
    os.utime(vendor, ns=(3_000_000_000_000_000_000, 3_000_000_000_000_000_000))
    third = Backendhandler.BackendHandler._backend_stamp()
    assert third != second, "TensorRT vendor-root install/uninstall must invalidate the cache too"
