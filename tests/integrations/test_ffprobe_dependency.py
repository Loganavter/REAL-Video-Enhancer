"""FFProbe runtime dependency: URL map, archive extraction and download() with a fake popup (no network/Qt window)."""

from __future__ import annotations

import io
import os
import stat
import tarfile
import zipfile
from pathlib import Path

import pytest

_ROOT = str(Path(__file__).resolve().parents[2])

from src import constants  # noqa: E402
from src.integrations import DownloadDeps  # noqa: E402
from src.integrations.download_jobs import DownloadJob, DownloadText  # noqa: E402



def _write_zip(path: Path, members: dict[str, str]) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return path


def _write_tar_xz(path: Path, members: dict[str, str]) -> Path:
    with tarfile.open(path, "w:xz") as archive:
        for name, data in members.items():
            payload = data.encode("utf-8")
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
    return path


# --- URL map ----------------------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("platform_name", "arch", "expected"),
    [
        ("linux", "x86_64",
         "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-linux64-gpl.tar.xz"),
        ("linux", "amd64",
         "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-linux64-gpl.tar.xz"),
        ("linux", "aarch64",
         "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-linuxarm64-gpl.tar.xz"),
        ("linux", "ARM64",
         "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-linuxarm64-gpl.tar.xz"),
        ("win32", "x86_64",
         "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip"),
        ("win32", "AMD64",
         "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip"),
        ("win32", "arm64",
         "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-winarm64-gpl.zip"),
        ("win32", "aarch64",
         "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-winarm64-gpl.zip"),
        ("darwin", "x86_64", "https://evermeet.cx/ffmpeg/ffprobe-7.1.zip"),
        ("darwin", "arm64", "https://evermeet.cx/ffmpeg/ffprobe-7.1.zip"),
        ("darwin", "aarch64", "https://evermeet.cx/ffmpeg/ffprobe-7.1.zip"),
    ],
)
def test_ffprobe_download_link_map(monkeypatch, platform_name, arch, expected):
    monkeypatch.setattr(DownloadDeps, "PLATFORM", platform_name)
    monkeypatch.setattr(DownloadDeps, "CPU_ARCH", arch)
    probe = DownloadDeps.FFProbe()
    assert probe.get_download_link() == expected


@pytest.mark.parametrize(
    ("platform_name", "arch"),
    [("freebsd", "x86_64"), ("linux", "riscv64"), ("linux", ""), ("", "x86_64")],
)
def test_unknown_platform_or_arch_fails_clearly_without_download(monkeypatch, tmp_path, platform_name, arch):
    monkeypatch.setattr(DownloadDeps, "PLATFORM", platform_name)
    monkeypatch.setattr(DownloadDeps, "CPU_ARCH", arch)
    probe = DownloadDeps.FFProbe()
    probe.download_path = str(tmp_path / "ffprobe_archive")
    probe.installed_path = str(tmp_path / "bin" / "ffprobe")
    calls = []

    class FakeUI:
        def require_network(self):
            calls.append("network")

    with pytest.raises(ValueError) as error:
        probe.download(FakeUI())
    assert "ffprobe" in str(error.value).lower()
    assert calls == [], "an unsupported target fails before asking for the network"
    assert not os.path.exists(probe.installed_path)

    with pytest.raises(ValueError) as job_error:
        probe.download_job()
    assert "ffprobe" in str(job_error.value).lower()
    assert calls == [], "the pure job builder also rejects the unsupported target without UI side effects"


# --- archive extraction -----------------------------------------------------------------------------

def test_extract_ffprobe_from_zip_takes_only_ffprobe_and_removes_the_archive(tmp_path):
    archive = _write_zip(tmp_path / "ffprobe-archive", {
        "ffmpeg-master-latest-linux64-gpl/bin/ffmpeg": "FFMPEG",
        "ffmpeg-master-latest-linux64-gpl/bin/ffplay": "FFPLAY",
        "ffmpeg-master-latest-linux64-gpl/bin/ffprobe": "FFPROBE-BINARY",
        "ffmpeg-master-latest-linux64-gpl/README.txt": "docs",
    })
    installed = tmp_path / "bin" / "ffprobe"
    installed.parent.mkdir()

    result = DownloadDeps.extract_ffprobe_from_archive(str(archive), str(installed))

    assert result == str(installed)
    assert installed.read_bytes() == b"FFPROBE-BINARY"
    assert not archive.exists(), "the archive is removed after extraction"
    assert sorted(p.name for p in installed.parent.iterdir()) == ["ffprobe"], "only ffprobe is written"


def test_extract_ffprobe_from_tar_xz_ignores_ffmpeg_and_ffplay(tmp_path):
    archive = _write_tar_xz(tmp_path / "ffprobe-download", {
        "ffmpeg-master-latest-linux64-gpl/bin/ffmpeg": "FFMPEG",
        "ffmpeg-master-latest-linux64-gpl/bin/ffplay": "FFPLAY",
        "ffmpeg-master-latest-linux64-gpl/bin/FFPROBE": "FFPROBE-TAR",
    })
    installed = tmp_path / "bin" / "ffprobe"
    installed.parent.mkdir()

    DownloadDeps.extract_ffprobe_from_archive(str(archive), str(installed))

    assert installed.read_bytes() == b"FFPROBE-TAR"
    assert not archive.exists()
    assert sorted(p.name for p in installed.parent.iterdir()) == ["ffprobe"]


def test_extract_ffprobe_accepts_the_windows_executable_name(tmp_path):
    archive = _write_zip(tmp_path / "ffprobe.zip", {
        "bin/ffmpeg.exe": "FFMPEG",
        "bin/ffprobe.exe": "FFPROBE-EXE",
    })
    installed = tmp_path / "bin" / "ffprobe.exe"
    installed.parent.mkdir()

    DownloadDeps.extract_ffprobe_from_archive(str(archive), str(installed))

    assert installed.read_bytes() == b"FFPROBE-EXE"
    assert sorted(p.name for p in installed.parent.iterdir()) == ["ffprobe.exe"]


@pytest.mark.parametrize("kind", ["zip", "tar"])
def test_archive_without_an_ffprobe_member_raises(tmp_path, kind):
    archive = tmp_path / "archive"
    members = {"bin/ffmpeg": "x", "bin/ffplay": "x", "bin/ffprobe-old": "x"}
    if kind == "zip":
        _write_zip(archive, members)
    else:
        _write_tar_xz(archive, members)
    installed = tmp_path / "bin" / "ffprobe"
    installed.parent.mkdir()

    with pytest.raises(ValueError, match="ffprobe"):
        DownloadDeps.extract_ffprobe_from_archive(str(archive), str(installed))
    assert not installed.exists()


# --- download() with a fake popup -------------------------------------------------------------------

def test_ffprobe_download_uses_the_popup_extracts_and_marks_executable(monkeypatch, tmp_path):
    monkeypatch.setattr(DownloadDeps, "PLATFORM", "linux")
    monkeypatch.setattr(DownloadDeps, "CPU_ARCH", "x86_64")
    calls = []

    class FakeUI:
        def require_network(self):
            calls.append("network")

        def progress(self, *, link, download_location, title):
            calls.append(("popup", link, download_location, title))
            _write_zip(Path(download_location), {
                "ffmpeg-build/bin/ffmpeg": "FFMPEG",
                "ffmpeg-build/bin/ffprobe": "FFPROBE-BIN",
            })

    probe = DownloadDeps.FFProbe()
    probe.download_path = str(tmp_path / "ffprobe_archive")
    probe.installed_path = str(tmp_path / "bin" / "ffprobe")

    probe.download(FakeUI())

    assert calls[0] == "network"
    assert calls[1] == (
        "popup",
        "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-linux64-gpl.tar.xz",
        probe.download_path,
        DownloadText("ui.downloads.deps_downloading_ffprobe"),
    )
    installed = Path(probe.installed_path)
    assert installed.read_bytes() == b"FFPROBE-BIN"
    if os.name != "nt":
        # Windows has no POSIX executable bit; the product only chmods non-Windows targets.
        assert installed.stat().st_mode & stat.S_IXUSR
    assert not os.path.exists(probe.download_path)
    assert sorted(p.name for p in installed.parent.iterdir()) == ["ffprobe"]


def test_ffprobe_download_job_is_pure_and_requires_network_without_side_effects(monkeypatch, tmp_path):
    monkeypatch.setattr(DownloadDeps, "PLATFORM", "linux")
    monkeypatch.setattr(DownloadDeps, "CPU_ARCH", "x86_64")
    monkeypatch.setattr(DownloadDeps.FFProbe, "download_path", str(tmp_path / "ffprobe_archive"))

    job = DownloadDeps.FFProbe().download_job()

    assert isinstance(job, DownloadJob)
    assert job.requires_network is True
    assert job.title == DownloadText("ui.downloads.deps_downloading_ffprobe")
    assert job.link == (
        "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-linux64-gpl.tar.xz"
    )
    assert job.download_path == str(tmp_path / "ffprobe_archive")
    assert not tmp_path.exists() or not list(tmp_path.iterdir())


# --- constants / dependency contract ----------------------------------------------------------------

def test_ffprobe_path_and_is_installed_contract():
    expected = os.path.join(
        constants.CWD, "bin", "ffprobe.exe" if constants.PLATFORM == "win32" else "ffprobe"
    )
    assert constants.FFPROBE_PATH == expected
    assert DownloadDeps.FFProbe.installed_path == constants.FFPROBE_PATH
    assert os.path.dirname(DownloadDeps.FFProbe.download_path) == constants.CWD

    source = (Path(_ROOT) / "src" / "constants.py").read_text(encoding="utf-8")
    is_installed_line = next(line for line in source.splitlines() if line.startswith("IS_INSTALLED ="))
    assert "FFMPEG_PATH" in is_installed_line
    assert "FFPROBE_PATH" in is_installed_line
    assert "PYTHON_EXECUTABLE_PATH" in is_installed_line


def test_ffprobe_is_a_dependency_defined_after_ffmpeg():
    names = [cls.__name__ for cls in DownloadDeps.Dependency.__subclasses__()]
    assert "FFMpeg" in names and "FFProbe" in names
    assert names.index("FFProbe") == names.index("FFMpeg") + 1
    assert issubclass(DownloadDeps.FFProbe, DownloadDeps.Dependency)


def test_dependency_installed_predicates_follow_installed_artifacts(tmp_path, monkeypatch):
    monkeypatch.setattr(DownloadDeps.FFProbe, "download_path", str(tmp_path / "ffprobe_archive"))
    probe = DownloadDeps.FFProbe()
    probe.installed_path = str(tmp_path / "bin" / "ffprobe")
    assert probe.is_installed() is False
    Path(probe.installed_path).parent.mkdir()
    Path(probe.installed_path).write_text("probe", encoding="utf-8")
    assert probe.is_installed() is True

    monkeypatch.setattr(DownloadDeps.Python, "download_path", str(tmp_path / "python" / "python.tar.gz"))
    monkeypatch.setattr(DownloadDeps, "PYTHON_EXECUTABLE_PATH", str(tmp_path / "python" / "python3"))
    python_dep = DownloadDeps.Python()
    assert python_dep.is_installed() is False
    Path(DownloadDeps.PYTHON_EXECUTABLE_PATH).parent.mkdir(parents=True, exist_ok=True)
    Path(DownloadDeps.PYTHON_EXECUTABLE_PATH).write_text("python", encoding="utf-8")
    assert python_dep.is_installed() is True

    monkeypatch.setattr(DownloadDeps.Backend, "download_path", str(tmp_path / "backend.tar.gz"))
    monkeypatch.setattr(DownloadDeps, "USE_LOCAL_BACKEND", False)
    monkeypatch.setattr(DownloadDeps, "BACKEND_PATH", str(tmp_path / "backend"))
    backend = DownloadDeps.Backend()
    assert backend.is_installed() is False
    Path(DownloadDeps.BACKEND_PATH).mkdir()
    (Path(DownloadDeps.BACKEND_PATH) / "rve-backend.py").write_text("", encoding="utf-8")
    assert backend.is_installed() is True
