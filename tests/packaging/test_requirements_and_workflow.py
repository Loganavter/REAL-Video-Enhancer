from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _logical_lines(path: Path):
    lines = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        lines.append(line)
    return lines


def test_requirements_pin_toolkit_and_markdown():
    lines = _logical_lines(REPO_ROOT / "requirements.txt")
    assert "sli-ui-toolkit==2026.12.21" in lines
    assert any(line.startswith("markdown>=") for line in lines)
    assert "PySide6-essentials==6.12.1" in lines
    text = "\n".join(lines)
    # The requirements file must name the published package, never a sibling checkout.
    assert "-e " not in text
    assert "sli-ui-toolkit/src" not in text
    assert "file:" not in text


def test_requirements_gui_includes_runtime_and_pyinstaller_pin():
    lines = _logical_lines(REPO_ROOT / "requirements-gui.txt")
    assert "-r requirements.txt" in lines
    assert "pyinstaller==6.16.0" in [line.lower() for line in lines]


def _job_block(text: str, job: str) -> str:
    marker = f"\n  {job}:\n"
    start = text.find(marker)
    assert start >= 0, f"missing job {job}"
    rest = text[start + len(marker):]
    ends = [
        position
        for position in (rest.find("\n  build-"), rest.find("\n  Release:"))
        if position >= 0
    ]
    return rest if not ends else rest[: min(ends)]


def test_workflow_new_entrypoint_on_all_platforms():
    text = (REPO_ROOT / ".github" / "workflows" / "prerelease.yml").read_text(encoding="utf-8")
    for job in (
        "build-Windows",
        "build-Linux",
        "build-Linux_arm64",
        "build-MacOS_x86_64",
        "build-MacOS_arm64",
    ):
        block = _job_block(text, job)
        assert "build/build_app.py" in block, job
        assert "requirements-gui.txt" in block, job
        assert "--skip-deps" in block, job
        assert "cx_freeze" not in block, job
    assert "cx_freeze" not in text
    assert "brew install pyside" not in text.lower()
    assert "continue-on-error: true" not in text
    assert "|| true" not in text


def test_workflow_preserves_artifacts_and_installer():
    text = (REPO_ROOT / ".github" / "workflows" / "prerelease.yml").read_text(encoding="utf-8")
    for needle in (
        "REAL-Video-Enhancer-${{ env.APP_VERSION }}-Windows-portable_x86_64.zip",
        "REAL-Video-Enhancer-${{ env.APP_VERSION }}-Windows-Setup_x86_64.exe",
        "REAL-Video-Enhancer-${{ env.APP_VERSION }}-Linux-portable_x86_64.zip",
        "REAL-Video-Enhancer-${{ env.APP_VERSION }}-Linux-portable_arm64.zip",
        "REAL-Video-Enhancer-${{ env.APP_VERSION }}-MacOS_x86_64.zip",
        "REAL-Video-Enhancer-${{ env.APP_VERSION }}-MacOS_arm64.zip",
        "REAL-Video-Enhancer.nsi",
    ):
        assert needle in text
    assert "makensis /DARCH=x64 REAL-Video-Enhancer.nsi" in text
    # One requirements install per job: requirements-gui.txt includes requirements.txt.
    assert text.count("pip install -r requirements-gui.txt") >= 5
    assert "pip install -r requirements.txt" not in text


def test_ci_workflow_declares_windows_test_job():
    text = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    for needle in (
        "test-windows",
        "windows-2022",
        "actions/checkout@v4",
        "actions/setup-python@v5",
        "requirements.txt",
        "pytest tests",
        "QT_QPA_PLATFORM: offscreen",
        "pull_request:",
        "workflow_dispatch:",
        'python -m pip install --force-reinstall --no-deps "sli-ui-toolkit @ git+https://github.com/Loganavter/sli-ui-toolkit@5ccfaa0f"',
    ):
        assert needle in text, needle
    assert "continue-on-error" not in text
    assert "|| true" not in text


def test_build_tooling_static_checker_passes():
    completed = subprocess.run(
        [sys.executable, str(REPO_ROOT / "build" / "ci" / "check_build_tooling.py")],
        cwd=str(REPO_ROOT),
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_build_scripts_have_no_silent_failure_patterns_or_venv_paths():
    for relative in ("build.py", "build/build_app.py"):
        text = (REPO_ROOT / relative).read_text(encoding="utf-8")
        assert "os.system" not in text, relative
        assert "venv" not in text.lower(), relative
        assert "command.split()" not in text, relative
        compile(text, relative, "exec")
