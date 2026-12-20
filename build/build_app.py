#!/usr/bin/env python3
"""Cross-platform PyInstaller builder for REAL Video Enhancer.

Builds the onedir bundle from ``build/rve.spec`` using the Python interpreter
that invoked this script (the caller's provisioned interpreter, e.g. the CI
setup-python interpreter or the user's explicit environment - this script
never creates its own virtual environment). Every subprocess call is
failure-checked; a failed dependency install, resource compile, PyInstaller
run, backend copy or bundle-data validation stops the build with a non-zero
exit code.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import os
import shutil
import subprocess
import sys
from pathlib import Path

BUILD_DIR = Path(__file__).resolve().parent
REPO_ROOT = BUILD_DIR.parent
if str(BUILD_DIR) not in sys.path:
    sys.path.insert(0, str(BUILD_DIR))

from spec_data import (  # noqa: E402  (needs BUILD_DIR on sys.path)
    APP_NAME,
    bundle_exe_name,
    dist_dir_for,
    find_pyside6_root,
    find_toolkit_root,
)

SPEC_PATH = BUILD_DIR / "rve.spec"
VALIDATOR_PATH = BUILD_DIR / "ci" / "validate_bundle_data.py"
NSIS_SCRIPT = REPO_ROOT / "REAL-Video-Enhancer.nsi"

PYINSTALLER_PIN = "pyinstaller==6.16.0"
PYINSTALLER_VERSION = "6.16.0"
MIN_PYTHON = (3, 10)
MAX_PYTHON_EXCLUSIVE = (3, 15)

DEFAULT_REQUIREMENTS_GUI = REPO_ROOT / "requirements-gui.txt"
DEFAULT_REQUIREMENTS = REPO_ROOT / "requirements.txt"
WORK_PATH = REPO_ROOT / ".pyinstaller-work"


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "y", "on"}


def run_checked(args, *, cwd=REPO_ROOT):
    """Run a command and return 0 on success, its exit code on failure.

    ``check=True`` makes Python raise on a non-zero status; the exception is
    caught here so the caller gets a clean diagnostic and a failing return code
    instead of a traceback or a silently ignored failure.
    """
    command = [str(arg) for arg in args]
    print(f"> {' '.join(command)}", flush=True)
    try:
        completed = subprocess.run(command, cwd=str(cwd), check=True)
    except subprocess.CalledProcessError as exc:
        print(
            f"ERROR: command failed with exit code {exc.returncode}: {' '.join(command)}",
            file=sys.stderr,
            flush=True,
        )
        return int(exc.returncode) or 1
    return 0


def run_passthrough(args, *, cwd=REPO_ROOT):
    """Run a command and propagate its exact exit code (used for --run)."""
    command = [str(arg) for arg in args]
    print(f"> {' '.join(command)}", flush=True)
    completed = subprocess.run(command, cwd=str(cwd), check=False)
    return int(completed.returncode)


def ensure_supported_python():
    version = sys.version_info
    if (version.major, version.minor) < MIN_PYTHON or (version.major, version.minor) >= MAX_PYTHON_EXCLUSIVE:
        print(
            f"Unsupported Python {version.major}.{version.minor}.{version.micro}. "
            f"Use Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]}-{MAX_PYTHON_EXCLUSIVE[0]}.{MAX_PYTHON_EXCLUSIVE[1] - 1} for builds.",
            file=sys.stderr,
        )
        return 1
    return 0


def choose_requirements(explicit: Path | None = None) -> Path:
    if explicit is not None:
        return Path(explicit)
    if DEFAULT_REQUIREMENTS_GUI.is_file():
        return DEFAULT_REQUIREMENTS_GUI
    return DEFAULT_REQUIREMENTS


def ensure_python_dependencies(requirements_path: Path | None = None):
    requirements = choose_requirements(requirements_path)
    if not requirements.is_file():
        print(f"ERROR: requirements file not found: {requirements}", file=sys.stderr)
        return 1

    print(f"Installing application/build dependencies from {requirements}", flush=True)
    if run_checked([sys.executable, "-m", "pip", "install", "-r", str(requirements)]) != 0:
        print("ERROR: failed to install Python dependencies.", file=sys.stderr)
        return 1

    try:
        installed_pyinstaller = importlib.metadata.version("pyinstaller")
    except importlib.metadata.PackageNotFoundError:
        installed_pyinstaller = None
    if installed_pyinstaller != PYINSTALLER_VERSION:
        print(f"Installing {PYINSTALLER_PIN} (found {installed_pyinstaller or 'none'})", flush=True)
        if run_checked([sys.executable, "-m", "pip", "install", PYINSTALLER_PIN]) != 0:
            print(f"ERROR: failed to install {PYINSTALLER_PIN}.", file=sys.stderr)
            return 1

    if (
        run_checked(
            [
                sys.executable,
                "-c",
                "import PySide6, PySide6.QtCore, PySide6.QtGui, PySide6.QtWidgets, PySide6.QtSvg",
            ]
        )
        != 0
    ):
        print(
            "ERROR: PySide6 is not importable in the chosen Python environment. "
            "Install requirements-gui.txt with this interpreter (or pass --skip-deps after installing).",
            file=sys.stderr,
        )
        return 1

    if (
        run_checked(
            [
                sys.executable,
                "-c",
                "import sli_ui_toolkit, markdown",
            ]
        )
        != 0
    ):
        print(
            "ERROR: sli_ui_toolkit and markdown must be importable in the build interpreter "
            "(requirements.txt pins sli-ui-toolkit==2026.12.20 and markdown>=3.4).",
            file=sys.stderr,
        )
        return 1
    return 0


def find_rcc(pyside6_root: Path) -> Path | None:
    """Locate PySide6's rcc binary from the active build environment."""
    root = Path(pyside6_root)
    candidates = [
        root / "Qt" / "libexec" / "rcc",
        root / "Qt" / "libexec" / "rcc.exe",
        root / "Qt6" / "libexec" / "rcc",
        root / "Qt6" / "libexec" / "rcc.exe",
        root / "Qt" / "bin" / "rcc.exe",
        root / "Qt" / "bin" / "rcc",
        root / "Qt6" / "bin" / "rcc.exe",
        root / "Qt6" / "bin" / "rcc",
        root / "rcc.exe",
        root / "rcc",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    located = shutil.which("rcc")
    if located:
        return Path(located)
    return None


def compile_resources():
    """Compile resources.qrc to resources_rc.py with the environment's rcc."""
    qrc_path = REPO_ROOT / "resources.qrc"
    output_path = REPO_ROOT / "resources_rc.py"
    if not qrc_path.is_file():
        print(f"ERROR: Qt resource file not found: {qrc_path}", file=sys.stderr)
        return 1

    try:
        pyside6_root = find_pyside6_root()
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    rcc_path = find_rcc(pyside6_root)
    if rcc_path is None:
        print(
            "ERROR: PySide6 rcc was not found in the build environment "
            f"(looked under {pyside6_root} and PATH).",
            file=sys.stderr,
        )
        return 1

    print(f"Compiling {qrc_path.name} -> {output_path.name} with {rcc_path}", flush=True)
    result = run_checked([rcc_path, "-g", "python", str(qrc_path), "-o", str(output_path)])
    if result != 0:
        output_path.unlink(missing_ok=True)
        print("ERROR: rcc failed to compile resources.qrc.", file=sys.stderr)
        return 1
    if not output_path.is_file() or output_path.stat().st_size == 0:
        print(f"ERROR: rcc produced no/empty {output_path.name}.", file=sys.stderr)
        return 1
    return 0


def build_pyinstaller():
    print(f"Running PyInstaller with {SPEC_PATH}", flush=True)
    print(
        f"Console subsystem: {'enabled' if (_env_flag('BUILD_CONSOLE') or _env_flag('RVE_BUILD_CONSOLE')) else 'disabled (windowed)'}",
        flush=True,
    )
    args = [
        sys.executable,
        "-m",
        "PyInstaller",
        str(SPEC_PATH),
        "--noconfirm",
        "--distpath",
        str(REPO_ROOT / "dist"),
        "--workpath",
        str(WORK_PATH),
    ]
    result = run_checked(args)
    if result != 0:
        print("ERROR: PyInstaller build failed.", file=sys.stderr)
        return result
    shutil.rmtree(WORK_PATH, ignore_errors=True)
    return 0


def copy_bundle_root_files(dist_dir: Path):
    """Place CHANGELOG.md and LICENSE next to the executable.

    HomeTab reads ``os.path.join(CWD, "CHANGELOG.md")`` and in a frozen build
    ``CWD``/``APP_DIR`` is the directory holding the executable - not
    ``_internal`` where the spec's datas land.
    """
    dist_dir = Path(dist_dir)
    for name in ("CHANGELOG.md", "LICENSE"):
        source = REPO_ROOT / name
        if not source.is_file():
            print(f"ERROR: required bundle root file is missing from the repo: {source}", file=sys.stderr)
            return 1
        target = dist_dir / name
        shutil.copy2(source, target)
        if not target.is_file():
            print(f"ERROR: failed to copy {source} to {target}", file=sys.stderr)
            return 1
    return 0


def copy_backend(dist_dir: Path):
    dist_dir = Path(dist_dir)
    source = REPO_ROOT / "backend"
    target = dist_dir / "backend"
    if not (source / "rve-backend.py").is_file():
        print(f"ERROR: backend entry point not found: {source / 'rve-backend.py'}", file=sys.stderr)
        return 1
    print(f"Copying backend: {source} -> {target}", flush=True)
    shutil.copytree(
        source,
        target,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git"),
    )
    if not (target / "rve-backend.py").is_file():
        print(f"ERROR: backend failed to copy to {target}", file=sys.stderr)
        return 1
    return 0


def patch_linux_libxcb_cursor(dist_dir: Path):
    """Copy libxcb-cursor.so.0 into the Qt lib dir for Linux bundles."""
    if not sys.platform.startswith("linux"):
        return 0
    if _env_flag("RVE_SKIP_LIBXCB_CURSOR"):
        print("Skipping libxcb-cursor bundling (RVE_SKIP_LIBXCB_CURSOR is set).", flush=True)
        return 0

    candidates = []
    override = os.environ.get("RVE_LIBXCB_CURSOR_PATH", "").strip()
    if override:
        candidates.append(Path(override))
    candidates.extend(
        [
            Path("/usr/lib/x86_64-linux-gnu/libxcb-cursor.so.0"),
            Path("/usr/lib/aarch64-linux-gnu/libxcb-cursor.so.0"),
            Path("/usr/lib64/libxcb-cursor.so.0"),
            Path("/usr/lib/libxcb-cursor.so.0"),
        ]
    )
    library = next((path for path in candidates if path.is_file()), None)
    if library is None:
        print(
            "ERROR: libxcb-cursor.so.0 not found on the build host; install libxcb-cursor0 "
            "or set RVE_LIBXCB_CURSOR_PATH (or RVE_SKIP_LIBXCB_CURSOR=1 to skip).",
            file=sys.stderr,
        )
        return 1

    internal = dist_dir / "_internal"
    qml_candidates = [
        internal / "PySide6" / "Qt" / "lib",
        internal / "PySide6" / "Qt6" / "lib",
        dist_dir / "PySide6" / "Qt" / "lib",
        dist_dir / "lib" / "PySide6" / "Qt" / "lib",
    ]
    target_dir = next((path for path in qml_candidates if path.is_dir()), None)
    if target_dir is None:
        target_dir = internal / "PySide6" / "Qt" / "lib"
        target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / "libxcb-cursor.so.0"
    shutil.copy2(library, target)
    print(f"Copied {library} -> {target}", flush=True)
    return 0


def validate_bundle(dist_dir: Path):
    print(f"Validating bundle data in {dist_dir}", flush=True)
    args = [
        sys.executable,
        str(VALIDATOR_PATH),
        "--bundle",
        str(dist_dir),
        "--repo-root",
        str(REPO_ROOT),
    ]
    result = run_checked(args)
    if result != 0:
        print("ERROR: bundle data validation failed.", file=sys.stderr)
        return result
    return 0


def build_nsis_installer():
    """Optional guarded NSIS installer step (Windows only)."""
    if sys.platform != "win32":
        print("NSIS installer step skipped (not Windows).", flush=True)
        return 0
    makensis = shutil.which("makensis")
    if makensis is None:
        print(
            "ERROR: makensis was not found on PATH; install NSIS to build the installer.",
            file=sys.stderr,
        )
        return 1
    if not NSIS_SCRIPT.is_file():
        print(f"ERROR: NSIS script not found: {NSIS_SCRIPT}", file=sys.stderr)
        return 1
    return run_checked([makensis, "/DARCH=x64", str(NSIS_SCRIPT)], cwd=REPO_ROOT)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--requirements",
        type=Path,
        default=None,
        help="Requirements file to install (default: requirements-gui.txt if present, else requirements.txt)",
    )
    parser.add_argument(
        "--skip-deps",
        action="store_true",
        help="Do not run pip install (the caller already provisioned the interpreter)",
    )
    parser.add_argument(
        "--copy-backend",
        "--copy_backend",
        dest="copy_backend",
        action="store_true",
        help="Copy the backend/ directory into the built bundle",
    )
    parser.add_argument(
        "--installer",
        action="store_true",
        help="Run makensis on REAL-Video-Enhancer.nsi after a successful Windows build",
    )
    args = parser.parse_args(argv)

    os.chdir(REPO_ROOT)
    print(f"Repo root: {REPO_ROOT}", flush=True)
    print(f"Using Python: {sys.executable}", flush=True)

    if ensure_supported_python() != 0:
        return 1
    if not args.skip_deps:
        if ensure_python_dependencies(args.requirements) != 0:
            return 1
    if find_toolkit_root() is None:
        print(
            "ERROR: sli_ui_toolkit is not importable in the build interpreter.",
            file=sys.stderr,
        )
        return 1
    if compile_resources() != 0:
        return 1
    if build_pyinstaller() != 0:
        return 1

    dist_dir = dist_dir_for(REPO_ROOT)
    if not dist_dir.is_dir():
        print(f"ERROR: expected bundle directory was not created: {dist_dir}", file=sys.stderr)
        return 1
    if copy_bundle_root_files(dist_dir) != 0:
        return 1
    if args.copy_backend and copy_backend(dist_dir) != 0:
        return 1
    if patch_linux_libxcb_cursor(dist_dir) != 0:
        return 1
    if validate_bundle(dist_dir) != 0:
        return 1

    executable = dist_dir / bundle_exe_name(sys.platform)
    if not executable.is_file():
        print(f"ERROR: bundle executable not found: {executable}", file=sys.stderr)
        return 1
    print(f"Build complete. Executable: {executable}", flush=True)

    if args.installer and build_nsis_installer() != 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
