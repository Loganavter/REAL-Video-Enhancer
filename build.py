#!/usr/bin/env python3
"""Root CLI entry point for REAL Video Enhancer development and builds.

The actual packaging implementation lives in ``build/build_app.py`` (with
``build/rve.spec`` and ``build/spec_data.py``). This wrapper keeps the
existing ``python build.py --build pyinstaller --copy_backend`` invocation
working, runs the app/backend in the current interpreter (no throwaway
virtual environment is created) and makes the retired CxFreeze/Nuitka choices
fail loudly instead of silently producing an incomplete bundle.
"""

from __future__ import annotations

import argparse
import platform
import subprocess
import sys
from pathlib import Path

PLATFORM = sys.platform
CPU_ARCH = "x86_64" if platform.machine() == "AMD64" else platform.machine()
OUTPUT_FOLDER = "dist"
REPO_ROOT = Path(__file__).resolve().parent
BUILD_APP_SCRIPT = REPO_ROOT / "build" / "build_app.py"

print(f"Platform: {PLATFORM}")
print(f"CPU Arch: {CPU_ARCH}")
print(f"OUTPUT_FOLDER: {OUTPUT_FOLDER}")


def set_mainwindow_size():
    """Kept as a name for scripts that still call it: there is no .ui file to resize.

    The interface is assembled in code (``src/ui/shell/window.py``,
    ``src/ui/pages/``), and the Designer file was removed with it.
    """
    return None


def run_command(args, *, cwd=REPO_ROOT):
    """Run a command, print it, and return its exact exit status."""
    command = [str(arg) for arg in args]
    print(f"> {' '.join(command)}", flush=True)
    completed = subprocess.run(command, cwd=str(cwd), check=False)
    return int(completed.returncode)


def build_resources():
    """Compile resources.qrc to resources_rc.py using the environment's rcc."""
    build_dir = str(REPO_ROOT / "build")
    if build_dir not in sys.path:
        sys.path.insert(0, build_dir)
    import build_app  # noqa: PLC0415 - local import keeps the CLI light

    return build_app.compile_resources()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", help="Run the application in the current interpreter", action="store_true")
    parser.add_argument("--run_backend", help="Run the backend in the current interpreter", action="store_true")
    parser.add_argument(
        "--build",
        help="Build the application with a specific builder.",
        default="gui",
        choices=["pyinstaller", "cx_freeze", "nuitka", "gui"],
    )
    parser.add_argument("--copy_backend", help="Copy the backend to the build directory", action="store_true")
    parser.add_argument(
        "--skip-deps",
        "--no-install-deps",
        dest="skip_deps",
        action="store_true",
        help="Do not install requirements in the current interpreter (caller provisioned it)",
    )
    parser.add_argument(
        "--installer",
        action="store_true",
        help="Run the guarded NSIS installer step after a Windows build",
    )
    args = parser.parse_args(argv)

    if args.run:
        return run_command([sys.executable, str(REPO_ROOT / "REAL-Video-Enhancer.py")])
    if args.run_backend:
        return run_command([sys.executable, str(REPO_ROOT / "backend" / "rve-backend.py")])

    if args.build == "pyinstaller":
        build_args = [sys.executable, str(BUILD_APP_SCRIPT)]
        if args.copy_backend:
            build_args.append("--copy-backend")
        if args.skip_deps:
            build_args.append("--skip-deps")
        if args.installer:
            build_args.append("--installer")
        return run_command(build_args)

    if args.build in {"cx_freeze", "nuitka"}:
        print(
            f"ERROR: the '{args.build}' builder is retired and does not collect the app's runtime data "
            "(shaders, fonts, tiles, i18n packs, toolkit data). Use '--build pyinstaller' "
            "(build/build_app.py) instead.",
            file=sys.stderr,
        )
        return 2

    print("No build requested (use --build pyinstaller, --run or --run_backend).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
