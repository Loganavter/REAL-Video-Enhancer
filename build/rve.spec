# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for REAL Video Enhancer (Windows, Linux, macOS).

Data collection lives in build/spec_data.py so it can be unit-tested without
running PyInstaller. Windowed by default; set BUILD_CONSOLE=1 (or
RVE_BUILD_CONSOLE=1) to build a console-subsystem executable that prints
startup tracebacks.
"""

import os
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_submodules

SPEC_DIR = Path(SPEC).resolve().parent
REPO_ROOT = SPEC_DIR.parent
if str(SPEC_DIR) not in sys.path:
    sys.path.insert(0, str(SPEC_DIR))

from spec_data import (  # noqa: E402  (needs SPEC_DIR on sys.path)
    APP_HIDDENIMPORTS,
    APP_NAME,
    collect_app_data,
    collect_pyside6_binaries,
    collect_pyside6_data,
    collect_toolkit_data,
    discover_project_submodules,
    find_pyside6_root,
    find_toolkit_root,
)


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "y", "on"}


# Windowed by default. BUILD_CONSOLE=1 gives a console build so startup crashes
# print a traceback instead of only showing the bootloader dialog.
BUILD_CONSOLE = _env_flag("BUILD_CONSOLE") or _env_flag("RVE_BUILD_CONSOLE")

ICON_PATH = REPO_ROOT / "src" / "resources" / "icons" / "logo-v2.ico"
QT_RUNTIME_HOOK = SPEC_DIR / "pyi_rth_pyside6.py"

TOOLKIT_ROOT = find_toolkit_root()
if TOOLKIT_ROOT is None:
    raise SystemExit(
        "sli_ui_toolkit is not importable in the build interpreter; "
        "install requirements-gui.txt (sli-ui-toolkit==2026.12.20) before packaging."
    )

PYSIDE6_ROOT = find_pyside6_root()

APP_DATAS = collect_app_data(REPO_ROOT)
APP_DATAS.extend(collect_toolkit_data(TOOLKIT_ROOT))

PYSIDE6_DATAS = collect_pyside6_data(PYSIDE6_ROOT)
PYSIDE6_BINARIES = collect_pyside6_binaries(PYSIDE6_ROOT)

APP_HIDDENIMPORTS = list(APP_HIDDENIMPORTS)
APP_HIDDENIMPORTS.extend(discover_project_submodules(REPO_ROOT))
try:
    APP_HIDDENIMPORTS.extend(collect_submodules("sli_ui_toolkit"))
except Exception as _toolkit_exc:  # pragma: no cover - only a broken install hits this
    print(f"[spec] collect_submodules(sli_ui_toolkit) failed: {_toolkit_exc}")

a = Analysis(
    [str(REPO_ROOT / "REAL-Video-Enhancer.py")],
    pathex=[str(REPO_ROOT), str(REPO_ROOT / "src")],
    binaries=PYSIDE6_BINARIES,
    datas=APP_DATAS + PYSIDE6_DATAS,
    hiddenimports=sorted(set(APP_HIDDENIMPORTS)),
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[str(QT_RUNTIME_HOOK)] if QT_RUNTIME_HOOK.is_file() else [],
    excludes=[],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=None,
    noarchive=False,
)
pyz = PYZ(a.pure, a.zipped_data, cipher=None)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=APP_NAME,
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=BUILD_CONSOLE,
    disable_windowed_traceback=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(ICON_PATH) if ICON_PATH.exists() else None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    name=APP_NAME,
)
