"""A missing toolkit must fail with a remedy, not with `ModuleNotFoundError` three imports deep.

That exact failure happened: W4 made the toolkit an import-time dependency of the app, every measurement ran with
`PYTHONPATH` set, and `./run.sh` for the owner died on the first page import. This pins the bootstrap's contract:
it resolves the toolkit or explains what to install, and a bogus override does not shadow a working checkout.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from src.ui.theme import toolkit_boot

ROOT = Path(__file__).resolve().parents[2]


def test_source_resolves_or_is_already_importable() -> None:
    found = toolkit_boot.source()
    if found is None:
        # Already importable in this interpreter - the normal case once the toolkit is installed.
        import sli_ui_toolkit  # noqa: F401
        return
    assert os.path.isfile(os.path.join(found, "sli_ui_toolkit", "__init__.py")), found
    assert found in sys.path


def test_bogus_override_falls_back_to_a_real_checkout(monkeypatch) -> None:
    monkeypatch.setenv("RVE_TOOLKIT_PATH", "/nonexistent/toolkit")
    try:
        found = toolkit_boot.source()
    except ImportError:
        return          # nothing installed and no sibling checkout: the message is what matters, tested below
    assert found is None or os.path.isfile(os.path.join(found, "sli_ui_toolkit", "__init__.py"))


def test_error_names_both_remedies(monkeypatch, tmp_path) -> None:
    """No install, no sibling: the message must say what to do (install it, or point RVE_TOOLKIT_PATH at it)."""
    monkeypatch.setattr(toolkit_boot, "_REPO", str(tmp_path / "repo"))
    monkeypatch.setenv("RVE_TOOLKIT_PATH", str(tmp_path / "missing"))
    monkeypatch.setitem(sys.modules, "sli_ui_toolkit", None)   # make `import sli_ui_toolkit` fail deterministically
    try:
        toolkit_boot.source()
    except ImportError as exc:
        message = str(exc)
        assert "RVE_TOOLKIT_PATH" in message
        assert "pip install" in message
    else:
        raise AssertionError("a missing toolkit must raise ImportError with a remedy")
    finally:
        sys.modules.pop("sli_ui_toolkit", None)


def test_importing_dialogs_before_qapplication_does_not_warn_about_fonts() -> None:
    """`REAL-Video-Enhancer.py` imports QTcustom at module scope, before `main()` creates QApplication.

    The dialog module may resolve the toolkit path there, but font registration needs a QGuiApplication: calling
    `toolkit_boot.ensure()` at import time printed "bundled fonts: no QGuiApplication yet - skipping registration"
    on every launch (measured 2026-12-15). A child process gives the import a genuinely fresh Qt state.
    """
    probe = (
        "import sys, types; "
        "c = types.ModuleType('cpuinfo'); c.get_cpu_info = lambda: {'brand_raw': 'unknown'}; "
        "sys.modules['cpuinfo'] = c; "
        "p = types.ModuleType('pypresence'); p.Presence = object; sys.modules['pypresence'] = p; "
        "import src.ui.dialogs.QTcustom; print('imported')"
    )
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen", "PYTHONDONTWRITEBYTECODE": "1"}
    result = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, f"import failed:\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    assert result.stdout.strip() == "imported"
    assert "bundled fonts:" not in result.stderr, result.stderr
    assert "no QGuiApplication yet" not in result.stderr, result.stderr
