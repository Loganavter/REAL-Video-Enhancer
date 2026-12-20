"""No undefined name in the app: the offscreen suite cannot execute every path a person presses.

Measured 2026-12-11, by me: the start's refusal for an empty pass called `i18n.translate(...)` in a module where `i18n`
is imported INSIDE the methods that use it - `NameError` on the very press the fix was for, while 3233 offscreen
tests were green, because `startRender` needs a window. The backend has had this gate since 2026-11-27 (a `del image`
followed by its use killed a real render); the app, which is far more code a test cannot drive, had none.

The rule is the backend test's, unchanged and deliberately narrow: an UNDEFINED NAME fails. Unused imports, unused
locals, f-strings without placeholders and shadowed loop variables are style, not dead code, and are not this test's
business. `pyflakes` is the instrument the backend test already uses; a missing pyflakes skips, as there.

The three real defects it found while being written are fixed in the same commit: the legacy pixmap branch of
`_display_commit` read `frame.*` in a scope that only has `image`, `capture_server` read a `qt_widgets` alias in a dead
`if False` expression, and two forward annotations (`ConsoleLine`, `RenderQueueTable`) had no type-only import.
"""

from __future__ import annotations

import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
TARGETS = ("src", "REAL-Video-Enhancer.py")

#: Names that exist only for a type checker, or that a vendored/optional import brings in at runtime only. A line whose
#: message names one of these is still a failure - the list is here so a reviewer can see what was considered.
IGNORED = ()


def test_no_undefined_name_in_the_app():
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pyflakes", *TARGETS],
            cwd=ROOT, capture_output=True, text=True, timeout=300,
        )
    except FileNotFoundError:                     # pragma: no cover - the interpreter always has a module runner
        pytest.skip("pyflakes is not installed for this interpreter")
    if "No module named pyflakes" in result.stderr:
        pytest.skip("pyflakes is not installed for this interpreter")

    offenders = [
        line for line in result.stdout.splitlines()
        if "undefined name" in line and not any(name in line for name in IGNORED)
    ]
    assert offenders == [], (
        "undefined names in the app (a live path would raise NameError where no offscreen test can go):\n"
        + "\n".join(offenders)
    )


def test_the_gate_sees_the_names_it_claims_to(tmp_path):
    """A guard on the guard: pyflakes must have READ the target files, not skipped them all.

    Breaks it: a typo in `TARGETS`, a vendored directory swallowing the tree, or a pyflakes version that prints nothing
    for any input - the first test would then pass on an empty offender list.

    The probe lives in `tmp_path`, not in the tree. It used to be written into `harness/tests/`, a directory that is
    EMPTY and therefore UNTRACKED: a clone does not have it, `write_text` raised `FileNotFoundError`, the clause below
    caught it as "pyflakes is not installed", and the guard skipped while reporting the wrong reason. That is how one
    test's outcome came to differ between a clone and the shared checkout (measured 2026-12-11: 3253/66/1 against
    3254/65/1 for the same commit).
    """
    sample = tmp_path / "_pyflakes_probe_sample.py"
    sample.write_text("def broken():\n    return undefined_for_this_probe\n", encoding="utf-8")
    try:
        result = subprocess.run([sys.executable, "-m", "pyflakes", str(sample)],
                                cwd=ROOT, capture_output=True, text=True, timeout=120)
    except FileNotFoundError:                     # pragma: no cover - the interpreter always exists
        pytest.skip(f"the interpreter cannot run pyflakes: {sys.executable} is missing")
    if "No module named pyflakes" in result.stderr:
        pytest.skip("pyflakes is not installed for this interpreter")
    assert "undefined name 'undefined_for_this_probe'" in result.stdout, (
        f"the instrument could not see a planted undefined name: {result.stdout!r} {result.stderr!r}")
