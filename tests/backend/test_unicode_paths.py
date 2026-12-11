"""The Unicode path handoff: a Windows ANSI path is opened in Python, not in C++.

Measured 2026-12-11 on Windows 11: ``torch.jit.load``/``save`` resolve the file
name through the ANSI code page and fail with ``errno 2`` for an existing file
under ``C:\\Users\\<non-ascii>``. These rows pin the decision, not torch: the
loader is injected, so the suite stays torch-free.
"""
from __future__ import annotations

from pathlib import Path

from backend.src.pytorch import unicode_paths


def _recorder():
    seen: list[object] = []

    def load(target, **kwargs):
        seen.append((target, kwargs))
        return "model"

    return seen, load


def test_an_ascii_path_reaches_the_loader_as_a_string(tmp_path: Path) -> None:
    path = tmp_path / "model.pt"
    path.write_bytes(b"x")
    seen, load = _recorder()

    assert unicode_paths.load_jit(path, load, _windows=True, map_location="cpu") == "model"

    target, kwargs = seen[0]
    assert isinstance(target, str), "a C++ lookup only fails on a non-ASCII name"
    assert kwargs == {"map_location": "cpu"}


def test_a_non_ascii_windows_path_is_handed_over_as_an_open_file(tmp_path: Path) -> None:
    path = tmp_path / "модель.pt"
    path.write_bytes(b"x")
    seen, load = _recorder()

    assert unicode_paths.load_jit(path, load, _windows=True) == "model"

    target, _ = seen[0]
    assert hasattr(target, "read"), "the loader must receive a file object"
    assert target.closed, "the handle is the loader's whole lifetime - close it here"


def test_a_posix_host_passes_the_path_through_even_when_non_ascii() -> None:
    seen, load = _recorder()

    unicode_paths.load_jit("модель.pt", load, _windows=False)

    target, _ = seen[0]
    assert target == "модель.pt", "POSIX resolves a non-ASCII path natively"


def test_the_decision_is_about_ascii_not_about_the_separator() -> None:
    assert unicode_paths.needs_python_handoff(r"C:\Users\Джорж\m.pt", _windows=True)
    assert not unicode_paths.needs_python_handoff(r"C:\Users\jorj\m.pt", _windows=True)
    assert not unicode_paths.needs_python_handoff("Джорж/m.pt", _windows=False)
