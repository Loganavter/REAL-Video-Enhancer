"""The Unicode path handoff: a Windows ANSI path is opened in Python, not in C++.

Measured 2026-12-11 on Windows 11: ``torch.jit.load``/``save`` resolve the file
name through the ANSI code page and fail with ``errno 2`` for an existing file
under ``C:\\Users\\<non-ascii>``. These rows pin the decision, not torch: the
loader is injected, so the suite stays torch-free.

The second half pins the STAGING handoff for the APIs that only take a name -
ncnn's ``load_param``/``load_model`` and ``cv2.VideoCapture``. Those rows force
the Windows branch with ``_windows=True`` and stage real files under
``tmp_path``; on a POSIX host the same call is a pass-through, which is the row
that keeps the Linux suite meaningful.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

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


# --- the staging handoff (ncnn / OpenCV: name-only C++ APIs) -------------------------------------


def _hardlinks_supported(directory: Path) -> bool:
    """Capability probe for the hardlink row: a copy-only filesystem is not a defect."""
    source = directory / "probe"
    source.write_bytes(b"x")
    try:
        os.link(source, directory / "probe-link")
    except OSError:
        return False
    return True


def test_a_posix_host_yields_the_same_path_and_creates_nothing(tmp_path: Path) -> None:
    path = tmp_path / "модель.param"
    path.write_bytes(b"x")
    unused_root = tmp_path / "stage"

    with unicode_paths.staged_path(path, _windows=False, _temp_root=unused_root) as staged:
        assert staged is path, "POSIX resolves a non-ASCII path natively - zero behaviour change"

    assert not unused_root.exists(), "no staging directory may be created off the Windows branch"


def test_an_ascii_windows_path_is_not_staged(tmp_path: Path) -> None:
    path = tmp_path / "model.param"
    path.write_bytes(b"x")
    unused_root = tmp_path / "stage"

    with unicode_paths.staged_path(path, _windows=True, _temp_root=unused_root) as staged:
        assert staged is path

    assert not unused_root.exists()


def test_a_non_ascii_windows_path_is_staged_to_an_ascii_name(tmp_path: Path) -> None:
    stage_root = tmp_path / "stage"
    stage_root.mkdir()
    path = tmp_path / "модель.param"
    path.write_bytes(b"param-bytes")

    with unicode_paths.staged_path(path, _windows=True, _temp_root=stage_root) as staged:
        staged_path = Path(staged)
        assert staged_path != path
        assert str(staged_path).isascii(), "the C++ lookup reads the name through the ANSI code page"
        assert staged_path.suffix == ".param", "the consumer picks its parser/demuxer partly by extension"
        assert staged_path.read_bytes() == b"param-bytes"
        assert staged_path.parent.parent == stage_root
        assert staged_path.exists()

    assert not staged_path.exists(), "the staged file is removed when the handle goes out of service"
    assert list(stage_root.iterdir()) == [], "the staging directory is removed with its contents"
    assert path.exists(), "staging never touches the source"


def test_a_staged_file_is_a_hardlink_when_the_filesystem_allows_it(tmp_path: Path) -> None:
    stage_root = tmp_path / "stage"
    stage_root.mkdir()
    if not _hardlinks_supported(tmp_path):
        pytest.skip("this filesystem refuses hardlinks, so the row can only test the copy fallback - "
                    "a filesystem with link support restores it")
    path = tmp_path / "модель.bin"
    path.write_bytes(b"weights")

    with unicode_paths.staged_path(path, _windows=True, _temp_root=stage_root) as staged:
        assert os.stat(staged).st_ino == path.stat().st_ino, "a link costs nothing; a copy reads the model twice"


def test_a_link_refusal_falls_back_to_a_copy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "модель.bin"
    source.write_bytes(b"weights")
    target = tmp_path / "0.bin"

    def refuse(*_args, **_kwargs):
        raise OSError("links are not supported here")

    monkeypatch.setattr(unicode_paths.os, "link", refuse)

    unicode_paths._link_or_copy(str(source), str(target))

    assert target.read_bytes() == b"weights", "the staged file must still be the same bytes"


def test_a_pair_of_related_files_stages_together_with_their_suffixes(tmp_path: Path) -> None:
    """ncnn needs `<base>.param` and `<base>.bin`; both names must be ASCII and kept apart."""
    stage_root = tmp_path / "stage"
    stage_root.mkdir()
    param = tmp_path / "модель.param"
    weights = tmp_path / "модель.bin"
    param.write_bytes(b"param")
    weights.write_bytes(b"bin")

    with unicode_paths.staged_paths(param, weights, _windows=True, _temp_root=stage_root) as (staged_param, staged_bin):
        assert staged_param != staged_bin
        assert str(staged_param).isascii() and str(staged_bin).isascii()
        assert Path(staged_param).suffix == ".param"
        assert Path(staged_bin).suffix == ".bin"
        assert Path(staged_param).read_bytes() == b"param"
        assert Path(staged_bin).read_bytes() == b"bin"

    assert not Path(staged_param).exists() and not Path(staged_bin).exists()


def test_an_unstageable_file_falls_back_to_its_own_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A staging failure must be an honest failure at the C++ call, never a dropped unit of work."""
    stage_root = tmp_path / "stage"
    stage_root.mkdir()
    path = tmp_path / "модель.param"
    path.write_bytes(b"x")

    def refuse(*_args, **_kwargs):
        raise OSError("the staging volume is read-only")

    monkeypatch.setattr(unicode_paths, "_link_or_copy", refuse)

    with unicode_paths.staged_path(path, _windows=True, _temp_root=stage_root) as staged:
        assert staged is path

    assert list(stage_root.iterdir()) == []


def test_a_non_ascii_staging_root_is_refused_rather_than_used(tmp_path: Path) -> None:
    """Windows' own temp dir lives under the non-ASCII profile - staging there repeats the defect."""
    stage_root = tmp_path / "Джорж"
    stage_root.mkdir()
    path = tmp_path / "модель.param"
    path.write_bytes(b"x")

    with unicode_paths.staged_path(path, _windows=True, _temp_root=stage_root) as staged:
        assert staged is path, "no ASCII root: fall back to the original path and let C++ report it"

    assert list(stage_root.iterdir()) == []
