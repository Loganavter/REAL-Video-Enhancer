"""`preview.paths`: the one memoised path identity the preview compares call dozens of times a frame."""

from __future__ import annotations

import os
import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parents[2])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.preview import paths  # noqa: E402


def test_a_spelling_is_resolved_once_not_once_per_question(monkeypatch, tmp_path):
    """Measured 2026-12-21: 232 `lstat` calls per rendered frame from `os.path.realpath` on every `inputs_of`."""
    paths.forget()
    real = os.path.realpath
    calls: list[str] = []

    def counting(path):
        calls.append(str(path))
        return real(path)

    monkeypatch.setattr(paths.os.path, "realpath", counting)
    target = tmp_path / "clip.mkv"
    target.write_bytes(b"")
    spelling = str(target)
    for _ in range(20):
        assert paths.same_file(spelling, spelling) is True
    assert calls.count(spelling) == 1, f"realpath re-ran {calls.count(spelling)} times for one spelling"
    paths.forget()
    assert paths.same_file(spelling, spelling) is True
    assert calls.count(spelling) == 2, "forget() drops the memoised resolutions"
    paths.forget()


def test_empty_and_missing_paths_keep_the_old_answers(tmp_path):
    paths.forget()
    assert paths.resolved("") == ""
    assert paths.resolved(None) == ""
    assert paths.same_file("", "") is False, "two empty paths are not 'the same file'"
    missing = str(tmp_path / "no-such-file.mkv")
    assert paths.resolved(missing) == os.path.realpath(missing)
    assert paths.same_file(missing, missing) is True
    paths.forget()
