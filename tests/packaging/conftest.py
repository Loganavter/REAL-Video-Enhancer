"""Shared scratch fixture for packaging tests.

Scratch directories live inside the repository (not /tmp) and are removed at
teardown, so a test run leaves no untracked files behind.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
BUILD_DIR = REPO_ROOT / "build"
if str(BUILD_DIR) not in sys.path:
    sys.path.insert(0, str(BUILD_DIR))


@pytest.fixture
def scratch():
    base = REPO_ROOT / ".pytest-packaging-tmp"
    base.mkdir(exist_ok=True)
    created = []

    def make(prefix="case-"):
        path = Path(tempfile.mkdtemp(prefix=prefix, dir=str(base)))
        created.append(path)
        return path

    yield make

    for path in created:
        shutil.rmtree(path, ignore_errors=True)
    try:
        base.rmdir()
    except OSError:
        pass
