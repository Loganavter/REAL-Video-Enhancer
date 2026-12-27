"""Cheap gate for the marker tables: the tables describe the tree, and the tree describes the tables.

Reads files and calls the hook on light stand-in items; it never builds a widget and never shells out to pytest.
A failure here names which of the two directions drifted, so a new test file cannot quietly go untyped.
"""
from __future__ import annotations

import configparser
import importlib.util
from collections import Counter
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent          # this group's directory (`tests/gate`); the conftest is one up
ROOT = HERE.parent.parent
PYTEST_INI = ROOT / "pytest.ini"
TESTING_DOC = ROOT / "docs" / "TESTING.md"

# The conftest is one directory up (the suite is grouped by type) but is not a package; load the same file pytest
# loads, by path.
_spec = importlib.util.spec_from_file_location("rve_tier_conftest", HERE.parent / "conftest.py")
tiers = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tiers)


def _on_disk() -> set[str]:
    """Every test module in the suite: grouped into `tests/<type>/`, so the walk is recursive."""
    return {path.name for path in HERE.parent.rglob("test_*.py")}


def _registered_markers() -> set[str]:
    """Names from pytest.ini's `markers =` block - the single source of registration, not a second list here."""
    config = configparser.ConfigParser()
    config.read(PYTEST_INI, encoding="utf-8")
    block = config.get("pytest", "markers")
    return {
        line.split(":", 1)[0].strip()
        for line in block.splitlines()
        if ":" in line and not line.lstrip().startswith("#")
    }


def _documented_types() -> set[str]:
    """First column of the type table in TESTING.md (four columns, third one is the `-m` command)."""
    return set(_documented_type_counts())


def _documented_type_counts() -> dict[str, int]:
    """The type table's file counts: first column (type) -> fourth column (files)."""
    section = TESTING_DOC.read_text(encoding="utf-8").split("## Type taxonomy", 1)[1].split("\n## ", 1)[0]
    found: dict[str, int] = {}
    for line in section.splitlines():
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) == 4 and cells[2].startswith("`pytest tests -m"):
            found[cells[0]] = int(cells[3])
    return found


def _documented_slow_files() -> dict[str, str]:
    """The slow shelf table's ``file -> type`` rows (backticked filename, type, measured reason)."""
    section = TESTING_DOC.read_text(encoding="utf-8").split("## The orthogonal `slow` shelf", 1)[1].split("\n## ", 1)[0]
    found: dict[str, str] = {}
    for line in section.splitlines():
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) == 3 and cells[0].startswith("`") and cells[0].endswith("`"):
            found[cells[0].strip("`")] = cells[1]
    return found


class _Item:
    """Enough of a pytest item for `pytest_collection_modifyitems`; no collection, no widgets."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.markers: list = []

    def add_marker(self, mark) -> None:
        self.markers.append(mark)

    def get_closest_marker(self, name: str):
        return next((mark for mark in reversed(self.markers) if mark.mark.name == name), None)


def test_every_test_file_has_a_type() -> None:
    missing = sorted(_on_disk() - set(tiers.TYPE_MARKERS))
    assert not missing, f"test files with no TYPE_MARKERS entry: {missing}"


def test_every_type_entry_names_a_file() -> None:
    dead = sorted(set(tiers.TYPE_MARKERS) - _on_disk())
    assert not dead, f"TYPE_MARKERS entries with no file on disk: {dead}"


def test_type_names_form_a_set_and_are_registered() -> None:
    declared = list(tiers.TYPE_MARKERS.values())
    type_names = set(declared)
    assert len(type_names) == len(set(type_names))  # no basename maps to two types (a dict cannot)
    assert "" not in type_names and "unclassified" not in type_names
    assert "slow" not in type_names, "slow is orthogonal, not a subject"
    assert type_names <= _registered_markers(), f"unregistered types: {sorted(type_names - _registered_markers())}"


def test_slow_is_registered_and_subset_of_typed_files() -> None:
    assert "slow" in _registered_markers()
    assert tiers.SLOW_FILES <= set(tiers.TYPE_MARKERS), f"slow files without a type: {sorted(tiers.SLOW_FILES - set(tiers.TYPE_MARKERS))}"


def test_documented_type_table_matches_the_code() -> None:
    documented = _documented_types()
    declared = set(tiers.TYPE_MARKERS.values())
    assert documented == declared, (
        f"undocumented types: {sorted(declared - documented)}; dead table rows: {sorted(documented - declared)}"
    )


def test_documented_type_counts_match_the_code() -> None:
    documented = _documented_type_counts()
    declared = Counter(tiers.TYPE_MARKERS.values())
    mismatch = {
        name: (documented.get(name), declared.get(name, 0))
        for name in sorted(set(documented) | set(declared))
        if documented.get(name) != declared.get(name, 0)
    }
    assert not mismatch, f"documented counts differ from TYPE_MARKERS (documented, actual): {mismatch}"


def test_documented_slow_table_matches_the_code() -> None:
    documented = _documented_slow_files()
    slow = set(tiers.SLOW_FILES)
    missing = sorted(slow - set(documented))
    extra = sorted(set(documented) - slow)
    assert not missing and not extra, f"slow table missing={missing} extra={extra}"
    wrong_type = {
        name: (documented[name], tiers.TYPE_MARKERS.get(name))
        for name in sorted(slow)
        if documented[name] != tiers.TYPE_MARKERS.get(name)
    }
    assert not wrong_type, f"slow table rows with the wrong type: {wrong_type}"


def test_hook_attaches_the_tables_and_the_marker_expressions_select() -> None:
    """`-m <type>` selects exactly that type's files; `-m "not slow"` drops exactly SLOW_FILES."""
    items = [_Item(HERE / name) for name in tiers.TYPE_MARKERS]
    other_types = set(tiers.TYPE_MARKERS.values())

    tiers.pytest_collection_modifyitems(None, items)
    for item in items:
        basename = item.path.name
        expected_type = tiers.TYPE_MARKERS[basename]
        decorator = getattr(pytest.mark, expected_type)
        assert decorator.mark.name == expected_type, f"pytest.mark.{expected_type} is missing"
        assert item.get_closest_marker(expected_type) is not None, f"{basename} did not get {expected_type}"
        assert not [name for name in other_types - {expected_type} if item.get_closest_marker(name) is not None], (
            f"{basename} got more than one type"
        )
        assert (item.get_closest_marker("slow") is not None) == (basename in tiers.SLOW_FILES), (
            f"{basename}: slow marker does not match SLOW_FILES"
        )

    for type_name in other_types:
        selected = sorted(item.path.name for item in items if item.get_closest_marker(type_name) is not None)
        expected = sorted(name for name, value in tiers.TYPE_MARKERS.items() if value == type_name)
        assert selected == expected, f"-m {type_name} selects {selected}, expected {expected}"

    fast = sorted(item.path.name for item in items if item.get_closest_marker("slow") is None)
    assert fast == sorted(set(tiers.TYPE_MARKERS) - tiers.SLOW_FILES)

    # Idempotent: a second pass must not duplicate markers (the hook runs once per collection, but a rerun is safe).
    tiers.pytest_collection_modifyitems(None, items)
    for item in items:
        assert len(item.markers) == 1 + (item.path.name in tiers.SLOW_FILES)
