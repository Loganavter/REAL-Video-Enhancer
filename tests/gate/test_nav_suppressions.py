"""Suppressions in the nav harness expire, carry an owner, and name the contract rule they lean on.

Review of `inv-navmap-crossing-review-2026-12-04` (2026-12-04): the two `--compare` residuals were parked as `notes`,
which is where defects go to die. A suppression is accepted debt: it has a reason, a contract reference, an owner and a
date, and an expired one fails the gate.
"""

from __future__ import annotations

import datetime as _dt
from pathlib import Path

import pytest

pytest.importorskip("yaml")

YAML_PATH = Path(__file__).resolve().parents[2] / "harness" / "nav_suppressions.yaml"
REQUIRED = ("id", "kind", "reason", "contract_ref", "owner", "expires")


def _load():
    import yaml

    return yaml.safe_load(YAML_PATH.read_text(encoding="utf-8"))


def test_every_suppression_has_an_owner_a_reason_and_a_contract_rule():
    data = _load()
    entries = data.get("suppressions") or []
    assert entries, "the file exists but suppresses nothing - a suppression list that empties silently is a drift"
    ids = [entry.get("id") for entry in entries]
    assert len(ids) == len(set(ids)), f"duplicate suppression ids: {ids}"
    for entry in entries:
        for field in REQUIRED:
            assert entry.get(field), f"{entry.get('id')!r}: missing {field}"


def test_no_suppression_is_expired():
    """An expired entry is a defect that outlived its excuse, not a pass with a note."""
    today = _dt.date.today()
    expired = []
    for entry in _load().get("suppressions") or []:
        raw = entry.get("expires")
        assert isinstance(raw, _dt.date), f"{entry.get('id')!r}: expires must be a date, got {raw!r}"
        if raw < today:
            expired.append((entry.get("id"), raw.isoformat()))
    assert not expired, f"expired nav suppressions: {expired} - fix the app or renew with a measurement"


def test_the_generator_uses_the_ids_it_declares():
    """The harness stamps a suppression id on the note it produces; an id nobody stamps is dead weight."""
    script = (Path(__file__).resolve().parents[2] / "harness" / "scripts" / "nav_scenarios.py").read_text(encoding="utf-8")
    ids = {entry["id"] for entry in _load().get("suppressions") or []}
    stamped = {entry["id"] for entry in _load().get("suppressions") or [] if entry["id"] in script}
    # Every id must be referenced from the harness: otherwise a suppression outlived the note it silenced.
    assert ids == stamped, f"suppressions not referenced by nav_scenarios.py: {sorted(ids - stamped)}"


# --- the row members the sweep reads: a NavSubTarget is not a widget -----------------------------------------------

def test_the_geometry_helpers_resolve_a_nav_sub_target_to_its_owner(qapp):
    """The toolkit's rows may hold a `NavSubTarget`, whose Qt focus lives on its `owner`.

    Measured 2026-12-08 on a leased display, twice: the first sweep died with `isVisible` on the target, and the fix
    for that one died two functions later with `mapToGlobal`. So every question here goes through `_widget_of`, and
    this test pins the resolution rather than the two call sites that happened to be reached.
    """
    from PySide6.QtWidgets import QWidget

    from harness.scripts import nav_scenarios as S

    owner = QWidget()
    owner.resize(120, 40)
    owner.show()

    class _Target:                      # the toolkit's shape: owner + is_active, no widget methods
        def __init__(self, owner):
            self.owner = owner

        def is_active(self) -> bool:
            return True

    target = _Target(owner)
    assert S._widget_of(target) is owner
    assert S._widget_of(owner) is owner
    assert S._usable(target) is True
    assert isinstance(S._center_x(target), float)
    owner.hide()
    assert S._usable(target) is False, "the owner's visibility is the answer, and it can change"
