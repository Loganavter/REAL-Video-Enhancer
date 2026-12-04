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

YAML_PATH = Path(__file__).resolve().parents[1] / "nav_suppressions.yaml"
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
    script = (Path(__file__).resolve().parents[1] / "scripts" / "nav_scenarios.py").read_text(encoding="utf-8")
    ids = {entry["id"] for entry in _load().get("suppressions") or []}
    stamped = {entry["id"] for entry in _load().get("suppressions") or [] if entry["id"] in script}
    # Every id must be referenced from the harness: otherwise a suppression outlived the note it silenced.
    assert ids == stamped, f"suppressions not referenced by nav_scenarios.py: {sorted(ids - stamped)}"
