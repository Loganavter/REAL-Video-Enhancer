"""W1: the tables are ordered data with a declared audit id and an exact read surface.

The precedence is the tuple index. Each predicate is checked against its own ``read`` declaration with a
recording mapping (a rule that reads an undeclared fact fails here even if the arbiter happens to pass).
The audit coverage test is the bridge to the investigation's 30 decision points: every id appears once,
either as a rule or as a named ``NOT_ARBITRATED`` reason.
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from typing import Any

import pytest

from src.preview.rule_tables import FRAME_RULES, NOT_ARBITRATED, PANE_RULES, SEEK_RULES, Rule

TABLES = (("seek", SEEK_RULES), ("frame", FRAME_RULES), ("pane", PANE_RULES))


class _Recorder(dict):
    """Minimal recording mapping: a predicate's reads, not the whole bag."""

    def __init__(self, **facts) -> None:
        super().__init__(**facts)
        self.read: list[str] = []

    def get(self, key: str, default: Any = None) -> Any:
        self.read.append(key)
        return super().get(key, default)

    def __getitem__(self, key: str) -> Any:
        self.read.append(key)
        return super().__getitem__(key)


def test_the_three_tables_are_ordered_tuples_of_frozen_rules():
    for name, rules in TABLES:
        assert isinstance(rules, tuple), name
        assert all(isinstance(rule, Rule) for rule in rules), name
        assert all(rule.id.startswith(name + ".") for rule in rules), name
        assert len({rule.id for rule in rules}) == len(rules), name
        assert len({rule.code for rule in rules}) == len(rules), name
        rule = rules[0]
        with pytest.raises(FrozenInstanceError):
            rule.id = "changed"


def test_the_declared_order_is_the_spec():
    assert [rule.id for rule in SEEK_RULES] == [
        "seek.unknown-length", "seek.not-yet-produced", "seek.owner-route",
        "seek.park-unproduced", "seek.serve",
    ]
    assert [rule.id for rule in FRAME_RULES] == [
        "frame.no-pane", "frame.tab-changed", "frame.foreign-instance", "frame.stale-result",
        "frame.queue-empty", "frame.panning", "frame.moment-behind", "frame.admit",
    ]
    assert [rule.id for rule in PANE_RULES] == [
        "pane.no-appearance", "pane.pass-failed", "pane.no-picture",
        "pane.position-unprocessed", "pane.paint",
    ]


def test_every_predicate_reads_exactly_the_keys_it_declares():
    for _, rules in TABLES:
        for rule in rules:
            recording = _Recorder()
            rule.predicate(recording)
            assert set(recording.read) == set(rule.read), rule.id


def test_the_final_rule_of_each_table_is_a_total_fallback():
    for _, rules in TABLES:
        assert rules[-1].outcome is not None
        assert rules[-1].predicate(_Recorder()) is True


RULES_BY_AUDIT_ID = {rule.audit_id: rule.id for _, rules in TABLES for rule in rules}


def test_audit_coverage_is_exactly_one_through_thirty():
    ids = list(RULES_BY_AUDIT_ID) + list(NOT_ARBITRATED)
    assert len(ids) == 30                                   # no id appears twice
    assert set(ids) == set(range(1, 31))                    # and none is missing
    assert not (RULES_BY_AUDIT_ID.keys() & NOT_ARBITRATED.keys())
    assert all(isinstance(reason, str) and reason.strip() for reason in NOT_ARBITRATED.values())


def test_the_rule_audit_ids_are_contiguous_in_table_order():
    assert [rule.audit_id for rules in (SEEK_RULES, FRAME_RULES, PANE_RULES) for rule in rules] == list(range(1, 19))
