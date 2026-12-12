"""One arbiter: one verdict per decision, naming its inputs, its candidates and its winner (W1).

No Qt, no page, no clock, no I/O: the tables are plain data and the facts are a plain mapping, so every
decision is testable with the stdlib only. Phase 3 wires the call sites; this phase only fixes the contract.

Precedence. Each table is ordered and the FIRST matching rule wins; the INDEX is the precedence. The
case-study press is served by its askable route, with the grey-band park visible as a candidate that lost
because the route rule stands above it. The final row of each table is total, so a verdict always exists.

A predicate reads its facts through a recording mapping. ``Verdict.inputs`` contains EXACTLY the keys the
winning rule read, not the whole bag; ``candidates`` lists every other rule whose predicate also matched,
with its code, so a disagreement is visible in one line.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from .rule_tables import FRAME_RULES, PANE_RULES, SEEK_RULES, Rule

__all__ = ["Verdict", "decide_frame", "decide_pane", "decide_seek"]

#: A seek route names a painter in the page's vocabulary: a decoder answers a file, the block answers a feed.
_ROUTE_PAINTER = {
    "queue": "queue",
    "file": "file",
    "decoder": "file",
    "tail": "tail",
    "display": "feed",
}


@dataclass(frozen=True)
class Verdict:
    """The one answer: what paints, the refusal code, the deciding inputs, the losers and the winner."""

    painter: str | None
    code: str
    inputs: dict[str, object]
    candidates: tuple[tuple[str, str], ...]
    winner: str


class _Recording(Mapping):
    """A read-only view of the facts that remembers every key a predicate asked for."""

    def __init__(self, facts: Mapping[str, object]) -> None:
        self._facts = facts
        self.read: list[str] = []

    def __getitem__(self, key: str) -> object:
        self.read.append(key)
        return self._facts[key]

    def get(self, key: str, default: object = None) -> object:
        self.read.append(key)
        return self._facts.get(key, default)

    def __contains__(self, key: object) -> bool:
        self.read.append(key)  # type: ignore[arg-type]
        return key in self._facts

    def __iter__(self):
        return iter(self._facts)

    def __len__(self) -> int:
        return len(self._facts)


def _painter(outcome: str | None, inputs: dict[str, object]) -> str | None:
    """Resolve a table's outcome into the painter vocabulary (no fact is recomputed here)."""
    if outcome == "route":
        return _ROUTE_PAINTER.get(str(inputs.get("route") or ""), "none")
    if outcome == "source":
        source = inputs.get("source")
        if source is None or str(source) in ("", "none"):
            return "plate" if inputs.get("plate") else "none"
        return str(source)
    return outcome


def _decide(rules: tuple[Rule, ...], facts: Mapping[str, object]) -> Verdict:
    """Evaluate every rule once, then name the winner and the losing candidates."""
    matched: list[tuple[Rule, dict[str, object]]] = []
    for rule in rules:
        recording = _Recording(facts)
        if rule.predicate(recording):
            inputs = {key: facts.get(key) for key in recording.read}
            matched.append((rule, inputs))
    if not matched:                                   # a total fallback makes this unreachable
        raise AssertionError("a table with no matching rule has no total fallback")
    winner, inputs = matched[0]                           # first match by table index
    candidates = tuple((rule.id, rule.code) for rule, _ in matched if rule is not winner)
    return Verdict(
        painter=_painter(winner.outcome, inputs),
        code=winner.code,
        inputs=inputs,
        candidates=candidates,
        winner=winner.id,
    )


def decide_seek(facts: Mapping[str, object]) -> Verdict:
    """Which route answers this press: a refusal, the owner's route, or the total serve."""
    return _decide(SEEK_RULES, facts)


def decide_frame(facts: Mapping[str, object]) -> Verdict:
    """May this picture paint now: the pane's one gate over identity, origin and the transport."""
    return _decide(FRAME_RULES, facts)


def decide_pane(facts: Mapping[str, object]) -> Verdict:
    """What the pane shows: a refusal, or one paint whose inputs carry band, ceiling and plate."""
    return _decide(PANE_RULES, facts)
