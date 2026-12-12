"""The three ordered decision tables the arbiter reads (phase 2, W1).

A ``Rule`` is one line of one table: a stable ``id``, one ``code`` from the shared refusal vocabulary, the
investigation's ``audit_id`` (1..30), the exact fact keys its predicate may ``read``, the ``predicate`` itself and
its ``outcome`` (a painter, or ``None`` for a refusal). The tables are TUPLES: their INDEX is the precedence,
and the last row of each is a total fallback (``seek.serve`` / ``frame.admit`` / ``pane.paint``).

Two outcome values are indirections, not painters: ``"route"`` says the painter is the winning rule's ``route``
input, and ``"source"`` says it is the picture's ``source`` input (or the plate when no source is named). The
arbiter resolves them into the one painter vocabulary; no caller re-derives the decision.

The fact names are the ones the read sites already use: ``duration``/``produced_edge_s``/``target_s``/``fps``
from the strip and the produced edge, ``askable`` (an item's own decoder, a finished file or a source-preview
read can answer this moment), ``route`` (queue/file/tail/decoder/display), ``painter``, ``tab_changed``,
``instance_matches``, ``origin`` (INPUT or RESULT), ``epoch_matches``, ``queue_empty``, ``panning``,
``moment_behind``, ``answers_seek``, ``appearance``, ``pass_failed``, ``picture``, ``plate``, ``band_s``,
``askable_s`` and ``moment_s``.

``askable_s`` is the verdict's own output: a live render's ceiling is the produced edge it has reached,
a finished file's is the whole clip. One function in phase 3 computes it; the rule only compares it against
the moment (it never derives a second ceiling).

``NOT_ARBITRATED`` names the decision points that are NOT a paint/refuse choice - a mint, a derived phase, a
retry schedule, a telemetry cadence gate - with the reason each one stays out of the tables. Together with the
rules' ``audit_id``s it covers 1..30 exactly once (a test asserts that).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping

__all__ = ["FRAME_RULES", "NOT_ARBITRATED", "PANE_RULES", "SEEK_RULES", "Rule"]


@dataclass(frozen=True)
class Rule:
    """One ordered line of a decision table. Frozen: a rule cannot be edited after the table is built."""

    id: str
    code: str
    audit_id: int
    read: tuple[str, ...]
    predicate: Callable[[Mapping[str, object]], bool]
    outcome: str | None


# -- seek: which route answers a press -------------------------------------------------------------


def _seek_unknown_length(m: Mapping[str, object]) -> bool:
    duration = m.get("duration")
    return duration is None or float(duration) <= 0.0


def _seek_not_yet_produced(m: Mapping[str, object]) -> bool:
    edge = m.get("produced_edge_s")
    preview = m.get("source_preview")
    return (edge is None or float(edge) <= 0.0) and not bool(preview)


def _seek_owner_route(m: Mapping[str, object]) -> bool:
    # "A route can serve THIS moment", not merely "a route exists": a queue item's own decoder, a finished
    # file whose length covers the target, a tail whose file reaches it, or a display ask the renderer can
    # answer. The caller reduces those to `askable`; a source-preview read is askable on its own.
    route = m.get("route")
    askable = m.get("askable")
    preview = m.get("source_preview")
    return (str(route or "") in ("queue", "file", "tail", "decoder", "display")
            and (bool(askable) or bool(preview)))


def _seek_park_unproduced(m: Mapping[str, object]) -> bool:
    target = m.get("target_s")
    edge = m.get("produced_edge_s")
    fps = m.get("fps")
    if target is None or edge is None:
        return False
    # The same one-frame tolerance `_past_the_produced_band` uses: a moment inside it is not past the band.
    tolerance = 0.5 / max(1.0, float(fps or 24.0))
    return float(target) > float(edge) + tolerance


def _seek_serve(m: Mapping[str, object]) -> bool:
    # The total fallback still answers, but through the route: the arbiter maps an unknown/empty route to
    # `none`. Serving never invents a painter that is outside the page's vocabulary.
    m.get("route")
    return True


SEEK_RULES: tuple[Rule, ...] = (
    Rule("seek.unknown-length", "unknown-length", 1, ("duration",), _seek_unknown_length, None),
    Rule("seek.not-yet-produced", "not-yet-produced", 2, ("produced_edge_s", "source_preview"),
         _seek_not_yet_produced, None),
    Rule("seek.owner-route", "owner-route", 3, ("route", "askable", "source_preview"),
         _seek_owner_route, "route"),
    # The park is the produced-edge comparison, and it LOSES to an askable route above it. That is the fix:
    # a source-preview read (or any other askable route) is served even when the render's produced edge is
    # behind the moment - "reachable" and "produced" are different facts.
    Rule("seek.park-unproduced", "park-unproduced", 4, ("target_s", "produced_edge_s", "fps"),
         _seek_park_unproduced, None),
    Rule("seek.serve", "serve", 5, ("route",), _seek_serve, "route"),
)


# -- frame: may THIS picture paint now -------------------------------------------------------------


def _frame_no_pane(m: Mapping[str, object]) -> bool:
    painter = m.get("painter")
    return painter is None or str(painter) in ("", "none")


def _frame_tab_changed(m: Mapping[str, object]) -> bool:
    return bool(m.get("tab_changed"))


def _frame_foreign_instance(m: Mapping[str, object]) -> bool:
    return not bool(m.get("instance_matches"))


def _frame_stale_result(m: Mapping[str, object]) -> bool:
    origin = m.get("origin")
    epoch_matches = m.get("epoch_matches")
    return str(origin or "") == "RESULT" and not bool(epoch_matches)


def _frame_queue_empty(m: Mapping[str, object]) -> bool:
    return bool(m.get("queue_empty"))


def _frame_panning(m: Mapping[str, object]) -> bool:
    return bool(m.get("panning"))


def _frame_moment_behind(m: Mapping[str, object]) -> bool:
    behind = m.get("moment_behind")
    answers = m.get("answers_seek")
    return bool(behind) and not bool(answers)


def _frame_admit(m: Mapping[str, object]) -> bool:
    m.get("source")
    return True                                  # the total fallback


FRAME_RULES: tuple[Rule, ...] = (
    Rule("frame.no-pane", "no-pane", 6, ("painter",), _frame_no_pane, None),
    Rule("frame.tab-changed", "tab-changed", 7, ("tab_changed",), _frame_tab_changed, None),
    Rule("frame.foreign-instance", "foreign-instance", 8, ("instance_matches",), _frame_foreign_instance, None),
    # A result generation is a fence for RESULTS only. An INPUT picture's epoch is meaningless.
    Rule("frame.stale-result", "stale-result", 9, ("origin", "epoch_matches"), _frame_stale_result, None),
    Rule("frame.queue-empty", "queue-empty", 10, ("queue_empty",), _frame_queue_empty, None),
    Rule("frame.panning", "panning", 11, ("panning",), _frame_panning, None),
    Rule("frame.moment-behind", "moment-behind", 12, ("moment_behind", "answers_seek"), _frame_moment_behind, None),
    Rule("frame.admit", "admit", 13, ("source",), _frame_admit, "source"),
)


# -- pane: the plate, the band and the ceiling from ONE verdict -----------------------------------


def _pane_no_appearance(m: Mapping[str, object]) -> bool:
    return not bool(m.get("appearance"))


def _pane_pass_failed(m: Mapping[str, object]) -> bool:
    return bool(m.get("pass_failed"))


def _pane_no_picture(m: Mapping[str, object]) -> bool:
    picture = m.get("picture")
    plate = m.get("plate")
    return picture is None and not bool(plate)


#: Half a frame at 24 fps: the same order of tolerance the seek table's band comparison uses, without
#: making this rule read a second clock. The moment is compared against the ASKABLE ceiling, not the band -
#: a clip whose askable range covers the moment is watchable even when its produced band is empty.
_MOMENT_TOLERANCE_S = 0.5 / 24.0


def _pane_position_unprocessed(m: Mapping[str, object]) -> bool:
    moment_s = m.get("moment_s")
    askable_s = m.get("askable_s")
    band_s = m.get("band_s")
    plate = m.get("plate")
    if moment_s is None or askable_s is None or band_s is None or bool(plate):
        return False
    return float(moment_s) > float(askable_s) + _MOMENT_TOLERANCE_S


def _pane_paint(m: Mapping[str, object]) -> bool:
    # The three OUTPUTS travel in the winning rule's inputs, so the page cannot re-derive any of them.
    m.get("band_s")
    m.get("askable_s")
    m.get("plate")
    m.get("source")
    return True                                  # the total fallback


PANE_RULES: tuple[Rule, ...] = (
    Rule("pane.no-appearance", "no-appearance", 14, ("appearance",), _pane_no_appearance, None),
    Rule("pane.pass-failed", "pass-failed", 15, ("pass_failed",), _pane_pass_failed, None),
    Rule("pane.no-picture", "no-picture", 16, ("picture", "plate"), _pane_no_picture, None),
    Rule("pane.position-unprocessed", "position-unprocessed", 17,
         ("moment_s", "askable_s", "band_s", "plate"), _pane_position_unprocessed, None),
    Rule("pane.paint", "paint", 18, ("band_s", "askable_s", "plate", "source"), _pane_paint, "source"),
)


#: The other decision points, numbered in the investigation's matrix. A reason is MANDATORY: an empty one
#: would be a decision silently dropped from the contract instead of deliberately left outside it.
NOT_ARBITRATED: dict[int, str] = {
    19: "the result-generation mint: a fact write at the landing site, not a choice between painters",
    20: "phase_of: a derived name of the clip's state, not a paint/refuse verdict",
    21: "reachable(): a reach reading whose number is an input to the seek and pane tables",
    22: "pictured(): an existence reading that feeds the phase, not a gate on a picture",
    23: "the loan guards: whether to write an ask, not which painter answers it",
    24: "the loan close: the lifetime of an ask the page owns, not a refusal",
    25: "the display loan's back-off: a retry schedule, not a decision about a picture",
    26: "the poster fallback: a producer's local decode, not a verdict on an offered picture",
    27: "the pair commit valve: a second half's timing, not the pane's painter",
    28: "producer dropped telemetry: a log dedupe policy, not a verdict",
    29: "the sink's held-picture reconciliation: cache invalidation, not a paint decision",
    30: "the telemetry level gate: cadence of a line, not a decision that can empty the pane",
}
