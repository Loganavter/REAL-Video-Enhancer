"""Typed records and a loss-free parser for recorded preview telemetry sessions.

A session is the text from one ``# preview telemetry session`` header up to the
next one. Every non-header line is either extracted into a typed record or kept
verbatim in :attr:`Session.unknown` - there is no third, silent outcome.

Field extraction mirrors ``src.preview.transport.telemetry.parse``: ``shlex``
keeps a quoted value whole and ``_event`` is the space-joined kind before the
first ``key=value`` token. Values stay strings, exactly as written.

``lineno`` is 1-based WITHIN the session text; the header, when present, is
line 1. The two extra record lists (``scrubs``, ``causes``) and the extra
``path`` field on a clear are appended after the ten documented constructor
arguments, so existing positional callers keep working.

The two harness readers name their fields as follows (and this parser agrees):

* ``harness/scripts/live_matrix.sh`` reads ``route``, ``press``, ``paints``,
  ``result_t``/``original_t``, ``frame=``, ``generation``, ``pair_off``;
* ``harness/scripts/seek_profile.py`` joins on ``press`` + ``generation`` and
  reads ``route``, ``target_s``, ``turnaround_ms``, ``ts``.

Nothing here rounds, coerces or renames a value: a reader that wants a float
can convert one, but the fixture keeps the log's own spelling.
"""

from __future__ import annotations

import re
import shlex
from dataclasses import dataclass, field

HEADER_PREFIX = "# preview telemetry session"

#: `preview unprocessed -> shown (not_ready=1, picture=0, ..., says=...)`.
#: The first parenthesised group can be a free-text note ("first pass").
_PLATE = re.compile(r"^preview unprocessed -> (shown|hidden)\b(.*)$")
_GROUP = re.compile(r"\(([^()]*)\)")
_PID = re.compile(r"/(?:image_display|seek_state|status_state)(\d+)")


@dataclass(frozen=True)
class Record:
    """One extracted line. ``fields`` is the raw ``key=value`` map, strings only."""

    lineno: int
    fields: dict[str, str]

    @property
    def kind(self) -> str:
        """The line's event kind (``fields['_event']``), e.g. ``seek press``."""
        return self.fields.get("_event", "")


@dataclass(frozen=True)
class Press(Record):
    """``preview: seek press`` - a gesture and the moment it pointed at."""


@dataclass(frozen=True)
class Decide(Record):
    """``preview: seek decide`` - the route, answerability and target the log claims."""


@dataclass(frozen=True)
class Scrub(Record):
    """``preview: seek scrub`` - a scrub-step record, kept apart from presses."""


@dataclass(frozen=True)
class Refusal(Record):
    """``preview: seek refused`` - a press the route declined."""


@dataclass(frozen=True)
class Arrival(Record):
    """``preview: engine event what=FrameArrived`` - a picture reaching the pane."""


@dataclass(frozen=True)
class Cause(Record):
    """``sink drop`` / ``source decision`` / ``producer dropped`` - a named reason."""


@dataclass(frozen=True)
class Clear(Record):
    """``frame cleared`` or an ``engine event`` whose ``what`` is Cleared/SourcePreview."""

    @property
    def cause(self) -> str:
        """Which of the three clear families this is."""
        what = self.fields.get("what")
        if what in ("Cleared", "SourcePreview"):
            return what
        return self.kind  # "frame cleared"


@dataclass(frozen=True)
class Snapshot(Record):
    """``preview: snapshot`` - the per-second state line, ``kind=`` at its front."""


@dataclass(frozen=True)
class Plate(Record):
    """``preview unprocessed -> shown|hidden`` from the app's ``log.txt``."""


@dataclass(frozen=True)
class Video(Record):
    """``preview: video run=...`` from the app's ``log.txt``, when present."""


@dataclass(frozen=True)
class Session:
    """One recorded session. Every list preserves file order and original line numbers."""

    header: str
    presses: list[Press]
    decides: list[Decide]
    arrivals: list[Arrival]
    refusals: list[Refusal]
    clears: list[Clear]
    snapshots: list[Snapshot]
    plate: list[Plate]
    video: list[Video]
    unknown: list[str]
    # Optional additions after the ten documented arguments (default empty):
    scrubs: list[Scrub] = field(default_factory=list)
    causes: list[Cause] = field(default_factory=list)

    @property
    def pid(self) -> str | None:
        """The process id from the header, used to join the app log to this session."""
        match = re.search(r"\bpid=(\d+)", self.header)
        return match.group(1) if match else None

    @property
    def unknown_count(self) -> int:
        """Lines that matched no record family - a parser that drops a line lies."""
        return len(self.unknown)


def parse_fields(line: str) -> dict[str, str]:
    """The field map for ONE ``preview:`` line, mirroring ``telemetry.parse``.

    An unbalanced quote (a truncated last line) is a malformed record, not a
    crash: it answers ``{}`` so the caller can keep the raw line in ``unknown``.
    """
    text = line.strip()
    if not text.startswith("preview: "):
        return {}
    try:
        tokens = shlex.split(text[len("preview: "):])
    except ValueError:
        return {}
    first = next((index for index, token in enumerate(tokens) if "=" in token), len(tokens))
    fields: dict[str, str] = {"_event": " ".join(tokens[:first])}
    for token in tokens[first:]:
        key, _, value = token.partition("=")
        fields[key] = value
    return fields


def _parse_plate(line: str) -> dict[str, str]:
    """Fields for an app-log ``preview unprocessed ->`` line (not a ``preview:`` line).

    The parenthesised ``key=value`` pairs become fields directly; a group with
    no ``=`` is a free-text note, kept as ``note`` instead of discarded.
    """
    match = _PLATE.match(line.strip())
    if match is None:
        return {}
    fields: dict[str, str] = {"_event": "preview unprocessed", "state": match.group(1)}
    for group in _GROUP.findall(match.group(2)):
        if "=" not in group:
            note = group.strip()
            if note:
                fields["note"] = note
            continue
        for part in group.split(","):
            key, sep, value = part.strip().partition("=")
            if sep:
                fields[key.strip()] = value.strip()
    return fields


def parse_session(text: str) -> Session:
    """Parse one session's text (header optional) into typed records plus ``unknown``.

    Classification is by the ``_event``/``what`` names the writer uses, never by
    a substring of the whole line: a literal ``what=FrameArrived`` in a free-text
    reason must not be mistaken for an arrival.
    """
    lines = text.splitlines()
    header = lines[0] if lines and lines[0].startswith(HEADER_PREFIX) else ""
    presses: list[Press] = []
    decides: list[Decide] = []
    scrubs: list[Scrub] = []
    refusals: list[Refusal] = []
    arrivals: list[Arrival] = []
    causes: list[Cause] = []
    clears: list[Clear] = []
    snapshots: list[Snapshot] = []
    plate: list[Plate] = []
    video: list[Video] = []
    unknown: list[str] = []

    for lineno, raw in enumerate(lines, 1):
        if raw.startswith(HEADER_PREFIX):
            continue                       # session metadata, not a record
        fields = parse_fields(raw)
        if not fields:
            fields = _parse_plate(raw)
            if fields:
                plate.append(Plate(lineno, fields))
                continue
            unknown.append(raw)
            continue

        kind = fields.get("_event", "")
        what = fields.get("what", "")
        if kind == "seek press":
            presses.append(Press(lineno, fields))
        elif kind == "seek decide":
            decides.append(Decide(lineno, fields))
        elif kind == "seek scrub":
            scrubs.append(Scrub(lineno, fields))
        elif kind == "seek refused":
            refusals.append(Refusal(lineno, fields))
        elif kind == "engine event" and what == "FrameArrived":
            arrivals.append(Arrival(lineno, fields))
        elif kind in ("sink drop", "source decision", "producer dropped"):
            causes.append(Cause(lineno, fields))
        elif kind == "frame cleared" or (kind == "engine event" and what in ("Cleared", "SourcePreview")):
            clears.append(Clear(lineno, fields))
        elif kind == "snapshot":
            snapshots.append(Snapshot(lineno, fields))
        elif kind == "video":
            video.append(Video(lineno, fields))
        else:
            unknown.append(raw)

    return Session(header, presses, decides, arrivals, refusals, clears, snapshots,
                   plate, video, unknown, scrubs, causes)


def parse_text(text: str) -> list[Session]:
    """Split on session headers and parse each part; a headerless file is one session."""
    lines = text.splitlines()
    starts = [index for index, line in enumerate(lines) if line.startswith(HEADER_PREFIX)]
    if not starts:
        return [parse_session(text)]
    if starts[0] != 0:                     # a preamble before the first header is its own session
        starts = [0] + starts
    return [parse_session("\n".join(lines[start:end]))
            for start, end in zip(starts, starts[1:] + [len(lines)])]


def parse_file(path: str) -> list[Session]:
    """Parse a whole log file into sessions in file order."""
    with open(path, encoding="utf-8", errors="replace") as handle:
        return parse_text(handle.read())


def app_log_pid(text: str) -> str | None:
    """The app process id named by a ``display:/seek_state...`` line of ``log.txt``.

    The app log has no session header; this is the join key back to the preview
    log, whose header carries ``pid=``. ``None`` means no such line was found.
    """
    match = _PID.search(text)
    return match.group(1) if match else None


def press_facts(session: Session) -> list[dict]:
    """One row per press: the log's own route, answerability and target from its decide.

    The join is by the ``press`` counter the writer stamped on both lines, not
    by list position (a superseded press can leave decides without a press).
    """
    decides: dict[str, list[Decide]] = {}
    for decide in session.decides:
        decides.setdefault(decide.fields.get("press", ""), []).append(decide)
    rows = []
    for index, press in enumerate(session.presses, 1):
        number = press.fields.get("press", str(index))
        decide = (decides.get(number) or [None])[0]
        rows.append({
            "lineno": press.lineno,
            "press": number,
            "target_s": press.fields.get("target_s"),
            "route": decide.fields.get("route") if decide else None,
            "answerable": decide.fields.get("answerable") if decide else None,
            "decide_target_s": decide.fields.get("target_s") if decide else None,
        })
    return rows


def clear_facts(session: Session) -> list[dict]:
    """One row per clear: did a line name a cause, and did a picture arrive after?

    The CAUSE window is the lines from the previous clear up to this clear: a
    ``source decision``/``sink drop``/``producer dropped`` with a ``why`` there
    names the reason. The ARRIVAL window runs from this clear to the next one.
    Both windows are half-open at the far end, so two clears cannot share a fact.
    """
    rows = []
    boundaries = [0] + [clear.lineno for clear in session.clears]
    for index, clear in enumerate(session.clears):
        lower, upper = boundaries[index], boundaries[index + 1]
        named = [cause.fields.get("why") for cause in session.causes
                 if lower < cause.lineno <= upper and cause.fields.get("why")
                 and cause.fields.get("why") != "-"]
        following = [arrival for arrival in session.arrivals
                     if clear.lineno < arrival.lineno <= upper]
        rows.append({
            "lineno": clear.lineno,
            "kind": clear.cause,
            "cause": named[-1] if named else None,
            "arrival_followed": bool(following),
            "arrivals_after": len(following),
        })
    return rows


def counts(session: Session) -> dict[str, int]:
    """The record-family census used by the frozen baseline files."""
    return {
        "press": len(session.presses),
        "decide": len(session.decides),
        "scrub": len(session.scrubs),
        "refusal": len(session.refusals),
        "arrival": len(session.arrivals),
        "cause": len(session.causes),
        "clear": len(session.clears),
        "snapshot": len(session.snapshots),
        "plate": len(session.plate),
        "video": len(session.video),
        "unknown": session.unknown_count,
    }
