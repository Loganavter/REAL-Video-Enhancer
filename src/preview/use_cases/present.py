"""Presentation: hand the pane the compare's source half for the moment the pane ITSELF shows.

Owns, and is the only path for: taking the pane's own moment (`shown_moment()`), asking the register for the picture of
that moment (a bounded lookup), and handing the answer to the pane (`set_source`, or the legacy `set_original` for a
double that predates the register API). A moment with no picture is handed over as `None` - a gap is the honest answer,
a neighbour's picture is not.

`paint_pair` is the same path under the name the paint routes look up when a result has just been painted, so both
halves change in one repaint.

`paint_publication_pair` is the OTHER half of plan P4b: when the renderer sends one picture that already carries its
original (the display block's `DISPLAY_FLAG_HAS_ORIGINAL`), the pane's source half comes from THAT publication and the
register/decoder are not asked for it at all. The decision rules are the same ones `sync_compare_source` applies - the
pane's own moment, a gap instead of a neighbour, no source half at all while the poster (a fallback picture, not a
frame whose original exists) is what the pane shows.

May not touch: the view mode, the choice of a picture, a queue, a decoder, the register's contents, or any other state
on the tab. There is deliberately no mode/picture/queue branch in here - each of those was a place where a flag could
disagree with what the pane actually held, which is the whole defect class this wave removes. No widget is constructed
and no signal is connected: the tab keeps its wiring and its state.

Reads from the tab: `page_handles.proc.previewLabel`, `_source_register`, `_result_generation`,
`_compare_playhead()`, `_source_tolerance()`, `_preview_playhead` (the fallback when `_compare_playhead` raises),
`sink_source()` (the poster question: what did the one presenter paint, through `PreviewHost.sink_source`).
"""

from __future__ import annotations

from ..source_register import SourcePicture

__all__ = ["paint_pair", "paint_publication_pair", "sync_compare_source"]


def sync_compare_source(tab, *, paint: bool = False) -> None:
    """Hand the pane the register's picture FOR THE MOMENT IT IS SHOWING, or nothing.

    The only presentation path for the compare's source half. `shown_moment()` is the result's own moment (the
    pane's state, not a tab clock), `picture_for` is a BOUNDED match, and `set_source` is the pane's only source API.
    A moment with no picture is handed over as `None`: a gap is the honest answer, a neighbour's picture is not.
    There is deliberately no mode/picture/queue branch here - each of those was a place where a flag could disagree
    with what the pane actually held, which is the whole defect class this wave removes.
    """
    pane = getattr(getattr(getattr(tab, "page_handles", None), "proc", None), "previewLabel", None)
    if pane is None:
        return
    if _result_is_a_fallback(tab):
        # The POSTER is a fallback picture, not a frame whose original exists: it was decoded from frame 0 of the
        # compare's OWN source file, so handing the pane that file's 0 s picture would draw the poster beside itself
        # (the former strict xfail, plan P4b). No source half is offered at all while the poster is what the pane shows.
        return
    # Tell the pair writer whether the source side is alive, on EVERY sync (a paint and an arrival both come through
    # here): while it is, the hard limit holds rather than painting the result alone - at the start of a render the
    # decoder is still walking to the playhead and the valve used to expire first (user's log 2026-11-27: three
    # `pair stale ... waited_s=1.50` in the first five seconds of media).
    note_alive = getattr(pane, "note_source_alive", None)
    if callable(note_alive):
        try:
            import time as _time

            now = _time.monotonic()
            arrived = getattr(tab, "_source_last_arrival_mono", None)
            asked = getattr(tab, "_source_last_ask_mono", None)
            fresh_arrival = arrived is not None and (now - float(arrived)) < 2.0
            # An ASK without an arrival is a rewind in progress - the decoder is working, it is simply silent until the
            # walk reaches the target. Only while the register has produced something in the last five seconds, so a
            # decoder that is gone still lets the hard limit fire.
            asking = (asked is not None and (now - float(asked)) < 3.0
                      and arrived is not None and (now - float(arrived)) < 5.0)
            # Neither stamp yet: the switch has just OPENED the decoder (a 1440p open costs a few hundred ms) and not a
            # single ask has gone out. That is not a dead source - it is a source that has not been asked yet - so the
            # hard limit waits for the first ask instead of painting the result alone in the meantime (measured
            # 2026-11-27: `pair stale ... moment=2.000/2.125/3.500 generation=1`, all before the first arrival).
            opening = (arrived is None and asked is None
                       and getattr(tab, "_source_decoder", None) is not None)
            note_alive(fresh_arrival or asking or opening)
        except Exception:
            pass
    moment_of = getattr(pane, "shown_moment", None)
    moment = None
    if callable(moment_of):
        try:
            moment = moment_of()
        except Exception:
            moment = None
    if moment is None:
        # An unnamed result (a queue item, a compare opened before the first frame) still has a playhead; the
        # register can answer for it, so the source half is not forced to wait for a result that does not exist.
        try:
            moment = float(tab._compare_playhead())
        except Exception:
            moment = float(getattr(tab, "_preview_playhead", 0.0) or 0.0)
    register = getattr(tab, "_source_register", None)
    generation = int(getattr(tab, "_result_generation", 0))
    tolerance = tab._source_tolerance()
    snapshot = None
    if register is not None:
        snapshot = register.picture_for(moment, tolerance, generation=generation)
        if snapshot is None:
            # A finished-file hand-over mints a generation and empties the register while the PICTURE on the pane
            # does not change. Offering a gap over the pair already on screen blanks its left half for one frame
            # (2026-12-21: `source decision why=gap pane_moment=30.989292 pane_gen=9` before the new frame arrived).
            # Retain the pane's own source at that exact moment; a neighbour or a cleared pane is still refused.
            snapshot = _retained_source(pane, moment, tolerance, generation)
        if snapshot is None and paint:
            # WHICH filter refused it, at level 1 - and ONLY for a PAINT, once per PAINTED RESULT. This function is also
            # called from the source-feed offer path (`_sync_compare_source`), so logging every miss made the counter
            # measure the fill's questions rather than the picture: one window had 1020 gap lines for 3 genuinely missing
            # painted moments (measured 2026-11-27). `paint=True` comes from `paint_pair`, the one path where a result has
            # just been painted and the pane needs its other half NOW - and that path runs more than once per painted
            # result (the pane's own repaint and the decoder's arrival both reach it), so the moment is deduped: one
            # line per result, not per call. The set lives on the tab and is dropped when the result generation moves,
            # because a new generation is a new picture and its miss is news again.
            why = getattr(register, "last_refusal", None)
            if why and _first_gap_for(tab, why):
                try:
                    from ..transport import telemetry

                    if telemetry.level() >= 1:
                        telemetry.event("compare gap", **{k: v for k, v in why.items() if v is not None})
                except Exception:
                    pass
    _note_ask(tab, pane, moment, moment_was_named=callable(moment_of), snapshot=snapshot,
              generation=generation)
    setter = getattr(pane, "set_source", None)
    if callable(setter):
        setter(snapshot)
        return
    # A pane from before the register API (an old harness double): one compatibility call, through the same moment
    # check the pane's `set_source` applies.
    legacy = getattr(pane, "set_original", None)
    if callable(legacy):
        if snapshot is None:
            legacy(None)
        else:
            legacy(snapshot.picture, media_time=snapshot.moment)


def _retained_source(pane, moment, tolerance, generation: int):
    """The source half the pane is ALREADY showing for `moment`, or None.

    A file hand-over mints a new result generation and empties the register while the picture on the pane - and
    the source paired with it - does not change. The next sync then has no register answer and offers a gap over a
    complete pair: the left half disappears for one frame and comes back when the decoder's new-generation frame
    arrives (owner capture 2026-12-21, `source decision why=gap pane_moment=30.989292 pane_gen=9` followed by
    `source delivered pts=30.989`). That one frame is the report.

    The pane's own source at the EXACT moment it shows is the one picture that cannot be a neighbour, so it is the
    only half allowed to bridge the mint. It carries the generation of the picture on screen, not the tab's new
    one - the pane's `set_source` gate requires that identity and would clear the half on a mismatch. The same
    bounds as a fresh offer apply: a cleared pane, an unnamed moment and a different moment all answer None, so
    a stale source is never promoted into the new generation (PREVIEWER_RULES §3/§4). A real register answer from
    the new generation always wins over this fallback.
    """
    if moment is None:
        return None
    try:
        pair = getattr(pane, "_pair", None)
        if pair is not None and bool(getattr(pair, "cleared", False)):
            return None
        original = getattr(pane, "_original", None)
        original_moment = getattr(pane, "_original_time", None)
        if original is None or original_moment is None:
            return None
        if abs(float(original_moment) - float(moment)) > float(tolerance) + 1e-9:
            return None
        # The generation of the PICTURE on screen: the source half belongs to that pair, not to the tab's newer
        # generation. `set_source` checks the snapshot against `_painted_generation`, so stamping it with the
        # tab's number would be refused as a stranger and would clear the half we are trying to keep.
        painted = getattr(pane, "_painted_generation", None)
        if painted is None or int(painted) == int(generation):
            # No mint happened (a plain register clear): an ordinary gap must still clear the half - the
            # single-mode test pins that a `clear()` is a gap, not a retention. The hand-over's signature is
            # exactly `pane_gen=9` against the ask's `generation=12`: the tab moved, the picture did not.
            return None
        held_generation = int(painted)
    except (TypeError, ValueError):
        return None
    if (hasattr(original, "strides") and hasattr(original, "format")
            and not hasattr(original, "isNull")):
        # A frame snapshot's `_original` is the PreviewFrame itself; retain it as the same spelling so the renderer's
        # source half keeps its format/planes across the hand-over instead of being coerced to a QImage.
        return SourcePicture(moment=float(moment), picture=None, origin="retained",
                             generation=int(held_generation), frame=original)
    return SourcePicture(moment=float(moment), picture=original, origin="retained",
                         generation=int(held_generation))


def _note_ask(tab, pane, moment, *, moment_was_named: bool, snapshot, generation: int) -> None:
    """ONE line per painted (moment, generation, mode): what the register was asked for, what it held, which branch.

    The three values that decide whether a flash can paint at all, and the only ones that separate "the arrival is
    late" from "the pane and the source name the SAME picture differently": a gap whose held newest is a couple of
    frames behind the wanted moment is a clock disagreement, not a slow decoder (user's live capture, 2026-12-02:
    `asked 0.083s` answered by a `0.000s idx=0` arrival -> gap, and the pane never painted the source).

    Level 2 only, and deduped like the gap line: this function runs on every arrival and every painted result, so an
    undeduped line would measure the call rate instead of the decision.
    """
    try:
        from ..transport import telemetry

        if telemetry.level() < 2:
            return
    except Exception:
        return
    mode = None
    pair = getattr(pane, "_pair", None)
    if pair is not None:
        mode = getattr(pair, "_mode", None)
    if mode is None:
        mode_of = getattr(pane, "view_mode", None)
        if callable(mode_of):
            try:
                mode = mode_of()
            except Exception:
                mode = None
    key = (int(generation), None if moment is None else round(float(moment), 3), str(mode))
    seen = getattr(tab, "_compare_ask_seen", None)
    if not isinstance(seen, set):
        seen = set()
        tab._compare_ask_seen = seen
    if key in seen:
        return
    seen.add(key)
    if len(seen) > 4096:
        seen.clear()
        seen.add(key)
    register = getattr(tab, "_source_register", None)
    held = None
    if register is not None:
        try:
            held = register.newest_moment(generation=int(generation))
        except Exception:
            held = None
    try:
        telemetry.event(
            "compare source ask",
            wanted="-" if moment is None else f"{float(moment):.3f}",
            named=int(bool(moment_was_named)),
            held="-" if held is None else f"{float(held):.3f}",
            answer=("none" if snapshot is None
                    else f"{float(snapshot.moment):.3f}/{getattr(snapshot, 'origin', '?')}"),
            mode=str(mode),
            generation=int(generation),
        )
    except Exception:
        pass


def _first_gap_for(tab, why: dict) -> bool:
    """True the first time THIS painted moment is reported missing; False for its repeats.

    A gap is a property of a picture, not of a call: `paint_pair` runs for the pane's repaint and again when the
    decoder lands, so an undeduped counter reports the same missing moment several times and the number stops meaning
    "how many painted moments had no source". The key is the moment plus the generation it was wanted in; the set is
    capped so a long job cannot grow it without bound.
    """
    try:
        key = (int(why.get("wanted_generation") or 0), float(why.get("wanted")))
    except Exception:
        return True
    seen = getattr(tab, "_compare_gap_seen", None)
    generation = key[0]
    if not isinstance(seen, set) or getattr(tab, "_compare_gap_generation", None) != generation:
        seen = set()
        tab._compare_gap_seen = seen
        tab._compare_gap_generation = generation
    if key in seen:
        return False
    seen.add(key)
    if len(seen) > 8192:
        seen.clear()
        seen.add(key)
    return True


def paint_pair(tab, playhead: float | None = None) -> None:
    """One entry point for "the result has just been painted; give it its other half in the same repaint".

    A minimal host (a harness that builds the tab without `__init__`) reaches the paint paths with nothing to pair,
    which is why the call sites look it up instead of calling it. The presentation rule itself is the pane's: the
    frame it now shows, the register's bounded answer, `set_source`. A caller that wants to force one moment can
    still name it, but the moment is only ever used to READ the register - never to assert a picture exists.
    """
    # The same one path as `sync_compare_source`, without the delegator hop: the tab's `_source_paint_pair` exists to
    # BE this call, so it calls the module directly rather than looping through its own `_sync_compare_source`.
    # `paint=True`: this call happens because a result was just painted, so a miss here is a gap on screen.
    sync_compare_source(tab, paint=True)


def paint_publication_pair(tab, pane, moment, picture, *, index: int | None = None) -> bool:
    """Paint the pane's source half from the SAME publication that carried the result; True when it owned the half.

    Plan P4b: the display block sends the result and the input frame it was composited from in one slot, so in a
    compare mode the left half is not a second decode - the two halves cannot name different moments because they
    never travelled separately. The rules are the pane's own, unchanged:

    * the snapshot names THE RESULT'S moment (the pane's clock) and the page's current generation, so `set_source`'s
      identity guards still decide whether it is painted;
    * **a pair is atomic**: when the publication's moment is not the moment the pane shows (the result was refused as
      older, or a generation arrived late), the result stays and the source half becomes a GAP - never the mismatched
      original, which would put a neighbour's picture beside this moment;
    * the POSTER never pairs: it is a fallback picture, not a frame whose original exists (`sync_compare_source`
      refuses the source half outright while the sink holds it).

    Returns True when this publication owned the source half - a pair painted, or the gap that replaced one - so the
    caller does NOT offer the register, does NOT ask the decoder for this picture, and does not let `paint_pair`
    re-present the same moment from the register. False means "not the pair's case" (a pane from before
    `set_source`, `single` where the LMB flash keeps its own ask, no moment): the caller keeps today's path exactly.
    """
    if pane is None or picture is None or moment is None:
        return False
    setter = getattr(pane, "set_source", None)
    if not callable(setter):
        return False                    # an old harness double: the register/decoder path is its own
    if not _comparing(pane):
        # `single` is the LMB flash: a flash may ask for a moment the renderer has not produced, so it is not this
        # publication's case - the decoder ask stays exactly as it was.
        return False
    if _result_is_a_fallback(tab):
        # The publication never became the pane's result (the sink refused it) and what the pane shows is the poster:
        # a fallback picture pairs with nothing, and its moment is not worth a decode either.
        return True
    result_moment = None
    moment_of = getattr(pane, "shown_moment", None)
    if callable(moment_of):
        try:
            result_moment = moment_of()
        except Exception:
            result_moment = None
    tolerance = _source_half_frame_s(tab, pane)
    if tolerance is None:
        return False                    # a pane that names no cadence: today's path, unchanged
    if result_moment is None or abs(float(moment) - float(result_moment)) > tolerance + 1e-9:
        _log_pair_gap(tab, moment, index, result_moment)
        setter(None)                    # the RESULT and a GAP, never the mismatched original
        return True
    setter(SourcePicture(moment=float(result_moment), picture=picture, origin="publication",
                         generation=int(getattr(tab, "_result_generation", 0))))
    return True


def _comparing(pane) -> bool:
    """Whether the pane is in a compare mode at all (`sbs`/`split`); the pane's own answer, never a tab flag."""
    mode_of = getattr(pane, "view_mode", None)
    if not callable(mode_of):
        return False
    try:
        return mode_of() in ("sbs", "split")
    except Exception:
        return False


def _source_half_frame_s(tab, pane):
    """The pane's half-frame identity bound, or None when it cannot answer (a pane from before the cadence)."""
    tolerance_of = getattr(pane, "source_half_frame_s", None)
    if callable(tolerance_of):
        try:
            return float(tolerance_of())
        except Exception:
            pass
    fallback = getattr(tab, "_source_tolerance", None)
    if callable(fallback):
        try:
            return float(fallback())
        except Exception:
            pass
    return None


def _result_is_a_fallback(tab) -> bool:
    """Whether the picture on the pane is the sink's POSTER (a fallback, not a frame with an original of its own).

    Asked of the ONE presenter that painted it (`PreviewSink.current_source`), never of a page field: the sink is the
    only writer of "what is on the pane", so a flag beside it could disagree with the picture. Read through the host's
    declared surface (`PreviewHost.sink_source`, phase 5b-6); a hand-built owner without it falls back to its field.
    """
    reader = getattr(tab, "sink_source", None)
    if callable(reader):
        try:
            source = reader()
        except Exception:
            return False
    else:
        sink = getattr(tab, "_sink", None)
        current_of = getattr(sink, "current_source", None)
        if not callable(current_of):
            return False
        try:
            source = current_of()
        except Exception:
            return False
    from ..sink import POSTER

    return str(source or "") == POSTER


def _log_pair_gap(tab, moment, index, result_moment) -> None:
    """ONE `source decision why=pair` line per CHANGE, at level 1: why this publication's original was not painted.

    The pane's own `source decision` line reports the verdicts of a picture it was OFFERED; this one reports the
    picture the presentation REFUSED to offer at all (a pair whose halves name different moments), which otherwise
    leaves the left half blank with nothing in the log to explain it.
    """
    try:
        from ..transport import telemetry

        if telemetry.level() < 1:
            return
    except Exception:
        return
    key = (None if moment is None else round(float(moment), 3),
           None if index is None else int(index),
           None if result_moment is None else round(float(result_moment), 3))
    if key == getattr(tab, "_pair_gap_seen", None):
        return
    tab._pair_gap_seen = key
    try:
        telemetry.event(
            "source decision",
            why="pair",
            moment="-" if moment is None else f"{float(moment):.3f}",
            original_index="-" if index is None else int(index),
            result_moment="-" if result_moment is None else f"{float(result_moment):.3f}",
        )
    except Exception:
        pass

