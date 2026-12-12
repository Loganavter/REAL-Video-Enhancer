"""The previewer engine is one table: `step(state, event)` -> (state, effects), and no Qt anywhere in the way.

Why this file exists. `src/preview/engine.py` is the page's picture-admission decision as one pure function: a frozen
state, one frozen event per real thing that happens, and the effects a caller must perform. The point of the module is that its rules can be READ as a table, so this file is the table -
every rule of the module docstring is a row here, and the two invariants that a row cannot express (`serial` never
decreases; `moment` moves only on an admitted frame or an explicit clear) are swept over every event the engine knows.

No Qt, no page, no window: the state is built by hand, the events are dataclasses, and the effects are compared by
their `kind` string - the same string the shadow's `preview-log.txt` line will carry, so a new effect cannot hide from
the log by having no name.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from src.preview.engine import (
    AskLoan,
    Clear,
    Cleared,
    DisplayAttached,
    EngineState,
    FrameArrived,
    FrameShown,
    JobFinished,
    JobStarted,
    LoanAsked,
    LoanClosed,
    OwnerNamed,
    PauseToggled,
    Press,
    Progressed,
    SerialMinted,
    SetPaused,
    SetSerial,
    SetSource,
    Source,
    SourceOpened,
    SourcePreview,
    TabChanged,
    TailChanged,
    Wanted,
    step,
)
from src.preview.state import PreviewBackendKind

_ROOT = Path(__file__).resolve().parents[2]

#: A preview whose tail is painting and the transport is playing: the ordinary streamed frame.
PLAYING_TAIL = EngineState(source=Source.TAIL, serial=7, paused=False, has_picture=True, moment=1.5,
                           picture_serial=7)
#: The same pane held (`_preview_paused`), with no ask outstanding: it may paint nothing.
HELD_TAIL = replace(PLAYING_TAIL, paused=True)
#: The held pane that asked the block for exactly one frame (`b3e4b7b1`).
LOANED_TAIL = replace(HELD_TAIL, loan_pending=True, loan_source=Source.TAIL)
#: An export whose display block paints it (`FEED`), playing.
PLAYING_FEED = EngineState(source=Source.FEED, serial=4, paused=False, has_picture=True, moment=2.0,
                           picture_serial=4)
#: The same feed held (an export's pane after the start hold), with no ask outstanding.
HELD_FEED = replace(PLAYING_FEED, paused=True)
#: A finished preview file held on a picture: the hand-over's destination.
HELD_FILE = EngineState(source=Source.FILE, serial=4, paused=True, has_picture=True, moment=4.25,
                        picture_serial=4)
#: The Render Queue tab showing one of its own items over that finished file (`f17cbfff`).
QUEUE_OVER_FILE = replace(HELD_FILE, source=Source.QUEUE, covered=Source.FILE)
#: Nothing has happened yet.
EMPTY = EngineState()

#: A state built from every field at once, for the sweeps: a picture that a careless transition could move.
CATALOGUE_STATE = EngineState(source=Source.TAIL, serial=9, paused=False, loan_pending=False,
                              has_picture=True, moment=3.75, picture_serial=9, covered=Source.FILE)

#: Every event the engine knows, one of each, with the fields set. The sweeps run all of them.
EVERY_EVENT = (
    JobStarted(preview=True, display_attached=True, rendering=True),
    JobStarted(preview=False, display_attached=True, rendering=True),
    FrameArrived(source=Source.TAIL, serial=9, moment=5.0),
    FrameArrived(source=Source.FEED, serial=9, moment=5.0),
    FrameArrived(source=Source.FEED, serial=9, moment=5.0, seek_answer=4),
    FrameArrived(source=Source.TAIL, serial=8, moment=5.0),
    Press(serial=9, target_s=5.0, served=True),
    Press(serial=9, target_s=5.0, served=True, seek=7),
    Press(serial=9, target_s=5.0, served=False),
    PauseToggled(paused=True),
    PauseToggled(paused=False),
    TabChanged(queue_shows_item=True),
    TabChanged(queue_shows_item=True, queue_empty=True),
    TabChanged(queue_shows_item=False),
    JobFinished(readable=True, completed=True),
    JobFinished(readable=True, completed=False),
    JobFinished(readable=False),
    Cleared(),
    SerialMinted(serial=12),
    SerialMinted(serial=3),
    SourceOpened(Source.FILE),
    SourceOpened(Source.QUEUE),
    LoanAsked(Source.FEED, 9, 2.0, 5, 0.02),
    Progressed(produced=1.0, duration=9.0, reach=4.0, playhead=1.0, fps=24.0, showable=True, failed=False),
    TailChanged(available=True),
    TailChanged(available=False),
)


# --- the rules, as rows -----------------------------------------------------------------------------------

# (name, state, event, expected fields, expected effect kinds, refused)
TABLE = (
    (
        "rule 1: a frame of the minted serial and the painting source is admitted",
        PLAYING_TAIL, FrameArrived(source=Source.TAIL, serial=7, moment=2.5),
        dict(source=Source.TAIL, serial=7, paused=False, has_picture=True, moment=2.5, loan_pending=False),
        (), False,
    ),
    (
        "rule 1: a frame of an OLD serial is refused, and the picture stays where it stood",
        PLAYING_TAIL, FrameArrived(source=Source.TAIL, serial=6, moment=9.0),
        dict(source=Source.TAIL, serial=7, moment=1.5), (), True,
    ),
    (
        "rule 1: a frame of a NEWER serial is refused too - only the mint admits",
        PLAYING_TAIL, FrameArrived(source=Source.TAIL, serial=8, moment=9.0),
        dict(serial=7, moment=1.5), (), True,
    ),
    (
        "rule 1: a frame from another source under the right serial is refused (the two painters)",
        PLAYING_TAIL, FrameArrived(source=Source.FEED, serial=7, moment=9.0),
        dict(source=Source.TAIL, moment=1.5), (), True,
    ),
    (
        "rule 1: a frame of a source that may not paint at all is refused",
        EMPTY, FrameArrived(source=Source.FILE, serial=0, moment=1.0),
        dict(source=Source.NONE, has_picture=False, moment=None), (), True,
    ),
    (
        "rule 3: a held pane refuses a streamed FEED frame and keeps the loan pending",
        replace(HELD_TAIL, source=Source.FEED), FrameArrived(source=Source.FEED, serial=7, moment=2.5),
        dict(paused=True, loan_pending=False, moment=1.5), (), True,
    ),
    (
        "rule 3: a held pane admits the frame it asked for and closes the loan",
        LOANED_TAIL, FrameArrived(source=Source.TAIL, serial=7, moment=2.5),
        dict(paused=True, loan_pending=False, has_picture=True, moment=2.5), (), False,
    ),
    (
        "rule 2: a served press mints the next serial and asks one frame of a held pane",
        HELD_TAIL, Press(serial=7, target_s=2.0, served=True),
        dict(serial=8, paused=True, loan_pending=True, moment=1.5), ("set_serial", "ask_loan"), False,
    ),
    (
        "rule 2: a served press into a PLAYING pane mints and asks nothing (the stream answers it)",
        PLAYING_FEED, Press(serial=4, target_s=2.5, served=True),
        dict(serial=5, paused=False, loan_pending=False, moment=2.0), ("set_serial",), False,
    ),
    (
        "rule 2: a refused press mints nothing and clears no loan",
        LOANED_TAIL, Press(serial=7, target_s=2.0, served=False),
        dict(serial=7, loan_pending=True, moment=1.5), (), True,
    ),
    (
        "a pause holds the transport and says so once",
        PLAYING_TAIL, PauseToggled(paused=True),
        dict(paused=True, moment=1.5), ("set_paused",), False,
    ),
    (
        "rule 3: a resume drops the loan - it only exists while held",
        LOANED_TAIL, PauseToggled(paused=False),
        dict(paused=False, loan_pending=False), ("set_paused",), False,
    ),
    (
        "a pause that changes nothing says nothing",
        HELD_TAIL, PauseToggled(paused=True),
        dict(paused=True), (), True,
    ),
    (
        "3f 3b: the page's `SerialMinted` is what moves the epoch - a start's ask is not a mint",
        replace(EMPTY, source=Source.TAIL, paused=True, loan_pending=True),
        SerialMinted(serial=6),
        dict(serial=6), (), False,
    ),
    (
        "the queue field FILLS after its tab was entered: the name holds and the emptiness clears",
        replace(HELD_FILE, source=Source.QUEUE, covered=Source.FILE, queue_empty=True),
        OwnerNamed(source=Source.QUEUE),
        dict(source=Source.QUEUE, queue_empty=False), ("set_source",), False,
    ),
    (
        "rule 4: the queue tab takes the pane, holds it and asks the item's one frame",
        HELD_FILE, TabChanged(queue_shows_item=True),
        dict(source=Source.QUEUE, covered=Source.FILE, paused=True, loan_pending=True, moment=4.25),
        ("set_source", "ask_loan"), False,
    ),
    (
        "rule 4: a tab switch never starts playback - the queue tab takes a PLAYING pane and holds it",
        PLAYING_FEED, TabChanged(queue_shows_item=True),
        dict(source=Source.QUEUE, covered=Source.FEED, paused=True), ("set_source", "set_paused", "ask_loan"), False,
    ),
    (
        "rule 4: the queue tab on an EMPTY field names the field and holds - and admits nothing (queue_empty)",
        HELD_FILE, TabChanged(queue_shows_item=True, queue_empty=True),
        dict(source=Source.QUEUE, queue_empty=True, covered=Source.FILE, paused=True, loan_pending=True),
        ("set_source", "ask_loan"), False,
    ),
    (
        "rule 5: a clear on an EMPTY queue field keeps the field's NAME (it has no picture, not no owner)",
        replace(HELD_FILE, source=Source.QUEUE, covered=Source.FILE, queue_empty=True), Cleared(),
        dict(source=Source.QUEUE, queue_empty=True, has_picture=False, moment=None, loan_pending=False),
        ("clear",), False,
    ),
    (
        "rule 4: leaving an EMPTY field clears the flag and hands the pane back like any other queue view",
        replace(HELD_FILE, source=Source.QUEUE, covered=Source.FILE, queue_empty=True),
        TabChanged(queue_shows_item=False),
        dict(source=Source.FILE, queue_empty=False, covered=Source.NONE, paused=True),
        ("set_source", "ask_loan"), False,
    ),
    (
        "rule 4: leaving the queue tab hands the pane back to the readable file, still held",
        QUEUE_OVER_FILE, TabChanged(queue_shows_item=False),
        dict(source=Source.FILE, covered=Source.NONE, paused=True, moment=4.25), ("set_source", "ask_loan"), False,
    ),
    (
        "rule 4: leaving restores the feed when a render feeds it (no file was ever readable)",
        replace(PLAYING_FEED, source=Source.QUEUE, covered=Source.FEED, paused=True),
        TabChanged(queue_shows_item=False),
        dict(source=Source.FEED, covered=Source.NONE, paused=True), ("set_source", "ask_loan"), False,
    ),
    (
        "rule 4: leaving with nothing covered stops owning the pane",
        replace(EMPTY, source=Source.QUEUE), TabChanged(queue_shows_item=False),
        dict(source=Source.NONE, covered=Source.NONE, paused=True), ("set_source", "ask_loan"), False,
    ),
    (
        "rule 6: a readable finish of a COMPLETED pass hands the pane to the file at the moment the picture stood",
        replace(PLAYING_TAIL, source=Source.TAIL, moment=4.0), JobFinished(readable=True, completed=True),
        dict(source=Source.FILE, paused=True, moment=4.0, loan_pending=True),
        ("set_source", "set_paused", "ask_loan"), False,
    ),
    (
        "rule 6: a readable finish of a pass that did NOT complete keeps the last state - the file is a partial one",
        PLAYING_TAIL, JobFinished(readable=True, completed=False),
        dict(source=Source.TAIL, paused=False, moment=1.5), (), True,
    ),
    (
        "rule 6: an unreadable finish keeps the last state - there is nothing to hand over to",
        PLAYING_TAIL, JobFinished(readable=False, completed=True),
        dict(source=Source.TAIL, paused=False, moment=1.5), (), True,
    ),
    (
        "rule 5: a clear empties the picture, the ask AND the painter (the sink's clear drops its source)",
        replace(HELD_FILE, loan_pending=True, loan_source=Source.FILE, loan_seek=3), Cleared(),
        dict(has_picture=False, moment=None, source=Source.NONE, serial=4, covered=Source.NONE,
             loan_pending=False, loan_source=Source.NONE, loan_seek=None, loan_target=None),
        ("clear",), False,
    ),
    (
        "rule 5: a clear on a PLAYING pane still names no painter: the next frame is refused until one is named",
        PLAYING_FEED, Cleared(),
        dict(has_picture=False, moment=None, source=Source.NONE, paused=False), ("clear",), False,
    ),
    (
        "a preview start names the block it HAS (the tail names itself when it is built, rule 8), holds, asks",
        EMPTY, JobStarted(preview=True, display_attached=True, rendering=True),
        dict(source=Source.FEED, serial=0, paused=True, loan_pending=True, has_picture=False, moment=None,
             feed=True),
        ("set_serial", "set_source", "ask_loan"), False,
    ),
    (
        "a preview start with no block has nobody to paint until the tail reports itself",
        EMPTY, JobStarted(preview=True, display_attached=False, rendering=True),
        dict(source=Source.NONE, serial=0, paused=True, feed=False),
        ("set_serial", "ask_loan"), False,
    ),
    (
        "rule 8: the tail that is built NAMES itself - the start could not",
        replace(EMPTY, source=Source.FEED, feed=True, serial=3, paused=True),
        TailChanged(available=True),
        dict(source=Source.TAIL), ("set_source",), False,
    ),
    (
        "rule 8: a tail that fails to build hands the pane back to the block this job has",
        replace(EMPTY, source=Source.TAIL, feed=True, serial=3, paused=True,
                loan_pending=True, loan_source=Source.TAIL),
        TailChanged(available=False),
        dict(source=Source.FEED, feed=True), ("set_source",), False,
    ),
    (
        "rule 8: a tail that was never named says nothing on a failure (the ordinary start-then-fail)",
        replace(EMPTY, source=Source.FEED, feed=True, serial=3, paused=True),
        TailChanged(available=False),
        dict(source=Source.FEED), (), True,
    ),
    (
        "an export start with a block names the feed and holds (the epoch moves when the page mints)",
        EMPTY, JobStarted(preview=False, display_attached=True, rendering=True),
        dict(source=Source.FEED, serial=0, paused=True), ("set_serial", "set_source", "ask_loan"), False,
    ),
    (
        "an export start with no block has nobody to paint (the pane keeps what it had)",
        EMPTY, JobStarted(preview=False, display_attached=False, rendering=True),
        dict(source=Source.NONE, serial=0, has_picture=False, moment=None), ("set_serial", "ask_loan"), False,
    ),
    (
        "a start of anything with nothing rendering is nobody",
        EMPTY, JobStarted(preview=True, display_attached=True, rendering=False),
        dict(source=Source.NONE, serial=0), ("set_serial", "ask_loan"), False,
    ),
    (
        "rule 7: a start does not move the picture - the old one stays and the new epoch refuses it",
        replace(PLAYING_TAIL, moment=6.5), JobStarted(preview=True, display_attached=True, rendering=True),
        dict(source=Source.FEED, serial=7, paused=True, has_picture=True, moment=6.5),
        ("set_serial", "set_source", "set_paused", "ask_loan"), False,
    ),
    (
        "rule 4 + a start under the queue tab: only what the queue covers changes",
        QUEUE_OVER_FILE, JobStarted(preview=False, display_attached=True, rendering=True),
        dict(source=Source.QUEUE, covered=Source.FEED, serial=4, paused=True, moment=4.25),
        ("set_serial",), False,
    ),
    (
        "the page's mint raises the engine's epoch and says nothing (P3d)",
        PLAYING_TAIL, SerialMinted(serial=12),
        dict(serial=12, source=Source.TAIL, paused=False, moment=1.5), (), False,
    ),
    (
        "a mint older than the epoch cannot take the engine's serial back (P3d)",
        replace(PLAYING_TAIL, serial=12), SerialMinted(serial=3),
        dict(serial=12), (), True,
    ),
    (
        "a newly opened source earns exactly one frame on a held pane (P3d)",
        HELD_FILE, SourceOpened(Source.FILE),
        dict(open_frame=Source.FILE, source=Source.FILE, paused=True, moment=4.25), (), False,
    ),
    # --- W5a: the admission cover - every branch of _frame_admitted/_not_passed/_tolerance/_frame_shown -----
    (
        "rule 1: an EMPTY queue field refuses every picture of the painter it still names",
        replace(HELD_FILE, source=Source.QUEUE, covered=Source.FILE, queue_empty=True),
        FrameArrived(source=Source.QUEUE, serial=4, moment=1.0),
        dict(source=Source.QUEUE, queue_empty=True, has_picture=True, moment=4.25), (), True,
    ),
    (
        "rule 3: the first picture of a just-opened decoder is admitted while held, and spends the open",
        replace(HELD_FILE, open_frame=Source.FILE), FrameArrived(source=Source.FILE, serial=4, moment=0.0),
        dict(source=Source.FILE, has_picture=True, moment=0.0, open_frame=None, loan_pending=False), (), False,
    ),
    (
        "rule 3: a held FEED refuses a picture that names no answer, and keeps the ask pending",
        replace(HELD_FEED, loan_pending=True, loan_source=Source.FEED),
        FrameArrived(source=Source.FEED, serial=4, seek_answer=None),
        dict(loan_pending=True, loan_source=Source.FEED, moment=2.0), (), True,
    ),
    (
        "rule 3: a held FEED admits the answer to the generation it asked for",
        replace(HELD_FEED, loan_pending=True, loan_source=Source.FEED, loan_seek=5, loan_target=0.0,
                half_frame=0.0),
        FrameArrived(source=Source.FEED, serial=4, moment=1.99, seek_answer=5, half_frame=0.02),
        dict(loan_pending=False, loan_source=Source.NONE, moment=1.99), (), False,
    ),
    (
        "rule 3: the answer to a SUPERSEDED ask is not this ask's answer",
        replace(HELD_FEED, loan_pending=True, loan_source=Source.FEED, loan_seek=5, loan_target=0.0),
        FrameArrived(source=Source.FEED, serial=4, moment=2.5, seek_answer=4),
        dict(loan_pending=True, loan_seek=5, moment=2.0), (), True,
    ),
    (
        "rule 3: a held decoder frame is admitted when nothing stands on the pane to be older than",
        replace(HELD_TAIL, has_picture=False, moment=None),
        FrameArrived(source=Source.TAIL, serial=7, moment=1.0),
        dict(has_picture=True, moment=1.0, paused=True), (), False,
    ),
    (
        "rule 3: a picture of the PREVIOUS epoch is not this pane's baseline, however old its moment",
        replace(HELD_TAIL, moment=9.0, picture_serial=3),
        FrameArrived(source=Source.TAIL, serial=7, moment=1.0),
        dict(has_picture=True, moment=1.0, picture_serial=7), (), False,
    ),
    (
        "rule 7: the pane's own accepted picture moves the engine's baseline",
        HELD_FILE, FrameShown(moment=5.0),
        dict(moment=5.0, has_picture=True), (), False,
    ),
    (
        "rule 7: a `FrameShown` from a pane that accepted nothing moves nothing",
        replace(HELD_FILE, has_picture=False, moment=None), FrameShown(moment=5.0),
        dict(has_picture=False, moment=None), (), True,
    ),
    (
        "rule 7: the pane's report of the moment it already holds is not a change",
        HELD_FILE, FrameShown(moment=4.25),
        dict(moment=4.25), (), True,
    ),
    # --- W5a: the ask, the press, the close, the source preview, the mint and the open ------------------------
    (
        "rule 2: a held press carries its seek generation into the loan it asks for",
        HELD_TAIL, Press(serial=7, target_s=2.0, served=True, seek=11),
        dict(serial=8, paused=True, loan_pending=True, loan_source=Source.TAIL, loan_seek=11,
             loan_target=2.0),
        ("set_serial", "ask_loan"), False,
    ),
    (
        "rule 3: an ask of NOBODY is no loan - there is no one to answer it",
        HELD_TAIL, LoanAsked(Source.NONE, 7, 2.0, 11, 0.02),
        dict(loan_pending=False, loan_source=Source.NONE, moment=1.5), (), True,
    ),
    (
        "rule 3: the page's ask names the generation and the moment the answer is judged by",
        HELD_FEED, LoanAsked(Source.FEED, 4, 0.0, 7, 0.02),
        dict(loan_pending=True, loan_source=Source.FEED, loan_seek=7, loan_target=0.0,
             half_frame=0.02), (), False,
    ),
    (
        "rule 3: a close of another owner's ask is that owner's fact",
        LOANED_TAIL, LoanClosed(Source.FEED),
        dict(loan_pending=True, loan_source=Source.TAIL), (), True,
    ),
    (
        "rule 3: a close of a loan nobody opened says nothing",
        HELD_TAIL, LoanClosed(Source.TAIL),
        dict(loan_pending=False), (), True,
    ),
    (
        "rule 3: the page's close of its own ask drops the loan the engine copied",
        replace(LOANED_TAIL, loan_seek=11, loan_target=2.0), LoanClosed(Source.TAIL),
        dict(loan_pending=False, loan_source=Source.NONE, loan_seek=None, loan_target=None), (), False,
    ),
    (
        "B.5: a repeated source-preview announcement is the same fact, not a new one",
        replace(HELD_FILE, source_preview=True), SourcePreview(active=True),
        dict(source_preview=True, moment=4.25), (), True,
    ),
    (
        "B.5: the source preview is the page's reach fact and moves no picture",
        HELD_FILE, SourcePreview(active=True),
        dict(source_preview=True, moment=4.25, has_picture=True), (), False,
    ),
    (
        "rule 2/7: a mint of the epoch the engine already holds is not a mint",
        PLAYING_TAIL, SerialMinted(serial=7),
        dict(serial=7, source=Source.TAIL, moment=1.5), (), True,
    ),
    (
        "rule 3: an opened QUEUE decoder earns its own first picture on a held pane",
        replace(HELD_FILE, source=Source.QUEUE, covered=Source.FILE), SourceOpened(Source.QUEUE),
        dict(source=Source.QUEUE, open_frame=Source.QUEUE, paused=True, moment=4.25), (), False,
    ),
    # --- W5a: the tab hand-back, the owner's other names, and the hold ---------------------------------------
    (
        "rule 4: leaving the queue tab restores a preview that is STILL WRITING (covered TAIL)",
        replace(HELD_FILE, source=Source.QUEUE, covered=Source.TAIL),
        TabChanged(queue_shows_item=False),
        dict(source=Source.TAIL, covered=Source.NONE, paused=True, loan_pending=True,
             loan_source=Source.TAIL),
        ("set_source", "ask_loan"), False,
    ),
    (
        "rule 4: leaving a PLAYING queue pane holds the transport it hands the pane back to",
        replace(QUEUE_OVER_FILE, paused=False), TabChanged(queue_shows_item=False),
        dict(source=Source.FILE, covered=Source.NONE, paused=True),
        ("set_source", "set_paused", "ask_loan"), False,
    ),
    (
        "the queue field's emptiness travels with the QUEUE name alone, not with any painter",
        replace(HELD_FILE, queue_empty=False), OwnerNamed(source=Source.FEED, queue_empty=True),
        dict(source=Source.FEED, queue_empty=False), ("set_source",), False,
    ),
    (
        "an owner change to the painter already named is not a change",
        HELD_FILE, OwnerNamed(source=Source.FILE),
        dict(source=Source.FILE), (), True,
    ),
    (
        "rule 8: the owner table's NONE does not take the pane from a block that paints this job",
        replace(PLAYING_FEED, feed=True), OwnerNamed(source=Source.NONE),
        dict(source=Source.FEED, feed=True), (), True,
    ),
    (
        "a pause on an EMPTY queue field is a hold like any other (the name stays)",
        replace(QUEUE_OVER_FILE, queue_empty=True, paused=False), PauseToggled(paused=True),
        dict(paused=True, queue_empty=True, source=Source.QUEUE), ("set_paused",), False,
    ),
    (
        "rule 3: a resume drops an outstanding loan that belonged to another source",
        replace(HELD_FEED, loan_pending=True, loan_source=Source.TAIL, loan_seek=9, loan_target=1.5),
        PauseToggled(paused=False),
        dict(paused=False, loan_pending=False, loan_source=Source.NONE, loan_seek=None, loan_target=None),
        ("set_paused",), False,
    ),
    # --- W5a: the start, the finish and the tail under the queue tab -----------------------------------------
    (
        "rule 8: a job started from the queue tab while PLAYING names the queue and holds it",
        PLAYING_TAIL, JobStarted(display_attached=True, queue_owns=True, rendering=True),
        dict(source=Source.QUEUE, covered=Source.FEED, paused=True, serial=7, feed=True,
             loan_pending=True, loan_source=Source.QUEUE),
        ("set_serial", "set_source", "set_paused", "ask_loan"), False,
    ),
    (
        "rule 8: a start while the queue tab owns the pane names the queue again and covers the new shape",
        QUEUE_OVER_FILE, JobStarted(display_attached=True, queue_owns=True, rendering=True),
        dict(source=Source.QUEUE, covered=Source.FEED, serial=4, paused=True, moment=4.25),
        ("set_serial", "set_source", "ask_loan"), False,
    ),
    (
        "rule 4: a start while the queue tab owns a PLAYING pane holds it and asks nothing of the queue",
        replace(QUEUE_OVER_FILE, paused=False), JobStarted(display_attached=True, rendering=True),
        dict(source=Source.QUEUE, covered=Source.FEED, paused=True, serial=4, moment=4.25),
        ("set_serial", "set_paused"), False,
    ),
    (
        "rule 6: a finish the queue tab covers makes the file what leaving restores, at the moment it stood",
        QUEUE_OVER_FILE, JobFinished(readable=True, completed=True),
        dict(source=Source.QUEUE, covered=Source.FILE, paused=True, moment=4.25, loan_pending=True,
             loan_source=Source.QUEUE, loan_target=4.25), (), False,
    ),
    (
        "rule 6: a finish under a PLAYING queue pane holds it (the queue asks for nothing)",
        replace(QUEUE_OVER_FILE, paused=False), JobFinished(readable=True, completed=True),
        dict(source=Source.QUEUE, covered=Source.FILE, paused=True), ("set_paused",), False,
    ),
    (
        "rule 8: an available tail becomes what the queue tab covers",
        replace(QUEUE_OVER_FILE, covered=Source.FILE), TailChanged(available=True),
        dict(source=Source.QUEUE, covered=Source.TAIL), (), False,
    ),
    (
        "rule 8: an available tail the queue tab already covers is not a change",
        replace(QUEUE_OVER_FILE, covered=Source.TAIL), TailChanged(available=True),
        dict(source=Source.QUEUE, covered=Source.TAIL), (), True,
    ),
    (
        "rule 8: an unavailable tail the queue tab does not cover corrects nothing",
        replace(QUEUE_OVER_FILE, covered=Source.FILE), TailChanged(available=False),
        dict(source=Source.QUEUE, covered=Source.FILE), (), True,
    ),
    (
        "rule 8: an unavailable tail under the queue tab hands what it covered to the block",
        replace(QUEUE_OVER_FILE, covered=Source.TAIL, feed=True), TailChanged(available=False),
        dict(source=Source.QUEUE, covered=Source.FEED), (), False,
    ),
    (
        "rule 8: an available tail that already paints says nothing",
        replace(EMPTY, source=Source.TAIL, feed=True, serial=3, paused=True), TailChanged(available=True),
        dict(source=Source.TAIL), (), True,
    ),
    # --- W5a: the late block, the request byte, the phase tick and the clear's byte --------------------------
    (
        "B.8: a block that attaches while nobody paints names the pane and asks its one frame",
        EMPTY, DisplayAttached(available=True, rendering=True),
        dict(source=Source.FEED, feed=True, loan_pending=True, loan_source=Source.FEED, serial=0, moment=None),
        ("set_source", "ask_loan"), False,
    ),
    (
        "B.8: a report of the block state the engine already holds is not a change",
        EMPTY, DisplayAttached(available=False, rendering=True),
        dict(source=Source.NONE, feed=False), (), True,
    ),
    (
        "B.8: a block that attaches while the queue covers nothing becomes what leaving restores",
        replace(EMPTY, source=Source.QUEUE), DisplayAttached(available=True, rendering=True),
        dict(source=Source.QUEUE, covered=Source.FEED, feed=True), (), False,
    ),
    (
        "B.8: a block that detaches while the queue covers it drops the restore",
        replace(EMPTY, source=Source.QUEUE, covered=Source.FEED, feed=True), DisplayAttached(available=False),
        dict(source=Source.QUEUE, covered=Source.NONE, feed=False), (), False,
    ),
    (
        "B.6: the request byte answered twice is the same answer",
        replace(HELD_FILE, wanted=True), Wanted(wanted=True),
        dict(wanted=True), (), True,
    ),
    (
        "rule 9: a tick that changes no number is the state it was",
        replace(PLAYING_TAIL, produced=1.0, duration=9.0, reach=4.0, playhead=1.0, fps=24.0,
                showable=True, failed=False),
        Progressed(produced=1.0, duration=9.0, reach=4.0, playhead=1.0, fps=24.0, showable=True,
                   failed=False),
        dict(produced=1.0, playhead=1.0), (), True,
    ),
    (
        "B.6: a clear takes the request byte off with the picture",
        replace(HELD_FILE, wanted=True), Cleared(),
        dict(wanted=False, has_picture=False, source=Source.NONE), ("clear", "set_wanted"), False,
    ),
)


@pytest.mark.parametrize("name,state,event,expected,kinds,refused", TABLE, ids=[row[0] for row in TABLE])
def test_the_table_of_transitions(name, state, event, expected, kinds, refused):
    new, effects = step(state, event)
    for attribute, value in expected.items():
        assert getattr(new, attribute) == value, f"{name}: {attribute} was {getattr(new, attribute)!r}"
    assert tuple(effect.kind for effect in effects) == kinds, f"{name}: effects {effects}"
    if refused:
        assert new is state, f"{name}: a refusal must return the SAME state object, not an equal copy"


# --- the invariants a row cannot express ------------------------------------------------------------------


@pytest.mark.parametrize("event", EVERY_EVENT, ids=[type(event).__name__ + str(i)
                                                    for i, event in enumerate(EVERY_EVENT)])
def test_moment_moves_only_on_an_admitted_frame_or_an_explicit_clear(event):
    """Rule 7: a press, a tab switch, a pause and a finish never move the picture; only rule 1's admission does."""
    new, _ = step(CATALOGUE_STATE, event)
    admitted = (isinstance(event, FrameArrived)
                and event.serial == CATALOGUE_STATE.serial
                and event.source == CATALOGUE_STATE.source
                and not CATALOGUE_STATE.paused)
    if isinstance(event, Cleared) or admitted:
        return
    assert new.moment == CATALOGUE_STATE.moment, f"{type(event).__name__} moved the picture"


def test_an_admitted_frame_moves_the_moment_and_a_clear_nils_it():
    admitted, _ = step(CATALOGUE_STATE, FrameArrived(source=Source.TAIL, serial=9, moment=5.5))
    assert admitted.moment == pytest.approx(5.5)
    cleared, effects = step(admitted, Cleared())
    assert cleared.moment is None and cleared.has_picture is False
    assert tuple(effect.kind for effect in effects) == ("clear",)


def test_the_serial_never_decreases_over_a_long_sequence():
    """Rule 7, swept: no event of any kind may take the mint back."""
    state = EMPTY
    script = (
        JobStarted(preview=True, display_attached=True, rendering=True),
        TailChanged(available=True),
        SerialMinted(serial=1),
        FrameArrived(source=Source.TAIL, serial=1, moment=0.1),
        Press(serial=1, target_s=0.5, served=True),
        Press(serial=2, target_s=0.5, served=False),
        FrameArrived(source=Source.TAIL, serial=1, moment=0.2),
        PauseToggled(paused=False),
        FrameArrived(source=Source.TAIL, serial=2, moment=0.5),
        TabChanged(queue_shows_item=True),
        SourceOpened(Source.QUEUE),
        TabChanged(queue_shows_item=False),
        JobFinished(readable=True, completed=True),
        SerialMinted(serial=2),
        FrameArrived(source=Source.FILE, serial=2, moment=0.9),
        Cleared(),
        FrameArrived(source=Source.FILE, serial=2, moment=0.9),
        JobFinished(readable=False),
        PauseToggled(paused=True),
        Press(serial=2, target_s=0.3, served=True),
        JobStarted(preview=False, display_attached=True, rendering=True),
    )
    seen = [state.serial]
    for event in script:
        state, _ = step(state, event)
        seen.append(state.serial)
    assert seen == sorted(seen), f"the mint went backwards: {seen}"


def test_a_refused_press_never_moves_the_mint_or_the_loan():
    """Rule 2's floor: the same serial, the same pending loan, the same object - and nothing for the log."""
    for state in (HELD_TAIL, LOANED_TAIL, PLAYING_TAIL):
        new, effects = step(state, Press(serial=state.serial, target_s=1.0, served=False))
        assert new is state
        assert effects == ()
        assert new.serial == state.serial
        assert new.loan_pending == state.loan_pending


def test_a_clear_drops_the_ask_with_the_picture_the_pane_no_longer_has():
    """Rule 5 as the page really is: a clear empties the picture AND the outstanding ask.

    Red before: the clear kept `loan_pending`, so a held pane went on admitting the next picture of the same serial
    (`engine=admit page=refuse why=loan`) while the page's clear path had already taken the painter away.

    The page's clear (`ProcessTab._clear_pane`) is only ever reached where NOTHING may paint - the empty Render
    Queue field (`_queue_field_is_empty` refuses every publication after it), an item that would not open, or no
    render owner at all - and it also drops the sink's painter (`PreviewSink.clear`: `_current_source = None`) and
    the pair (`VideoPreviewSurface._accept_result(None)`: a source half is refused until a result is offered again,
    `pair.py:222`). What may paint again is exactly what the page asks for next, so the ask does not survive either.
    """
    loaned = replace(LOANED_TAIL, has_picture=True, moment=1.5, loan_seek=4, loan_target=1.5, half_frame=0.02)
    cleared, effects = step(loaned, Cleared())

    assert tuple(effect.kind for effect in effects) == ("clear",)
    assert cleared.has_picture is False and cleared.moment is None
    assert cleared.loan_pending is False and cleared.loan_source is Source.NONE
    assert cleared.loan_seek is None and cleared.loan_target is None
    assert cleared.source is Source.NONE, "the sink's clear drops the painter too: nothing is named to paint"
    assert cleared.serial == loaned.serial, "a clear is not a mint"
    assert cleared.open_frame is None

    again, effects = step(cleared, FrameArrived(source=Source.TAIL, serial=loaned.serial, moment=3.0))
    assert again is cleared and effects == (), "a held pane with nothing asked paints nothing after a clear"

    playing, _ = step(replace(cleared, paused=False), FrameArrived(source=Source.TAIL, serial=loaned.serial,
                                                                  moment=3.0))
    assert playing.has_picture is False, \
        "a cleared pane names NO painter: even a playing pane admits nothing until one is named again"

    named, _ = step(replace(cleared, paused=False, source=Source.TAIL),
                    FrameArrived(source=Source.TAIL, serial=loaned.serial, moment=3.0))
    assert named.has_picture is True and named.moment == pytest.approx(3.0), \
        "once a new painter is named, a playing pane paints its frames"


# --- phase 3d: the page's mint, the decoder's open frame, and the loan's seek answer -----------------------


def test_a_mint_of_the_page_admits_a_frame_of_the_new_epoch():
    """Red before: `SerialMinted` was not an event at all (a TypeError), and a frame of the page's newer epoch
    was refused as a stranger's picture.

    The page mints a result generation in places the engine could not see (a hand-over to a finished file, a file
    opening), so its frames arrived one epoch ahead and were refused with `why=serial`. The mint is now an event:
    it raises the epoch, never lowers it, and carries no effect - nothing about it is the pane's to do.
    """
    minted, effects = step(PLAYING_TAIL, SerialMinted(serial=12))
    assert effects == (), "a mint is a fact, not a command"
    assert minted.serial == 12 and minted.source is Source.TAIL

    older, effects = step(minted, SerialMinted(serial=3))
    assert older is minted and effects == (), "a late mint of an older epoch is a no-op, not a rollback"

    admitted, _ = step(minted, FrameArrived(source=Source.TAIL, serial=12, moment=2.5))
    assert admitted is not minted, "the frame of the page's own epoch is admitted"
    assert admitted.moment == pytest.approx(2.5) and admitted.has_picture is True


def test_a_held_pane_takes_a_decoders_frames_by_the_moment_gate_not_by_an_ask():
    """A decoder's pictures are its own playback (live 2026-12-03, 3d run 7).

    The queue item published 0.000 then 0.042 with no ask between them and the page painted both; the one-frame-per-ask
    rule is the FEED's, where the renderer streams. A decoder's frame is admitted while held as long as it is not older
    than the picture on screen - the pane's own `_result_refusal` gate - and `SourceOpened` is no longer what buys it.
    """
    opened, effects = step(HELD_FILE, SourceOpened(Source.FILE))
    assert effects == () and opened.open_frame is Source.FILE

    first, _ = step(opened, FrameArrived(source=Source.FILE, serial=4, moment=0.0))
    assert first is not opened, "the decoder's own frame is admitted"
    assert first.has_picture is True and first.moment == pytest.approx(0.0)

    later, _ = step(first, FrameArrived(source=Source.FILE, serial=4, moment=0.5))
    assert later is not first and later.moment == pytest.approx(0.5),         "the next picture of the same decoder paints: it is the pane's playback, not a stream to gate"

    older, none = step(later, FrameArrived(source=Source.FILE, serial=4, moment=0.2))
    assert older is later and none == (), "the pane's moment gate still refuses a picture it has passed"


def test_a_pending_loan_is_paid_only_by_the_seek_answer_it_asked_for():
    """Red before: a held pane with a loan admitted ANY frame, so an answer to an older ask closed it.

    The page admits only the picture whose seek generation is the one its ask went out with
    (`ProcessTab._picture_answers_seek`). An earlier answer, and a streaming frame that names no answer, are
    refused here and leave the loan pending for the frame that is coming.
    """
    loaned = replace(HELD_FEED, loan_pending=True, loan_source=Source.FEED, loan_seek=5)

    earlier, effects = step(loaned, FrameArrived(source=Source.FEED, serial=4, seek_answer=4))
    assert earlier is loaned and effects == (), "an older answer is not this ask's answer"
    unnamed, _ = step(loaned, FrameArrived(source=Source.FEED, serial=4, seek_answer=None))
    assert unnamed is loaned, "a streaming frame answers no request"

    paid, _ = step(loaned, FrameArrived(source=Source.FEED, serial=4, moment=2.5, seek_answer=5))
    assert paid is not loaned and paid.loan_pending is False
    assert paid.moment == pytest.approx(2.5)


def test_a_loan_answer_is_judged_by_the_panes_moment_and_generation_gate():
    """Change 3 / key `loan`: the answer must also be a picture the PANE would take.

    `VideoPreviewSurface._result_refusal` refuses a result of an OLDER generation, and within one generation a
    moment older than the picture on screen by more than half a frame. The engine said nothing about either, so an
    answer that named the ask's own generation but a moment the pane had already passed was admitted here and
    dropped there.

    Red before: the loan branch compared `seek_answer` only, so both pictures below were admitted.
    """
    loaned = replace(HELD_FEED, loan_pending=True, loan_source=Source.FEED, loan_seek=5,
                     loan_target=0.0, half_frame=0.02)

    older, effects = step(loaned, FrameArrived(source=Source.FEED, serial=4, moment=1.0, seek_answer=5))
    assert older is loaned and effects == (), "a moment the picture has already passed is not this answer"
    assert older.loan_pending is True, "and the ask survives the picture that could not answer it"

    just_passed, _ = step(loaned, FrameArrived(source=Source.FEED, serial=4, moment=2.0 - 0.02,
                                               seek_answer=5))
    assert just_passed is not loaned, "within the pane's half frame it is still the same picture"

    # A picture of an OLDER GENERATION is refused by the passport before any ask is consulted (rule 1), and a
    # NEWER epoch is not this pane's either: the answer has to be this ask's epoch and this ask's generation.
    older_serial, _ = step(loaned, FrameArrived(source=Source.FEED, serial=3, moment=1.0, seek_answer=5))
    assert older_serial is loaned


def test_an_unnamed_ask_admits_only_an_answer_at_or_after_the_moment_it_asked_for():
    """Change 2 / key `loan`: an ask the page cannot name has no generation, so its MOMENT is the evidence.

    Red before: with `loan_seek is None` the engine admitted any NAMED answer - including the renderer's stream,
    which names every picture it publishes. The page's own gate (`ProcessTab._picture_answers_seek` with no wanted
    generation) accepts any named picture, and the pane then refuses a moment older than the one on screen, so the
    ask must be judged by the moment it asked for.
    """
    asked = replace(HELD_FEED, loan_pending=True, loan_source=Source.FEED, loan_seek=None,
                    loan_target=2.0, half_frame=0.0)

    before, effects = step(asked, FrameArrived(source=Source.FEED, serial=4, moment=1.5, seek_answer=3))
    assert before is asked and effects == (), "a named picture before the asked moment is not the answer"

    at, _ = step(asked, FrameArrived(source=Source.FEED, serial=4, moment=2.0, seek_answer=3))
    assert at is not asked and at.loan_pending is False, "at the asked moment is the answer"

    after, _ = step(asked, FrameArrived(source=Source.FEED, serial=4, moment=2.75, seek_answer=3))
    assert after is not asked, "and so is anything past it"


def test_a_display_loan_whose_generation_is_unnamed_still_refuses_a_streaming_frame():
    """Red before: the start's loan admitted the renderer's first streaming frame (`engine=admit page=refuse`).

    The page cannot name the generation of the frame-0 ask it writes before the renderer attaches, so the loan
    carries no seek generation. The display route names EVERY picture it publishes (`seek_answer=None` is a
    streaming frame), so an unnamed answer is still not this ask's answer; a named one is.
    """
    start = replace(HELD_FEED, loan_pending=True, loan_source=Source.FEED, loan_seek=None,
                    has_picture=False, moment=None, picture_serial=0)
    streamed, effects = step(start, FrameArrived(source=Source.FEED, serial=4))
    assert streamed is start and effects == ()

    answer, _ = step(start, FrameArrived(source=Source.FEED, serial=4, moment=0.0, seek_answer=3))
    assert answer is not start and answer.loan_pending is False


def test_the_moment_does_not_move_on_a_mint_or_an_open():
    """Rule 7 extended: the two facts the page announces cost nothing on the picture."""
    for event in (SerialMinted(serial=42), SourceOpened(Source.FILE)):
        new, _ = step(HELD_FILE, event)
        assert new.moment == HELD_FILE.moment and new.has_picture is HELD_FILE.has_picture


def test_the_page_announces_each_ask_with_the_generation_it_went_out_with():
    """Change 2 / key `loan`: the ask is a FACT the page writes, so the page names its generation.

    `_request_display_seek` (the start's frame-0 ask and every press) and `_renew_start_loan` (each re-ask writes a
    NEW generation) both hand the engine the generation the ask went out with; without it the engine's loan named
    nothing and it admitted the answer to the PREVIOUS ask (`engine=admit page=refuse why=loan`).

    Red before: `LoanAsked` did not exist, so the engine only ever heard the ask its own rules guessed - always
    unnamed.
    """
    start = replace(HELD_FEED, loan_pending=True, loan_source=Source.FEED,
                    has_picture=False, moment=None, picture_serial=0)
    asked, effects = step(start, LoanAsked(Source.FEED, 4, 0.0, 7, 0.02))
    assert effects == (), "an ask is a fact, not a command"
    assert asked.loan_pending is True and asked.loan_seek == 7
    assert asked.loan_target == pytest.approx(0.0) and asked.half_frame == pytest.approx(0.02)

    reasked, _ = step(asked, LoanAsked(Source.FEED, 4, 0.0, 8, 0.02))
    assert reasked.loan_seek == 8, "a re-ask writes a newer generation and the loan follows it"

    stale, _ = step(reasked, FrameArrived(source=Source.FEED, serial=4, moment=0.0, seek_answer=7))
    assert stale is reasked, "the answer to the superseded ask is not this ask's answer"

    paid, _ = step(reasked, FrameArrived(source=Source.FEED, serial=4, moment=0.0, seek_answer=8))
    assert paid is not reasked and paid.loan_pending is False


def test_a_new_epoch_resets_the_panes_moment_baseline():
    """`VideoPreviewSurface._accept_result` drops `_result_moment` when the generation RISES.

    A picture standing from the previous epoch is not this epoch's baseline, so the frame-0 answer of the new job is
    not "older than the picture on screen". Without that the engine refused exactly the answer the pane painted.
    """
    standing = replace(HELD_FEED, loan_pending=False, has_picture=True, moment=9.0, picture_serial=4)
    minted, _ = step(standing, SerialMinted(serial=5))
    asked, _ = step(minted, LoanAsked(Source.FEED, 5, 0.0, 2, 0.02))
    answer, _ = step(asked, FrameArrived(source=Source.FEED, serial=5, moment=0.0, seek_answer=2))

    assert answer.has_picture is True and answer.moment == pytest.approx(0.0)
    assert answer.loan_pending is False


def test_a_finish_hands_the_pane_to_the_file_and_admits_the_first_frame_of_its_epoch():
    """Rule 6 with the decoder's open: a completed, readable finish names FILE, and the file's own first picture is
    admitted."""
    finished, effects = step(PLAYING_FEED, JobFinished(readable=True, completed=True))
    assert finished.source is Source.FILE and finished.covered is Source.FILE
    assert finished.loan_pending is True and finished.loan_source is Source.FILE
    assert tuple(effect.kind for effect in effects) == ("set_source", "set_paused", "ask_loan")

    opened, _ = step(finished, SourceOpened(Source.FILE))
    frame, _ = step(opened, FrameArrived(source=Source.FILE, serial=4, moment=0.0))
    assert frame.has_picture is True and frame.moment == pytest.approx(0.0)
    assert frame.loan_pending is False


def test_step_rejects_an_event_it_does_not_know():
    with pytest.raises(TypeError):
        step(EMPTY, "frame")  # type: ignore[arg-type]


# --- the sequence the plan asks for: one press, one old frame, one admitted frame --------------------------


def test_a_press_an_old_frame_and_the_new_one():
    """start -> press -> refused press -> frame of the old serial -> frame of the new serial.

    The serial goes up exactly once (for the served press), an old frame moves nothing, and only the frame of the
    minted serial moves the moment - the passport, end to end.
    """
    state = replace(HELD_TAIL, serial=3, moment=1.0, loan_pending=False)
    serials, moments, kinds = [state.serial], [state.moment], []

    state, effects = step(state, Press(serial=3, target_s=2.0, served=True))
    kinds.append(tuple(effect.kind for effect in effects))
    serials.append(state.serial)
    moments.append(state.moment)
    assert state.serial == 4, "a served press mints exactly one serial"
    assert state.loan_pending is True, "a press into a held pane is the one-frame ask"

    state, effects = step(state, Press(serial=4, target_s=2.5, served=False))
    kinds.append(tuple(effect.kind for effect in effects))
    serials.append(state.serial)
    moments.append(state.moment)
    assert effects == (), "a refused press says nothing"
    assert state.serial == 4, "a refused press mints nothing"

    state, effects = step(state, FrameArrived(source=Source.TAIL, serial=3, moment=0.5))
    kinds.append(tuple(effect.kind for effect in effects))
    serials.append(state.serial)
    moments.append(state.moment)
    assert effects == () and state.moment == pytest.approx(1.0), "an old serial's picture moves nothing"
    assert state.loan_pending is True, "and it does not spend the loan either"

    state, effects = step(state, FrameArrived(source=Source.TAIL, serial=4, moment=2.5))
    kinds.append(tuple(effect.kind for effect in effects))
    serials.append(state.serial)
    moments.append(state.moment)
    assert effects == ()
    assert state.moment == pytest.approx(2.5), "only the frame of the minted serial moves the picture"
    assert state.loan_pending is False, "the admitted frame is the loan answered"

    assert serials == [3, 4, 4, 4, 4], f"the serial went up exactly once: {serials}"
    assert moments == [pytest.approx(1.0)] * 4 + [pytest.approx(2.5)], f"only the last frame moved: {moments}"
    assert kinds == [("set_serial", "ask_loan"), (), (), ()], f"only the press spoke: {kinds}"


# --- the module is the contract: stdlib, named effects, no second state -----------------------------------


_NO_QT_SCRIPT = """
import sys


class _NoPySide6:
    \"\"\"Refuse the toolkit at find time: an already-imported PySide6 would prove nothing.\"\"\"

    def find_spec(self, name, path=None, target=None):
        if name == "PySide6" or name.startswith("PySide6."):
            raise ImportError("PySide6 is blocked for this proof")
        return None


sys.meta_path.insert(0, _NoPySide6())
import src.preview.engine as engine

print(engine.__file__)
print(engine.step.__name__, engine.EngineState.__name__)
"""


def test_the_engine_imports_without_qt():
    """No window, no page, no I/O: prove it by importing the decision where PySide6 CANNOT be imported."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(_ROOT), os.path.join(str(_ROOT), "src"), env.get("PYTHONPATH", "")]).strip(os.pathsep)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    completed = subprocess.run([sys.executable, "-c", _NO_QT_SCRIPT], cwd=str(_ROOT), env=env,
                               capture_output=True, text=True, timeout=120)
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.splitlines()[0].endswith(os.path.join("src", "preview", "engine.py")), completed.stdout
    assert completed.stdout.splitlines()[1].startswith("step "), completed.stdout


def test_every_effect_has_its_own_kind_string():
    """The log reads the effect off `kind`: every effect the module DEFINES must answer with a unique name.

    The sample of five passed a sixth effect added with a duplicate kind; discovering the module's own effect classes
    (the frozen dataclasses carrying `kind`) keeps a new one honest without editing this row.
    """
    import src.preview.engine as engine
    from dataclasses import fields, is_dataclass

    effects = [cls for _, cls in vars(engine).items()
               if isinstance(cls, type) and is_dataclass(cls)
               and any(field.name == "kind" for field in fields(cls))]
    assert effects, "the engine's effects must be discoverable by their `kind` field"
    kinds = [cls().kind for cls in effects]
    assert all(isinstance(kind, str) and kind for kind in kinds), kinds
    assert len(set(kinds)) == len(kinds), f"two effects answer to one name: {sorted(kinds)}"


def test_the_state_and_the_effects_are_frozen():
    """A frozen state is what makes `step` a function and the shadow comparable: nobody may edit it in place."""
    with pytest.raises(Exception):
        EMPTY.serial = 1  # type: ignore[misc]
    with pytest.raises(Exception):
        SetSource(Source.FEED).source = Source.TAIL  # type: ignore[misc]


def test_a_job_started_from_the_queue_tab_keeps_the_queue_as_the_painter():
    """Live 2026-12-03: `frame engine=refuse page=admit why=source source=file->queue` right after `pane owner
    source=queue`.

    The job's start replaces the engine with a FRESH one (no `covered`/`source` history), and the start was observed
    without the one fact a fresh engine cannot know: the Render Queue tab owns the pane at that moment. `queue_owns`
    carries it, so the queue item's first picture is not judged against the painter the tab covered.
    """
    from src.preview.engine import EngineState, FrameArrived, JobStarted, SetSource, Source, step

    state, effects = step(EngineState(), JobStarted(rendering=True, display_attached=True, queue_owns=True))
    assert state.source is Source.QUEUE, "a job started from the queue tab must keep the queue as the painter"
    assert state.covered is Source.FEED, "leaving the queue tab must restore the renderer's feed"
    assert any(isinstance(effect, SetSource) and effect.source is Source.QUEUE for effect in effects)

    admitted, _ = step(state, FrameArrived(source=Source.QUEUE, serial=state.serial, moment=1.0))
    assert admitted is not state, "the queue item's own first picture must be admitted"

    refused, none = step(state, FrameArrived(source=Source.FEED, serial=state.serial, moment=1.0))
    assert refused is state and none == (), "the renderer's feed must not paint over the queue item"


def test_an_owner_change_without_a_tab_switch_is_carried_by_owner_named():
    """Live 2026-12-03 (3d run 6, level 2): the Render Queue tab is already current when its field fills.

    The page's owner table flips `FEED`/`FILE` -> `QUEUE_FILE` with NO tab change, so a `TabChanged` never happens and
    the engine used to keep the old painter (`source=file->queue`, `engine=refuse page=admit`). `OwnerNamed` carries
    the fact the page observed; it adopts the painter, keeps the picture and the epoch, and touches no `covered`.
    """
    from src.preview.engine import EngineState, OwnerNamed, SetSource, Source, step

    state = EngineState(source=Source.FILE, serial=4, paused=True, has_picture=True, moment=0.042)
    next_state, effects = step(state, OwnerNamed(source=Source.QUEUE))

    assert next_state.source is Source.QUEUE, "the owner table's answer is the engine's painter"
    assert next_state.serial == 4 and next_state.moment == 0.042, "an owner change names no new epoch and moves no picture"
    assert next_state.covered is Source.NONE, "only a tab switch covers a painter"
    assert any(isinstance(effect, SetSource) and effect.source is Source.QUEUE for effect in effects)

    same, none = step(next_state, OwnerNamed(source=Source.QUEUE))
    assert same is next_state and none == (), "the same painter is not a change"


def test_the_field_filling_after_the_tab_was_entered_admits_the_items_first_picture():
    """A tab entered with nothing selected says `queue_empty`; filling the field must clear it, or nothing paints.

    Measured 2026-12-10 from the owner's level-2 log: the pane was entered on an empty field (`TabChanged` with
    `queue_empty`), the item was shown, the decoder published - and the engine refused the picture while the pane
    stayed blank; choosing ANOTHER row was the first thing that painted. The name never moved (queue -> queue), so
    `OwnerNamed` fired for the FLAG, not for the painter.
    """
    state = replace(HELD_FILE, source=Source.QUEUE, covered=Source.FILE, queue_empty=True, serial=3, paused=True)
    refused, _ = step(state, FrameArrived(source=Source.QUEUE, serial=3, moment=1.0))
    assert refused is state, "an empty field admitted a picture"

    filled, _ = step(state, OwnerNamed(source=Source.QUEUE))
    assert filled.queue_empty is False
    admitted, _ = step(filled, FrameArrived(source=Source.QUEUE, serial=3, moment=1.0))
    assert admitted is not filled, "the field's first picture was refused after the field filled"
    assert admitted.moment == pytest.approx(1.0)


def test_the_event_union_names_every_event_the_step_dispatches():
    """The `Event` sum type must be the whole sum, and it was one short: `OwnerNamed` was missing.

    `OwnerNamed` is dispatched by `step()`, exported by `__all__` and pinned by the row above, but the union at the end
    of the declarations named ten events while `step()` handled eleven - so a reader of the TYPE (a checker, an editor,
    the next event added beside it) was told a lie about what the function accepts.

    Both sets are derived from the module instead of being written out here: an event is a dataclass the module declares
    that `step()` does not answer with `TypeError`; a non-event (an effect, the state itself) raises exactly that.
    """
    import dataclasses
    from typing import get_args

    from src.preview import engine as module

    declared = set(get_args(module.Event))
    candidates = {
        value for value in vars(module).values()
        if isinstance(value, type)
        and dataclasses.is_dataclass(value)
        and value.__module__ == module.__name__
        and value is not module.EngineState
    }
    handled = set()
    for candidate in candidates:
        try:
            module.step(module.EngineState(), candidate())
        except TypeError:
            continue                    # `step()` does not know this class: an effect, not an event
        handled.add(candidate)

    assert handled, "the dispatch probe found no event at all - the module changed shape"
    assert declared == handled, (
        "the Event union and the events step() dispatches disagree: "
        f"only in the union {sorted(c.__name__ for c in declared - handled)}, "
        f"missing from the union {sorted(c.__name__ for c in handled - declared)}")


def test_a_preview_start_that_has_no_tail_names_the_block_the_page_can_actually_use():
    """D2 (`producer-surface.md` §D): a start must not name a tail that does not exist.

    The reproduction, and why it matters: `JobStarted(preview=True, display_attached=True, rendering=True)` names
    `TAIL` on the strength of `rendering` alone, but nothing says a tail was started. The page's own seed table names
    `FEED` for a press inside the produced band (`owner_of`: `may_paint` is the feed's permission), so the press writes
    a display ask (`use_cases/seek.py`) that the engine then refuses for its source - and the press is abandoned at
    1.5 s with an empty pane. The missing fact is "is there a tail at all"; `TailBridge.ensure` is the object that
    knows, and it clears `_live_tail_wanted` on failure without telling the engine.
    """
    from test_preview_owner import _snap

    from src.preview.owner import owner_of

    state, _ = step(EngineState(), JobStarted(preview=True, display_attached=True, rendering=True))
    seed = owner_of(_snap(display_attached=True, is_preview=True, paused=True, seek_pending=True, rendering=True))
    assert seed.kind is PreviewBackendKind.NONE and seed.may_paint is True, (
        "the page's seed table names the feed for a press inside the produced band")
    assert state.source is Source.FEED, (
        f"the start names {state.source.value!r} while the page's seed names 'feed': a press then writes a display "
        "ask no gate will ever admit")

    admitted, _ = step(state, FrameArrived(source=Source.FEED, serial=state.serial, moment=0.0, seek_answer=1))
    assert admitted is not state, "the display answer to the press is refused by the source gate"
