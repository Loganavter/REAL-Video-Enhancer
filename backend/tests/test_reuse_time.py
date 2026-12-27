"""A gate-reused picture is NAMED by the source frame it stands for (measured 2026-12-03).

The reused picture is the cache's last rendered frame, and that one carries the pts of the frame it was RENDERED from.
Emitting that name made the render's CFR filler read every reuse as a hole and write a held duplicate: measured on a
493-frame CFR source with temporal reuse on - 630 output frames (142 reuses, 137 extra), a `.srcpts` that stepped
BACKWARD 107 times, a container running to 26.276 s while its content ended at 20.395 s, and a queue pane whose scrub
past the real content had no frame to answer with (owner: *"сик вообще не работает"*).

The rule is pure (`backend/rve_backend/utils/ReuseTime.py`), so this file needs no torch, no CUDA and no render.
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from backend.rve_backend.utils.ReuseTime import stamp_reuse  # noqa: E402


def test_a_reused_picture_carries_the_source_frame_s_own_time():
    cached = SimpleNamespace(pts=0.042)          # the picture was rendered for the PREVIOUS frame
    emitted = stamp_reuse(SimpleNamespace(pts=0.084), cached)

    assert emitted is cached, "the rule must not copy the picture"
    assert emitted.pts == 0.084, "the emitted picture was named by the cached frame, not by the one it stands for"


def test_no_cached_picture_stays_none():
    assert stamp_reuse(SimpleNamespace(pts=0.042), None) is None


def test_a_source_without_a_time_is_not_invented():
    emitted = SimpleNamespace(pts=0.042)
    assert stamp_reuse(SimpleNamespace(pts=None), emitted).pts == 0.042, "an unnamed source frame keeps the cache's own"


def test_consecutive_source_names_leave_the_cfr_filler_nothing_to_insert():
    """The arithmetic the fix exists for: the filler writes `round(delta*fps)-1` held frames when a name jumps.

    A CFR source named by its OWN frames never jumps; the same source named by the cache repeats one name per reuse and
    then jumps by the run's length - the 630-for-493 measurement, as arithmetic.
    """
    fps = 24.0

    def held(names):
        return [int(round((b - a) * fps)) - 1 for a, b in zip(names, names[1:])]

    own = [i / fps for i in range(30)]
    assert max(held(own)) <= 0, "a CFR source named by its own frames must not ask for a held frame"

    # What the bug looked like: frames 5, 6, 7 were reuses that kept frame 4's name.
    broken = own[:5] + [own[4]] * 3 + own[8:]
    assert max(held(broken)) >= 1, "the repeated names must be readable as a jump - otherwise this test proves nothing"
