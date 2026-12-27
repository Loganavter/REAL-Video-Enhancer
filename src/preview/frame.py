"""The picture's passport: the identity a producer hands to the ONE presenter.

Wave 0 made every producer name itself (`sink.FEED` / `sink.TAIL` / `sink.QUEUE` / `sink.FILE`); wave 2a made the
page's decision a typed snapshot. This module is the other half: a picture carries the epoch it was produced for, so
acceptance is decided by a number the frame brings, not by what the pane happens to remember seeing last. The sink
compares ``serial`` to the page's current generation through a callable the page supplies - this module never imports
the page, and the dataclass holds no reference to a widget, a decoder or a tab.

``path_key`` is deliberately a ``realpath``, never a raw path: two spellings of one file are one file, and a path
must not be shown to a user as an identity token. Nothing here derives a fact from another field: a producer fills
what it actually knows and leaves the rest ``None``. In particular ``origin`` and ``instance_id`` are the producer's
DECLARATIONS: the funnel copies them across; the sink never reconstructs either from the picture's source name.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FrameRef:
    """One picture's identity, minted at the publication site.

    ``serial`` is the job/seek epoch the picture was produced for (the page's ``_result_generation``). ``seq`` is a
    producer's own publication id when it has one (the feed's display sequence, a decoder's index). ``pts`` is the
    picture's content time in seconds and ``index`` its stream number when named. ``path_key`` is the ``realpath``
    of the file the picture belongs to, for the file-backed producers only.
    """

    source: str                 # feed | tail | file | queue | poster
    serial: int                 # the job/seek epoch the picture was produced for
    seq: int | None = None      # the producer's own publication id, when it has one
    pts: float | None = None    # content time of this picture, seconds
    index: int | None = None    # frame index when the producer names one
    path_key: str | None = None # realpath of the file it belongs to, never a raw path
    #: The display seek generation this picture answers (`None` = a streaming frame). The display route names every
    #: picture it publishes, and the pane's held gate compares this number with the open ask EXACTLY (engine rule A9).
    #: It travels with the picture so the sink's one comparison sees the same ask the bridge did.
    seek_answer: int | None = None
    #: The picture's DECLARED origin: `INPUT` (a queue item's own file, a user-opened file, a source preview) or
    #: `RESULT` (the live tail, a finished render, a staged display frame). `None` = undeclared: the sink falls to the
    #: conservative source default, never to a guessed INPUT. It is copied from what the producer declared - never
    #: derived from the source name, and never promoted to a truth the producer did not state (phase 6a).
    origin: str | None = None
    #: The producing INSTANCE's id, issued when the producer was constructed. Together with `source` and `pts` it is
    #: the picture's identity; the result generation is a fence for RESULTS only. `None` = the producer named none.
    instance_id: int | None = None
