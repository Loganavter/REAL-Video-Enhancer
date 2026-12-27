"""The previewer's identity vocabulary: origin, producer instance, picture key.

Stdlib only, no Qt, no page, no clock beyond a counter. This module is the shared language the three gates
(``sink``, ``queue_pane``, ``file_bridge``) and the W1 arbiter's ``frame.*`` rules use. It owns three facts:

* :func:`next_instance_id` - a monotonic, thread-safe id, issued when a producer is CONSTRUCTED and never
  changed afterwards. It answers "which decoder/tail is on the pane" and is deliberately unrelated to the
  result generation, which answers "is this RESULT still the answer to the render's last ask".
* :class:`FrameKey` - the picture's identity: which producer instance, which source, which moment.

Nothing here reads the page or derives a fact from another field; a caller fills only what it knows.
"""

from __future__ import annotations

import itertools
import threading
from dataclasses import dataclass

__all__ = ["FrameKey", "next_instance_id"]

#: Issued ids start at 1 and are never reused. The lock makes the counter safe when a decoder is built on a
#: worker thread while the GUI thread builds another: two live instances must never share an identity.
_ids = itertools.count(1)
_id_lock = threading.Lock()


def next_instance_id() -> int:
    """Issue the next producer instance id (1, 2, 3, ...), once per construction, never reused."""
    with _id_lock:
        return next(_ids)


@dataclass(frozen=True)
class FrameKey:
    """One picture's identity: the source it names, the instance that produced it, its content moment."""

    source: str
    instance: int
    moment: float | None = None
