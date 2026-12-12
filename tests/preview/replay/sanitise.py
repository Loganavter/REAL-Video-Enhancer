"""Replace absolute user paths in a recorded line with stable, non-identifying ones.

Two placeholders, chosen by WHERE the path lived rather than by its extension:

* ``/home/<user>/...`` and ``~/...`` -> ``/media/clip.mov``
* ``/tmp/...``                     -> ``/media/out.mkv``

The mapping is deliberately many-to-one: no fixture keeps enough of a path to
reconstruct a home directory, a username or a live-artifact directory. The
replacement is stable across runs, so a diff of a fixture means a real change
in the record, not a new temp-directory name.
"""

from __future__ import annotations

import re

#: A path starts after a separator/word boundary and runs to whitespace or a quote.
#: `\` is excluded so the `key="..."` quoting used by telemetry cannot be broken.
_HOME = re.compile(r"(?<![A-Za-z0-9_/])(?:/home/[^\s\"'\\]+|~/[^\s\"'\\]+)")
_TMP = re.compile(r"(?<![A-Za-z0-9_/])/tmp/[^\s\"'\\]+")

CLIP = "/media/clip.mov"
OUT = "/media/out.mkv"


def sanitise(text: str) -> str:
    """The same text with every absolute home or ``/tmp`` path replaced.

    `/tmp` is substituted FIRST: a path such as ``/home/<user>/tmp/...`` is a
    home path, and the home rule must be the one that names it.
    """
    return _HOME.sub(CLIP, _TMP.sub(OUT, text))


def sanitise_file(src: str, dst: str) -> str:
    """Copy ``src`` through :func:`sanitise` into ``dst``; return ``dst``."""
    with open(src, encoding="utf-8", errors="replace") as handle:
        text = handle.read()
    with open(dst, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(sanitise(text))
    return dst
