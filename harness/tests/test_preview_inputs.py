"""The typed input snapshot: one adapter, one read per field, no hidden defaults (plan P2a).

Why this file exists. `owner_of(page)` used to reach into the live page ten-plus times, once reading the SAME field
twice (`_queue_pane_decoder`, for emptiness and again for the clock). Between the two reads a queue selection could
land and the decision would be made from two different frames. `PreviewInputs` is the one frozen answer: `inputs_of`
reads the page once per field, and `owner_of` is pure over that snapshot.

The three proofs here are cheap and windowless: the read counter (no field twice), a constructor that names every
field (a new input is an import-time error at every construction site, not an invisible field), and the `realpath`
identity moved out of the policy and into the adapter.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import fields
from types import SimpleNamespace

import pytest

from src.ui.preview.inputs import PreviewInputs, inputs_of


class _Process:
    """`subprocess.Popen` as the adapter reads it: one `poll()`, one answer."""

    def poll(self):
        return None


class _Counted:
    """Wrap a page namespace and count every attribute read by its dotted key.

    `__getattr__` is the ONLY way in: the three bookkeeping attributes are set on the instance, so normal access to
    them never reaches it. Nested namespaces are wrapped too, so a second read of `renderProcess.poll` or
    `page_handles.proc.previewLabel` is as visible as a second read of a top-level field.
    """

    def __init__(self, reads: Counter, prefix: str, target) -> None:
        object.__setattr__(self, "_reads", reads)
        object.__setattr__(self, "_prefix", prefix)
        object.__setattr__(self, "_target", target)

    def __getattr__(self, name: str):
        key = f"{self._prefix}.{name}" if self._prefix else name
        self._reads[key] += 1
        value = getattr(self._target, name)
        if isinstance(value, SimpleNamespace):
            return _Counted(self._reads, key, value)
        return value


#: Every page attribute `inputs_of` is allowed to touch, counted once. The old owner read `_queue_pane_decoder`
#: twice: a shape changing between the two reads produced a decision no single frame ever had.
_PAGE_READS = (
    "_queue_pane_owns",
    "_queue_pane_path",
    "_queue_pane_decoder",
    "_queue_pane_input",
    "currentRenderOptions",
    "currentRenderOptions.inputFile",
    "isPreview",
    "_preview_paused",
    "_display_seek_pending",
    "renderProcess",
    "renderProcess.poll",
    "_live_tail",
    "_preview_decoder",
    "_display",
    "_display.attached",
    "_feed",
    "page_handles",
    "page_handles.proc",
    "page_handles.proc.previewLabel",
)


def _counted_page(reads: Counter, *, shown: str = "/x/./a.mkv", rendered: str = "/x/a.mkv"):
    """A page whose every raw input counts its reads."""
    page = SimpleNamespace(
        _queue_pane_owns=True,
        _queue_pane_path="/x/a.mkv",
        _queue_pane_decoder=object(),
        _queue_pane_input=shown,
        currentRenderOptions=SimpleNamespace(inputFile=rendered),
        isPreview=False,
        _preview_paused=True,
        _display_seek_pending=False,
        renderProcess=_Counted(reads, "page.renderProcess", _Process()),
        _live_tail=object(),
        _preview_decoder=object(),
        _display=SimpleNamespace(attached=True),
        _feed=object(),
        page_handles=SimpleNamespace(proc=SimpleNamespace(previewLabel=object())),
    )
    return _Counted(reads, "page", page)


def test_inputs_of_reads_each_page_field_exactly_once():
    """A frozen answer: no field is read a second time, so it cannot change between two reads in one frame."""
    reads: Counter = Counter()
    snapshot = inputs_of(_counted_page(reads))

    assert isinstance(snapshot, PreviewInputs)
    assert dict(reads) == {f"page.{name}": 1 for name in _PAGE_READS}, (
        f"each page input must be read exactly once (got {dict(reads)})")


def test_no_preview_inputs_field_has_a_default():
    """Constructing the snapshot names EVERY input: a new field breaks every construction site at import time."""
    values = {field.name: (False if field.type == "bool" else None) for field in fields(PreviewInputs)}
    assert values, "the snapshot must have fields to pin"
    for field in fields(PreviewInputs):
        with pytest.raises(TypeError, match=field.name):
            PreviewInputs(**{name: value for name, value in values.items() if name != field.name})


@pytest.mark.parametrize("shown,rendered,expected", (
    ("/x/a.mkv", "/y/b.mkv", False),
    ("/x/./a.mkv", "/x/a.mkv", True),
))
def test_queue_is_live_job_is_the_realpath_identity(shown, rendered, expected):
    """The `realpath` comparison lives in the adapter, not in the policy; spelling never decides it."""
    reads: Counter = Counter()
    snapshot = inputs_of(_counted_page(reads, shown=shown, rendered=rendered))
    assert snapshot.queue_is_live_job is expected
