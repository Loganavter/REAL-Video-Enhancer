"""`QueueService` - the queue's public command API: typed results, no widget, no modal.

`RenderQueue` is the internal store (Q1: data only, one view hook). This module is the boundary a
consumer without a window (the capture channel, a test, a future second process) uses to command the
queue and read it back:

* ``add(input, output, *, overwrite=False)`` and ``add_many(items, *, overwrite=False)`` answer a
  frozen result - ``Added(indices=...)`` or ``OverwriteRequired(paths=..., message=...)`` - never a
  magic string and never a dialog. The overwrite POLICY belongs here; the QUESTION belongs to the
  page (a person's button) or to the channel (a refusal).
* ``add_many`` is ATOMIC: with ``overwrite=False``, if any target output already exists the whole
  batch refuses and nothing is mutated.
* ``rows()`` is an immutable snapshot (index, input, output, status, progress, error, fps, eta) -
  the shape ``queue:rows`` reads in Q3.

The module imports no Qt type and opens no dialog. The predicate that decides "would the page ask?"
is the page's own (``ProcessTab.would_ask_for_overwrite`` / ``OVERWRITE_QUESTION``); both are
injected or imported lazily, so importing this module never drags Qt in.

Why the constructor takes a store: the service is not a second queue. It owns the decision and the
batch write; the rows, the lock and the statuses stay in ``RenderQueue``.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Added:
    """The rows this command added, by their indices in the store after the write."""

    indices: tuple[int, ...]


@dataclass(frozen=True)
class OverwriteRequired:
    """The command refused because an output exists - the caller asks (page) or refuses (channel).

    ``message`` is the dialog's own sentence, so a refusal and the question cannot drift;
    ``paths`` is every conflicting output (all of them for an atomic batch, the one for a single add).
    """

    paths: tuple[str, ...]
    message: str


@dataclass(frozen=True)
class RowSnapshot:
    """One queue row as a read-only value - what the channel paints/reads, with no widget behind it."""

    index: int
    input: str
    output: str
    status: str
    progress: float | None
    error: str
    fps: float
    eta: float | None


class _SimpleRow:
    """The smallest row `RenderQueue.add` accepts, for a caller that hands over two paths only.

    The app always passes the page's `RenderOptions`; this is what keeps the documented
    ``add(input, output)`` interface usable without a page (a test, a future consumer).
    """

    def __init__(self, input_path: str, output_path: str) -> None:
        self.inputFile = input_path
        self.outputPath = output_path
        self.videoFrameCount = 0
        self.videoFps = 1
        self.state = None


def _default_message() -> str:
    """The dialog's own sentence, from the one module that owns it (lazy: this file stays Qt-free)."""
    from ..tabs.ProcessTab import OVERWRITE_QUESTION

    return OVERWRITE_QUESTION


def _default_exists(path: str) -> bool:
    """The page's own predicate, not a second copy of `os.path.isfile` (lazy for the same reason)."""
    from ..tabs.ProcessTab import would_ask_for_overwrite

    return would_ask_for_overwrite(path)


def _item_paths(item) -> tuple[str, str]:
    """Read `(input, output)` off a row object or a two-tuple; anything else is a caller bug, named."""
    output = getattr(item, "outputPath", None)
    if output is not None:
        return str(getattr(item, "inputFile", "") or ""), str(output)
    if isinstance(item, (tuple, list)) and len(item) == 2:
        return str(item[0] or ""), str(item[1] or "")
    raise TypeError(f"queue item must be a row (inputFile/outputPath) or an (input, output) pair: {item!r}")


class QueueService:
    """The queue's commands: typed results, atomic batches, and a frozen row snapshot.

    ``store`` is a `RenderQueue`. ``make_options(input, output)`` builds the app's `RenderOptions`
    when a caller passes paths only; the page also passes the row it already built (the widgets that
    decide the render settings live there, not here). ``exists(path)`` and ``message`` are injectable
    so a test can run the service with no Qt and no tab.
    """

    def __init__(self, store, *, make_options=None, exists=None, message=None) -> None:
        self._store = store
        self._make_options = make_options
        self._exists = exists or _default_exists
        self._message = message

    # -- add -------------------------------------------------------------------------------------

    def add(self, input_path, output_path, *, overwrite: bool = False, renderable=None) -> Added | OverwriteRequired:
        """Append one row, or answer what would have to be asked first.

        ``overwrite=False`` (the default) never touches the store: an existing target answer is
        ``OverwriteRequired`` and the caller decides. ``overwrite=True`` is the caller's recorded
        "yes" (the page asks, the channel never does).
        """
        input_path, output_path = str(input_path or ""), str(output_path or "")
        if not overwrite and self._exists(output_path):
            return OverwriteRequired(paths=(output_path,), message=self._message_for())
        row = self._renderable(input_path, output_path, renderable)
        start = len(self._store.getQueue())
        self._store.add(row)
        return Added(indices=(start,))

    def add_many(self, items, *, overwrite: bool = False) -> Added | OverwriteRequired:
        """Append a batch in ONE write, or refuse the WHOLE batch without mutating anything.

        A conflict anywhere refuses atomically: every conflicting output is named, and the store is
        not touched (the same rule as one add, lifted to the batch). Rows are appended in the order
        given, exactly as `RenderQueue.add_many` writes them.
        """
        prepared = []
        for item in items or ():
            # `RenderQueue.add_many` drops the `1` refusal sentinel and empty slots; do the same here.
            if item is None or isinstance(item, int):
                continue
            prepared.append((_item_paths(item), item))
        if not prepared:
            return Added(indices=())
        if not overwrite:
            conflicts = tuple(output for (_, output), _ in prepared if self._exists(output))
            if conflicts:
                return OverwriteRequired(paths=conflicts, message=self._message_for())
        rows = [self._renderable(input_path, output_path, item)
                for (input_path, output_path), item in prepared]
        start = len(self._store.getQueue())
        self._store.add_many(rows)
        return Added(indices=tuple(range(start, start + len(rows))))

    # -- rows ------------------------------------------------------------------------------------

    def rows(self) -> tuple[RowSnapshot, ...]:
        """A frozen snapshot of the queue: the shape a channel/table reads, with no widget in it."""
        snapshots = []
        for index, row in enumerate(tuple(self._store.getQueue())):
            state = getattr(row, "state", None)
            snapshots.append(RowSnapshot(
                index=index,
                input=str(getattr(row, "inputFile", "") or ""),
                output=str(getattr(row, "outputPath", "") or ""),
                status=str(getattr(state, "status", "pending") or "pending"),
                progress=getattr(state, "progress", None),
                error=str(getattr(state, "error", "") or ""),
                fps=float(getattr(state, "fps", 0.0) or 0.0),
                eta=getattr(state, "eta_seconds", None),
            ))
        return tuple(snapshots)

    # -- the store's commands --------------------------------------------------------------------

    def requeue(self) -> int:
        """Put the selected cancelled/failed rows back to `pending`; answer how many went."""
        return self._store.requeue_selected()

    def cancel(self) -> int:
        """Mark the selected rows cancelled (they stay in the queue); answer how many changed."""
        return self._store.cancel_selected()

    def remove(self) -> int:
        """Remove the selected rows; answer how many went."""
        return self._store.removeSelected()

    def move(self, direction: str = "up") -> bool:
        """Move the selected block one place; answer whether anything moved."""
        return self._store.moveSelected(direction)

    def take_next_pending(self):
        """The next pending row, marked `rendering`, or None - the pass's one-at-a-time take."""
        return self._store.take_next_pending()

    def mark_rendering(self, row) -> None:
        self._store.mark_rendering(row)

    def mark_finished(self, row, *, ok: bool = True, error: str = "") -> None:
        self._store.mark_finished(row, ok=ok, error=error)

    def update_progress(self, row, fraction=None, *, fps=None, eta_seconds=None) -> None:
        self._store.update_progress(row, fraction, fps=fps, eta_seconds=eta_seconds)

    # -- internals -------------------------------------------------------------------------------

    def _renderable(self, input_path: str, output_path: str, row):
        if row is not None and not isinstance(row, (tuple, list)):
            return row
        if self._make_options is not None:
            return self._make_options(input_path, output_path)
        return _SimpleRow(input_path, output_path)

    def _message_for(self) -> str:
        message = self._message
        if callable(message):
            message = message()
        if message is None:
            return _default_message()
        return str(message)


__all__ = ["Added", "OverwriteRequired", "RowSnapshot", "QueueService"]
